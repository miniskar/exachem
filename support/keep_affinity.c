// keep_affinity.so: LD_PRELOAD shim that keeps every thread inside the CPU set the process
// started with (e.g. from taskset -c 10-20).
//
// Why: the CUDA driver sets the affinity of a thread that first uses a GPU to all CPUs (through
// syscall(SYS_sched_setaffinity, ...)), and IRIS pins its worker threads to CPU <device number>
// (pthread_setaffinity_np). Plain taskset can't prevent either. Here every such request, through
// sched_setaffinity, pthread_setaffinity_np or syscall, is intersected with the start-up set; a
// request with no CPU in that set gets the whole set.
//
// Built into install/lib/keep_affinity.so by fixme.sh (gcc -O2 -shared -fPIC ... -ldl); run.sh uses it:
//   taskset -c 10-20 mpirun --bind-to none -x LD_PRELOAD=install/lib/keep_affinity.so -n 3 ...
// mpirun needs --bind-to none: its own per-rank core binding ignores the CPU set it was started in.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

typedef long (*syscall_fn)(long, ...);
typedef int (*pthread_aff_fn)(pthread_t, size_t, const cpu_set_t*);

static syscall_fn     real_syscall;
static pthread_aff_fn real_pthread_setaffinity_np;
static cpu_set_t      start_set;
static int            have_start;

__attribute__((constructor)) static void keep_affinity_init(void) {
  real_syscall                = (syscall_fn) dlsym(RTLD_NEXT, "syscall");
  real_pthread_setaffinity_np = (pthread_aff_fn) dlsym(RTLD_NEXT, "pthread_setaffinity_np");
  CPU_ZERO(&start_set);
  have_start = real_syscall && real_syscall(SYS_sched_getaffinity, 0, sizeof(start_set), &start_set) > 0;
}

// The request restricted to the start-up set (the whole set if they don't overlap).
static void clamp(size_t size, const cpu_set_t* req, cpu_set_t* out) {
  cpu_set_t r;
  CPU_ZERO(&r);
  memcpy(&r, req, size < sizeof(r) ? size : sizeof(r));
  CPU_AND(out, &r, &start_set);
  if(CPU_COUNT(out) == 0) *out = start_set;
}

long syscall(long n, ...) {
  if(!real_syscall) real_syscall = (syscall_fn) dlsym(RTLD_NEXT, "syscall"); // before the constructor
  va_list ap;
  va_start(ap, n);
  long a[6];
  for(int i = 0; i < 6; ++i) a[i] = va_arg(ap, long);
  va_end(ap);
  if(n == SYS_sched_setaffinity && have_start && a[2]) {
    cpu_set_t c;
    clamp((size_t) a[1], (const cpu_set_t*) a[2], &c);
    return real_syscall(n, a[0], (long) sizeof(c), &c);
  }
  return real_syscall(n, a[0], a[1], a[2], a[3], a[4], a[5]);
}

int sched_setaffinity(pid_t pid, size_t size, const cpu_set_t* mask) {
  if(!have_start || !mask) return (int) real_syscall(SYS_sched_setaffinity, pid, size, mask);
  cpu_set_t c;
  clamp(size, mask, &c);
  return (int) real_syscall(SYS_sched_setaffinity, pid, sizeof(c), &c);
}

int pthread_setaffinity_np(pthread_t th, size_t size, const cpu_set_t* mask) {
  if(!have_start) return real_pthread_setaffinity_np(th, size, mask);
  cpu_set_t c;
  clamp(size, mask, &c);
  return real_pthread_setaffinity_np(th, sizeof(c), &c);
}
