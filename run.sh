#!/bin/bash
# Run an input (default inputs/ci/h6_qflow.json) on NP MPI ranks (default 3), confined to CPUS
# (default 10-20). Output files go to the current directory.
#
# GA's MPI-PR network makes one rank per node a communication progress rank that runs no ExaChem
# code, so NP ranks give NP-1 compute ranks (each with its own GPU share and its own IRIS). NP=2 is
# the minimum: one compute rank, one IRIS instance. ExaChem without mpirun (one rank) aborts with
# "ranks per node, must be at least".
#
# taskset alone doesn't confine the run: mpirun's per-rank core binding ignores it (hence
# --bind-to none), the CUDA driver moves each GPU rank's main thread to all CPUs, and IRIS pins its
# workers to CPU 0, 1, ... install/lib/keep_affinity.so (support/keep_affinity.c, built by
# fixme.sh) keeps all of those inside CPUS.
#
# The IRIS build (fixme.sh USE_IRIS=1) runs QFLOW's VQE energies as IRIS tasks; by default on
# NWQ-Sim CUDA devices, IRIS_NWQSIM_DEVICE_FACTOR=4 per GPU. Override any IRIS_* / QIREE_* below
# from the environment, e.g. IRIS_ARCHS=qiree IRIS_LIB_QIREE=$PWD/qiree/build-nwqsim/lib/libcqiree.so
# IRIS_QIREE_DEVICE_FACTOR=8 for CPU devices.
E="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$E/setup.source" >/dev/null 2>&1
CPUS="${CPUS:-10-20}"
NP="${NP:-3}"
[ "$NP" -ge 2 ] 2>/dev/null || { echo "run.sh: NP=$NP; need at least 2 ranks (one is GA's MPI-PR progress rank)"; exit 1; }
C=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5
export LD_LIBRARY_PATH="$C/math_libs/13.2/targets/x86_64-linux/lib:$C/cuda/13.2/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OMPI_MCA_coll_hcoll_enable=0 TAMM_GPU_POOL="${TAMM_GPU_POOL:-40}"
# TAMM_IRIS_PERMUTE=1: TAMM's GPU tensor permutes run as IRIS host2cuda tasks on IRIS cuda devices
# (TAMM/src/tamm/kernels/gpu_permute_iris.{hpp,cpp}; TAMM configured with -DUSE_IRIS=ON), with the
# launchers in install/lib/tamm_permute.host2cuda.so. IRIS_ASYNC=1 also submits them without host
# waits (stream-ordered; TAMM_IRIS_PERMUTE_SUBMIT=sync|async overrides). TAMM_IRIS_PERMUTE_MIN=<n>
# keeps permutes below n elements on TAMM's direct launch.
# TAMM_IRIS_BLOCK=1: each GPU block multiply (copies, permutes, GEMM) as one IRIS task instead.
# TAMM_IRIS_BLOCK_POLICY=pinned (default: the rank's GPU) | ftf | sdq | roundrobin: the IRIS policy
# (with iris_gpu) that picks the GPU for each block task. Only pinned keeps the data local.
# The MultOps of a TAMM scheduler level share one block batch (flushed before the level barrier);
# TAMM_IRIS_BLOCK_LEVEL=0 gives one batch per MultOp.
if [ "${TAMM_IRIS_PERMUTE:-0}" = 1 ] || [ "${TAMM_IRIS_BLOCK:-0}" = 1 ]; then
  export TAMM_IRIS_PERMUTE TAMM_IRIS_BLOCK IRIS_ARCHS="${IRIS_ARCHS:-nwqsim:cuda}"
  # IRIS loads a single host2cuda library, and TAMM's kernels must be in it: a value left in the
  # shell (e.g. an IRIS test's kernel.host2cuda.so) gives "CUDA kernel:...block_multiply_host2cuda
  # not found". TAMM_HOST2CUDA=<lib> picks another build of TAMM's library.
  tamm_h2c="${TAMM_HOST2CUDA:-$E/install/lib/tamm_permute.host2cuda.so}"
  if [ -n "${IRIS_KERNEL_HOST2CUDA:-}" ] && [ "$IRIS_KERNEL_HOST2CUDA" != "$tamm_h2c" ]; then
    echo "run.sh: ignoring IRIS_KERNEL_HOST2CUDA=$IRIS_KERNEL_HOST2CUDA from the environment; using $tamm_h2c"
  fi
  export IRIS_KERNEL_HOST2CUDA="$tamm_h2c"
  [ -f "$IRIS_KERNEL_HOST2CUDA" ] || { echo "run.sh: $IRIS_KERNEL_HOST2CUDA not found (build/install TAMM with -DUSE_IRIS=ON)"; exit 1; }
fi
export IRIS_ARCHS="${IRIS_ARCHS:-nwqsim}"
export IRIS_LIB_QIREE="${IRIS_LIB_QIREE:-$E/qiree/build-nwqsim-gpu/lib/libcqiree.so}"
export IRIS_NWQSIM_DEVICE_FACTOR="${IRIS_NWQSIM_DEVICE_FACTOR:-4}"
export QIREE_NWQSIM_BACKEND="${QIREE_NWQSIM_BACKEND:-NVGPU}"
[ -f "$E/install/lib/keep_affinity.so" ] || { echo "run.sh: build install/lib/keep_affinity.so first (./fixme.sh)"; exit 1; }
# IRIS's NWQ-Sim CUDA devices need a GPU build of libcqiree whose libcudart resolves, and visible
# GPUs. Otherwise IRIS starts with no devices ("NO AVAILABLE DEVICES") and the VQE aborts; and a CPU
# libcqiree under IRIS_ARCHS=nwqsim quietly simulates on the CPU.
case ":$IRIS_ARCHS:" in *:nwqsim:*) nwqsim_arch=1 ;; *) nwqsim_arch=0 ;; esac
if [ "$nwqsim_arch" = 1 ]; then
  nwq_lib="$(dirname "$IRIS_LIB_QIREE")/libqirnwqsim.so"
  [ -f "$IRIS_LIB_QIREE" ] && [ -f "$nwq_lib" ] || { echo "run.sh: $IRIS_LIB_QIREE (or libqirnwqsim.so next to it) not found"; exit 1; }
  cudart="$(ldd "$nwq_lib" | grep 'libcudart')"
  [ -n "$cudart" ] || { echo "run.sh: $IRIS_LIB_QIREE is not a CUDA build of QIR-EE (use qiree/build-nwqsim-gpu)"; exit 1; }
  case "$cudart" in *"not found"*) echo "run.sh: libcudart not found for $nwq_lib ($cudart); check LD_LIBRARY_PATH"; exit 1 ;; esac
  if [ "${CUDA_VISIBLE_DEVICES+set}" = set ] && [ -z "$CUDA_VISIBLE_DEVICES" ]; then
    echo "run.sh: CUDA_VISIBLE_DEVICES is set but empty, so no GPU is visible"; exit 1
  fi
  ngpu="$(nvidia-smi -L 2>/dev/null | wc -l)"
  [ "$ngpu" -gt 0 ] || { echo "run.sh: nvidia-smi sees no GPU on $(hostname)"; exit 1; }
fi
# QFLOW always restarts (qflow-t_ccsd.cpp hard-codes restart = true): when <prefix>_files/ holds
# t1/t2 amplitudes for the last cycle from an earlier run, every cycle is skipped, no VQE runs and
# IRIS is never started. Remove this input's QFLOW cycle restart files so each run.sh does the VQE
# (SCF/Cholesky restart data stays). KEEP_QFLOW_RESTART=1 keeps them.
input="${1:-$E/inputs/ci/h6_qflow.json}"
if [ "${KEEP_QFLOW_RESTART:-0}" != 1 ]; then
  stem="$(basename "$input" .json)"
  old="$(find . -maxdepth 4 -path "./$stem.*_files/*" \( -name "$stem.*.qflow.cycle*" -o -name "${stem}.*_qflow_cycle_*.json" \) 2>/dev/null)"
  if [ -n "$old" ]; then
    echo "run.sh: removing $(echo "$old" | wc -l) QFLOW restart file(s) from an earlier run (KEEP_QFLOW_RESTART=1 keeps them)"
    echo "$old" | xargs rm -f
  fi
fi
echo "run.sh: $NP ranks ($((NP - 1)) compute), CPUs $CPUS on $(hostname); IRIS_ARCHS=$IRIS_ARCHS IRIS_NWQSIM_DEVICE_FACTOR=$IRIS_NWQSIM_DEVICE_FACTOR" \
     "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-<unset>} IRIS_LIB_QIREE=$IRIS_LIB_QIREE"
[ "${TAMM_IRIS_BLOCK:-0}" = 1 ] && echo "run.sh: TAMM GPU block multiplies as IRIS tasks" \
     "(IRIS_ASYNC=${IRIS_ASYNC:-0} IRIS_CUDA_PRIMARY_CONTEXT=${IRIS_CUDA_PRIMARY_CONTEXT:-0})"
[ "${TAMM_IRIS_PERMUTE:-0}" = 1 ] && echo "run.sh: TAMM permutes via IRIS host2cuda (TAMM_IRIS_PERMUTE_MIN=${TAMM_IRIS_PERMUTE_MIN:-0}," \
     "IRIS_ASYNC=${IRIS_ASYNC:-0} TAMM_IRIS_PERMUTE_SUBMIT=${TAMM_IRIS_PERMUTE_SUBMIT:-<default>}" \
     "IRIS_KERNEL_HOST2CUDA=$IRIS_KERNEL_HOST2CUDA)"
taskset -c "$CPUS" mpirun --bind-to none -x LD_PRELOAD="$E/install/lib/keep_affinity.so" -n "$NP" \
  "$E/install/bin/ExaChem" "$input"
