/*
 * ExaChem: Open Source Exascale Computational Chemistry Software.
 *
 * Copyright 2023-2024 Pacific Northwest National Laboratory, Battelle Memorial Institute.
 *
 * See LICENSE.txt for details
 */

#include "exachem/cc/ducc/qflow_iris.hpp"

#if defined(USE_NWQSIM) && defined(USE_IRIS)

#include "exachem/cc/ducc/qflow_qasm.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <mutex>
#include <sched.h>
#include <set>
#include <sstream>
#include <stdexcept>

#include <nlopt.hpp>

#include <iris/iris.h>
#include <iris/qiree.h>

// NWQSim VQE internals, used only to build the circuit and the qubit Hamiltonian
// (installed from the same NWQSim commit as libvqe.so).
#include <ansatz/ansatz.hpp>
#include <fermion_term.hpp>
#include <jw_transform.hpp>

namespace exachem::cc::ducc::qflow_iris {

namespace {

// The same parsing as qflow_nwqsim's build_data_from_ops.
vqe::hamiltonian_data fermion_data(const HamTerms& ops) {
  vqe::hamiltonian_data data;
  for(const auto& [config, coeff]: ops) {
    std::istringstream stream(config);
    std::string        token;
    vqe::fermion_term  term;
    term.coefficient = coeff;
    while(stream >> token) {
      if(token == "+") continue;
      bool creation = false;
      if(!token.empty() && token.back() == '^') {
        creation = true;
        token.pop_back();
      }
      if(token.empty()) continue;
      const std::size_t index = static_cast<std::size_t>(std::stoull(token));
      data.max_index          = std::max(data.max_index, index);
      term.operators.push_back(
        {index, creation ? vqe::fermion_op_kind::creation : vqe::fermion_op_kind::annihilation});
    }
    if(term.operators.empty()) data.constant += coeff;
    else data.terms.push_back(std::move(term));
  }
  return data;
}

struct Term {
  std::uint64_t support; // qubits the Pauli string acts on (x | z)
  double        coef;
};

// Terms measured together: they agree on the basis of every qubit they share.
struct Group {
  std::vector<char> basis; // per qubit: 0 (unused), 'X', 'Y' or 'Z'
  std::vector<Term> terms;
  std::string       suffix; // basis changes + measurement
};

char pauli_at(const vqe::pauli_term& p, std::size_t q) {
  const bool x = (p.x_mask >> q) & 1ULL;
  const bool z = (p.z_mask >> q) & 1ULL;
  return (x && z) ? 'Y' : (x ? 'X' : (z ? 'Z' : 0));
}

// Greedy qubit-wise-commuting grouping, largest coefficients first.
std::vector<Group> group_terms(const std::vector<vqe::pauli_term>& paulis, std::size_t nqubits,
                               double* constant) {
  std::vector<const vqe::pauli_term*> order;
  for(const auto& p: paulis) {
    if(p.x_mask == 0 && p.z_mask == 0) *constant += p.coefficient.real();
    else if(std::abs(p.coefficient.real()) > 0.0) order.push_back(&p);
  }
  std::stable_sort(order.begin(), order.end(), [](auto a, auto b) {
    return std::abs(a->coefficient.real()) > std::abs(b->coefficient.real());
  });

  std::vector<Group> groups;
  for(const auto* p: order) {
    Group* home = nullptr;
    for(auto& g: groups) {
      bool fits = true;
      for(std::size_t q = 0; q < nqubits && fits; q++) {
        const char b = pauli_at(*p, q);
        fits         = b == 0 || g.basis[q] == 0 || g.basis[q] == b;
      }
      if(fits) {
        home = &g;
        break;
      }
    }
    if(!home) {
      groups.push_back({std::vector<char>(nqubits, 0), {}, {}});
      home = &groups.back();
    }
    for(std::size_t q = 0; q < nqubits; q++)
      if(const char b = pauli_at(*p, q)) home->basis[q] = b;
    home->terms.push_back({p->x_mask | p->z_mask, p->coefficient.real()});
  }

  for(auto& g: groups) {
    std::ostringstream os;
    for(std::size_t q = 0; q < nqubits; q++) {
      if(g.basis[q] == 'X') os << "h q[" << q << "];\n";
      else if(g.basis[q] == 'Y') os << "sdg q[" << q << "];\nh q[" << q << "];\n";
    }
    os << "measure q -> c;\n";
    g.suffix = os.str();
  }
  return groups;
}

// Thread ids of this process (/proc/self/task).
std::set<pid_t> process_threads() {
  std::set<pid_t> tids;
  std::error_code ec;
  for(const auto& e: std::filesystem::directory_iterator("/proc/self/task", ec))
    tids.insert(static_cast<pid_t>(std::stol(e.path().filename().string())));
  return tids;
}

// One IRIS runtime per process, created on first use so only ranks that run VQEs pay for it.
int iris_devices(const std::string& backend, std::string* archs) {
  static std::once_flag once;
  static int            ndevs = 0;
  std::call_once(once, [&] {
    std::string b = backend;
    std::transform(b.begin(), b.end(), b.begin(), [](unsigned char c) { return std::toupper(c); });
    setenv("IRIS_ARCHS", (b == "GPU" || b == "NVGPU") ? "nwqsim" : "qiree", /*overwrite=*/0);

    // IRIS's Worker constructor pins the calling thread to CPU <device number> (0, 1, ...), and
    // the worker threads it then starts inherit that, whatever CPUs this rank was given (taskset,
    // mpirun binding) and in every rank alike. Put this thread and every thread iris_init started
    // back on this rank's own CPU set, so IRIS and NWQ-Sim run only where the rank may run.
    cpu_set_t  mask;
    const bool have_mask = sched_getaffinity(0, sizeof(mask), &mask) == 0;
    const auto before    = process_threads();
    static int argc      = 1;
    static char   name[] = "ExaChem";
    static char*  argv_[] = {name, nullptr};
    static char** argv    = argv_;
    // IRIS may already be running: with EXACHEM_IRIS_PERMUTE=1, iris_permute.cpp starts it for
    // TAMM's GPU permutes (iris_init then fails). Count only the QPU devices (QIR-EE/NWQ-Sim) the VQE runs on;
    // IRIS_ARCHS may also hold TAMM's cuda devices.
    if(iris_init(&argc, &argv, 1) == IRIS_SUCCESS) std::atexit([] { iris_finalize(); });
    int all = 0;
    iris_device_count(&all);
    for(int d = 0; d < all; d++) {
      int    type = 0;
      size_t size = 0;
      if(iris_device_info(d, iris_type, &type, &size) == IRIS_SUCCESS && (type & iris_qpu)) ndevs++;
    }
    if(have_mask) {
      sched_setaffinity(0, sizeof(mask), &mask);
      for(pid_t tid: process_threads())
        if(!before.count(tid)) sched_setaffinity(tid, sizeof(mask), &mask);
    }
  });
  const char* env = std::getenv("IRIS_ARCHS");
  *archs          = env ? env : "";
  return ndevs;
}

class Estimator {
public:
  Estimator(const vqe::circuit& circ, std::size_t nqubits, const std::vector<Group>& groups,
            double constant, std::uint32_t shots, int ndevs)
    : circ_(circ), nqubits_(nqubits), groups_(groups), constant_(constant), shots_(shots),
      ndevs_(ndevs) {}

  // <H> at circuit parameters `values`; *stderr_out gets its shot error.
  double operator()(const std::vector<double>& values, double* stderr_out = nullptr) {
    std::ostringstream os;
    os.precision(std::numeric_limits<double>::max_digits10);
    os << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << nqubits_ << "];\ncreg c["
       << nqubits_ << "];\n";
    gates_ = qflow_qasm::append_gates(os, circ_, values);
    const std::string body = os.str();

    double energy = constant_, variance = 0.0;
    // Bound the tasks in flight: each holds a (shots + 2)-record result buffer. Keep about 1 GiB
    // of them, but at least one per IRIS device.
    const std::size_t record_bytes = (std::size_t{shots_} + 2) * sizeof(CQireeResultRecord);
    const std::size_t kBatch =
      std::max<std::size_t>({1, static_cast<std::size_t>(ndevs_), (std::size_t{1} << 30) / record_bytes});
    for(std::size_t first = 0; first < groups_.size(); first += kBatch) {
      const std::size_t                  n = std::min(kBatch, groups_.size() - first);
      std::vector<iris::qiree::QireeTask> tasks(n);
      for(std::size_t i = 0; i < n; i++) {
        auto& t   = tasks[i];
        t.backend = "nwqsim";
        t.program = body + groups_[first + i].suffix;
        t.config  = "null";
        t.shots   = shots_;
        t.submit(/*sync=*/0);
      }
      for(std::size_t i = 0; i < n; i++) {
        auto& t = tasks[i];
        iris_task_wait(t.task);
        const auto counts = t.counts();
        t.release();
        ++ntasks_;

        // Per-shot value of this group's operator for outcome k (bit q = qubit q), then its mean
        // and variance over the shots.
        std::uint64_t total = 0;
        double        sum = 0.0, sum2 = 0.0;
        for(const auto& [key, count]: counts) {
          double v = 0.0;
          for(const auto& term: groups_[first + i].terms)
            v += (std::popcount(key & term.support) & 1) ? -term.coef : term.coef;
          total += count;
          sum += v * static_cast<double>(count);
          sum2 += v * v * static_cast<double>(count);
        }
        if(total != shots_)
          throw std::runtime_error(
            "[QFlow][IRIS] qiree task returned " + std::to_string(total) + " of " +
            std::to_string(shots_) +
            " shots (is IRIS_LIB_QIREE a libcqiree.so built with QIREE_USE_NWQSIM=ON?)");
        const double mean = sum / shots_;
        energy += mean;
        variance += std::max(0.0, sum2 / shots_ - mean * mean) / shots_;
      }
    }
    ++evaluations_;
    if(stderr_out) *stderr_out = std::sqrt(variance);
    return energy;
  }

  std::size_t evaluations() const { return evaluations_; }
  std::size_t tasks() const { return ntasks_; }
  std::size_t gates() const { return gates_; }

private:
  const vqe::circuit&       circ_;
  std::size_t               nqubits_;
  const std::vector<Group>& groups_;
  double                    constant_;
  std::uint32_t             shots_;
  int                       ndevs_;
  std::size_t               evaluations_{0}, ntasks_{0}, gates_{0};
};

// NWQSim's statevector_cpu::expectation, ported as is (same masks and phase conventions as the
// Pauli terms its Jordan-Wigner transform produces).
double expectation(const std::vector<std::complex<double>>& a, const vqe::pauli_term& term) {
  const std::uint64_t x_mask = term.x_mask, z_mask = term.z_mask;
  const std::size_t   y_count = static_cast<std::size_t>(std::popcount(x_mask & z_mask));
  const double        sign    = (y_count / 2) % 2 ? -1.0 : 1.0;
  const bool          odd_y   = (y_count & 1) != 0;
  const std::size_t   dim     = a.size();
  double              value   = 0.0;
  if(x_mask == 0) {
    for(std::size_t idx = 0; idx < dim; ++idx) {
      const double p = std::norm(a[idx]);
      value += (std::popcount(idx & z_mask) & 1) ? -p : p;
    }
    return term.coefficient.real() * value;
  }
  const unsigned    max_x      = 63U - static_cast<unsigned>(std::countl_zero(x_mask));
  const std::size_t mask_lower = (std::size_t{1} << max_x) - 1;
  const std::size_t mask_upper = ~((std::size_t{1} << (max_x + 1)) - 1);
  for(std::size_t i = 0; i < dim / 2; ++i) {
    const std::size_t idx0 = ((i << 1) & mask_upper) | (i & mask_lower);
    const std::size_t idx1 = idx0 ^ x_mask;
    const double a0_r = a[idx0].real(), a0_i = a[idx0].imag();
    const double a1_r = a[idx1].real(), a1_i = a[idx1].imag();
    double       v0, v1;
    if(odd_y) {
      v0 = -a1_i * a0_r + a0_i * a1_r;
      v1 = -a0_i * a1_r + a1_i * a0_r;
    }
    else {
      v0 = a1_r * a0_r + a1_i * a0_i;
      v1 = a1_r * a0_r + a0_i * a1_i;
    }
    v0 *= sign;
    v1 *= sign;
    double contrib = (std::popcount(idx0 & z_mask) & 1) ? -v0 : v0;
    contrib += (std::popcount(idx1 & z_mask) & 1) ? -v1 : v1;
    value += contrib;
  }
  return term.coefficient.real() * value;
}

// Exact energies: one qiree task in QIR-EE statevector mode per parameter point.
class SvEstimator {
public:
  SvEstimator(const vqe::circuit& circ, std::size_t nqubits,
              const std::vector<vqe::pauli_term>& paulis, int ndevs)
    : circ_(circ), nqubits_(nqubits), paulis_(paulis), ndevs_(ndevs) {}

  // <H> at each point (all circuit parameters per point), computed concurrently.
  std::vector<double> operator()(const std::vector<std::vector<double>>& points) {
    const std::size_t dim = std::size_t{1} << nqubits_;
    // Result buffer: header + dim amplitude records (QireeTask allocates shots + 2).
    const auto        shots = static_cast<std::uint32_t>(dim + 1);
    const std::size_t record_bytes = (dim + 3) * sizeof(CQireeResultRecord);
    const std::size_t batch        = std::max<std::size_t>(
      {1, static_cast<std::size_t>(ndevs_), (std::size_t{1} << 30) / record_bytes});

    std::vector<double> energies(points.size());
    for(std::size_t first = 0; first < points.size(); first += batch) {
      const std::size_t                   n = std::min(batch, points.size() - first);
      std::vector<iris::qiree::QireeTask> tasks(n);
      for(std::size_t i = 0; i < n; i++) {
        std::ostringstream os;
        os.precision(std::numeric_limits<double>::max_digits10);
        os << "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[" << nqubits_ << "];\n";
        gates_ = qflow_qasm::append_gates(os, circ_, points[first + i]);
        auto& t   = tasks[i];
        t.backend = "nwqsim";
        t.program = os.str();
        t.config  = "{\"mode\": \"statevector\"}";
        t.shots   = shots;
        t.submit(/*sync=*/0);
      }
      for(std::size_t i = 0; i < n; i++) {
        auto& t = tasks[i];
        iris_task_wait(t.task);
        ++ntasks_;
        const auto& rec = t.records;
        if(rec[0].key != kStatevectorTag || rec[0].count != dim) {
          t.release();
          throw std::runtime_error(
            "[QFlow][IRIS] qiree task returned no state vector (IRIS_LIB_QIREE must be a "
            "libcqiree.so with QIR-EE's statevector mode, built with QIREE_USE_NWQSIM=ON)");
        }
        std::vector<std::complex<double>> amp(dim);
        for(std::size_t k = 0; k < dim; k++) {
          double re, im;
          std::memcpy(&re, &rec[1 + k].key, sizeof re);
          std::memcpy(&im, &rec[1 + k].count, sizeof im);
          amp[k] = {re, im};
        }
        t.release();
        double e = 0.0;
        for(const auto& p: paulis_) e += expectation(amp, p);
        energies[first + i] = e;
      }
    }
    evaluations_ += points.size();
    return energies;
  }

  std::size_t evaluations() const { return evaluations_; }
  std::size_t tasks() const { return ntasks_; }
  std::size_t gates() const { return gates_; }

private:
  // QIR-EE's QIREE_STATEVECTOR_TAG ("STATEVEC"), the key of the header record.
  static constexpr std::uint64_t      kStatevectorTag = 0x5354415445564543ULL;
  const vqe::circuit&                 circ_;
  std::size_t                         nqubits_;
  const std::vector<vqe::pauli_term>& paulis_;
  int                                 ndevs_;
  std::size_t                         evaluations_{0}, ntasks_{0}, gates_{0};
};

struct SvObjectiveCtx {
  SvEstimator*        estimate;
  std::vector<double> values; // all circuit parameters; the optimizer drives the first n
  double              step;   // forward-difference step (opts.gradient_step)
};

// Value and, when NLopt asks, the forward-difference gradient that qflow_nwqsim uses; the n+1
// points go to IRIS together.
double sv_objective(const std::vector<double>& x, std::vector<double>& grad, void* data) {
  auto* ctx = static_cast<SvObjectiveCtx*>(data);
  std::vector<std::vector<double>> points(1 + grad.size(), ctx->values);
  std::copy(x.begin(), x.end(), points[0].begin());
  for(std::size_t i = 0; i < grad.size(); i++) {
    std::copy(x.begin(), x.end(), points[1 + i].begin());
    points[1 + i][i] += ctx->step;
  }
  const auto e = (*ctx->estimate)(points);
  for(std::size_t i = 0; i < grad.size(); i++) grad[i] = (e[1 + i] - e[0]) / ctx->step;
  return e[0];
}

struct ObjectiveCtx {
  Estimator*          estimate;
  std::vector<double> values; // all circuit parameters; the optimizer drives the first n
  // Noise-aware stop (Options::noise_sigmas / noise_window).
  double              sigmas;
  std::size_t         window;
  double              best{std::numeric_limits<double>::infinity()};
  std::vector<double> best_x;
  std::size_t         stale{0}; // evaluations since the best improved by more than sigmas * error
  bool                noise_stop{false};
};

double objective(const std::vector<double>& x, std::vector<double>& grad, void* data) {
  auto* ctx = static_cast<ObjectiveCtx*>(data);
  if(!grad.empty()) std::fill(grad.begin(), grad.end(), 0.0); // derivative-free only
  std::copy(x.begin(), x.end(), ctx->values.begin());
  double       error  = 0.0;
  const double energy = (*ctx->estimate)(ctx->values, &error);
  if(energy < ctx->best - ctx->sigmas * error) ctx->stale = 0;
  else ++ctx->stale;
  if(energy < ctx->best) {
    ctx->best   = energy;
    ctx->best_x = x;
  }
  if(ctx->stale >= ctx->window) {
    ctx->noise_stop = true;
    throw nlopt::forced_stop(); // NLopt stops gracefully and keeps its best point
  }
  return energy;
}

} // namespace

Result run_vqe(const HamTerms& ham_terms, int n_part, const vqe::vqe_options& opts,
               const Options& iopts) {
  const bool sv_mode = iopts.mode == "statevector";
  if(!sv_mode && iopts.mode != "shots")
    throw std::invalid_argument("[QFlow][IRIS] unknown qflow_iris_mode '" + iopts.mode +
                                "' (expected statevector or shots)");
  if(!sv_mode && iopts.shots == 0)
    throw std::invalid_argument("[QFlow][IRIS] qflow_shots must be positive");

  Result r;
  r.mode         = iopts.mode;
  r.iris_devices = iris_devices(iopts.backend, &r.iris_archs);
  if(r.iris_devices <= 0)
    throw std::runtime_error("[QFlow][IRIS] IRIS has no devices (IRIS_ARCHS=" + r.iris_archs +
                             "). Set IRIS_LIB_QIREE to a libcqiree.so built with "
                             "QIREE_USE_NWQSIM=ON, and for IRIS_ARCHS=nwqsim put libcudart.so on "
                             "LD_LIBRARY_PATH.");

  // Qubit Hamiltonian and ansatz, as qflow_nwqsim builds them.
  const auto data = fermion_data(ham_terms);
  if(data.num_qubits() % 2 != 0)
    throw std::runtime_error("[QFlow][IRIS] Hamiltonian maps to an odd number of qubits");
  const std::size_t nqubits = data.num_qubits();
  if(nqubits > (sv_mode ? 30 : 64))
    throw std::runtime_error("[QFlow][IRIS] too many qubits for " + iopts.mode + " mode");
  const auto paulis = vqe::jordan_wigner_transform(data);

  vqe::molecular_environment env;
  env.n_spatial       = nqubits / 2;
  env.n_electrons     = static_cast<std::size_t>(n_part);
  env.constant_energy = data.constant.real();
  env.xacc_indexing   = opts.use_xacc_indexing;
  vqe::uccsd_ansatz ansatz(env, opts.trotter_steps, opts.symmetry_level);
  ansatz.build();
  const std::size_t nparams = ansatz.unique_parameter_count();
  if(nparams == 0) throw std::runtime_error("[QFlow][IRIS] the UCCSD ansatz has no parameters");
  for(const auto& p: paulis)
    if(p.x_mask != 0 || p.z_mask != 0) ++r.pauli_terms;

  // Shot estimates have no usable derivative: keep a derivative-free choice, else use COBYLA.
  nlopt::algorithm alg = opts.optimizer;
  if(!sv_mode &&
     std::string(nlopt_algorithm_name(static_cast<nlopt_algorithm>(alg))).find("no-derivative") ==
       std::string::npos)
    alg = nlopt::LN_COBYLA;
  nlopt::opt opt(alg, nparams);
  r.optimizer = opt.get_algorithm_name();

  // The same optimizer settings as qflow_nwqsim (vqe_runner.cpp).
  const double lower = std::min(opts.lower_bound, opts.upper_bound);
  const double upper = std::max(opts.lower_bound, opts.upper_bound);
  opt.set_lower_bounds(std::vector<double>(nparams, lower));
  opt.set_upper_bounds(std::vector<double>(nparams, upper));
  if(opts.max_evaluations > 0) opt.set_maxeval(static_cast<int>(opts.max_evaluations));
  if(opts.max_time > 0) opt.set_maxtime(opts.max_time);
  if(opts.relative_tolerance >= 0) opt.set_ftol_rel(opts.relative_tolerance);
  if(opts.absolute_tolerance >= 0) opt.set_ftol_abs(opts.absolute_tolerance);
  if(std::isfinite(opts.stop_value)) opt.set_stopval(opts.stop_value);
  for(const auto& [name, value]: opts.algorithm_parameters) opt.set_param(name.c_str(), value);

  std::vector<double> x(nparams, 0.0);
  if(opts.initial_parameters.size() == nparams) x = opts.initial_parameters;
  double        best   = 0.0;
  nlopt::result status = nlopt::FAILURE;
  auto          run    = [&] {
    try {
      status = opt.optimize(x, best);
    } catch(const nlopt::forced_stop&) {
      status = nlopt::FORCED_STOP;
    } catch(const std::exception& e) {
      // As qflow_nwqsim does: report, and return the best point found (not converged).
      std::cerr << "[QFlow][IRIS] NLopt optimization failed: " << e.what() << std::endl;
    }
  };

  std::vector<double> values(ansatz.parameter_count(), 0.0);
  bool                noise_stop = false;
  std::size_t         window     = 0;
  if(sv_mode) {
    SvEstimator    estimate(ansatz.get_circuit(), nqubits, paulis, r.iris_devices);
    SvObjectiveCtx ctx{&estimate, values, opts.gradient_step};
    opt.set_min_objective(sv_objective, &ctx);
    run();
    std::copy(x.begin(), x.end(), values.begin());
    r.energy      = best; // exact, as qflow_nwqsim reports it
    r.evaluations = estimate.evaluations();
    r.tasks       = estimate.tasks();
    r.gates       = estimate.gates();
  }
  else {
    double     constant = 0.0;
    const auto groups   = group_terms(paulis, nqubits, &constant);
    r.groups            = groups.size();
    window              = iopts.noise_window ? iopts.noise_window : 2 * (nparams + 1);
    Estimator    estimate(ansatz.get_circuit(), nqubits, groups, constant, iopts.shots,
                          r.iris_devices);
    ObjectiveCtx ctx{&estimate, values, iopts.noise_sigmas, window};
    if(iopts.initial_step > 0) opt.set_initial_step(iopts.initial_step);
    opt.set_min_objective(objective, &ctx);
    run();
    if(!ctx.best_x.empty()) x = ctx.best_x;
    noise_stop = ctx.noise_stop;
    // The minimum over noisy evaluations is biased low; report a fresh estimate instead.
    std::copy(x.begin(), x.end(), values.begin());
    r.energy      = estimate(values, &r.energy_stderr);
    r.evaluations = estimate.evaluations();
    r.tasks       = estimate.tasks();
    r.gates       = estimate.gates();
  }

  if(noise_stop) {
    r.stop_reason = "no improvement beyond " + std::to_string(iopts.noise_sigmas).substr(0, 4) +
                    " sigma (shot error) in " + std::to_string(window) + " evaluations";
  }
  else {
    switch(status) {
      case nlopt::SUCCESS: r.stop_reason = "NLopt success"; break;
      case nlopt::STOPVAL_REACHED: r.stop_reason = "stop value reached"; break;
      case nlopt::FTOL_REACHED: r.stop_reason = "energy tolerance reached"; break;
      case nlopt::XTOL_REACHED: r.stop_reason = "parameter tolerance reached"; break;
      case nlopt::MAXEVAL_REACHED: r.stop_reason = "evaluation limit reached"; break;
      case nlopt::MAXTIME_REACHED: r.stop_reason = "time limit reached"; break;
      default: r.stop_reason = "NLopt status " + std::to_string(static_cast<int>(status)); break;
    }
  }
  r.converged    = noise_stop || status > 0;
  r.nlopt_status = static_cast<int>(status);
  r.params       = qflow_qasm::labeled_parameters(ansatz, values);
  return r;
}

} // namespace exachem::cc::ducc::qflow_iris

#endif
