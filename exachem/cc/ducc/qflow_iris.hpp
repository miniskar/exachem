/*
 * ExaChem: Open Source Exascale Computational Chemistry Software.
 *
 * Copyright 2023-2024 Pacific Northwest National Laboratory, Battelle Memorial Institute.
 *
 * See LICENSE.txt for details
 */

#pragma once

// QFLOW VQE through IRIS's "qiree" tasks (iris/include/iris/qiree.h), for USE_IRIS builds.
//
// Here ExaChem runs the VQE itself instead of calling qflow_nwqsim. Every energy evaluation
// submits one OpenQASM 2.0 program per measurement basis as an IRIS qiree task. IRIS hands each to
// QIR-EE (libcqiree.so), which runs it on NWQ-Sim and returns shot counts, and the energy is
// estimated from those counts. NWQSim's VQE library is still used, but only to build the circuit
// and the qubit Hamiltonian, with the same UCCSD ansatz and Jordan-Wigner mapping as qflow_nwqsim
// (and the same gate expansion as the qcircuits/*.qasm files).
//
// Two modes (Options::mode). "statevector" (default) asks QIR-EE for NWQ-Sim's exact final state
// vector, one task per energy evaluation, and reproduces qflow_nwqsim's energies and optimizer. In
// "shots" mode the energies are shot estimates with a statistical error of about
// sqrt(sum_groups Var/shots); a derivative-based opts.optimizer is then replaced by LN_COBYLA, and
// a noise-aware rule stops it.

#if defined(USE_NWQSIM) && defined(USE_IRIS)

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <vqe_options.hpp>

namespace exachem::cc::ducc::qflow_iris {

using HamTerms  = std::vector<std::pair<std::string, std::complex<double>>>;
using VqeParams = std::vector<std::pair<std::vector<int>, double>>;

struct Options {
  // "statevector": each energy evaluation is one qiree task in QIR-EE's statevector mode (config
  //   {"mode": "statevector"}), which returns NWQ-Sim's exact final state; ExaChem computes <H> from
  //   it and runs opts.optimizer (L-BFGS with forward-difference gradients, as qflow_nwqsim does).
  //   Simulator only. The gradient points of a step run as parallel IRIS tasks.
  // "shots": one sampled task per measurement basis and a derivative-free optimizer, as on
  //   hardware (the settings below).
  std::string   mode{"statevector"};
  std::uint32_t shots{100000}; // "shots" mode: shots per measurement basis per energy evaluation
  // CC option qflow_backend. It only selects the IRIS architecture when IRIS_ARCHS isn't set:
  // "GPU"/"NVGPU" -> IRIS_ARCHS=nwqsim (NWQ-Sim on CUDA devices), anything else -> IRIS_ARCHS=qiree.
  std::string backend{"CPU"};
  // Initial optimizer step per parameter (NLopt set_initial_step). UCCSD amplitudes are small, and
  // NLopt's default (a fraction of the [lower, upper] bounds) wastes most of a noisy budget.
  double initial_step{0.05};
  // Noise-aware stop: the optimizer stops once `noise_window` consecutive evaluations fail to lower
  // the best energy by more than `noise_sigmas` times the shot error of an evaluation. opts'
  // absolute/relative tolerances can't fire when they are below the shot noise.
  // noise_window 0 = 2 * (parameters + 1), two full COBYLA simplex rounds.
  double      noise_sigmas{2.0};
  std::size_t noise_window{0};
};

struct Result {
  double      energy{0.0};        // fresh estimate at the final parameters
  double      energy_stderr{0.0}; // its statistical (shot) error; 0 in statevector mode
  bool        converged{false};   // noise-aware stop, or an NLopt success code (as qflow_nwqsim)
  int         nlopt_status{0};
  std::string stop_reason;        // why the optimizer stopped
  VqeParams   params;             // same keys and order as qflow_nwqsim's result
  std::size_t evaluations{0};     // energy evaluations, including the final one
  std::size_t pauli_terms{0};     // non-identity Pauli terms of the qubit Hamiltonian
  std::size_t groups{0};          // measurement bases (qubit-wise commuting groups); 0 in statevector mode
  std::size_t tasks{0};           // IRIS qiree tasks submitted
  std::size_t gates{0};           // ansatz gates per program (before the basis changes)
  std::string mode;               // "statevector" or "shots"
  std::string optimizer;          // NLopt algorithm actually used
  std::string iris_archs;         // IRIS_ARCHS in effect
  int         iris_devices{0};
};

// Run the VQE for (ham_terms, n_part) with the ansatz settings, bounds, budget and tolerances of
// `opts`. Throws std::runtime_error when IRIS has no device or a qiree task returns no results.
Result run_vqe(const HamTerms& ham_terms, int n_part, const vqe::vqe_options& opts,
               const Options& iopts);

} // namespace exachem::cc::ducc::qflow_iris

#endif
