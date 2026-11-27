/*
 * ExaChem: Open Source Exascale Computational Chemistry Software.
 *
 * Copyright 2023-2024 Pacific Northwest National Laboratory, Battelle Memorial Institute.
 *
 * See LICENSE.txt for details
 */

#pragma once

// Writes the quantum circuit that NWQSim's qflow_nwqsim simulated for one QFLOW combination as an
// OpenQASM 2.0 file, with the optimized VQE parameters bound. The file runs as-is with NWQSim's
// QASM frontend (NWQ-Sim/build/qasm/nwq_qasm -q <file>) and other OpenQASM 2.0 tools.
//
// qflow_nwqsim keeps its circuit internal and returns only the energy and the parameters keyed by
// excitation. The UCCSD circuit depends only on the qubit count, the electron count and the ansatz
// options, not on the Hamiltonian coefficients. So the writer rebuilds the identical
// vqe::uccsd_ansatz and binds the returned parameters to it. Gates are expanded exactly as NWQSim's
// CPU statevector applies them (including its Y-basis change), so the file reproduces the
// simulated state.

#if defined(USE_NWQSIM)

#include <complex>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include <vqe_options.hpp>

namespace vqe {
class circuit;
class uccsd_ansatz;
} // namespace vqe

namespace exachem::cc::ducc::qflow_qasm {

struct CircuitInfo {
  std::string header; // free-form provenance text, written as // comments at the top
  double      energy{0.0};
  bool        converged{false};
};

// Append the gates of `circ` as OpenQASM 2.0 statements, with `values[i]` bound to circuit parameter
// i. Only the statements are written (no header or qreg). Returns the number of gates written.
std::size_t append_gates(std::ostream& os, const vqe::circuit& circ,
                         const std::vector<double>& values);

// The parameters of `ansatz` keyed by excitation, in the form and order qflow_nwqsim returns them.
// `values[i]` is the value of circuit parameter i.
std::vector<std::pair<std::vector<int>, double>>
labeled_parameters(const vqe::uccsd_ansatz& ansatz, const std::vector<double>& values);

// Write the circuit for (ham_terms, n_part, opts) with parameters `params` (as returned by
// qflow_nwqsim) to `path`. Returns the number of gates written. Throws std::runtime_error when a
// parameter cannot be matched to the rebuilt ansatz or the file cannot be written.
std::size_t write_circuit(const std::string&                                               path,
                          const std::vector<std::pair<std::string, std::complex<double>>>& ham_terms,
                          int n_part, const vqe::vqe_options& opts,
                          const std::vector<std::pair<std::vector<int>, double>>& params,
                          const CircuitInfo&                                      info);

// Write the fermionic Hamiltonian in NWQSim's .hamil text format ("(re, im)<operators>" per line;
// readable by parseHamiltonianFile / vqe::read_hamiltonian_file). With the circuit file, this lets
// the VQE energy be reproduced from NWQSim alone. `header` lines are written as # comments.
void write_hamiltonian(const std::string&                                               path,
                       const std::vector<std::pair<std::string, std::complex<double>>>& ham_terms,
                       const std::string&                                               header);

} // namespace exachem::cc::ducc::qflow_qasm

#endif
