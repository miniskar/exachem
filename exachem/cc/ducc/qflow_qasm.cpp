/*
 * ExaChem: Open Source Exascale Computational Chemistry Software.
 *
 * Copyright 2023-2024 Pacific Northwest National Laboratory, Battelle Memorial Institute.
 *
 * See LICENSE.txt for details
 */

#include "exachem/cc/ducc/qflow_qasm.hpp"

#if defined(USE_NWQSIM)

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

// NWQSim VQE internals (installed from the same NWQSim commit as libvqe.so)
#include <ansatz/ansatz.hpp>

namespace exachem::cc::ducc::qflow_qasm {

namespace {

// Same parsing as qflow_nwqsim's build_data_from_ops: the qubit count is max orbital index + 1.
std::size_t hamiltonian_qubits(const std::vector<std::pair<std::string, std::complex<double>>>& ops) {
  std::size_t max_index = 0;
  for(const auto& [config, coeff]: ops) {
    std::istringstream stream(config);
    std::string        token;
    while(stream >> token) {
      if(token == "+") continue;
      if(!token.empty() && token.back() == '^') token.pop_back();
      if(token.empty()) continue;
      max_index = std::max(max_index, static_cast<std::size_t>(std::stoull(token)));
    }
  }
  return max_index + 1;
}

// Same as qflow_nwqsim's parse_parameter_label: the key under which it returns each parameter.
std::vector<int> parse_parameter_label(const std::string& label) {
  std::vector<int>   indices;
  std::istringstream stream(label);
  std::string        token;
  while(stream >> token) {
    if(token == "+") continue;
    if(!token.empty() && token.back() == '^') token.pop_back();
    if(token.empty()) continue;
    indices.push_back(std::stoi(token));
  }
  std::reverse(indices.begin(), indices.end());
  return indices;
}

double evaluate(const vqe::parameter_expression& expr, const std::vector<double>& values) {
  double result = 0.0;
  for(const auto& term: expr.terms) result += values.at(term.parameter_index) * term.coefficient;
  return expr.scale * result;
}

class QasmWriter {
public:
  explicit QasmWriter(std::ostream& os): os_(os) {}
  void x(std::size_t q) { line() << "x q[" << q << "];\n"; }
  void h(std::size_t q) { line() << "h q[" << q << "];\n"; }
  void s(std::size_t q) { line() << "s q[" << q << "];\n"; }
  void sdg(std::size_t q) { line() << "sdg q[" << q << "];\n"; }
  void cx(std::size_t c, std::size_t t) { line() << "cx q[" << c << "],q[" << t << "];\n"; }
  void rz(std::size_t q, double angle) { line() << "rz(" << angle << ") q[" << q << "];\n"; }
  std::size_t count() const { return count_; }

private:
  std::ostream& line() {
    ++count_;
    return os_;
  }
  std::ostream& os_;
  std::size_t   count_{0};
};

// exp(-i angle/2 P), expanded exactly as statevector_cpu::apply_pauli does it.
void emit_pauli_rotation(QasmWriter& w, std::ostream& os, const vqe::gate& g, double angle) {
  if(g.qubits.empty()) {
    // Identity-support rotation: a global phase only, which QASM cannot (and need not) express.
    os << "// global phase rotation(" << angle << ") omitted\n";
    return;
  }
  auto basis = [&](std::size_t q) {
    const bool x = (g.pauli.x_mask >> q) & 1ULL;
    const bool z = (g.pauli.z_mask >> q) & 1ULL;
    return (x && z) ? 'Y' : (x ? 'X' : 'Z');
  };
  // NWQSim's Y "forward" basis change is the matrix H*S (S applied first), its inverse is S^dg*H.
  for(std::size_t q: g.qubits) {
    if(basis(q) == 'X') w.h(q);
    else if(basis(q) == 'Y') {
      w.s(q);
      w.h(q);
    }
  }
  const std::size_t n = g.qubits.size();
  for(std::size_t k = n; k > 1; --k) w.cx(g.qubits[k - 1], g.qubits[k - 2]);
  w.rz(g.qubits[0], angle);
  for(std::size_t k = 1; k < n; ++k) w.cx(g.qubits[k], g.qubits[k - 1]);
  for(std::size_t q: g.qubits) {
    if(basis(q) == 'X') w.h(q);
    else if(basis(q) == 'Y') {
      w.h(q);
      w.sdg(q);
    }
  }
}

} // namespace

std::size_t append_gates(std::ostream& os, const vqe::circuit& circ,
                         const std::vector<double>& values) {
  QasmWriter w(os);
  for(const auto& g: circ.gates()) {
    switch(g.kind) {
      case vqe::gate_kind::x: w.x(g.qubits.at(0)); break;
      case vqe::gate_kind::h: w.h(g.qubits.at(0)); break;
      case vqe::gate_kind::cnot: w.cx(g.qubits.at(0), g.qubits.at(1)); break;
      case vqe::gate_kind::rz:
        w.rz(g.qubits.at(0), g.parametrized ? evaluate(g.expression, values) : g.angle);
        break;
      case vqe::gate_kind::pauli_rotation:
        emit_pauli_rotation(w, os, g, evaluate(g.expression, values));
        break;
    }
  }
  return w.count();
}

std::vector<std::pair<std::vector<int>, double>>
labeled_parameters(const vqe::uccsd_ansatz& ansatz, const std::vector<double>& values) {
  // Same order and keys as qflow_nwqsim's result: excitation order, one entry per parameter label.
  std::vector<std::pair<std::vector<int>, double>> out;
  std::vector<std::string>                         seen;
  const auto&                                      map = ansatz.excitation_parameter_map();
  for(const auto& excitation: ansatz.excitations()) {
    const auto it = map.find(excitation.label);
    if(it == map.end() || it->second >= values.size()) continue;
    if(std::find(seen.begin(), seen.end(), excitation.label) != seen.end()) continue;
    seen.push_back(excitation.label);
    out.emplace_back(parse_parameter_label(excitation.label), values[it->second]);
  }
  return out;
}

std::size_t write_circuit(const std::string&                                               path,
                          const std::vector<std::pair<std::string, std::complex<double>>>& ham_terms,
                          int n_part, const vqe::vqe_options& opts,
                          const std::vector<std::pair<std::vector<int>, double>>& params,
                          const CircuitInfo&                                      info) {
  // Rebuild the ansatz exactly as qflow_nwqsim does.
  const std::size_t          nqubits = hamiltonian_qubits(ham_terms);
  vqe::molecular_environment env;
  env.n_spatial     = nqubits / 2;
  env.n_electrons   = static_cast<std::size_t>(n_part);
  env.xacc_indexing = opts.use_xacc_indexing;
  vqe::uccsd_ansatz ansatz(env, opts.trotter_steps, opts.symmetry_level);
  ansatz.build();
  const vqe::circuit& circ = ansatz.get_circuit();

  // Map the returned (excitation indices -> value) pairs back to raw parameter indices.
  std::vector<double> values(ansatz.parameter_count(), std::numeric_limits<double>::quiet_NaN());
  for(const auto& [label, index]: ansatz.excitation_parameter_map()) {
    if(index >= values.size()) continue;
    const auto key = parse_parameter_label(label);
    auto       it  = std::find_if(params.begin(), params.end(),
                                  [&](const auto& p) { return p.first == key; });
    if(it == params.end()) continue;
    if(!std::isnan(values[index]) && values[index] != it->second)
      throw std::runtime_error("qflow_qasm: conflicting values for ansatz parameter " +
                               std::to_string(index));
    values[index] = it->second;
  }
  for(std::size_t i = 0; i < values.size(); i++) {
    if(std::isnan(values[i]))
      throw std::runtime_error("qflow_qasm: no VQE value returned for ansatz parameter " +
                               std::to_string(i) + " of " + std::to_string(values.size()));
  }

  std::ofstream os(path);
  if(!os) throw std::runtime_error("qflow_qasm: cannot open " + path);
  os.precision(std::numeric_limits<double>::max_digits10);

  std::istringstream header(info.header);
  for(std::string line; std::getline(header, line);) os << "// " << line << "\n";
  os << "// VQE energy: " << info.energy << " (converged: " << (info.converged ? "yes" : "no")
     << ")\n"
     << "// UCCSD ansatz: " << nqubits << " qubits, " << n_part << " electrons, "
     << values.size() << " parameters, trotter_steps " << opts.trotter_steps
     << ", symmetry_level " << opts.symmetry_level
     << ", xacc_indexing " << (opts.use_xacc_indexing ? "on" : "off") << "\n"
     << "// Parameters bound to the optimized values; no measurements (statevector circuit).\n"
     << "OPENQASM 2.0;\n"
     << "include \"qelib1.inc\";\n"
     << "qreg q[" << nqubits << "];\n";

  const std::size_t ngates = append_gates(os, circ, values);
  os.close();
  if(!os) throw std::runtime_error("qflow_qasm: error writing " + path);
  return ngates;
}

void write_hamiltonian(const std::string&                                               path,
                       const std::vector<std::pair<std::string, std::complex<double>>>& ham_terms,
                       const std::string&                                               header) {
  std::ofstream os(path);
  if(!os) throw std::runtime_error("qflow_qasm: cannot open " + path);
  os.precision(std::numeric_limits<double>::max_digits10);
  std::istringstream hdr(header);
  for(std::string line; std::getline(hdr, line);) os << "# " << line << "\n";
  for(const auto& [config, coeff]: ham_terms)
    os << "(" << coeff.real() << ", " << coeff.imag() << ")" << config << "\n";
  os.close();
  if(!os) throw std::runtime_error("qflow_qasm: error writing " + path);
}

} // namespace exachem::cc::ducc::qflow_qasm

#endif
