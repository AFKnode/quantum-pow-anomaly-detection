# qiskit_kernel.py
# The quantum kernel of the OC-SVM, built and run in Qiskit.
# Install:  pip install qiskit qiskit-aer
#
# Three ways to get a kernel value k(x, y) = |<phi(x)|phi(y)>|^2:
#   1. qiskit_states(): exact statevectors from Qiskit (used for the full benchmark)
#   2. shot_kernel():   the hardware method. Run U(x), then U(y)^dagger, measure all qubits,
#                       and k(x, y) = probability of measuring 00000. Estimated from shots.
#   3. resource_report(): transpile one kernel circuit to real hardware gates and count them.

# numpy for arrays.
import numpy as np
# QuantumCircuit builds circuits; transpile rewrites them into a hardware gate set.
from qiskit import QuantumCircuit, transpile
# ParameterVector holds symbolic angles that we fill in with each row's features.
from qiskit.circuit import ParameterVector
# Statevector simulates a circuit exactly.
from qiskit.quantum_info import Statevector

# Number of times the encoding block is repeated (same as detectors.py).
REPS = 2


def feature_map(params):
    # One qubit per feature.
    d = len(params)
    # Empty circuit with d qubits.
    qc = QuantumCircuit(d)
    # Repeat the encoding block.
    for _ in range(REPS):
        # Hadamard on every qubit: equal superposition.
        for q in range(d):
            # Apply H.
            qc.h(q)
        # Feature q rotates qubit q around Z by angle 2 * x_q.
        for q in range(d):
            # Apply RZ.
            qc.rz(2 * params[q], q)
        # Neighbouring qubits get a phase that depends on BOTH features (ZZ interaction).
        for q in range(d - 1):
            # Entangle qubit q with qubit q+1.
            qc.cx(q, q + 1)
            # Rotate by the product of the two features.
            qc.rz(2 * params[q] * params[q + 1], q + 1)
            # Undo the entangling gate.
            qc.cx(q, q + 1)
    # Return the parametrized circuit U(x).
    return qc


def kernel_circuit(d):
    # Two symbolic feature vectors: a = x, b = y.
    a, b = ParameterVector("a", d), ParameterVector("b", d)
    # U(a) followed by U(b)^dagger.
    qc = feature_map(a).compose(feature_map(b).inverse())
    # Measure every qubit; the all-zero outcome has probability |<phi(b)|phi(a)>|^2.
    qc.measure_all()
    # Return the circuit and its parameters.
    return qc, a, b


def qiskit_states(X):
    # X: (rows, d) angles. Returns (rows, 2^d) exact state vectors computed by Qiskit.
    d = X.shape[1]
    # Symbolic parameters.
    x = ParameterVector("x", d)
    # Build the circuit once.
    fm = feature_map(x)
    # Identical rows give identical states, so simulate each DISTINCT row only once.
    uniq, inverse = np.unique(X, axis=0, return_inverse=True)
    # One state per distinct row.
    out = np.empty((len(uniq), 2 ** d), dtype=complex)
    # Visit each distinct row.
    for i, row in enumerate(uniq):
        # Fill the angles in, simulate exactly, keep the amplitudes.
        out[i] = Statevector(fm.assign_parameters({x: row})).data
    # Copy each distinct state back to every row that had it.
    return out[inverse.reshape(-1)]


def shot_kernel(XA, XB, shots, seed=0):
    # Estimate k(a, b) for every pair from `shots` measurements, as real hardware would.
    from qiskit.primitives import StatevectorSampler
    # Number of features.
    d = XA.shape[1]
    # The compute-uncompute circuit.
    qc, a, b = kernel_circuit(d)
    # A random GENERATOR (not an integer) so every circuit gets fresh, independent measurement noise.
    # An integer seed makes Qiskit reuse the same random numbers for every circuit (correlated errors).
    sampler = StatevectorSampler(seed=np.random.default_rng(seed))
    # Every pair (i, j) as one parameter binding. Qiskit orders parameters by name: a[0..d-1], b[0..d-1].
    pairs = np.array([np.concatenate([xa, xb]) for xa in XA for xb in XB])
    # Run all bindings in one job.
    result = sampler.run([(qc, pairs)], shots=shots).result()[0]
    # Counts for every binding (measure_all names the register "meas").
    bitarray = result.data.meas
    # Raw measured bits, packed into bytes: shape (bindings, shots, bytes per outcome).
    raw = bitarray.array
    # A shot measured 00000 when all its bytes are zero; average over shots for each binding.
    zeros = (raw == 0).all(axis=-1).mean(axis=-1)
    # Reshape into a kernel matrix.
    return zeros.reshape(len(XA), len(XB))


def resource_report(d):
    # One kernel circuit, transpiled to a typical superconducting gate set.
    qc, _, _ = kernel_circuit(d)
    # Basis gates: arbitrary Z rotations, square-root-of-X, X and CNOT.
    t = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=1)
    # Gate counts by name.
    ops = dict(t.count_ops())
    # Report qubits, depth and gate counts (measurements excluded from the gate total).
    return {"qubits": t.num_qubits, "depth": t.depth(), "cx": ops.get("cx", 0),
            "single_qubit": sum(v for k, v in ops.items() if k not in ("cx", "measure", "barrier")),
            "ops": ops}
