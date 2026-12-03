# detectors.py
# Two one-class SVMs that learn "normal" miner behaviour and flag what falls outside it.
# The ONLY difference between them is the kernel (the similarity measure):
#   Quantum OC-SVM : k(x, y) = |<phi(x)|phi(y)>|^2, where |phi(x)> is made by a quantum circuit
#   RBF OC-SVM     : k(x, y) = exp(-gamma * |x - y|^2), the standard classical kernel
# Same features, same training rows, same bandwidth rule, same threshold rule.

# perf_counter measures run time.
from time import perf_counter

# numpy for arrays.
import numpy as np
# One-class SVM with a precomputed kernel.
from sklearn.svm import OneClassSVM

# Feature columns (5 features -> 5 qubits).
FEATURES = ["f_blocks", "f_burst", "f_orphaned", "f_empty", "f_codark"]
# Fraction of training points allowed outside the learned region.
NU = 0.05
# Maximum training rows (kernel training cost grows with the square of this).
MAX_TRAIN = 1500
# Rows scored per chunk (limits memory).
CHUNK = 4000
# Bandwidth candidates (quantum: angle scale; RBF: gamma).
Q_GRID = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
# RBF gamma candidates.
R_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
# Hardware estimate: each kernel entry is a probability estimated from shots.
# Standard error <= 1 / (2 sqrt(shots)); for +-0.02 we need 625 shots per entry.
SHOTS_PER_ENTRY = 625
# Which simulator builds the quantum states: "qiskit" (qiskit_kernel.py) or "numpy" (fast twin below).
BACKEND = "qiskit"


# ------------------------------------------------------------------
# Quantum feature map, simulated for many rows at once
# ------------------------------------------------------------------

def _apply_h(psi, q):
    # psi has shape (rows, 2, 2, ..., 2); qubit q lives on axis q + 1.
    a0, a1 = np.take(psi, 0, axis=q + 1), np.take(psi, 1, axis=q + 1)
    # Hadamard: ((a0 + a1), (a0 - a1)) / sqrt(2).
    return np.stack([(a0 + a1), (a0 - a1)], axis=q + 1) / np.sqrt(2)


def _apply_rz(psi, q, theta):
    # theta has one angle per row. RZ multiplies |0> by e^(-i theta/2) and |1> by e^(+i theta/2).
    # Shape that broadcasts one phase per row over the remaining qubit axes of a half.
    shape = [len(theta)] + [1] * (psi.ndim - 2)
    # Phase for the qubit-0 half.
    p0 = np.exp(-0.5j * theta).reshape(shape)
    # Phase for the qubit-1 half.
    p1 = np.exp(0.5j * theta).reshape(shape)
    # Multiply each half by its phase and put the halves back together.
    return np.stack([np.take(psi, 0, axis=q + 1) * p0, np.take(psi, 1, axis=q + 1) * p1], axis=q + 1)


def _apply_cx(psi, c, t):
    # Copy so we can edit.
    psi = psi.copy()
    # Index selecting control = 1.
    idx = [slice(None)] * psi.ndim
    # Control qubit's axis.
    idx[c + 1] = 1
    # Inside that half, the target axis shifts down by one if it came after the control axis.
    sub = psi[tuple(idx)]
    # Target axis inside `sub`.
    t_ax = t + 1 - (1 if t > c else 0)
    # Flip the target: reverse its axis.
    psi[tuple(idx)] = np.flip(sub, axis=t_ax)
    # Return the new state.
    return psi


def feature_map_states(X, reps=2):
    # X: (rows, d) angles. Returns (rows, 2^d) state vectors, qubit 0 = lowest bit.
    n, d = X.shape
    # Every row starts in |00..0>.
    psi = np.zeros((n,) + (2,) * d, dtype=complex)
    # Set the |00..0> amplitude to 1.
    psi[(slice(None),) + (0,) * d] = 1.0
    # Repeat the encoding block.
    for _ in range(reps):
        # Hadamard on every qubit.
        for q in range(d):
            # Apply.
            psi = _apply_h(psi, q)
        # RZ(2 x_q) on every qubit, one angle per row.
        for q in range(d):
            # Apply.
            psi = _apply_rz(psi, q, 2 * X[:, q])
        # Neighbour interaction: CX, RZ(2 x_q x_{q+1}), CX.
        for q in range(d - 1):
            # Entangle.
            psi = _apply_cx(psi, q, q + 1)
            # Rotate by a product of two features.
            psi = _apply_rz(psi, q + 1, 2 * X[:, q] * X[:, q + 1])
            # Un-entangle.
            psi = _apply_cx(psi, q, q + 1)
    # Flatten with qubit 0 as the lowest bit (reverse the qubit axes first).
    return np.transpose(psi, [0] + list(range(d, 0, -1))).reshape(n, -1)


def states(X):
    # Quantum states for angle rows X, built by the chosen simulator.
    if BACKEND == "qiskit":
        # Import only when needed, so the NumPy path works without Qiskit.
        from qiskit_kernel import qiskit_states
        # Exact statevectors from Qiskit.
        return qiskit_states(X)
    # Same circuit simulated directly in NumPy (checked equal to Qiskit by verify_qiskit.py).
    return feature_map_states(X)


def gates_per_kernel_circuit(d, reps=2):
    # One kernel entry needs U(x) then U(y)^dagger: twice the feature-map gates.
    per_map = reps * (d + d + 3 * (d - 1))
    # Both halves.
    return 2 * per_map


# ------------------------------------------------------------------
# Kernels
# ------------------------------------------------------------------

def q_kernel(SA, SB):
    # |<phi(a)|phi(b)>|^2 for all pairs of prepared states.
    return np.abs(SA.conj() @ SB.T) ** 2


def rbf_kernel(A, B, gamma):
    # Squared distances via |a|^2 + |b|^2 - 2 a.b (fast and memory-friendly).
    d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    # Gaussian kernel.
    return np.exp(-gamma * np.clip(d2, 0, None))


def _median_rule(kfun, grid):
    # Pick the parameter whose median off-diagonal training kernel value is closest to 0.5
    # (unsupervised; uses training rows only).
    def gap(g):
        # Kernel among training rows.
        K = kfun(g)
        # Off-diagonal values.
        return abs(np.median(K[~np.eye(len(K), dtype=bool)]) - 0.5)
    # Best parameter.
    return min(grid, key=gap)


# ------------------------------------------------------------------
# The two detectors
# ------------------------------------------------------------------

class Detector:
    # kind = "quantum" or "rbf".
    def __init__(self, kind):
        # Remember which kernel.
        self.kind = kind

    def _prep(self, Z):
        # Both kernels see the same clipped features (+-3 standard deviations).
        Zc = np.clip(Z, -3, 3)
        # Quantum: features become rotation angles scaled by the bandwidth.
        return states(Zc * self.bw) if self.kind == "quantum" else Zc

    def _K(self, A, B):
        # Kernel between two prepared sets.
        return q_kernel(A, B) if self.kind == "quantum" else rbf_kernel(A, B, self.bw)

    def fit(self, Z_train, Z_hold, rng):
        # Start the clock (includes the simulated quantum state preparation).
        t = perf_counter()
        # Subsample training rows if needed (same subsample for both kernels via the same rng seed).
        if len(Z_train) > MAX_TRAIN:
            # Random subset.
            Z_train = Z_train[rng.choice(len(Z_train), MAX_TRAIN, replace=False)]
        # Clip for the bandwidth search.
        Zc = np.clip(Z_train, -3, 3)
        # Choose the bandwidth from training rows only.
        if self.kind == "quantum":
            # Quantum angle scale.
            self.bw = _median_rule(lambda g: (lambda S: q_kernel(S, S))(states(Zc * g)), Q_GRID)
        # RBF gamma.
        else:
            # Classical gamma.
            self.bw = _median_rule(lambda g: rbf_kernel(Zc, Zc, g), R_GRID)
        # Prepared training set.
        self.S_tr = self._prep(Z_train)
        # Train the one-class SVM on the training kernel.
        self.model = OneClassSVM(kernel="precomputed", nu=NU).fit(self._K(self.S_tr, self.S_tr))
        # Threshold: flag 1% of HELD-OUT calibration rows.
        self.thr = float(np.percentile(self.score(Z_hold, timed=False), 99))
        # Kernel entries used so far: training square + held-out rows.
        self.entries = len(Z_train) ** 2 + len(Z_hold) * len(Z_train)
        # Training time.
        self.fit_time = perf_counter() - t
        # Allow chaining.
        return self

    def score(self, Z, timed=True):
        # Start the clock.
        t = perf_counter()
        # Scores chunk by chunk (higher = more anomalous).
        out = []
        # Visit each chunk.
        for i in range(0, len(Z), CHUNK):
            # Prepare and compare to the training rows.
            out.append(-self.model.decision_function(self._K(self._prep(Z[i:i + CHUNK]), self.S_tr)))
        # Record scoring time and kernel entries.
        if timed:
            # Time.
            self.score_time = perf_counter() - t
            # Entries.
            self.entries_scored = len(Z) * len(self.S_tr)
        # All scores.
        return np.concatenate(out)

    def resources(self, d):
        # Total kernel entries a deployment would compute.
        entries = self.entries + getattr(self, "entries_scored", 0)
        # Quantum hardware estimate: qubits, gates per circuit, and total shots.
        if self.kind == "quantum":
            # Quantum costs.
            # With Qiskit, replace the hand count by the transpiled circuit's real gate count.
            if BACKEND == "qiskit":
                # Transpiled resources of one kernel circuit.
                from qiskit_kernel import resource_report
                # Real hardware-basis counts.
                rr = resource_report(d)
                # Report them.
                return {"qubits": d, "gates_per_entry": rr["cx"] + rr["single_qubit"], "depth": rr["depth"],
                        "cx_per_entry": rr["cx"], "kernel_entries": entries,
                        "hardware_shots": entries * SHOTS_PER_ENTRY}
            # Hand count (NumPy backend).
            return {"qubits": d, "gates_per_entry": gates_per_kernel_circuit(d),
                    "kernel_entries": entries, "hardware_shots": entries * SHOTS_PER_ENTRY}
        # Classical cost: about 3d arithmetic operations per entry.
        return {"qubits": 0, "gates_per_entry": 0, "kernel_entries": entries, "flops": entries * 3 * d}
