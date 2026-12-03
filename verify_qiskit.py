# verify_qiskit.py
# Run this FIRST on your machine:  python verify_qiskit.py
# Three checks:
#   1. Qiskit's exact kernel equals the NumPy twin's kernel (same circuit, two simulators).
#   2. Hardware resources of one kernel circuit, after Qiskit transpiles it.
#   3. Shot noise: train the quantum OC-SVM on an exact kernel, then score with kernels
#      ESTIMATED from 100 / 625 / 2,500 shots (what real hardware gives) and see what changes.

# numpy for arrays.
import numpy as np
# One-class SVM with a precomputed kernel.
from sklearn.svm import OneClassSVM

# Detector helpers and the NumPy twin of the feature map.
import detectors as Dt
# The world simulator.
import game_sim as gs
# Qiskit versions of the kernel.
from qiskit_kernel import qiskit_states, resource_report, shot_kernel

# ---- Data: one small world, standardized with calibration statistics only ----
df, meta = gs.build(7, 15, seed=1)
# Calibration rows.
cal = df[df.period == "calibration"]
# Calibration mean and spread.
mu, sd = cal[Dt.FEATURES].mean(), cal[Dt.FEATURES].std().replace(0, 1)
# Standardized and clipped features.
Z = np.clip(((df[Dt.FEATURES] - mu) / sd).to_numpy(), -3, 3)
# Random generator for picking rows.
rng = np.random.default_rng(0)

# ---- Check 1: Qiskit kernel == NumPy kernel ----
# 40 random rows, bandwidth 0.5 (angle = 0.5 * feature).
X = Z[rng.choice(len(Z), 40, replace=False)] * 0.5
# Kernel from Qiskit statevectors.
Sq = qiskit_states(X)
# Kernel from the NumPy twin.
Sn = Dt.feature_map_states(X)
# Largest difference between the two kernel matrices.
diff = np.abs(Dt.q_kernel(Sq, Sq) - Dt.q_kernel(Sn, Sn)).max()
# Report (should be about 1e-15).
print(f"1. Max |Qiskit kernel - NumPy kernel| = {diff:.2e}  ->  {'SAME' if diff < 1e-9 else 'DIFFERENT: bug'}")

# ---- Check 2: hardware resources ----
rr = resource_report(len(Dt.FEATURES))
# Report.
print(f"2. One kernel circuit after transpiling: {rr['qubits']} qubits, depth {rr['depth']}, "
      f"{rr['cx']} CNOTs, {rr['single_qubit']} single-qubit gates")

# ---- Check 3: shot noise ----
# Training rows: 120 calibration rows.
tr_idx = rng.choice(np.flatnonzero(df.period == "calibration"), 120, replace=False)
# Test rows: all attack-labelled rows (up to 60) plus 120 normal non-calibration rows.
pos = np.flatnonzero((df.label == 1) & (df.period != "calibration"))
# Normal rows outside calibration.
neg = np.flatnonzero((df.label == 0) & (df.period != "calibration"))
# Combine.
te_idx = np.concatenate([rng.choice(pos, min(60, len(pos)), replace=False), rng.choice(neg, 120, replace=False)])
# Angles.
Xtr, Xte = Z[tr_idx] * 0.5, Z[te_idx] * 0.5
# Ground truth of test rows.
y = df.label.to_numpy()[te_idx] == 1
# Exact training kernel.
Str = qiskit_states(Xtr)
# Train the OC-SVM.
model = OneClassSVM(kernel="precomputed", nu=Dt.NU).fit(Dt.q_kernel(Str, Str))
# Exact test kernel and scores.
K_exact = Dt.q_kernel(qiskit_states(Xte), Str)
# Exact alarms (threshold 0 = the SVM's own boundary).
alarm_exact = model.decision_function(K_exact) < 0
# Report the exact reference.
print(f"3. Exact kernel: recall {alarm_exact[y].mean():.2f}, false-alarm rate {alarm_exact[~y].mean():.2f}")
# Try each shot budget (each needs len(test) x len(train) = 21,600 circuits).
for shots in [100, 625, 2500]:
    # Kernel estimated from measurements.
    K_shot = shot_kernel(Xte, Xtr, shots=shots, seed=shots)
    # Alarms with the noisy kernel.
    alarm = model.decision_function(K_shot) < 0
    # Average absolute kernel error.
    err = np.abs(K_shot - K_exact).mean()
    # Report.
    print(f"   {shots:5d} shots: mean kernel error {err:.4f}, recall {alarm[y].mean():.2f}, "
          f"false-alarm rate {alarm[~y].mean():.2f}, alarms agreeing with exact {(alarm == alarm_exact).mean():.2%}")
