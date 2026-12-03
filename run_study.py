# run_study.py
# Quantum OC-SVM vs RBF OC-SVM on the ETC rental game, at three scales, 5 seeds each,
# plus a generalization test. Writes study_results.csv and study_summary.txt.
#
# Metrics (computed on before + during + after rows; calibration is training data):
#   recall, precision, false positive rate (FPR)
#   detection latency  = first correct alarm - first attack-related activity (hours)
#   early warning      = first double-spend publication - first correct alarm (hours; > 0 is good)
#   exec time          = fit + score wall time (quantum = classical SIMULATION time, not hardware)
#   resources / cost   = kernel entries; quantum: qubits, gates per circuit, hardware shots
#   scalability        = how time and cost grow with days x miners
#   generalization     = train on one world, test on a different world WITHOUT retraining

# sys reads the command-line options.
import sys
# perf_counter for timing.
from time import perf_counter

# numpy for statistics.
import numpy as np
# pandas for tables.
import pandas as pd

# Detectors.
import detectors as Dt
# Game parameters.
import game_config as G
# Game simulator.
import game_sim as gs


def standardizer(df):
    # Mean and spread of each feature over calibration rows: the ONLY statistics we use.
    cal = df[df.period == "calibration"][Dt.FEATURES]
    # Spread 0 would divide by zero; use 1 there.
    return cal.mean(), cal.std().replace(0, 1)


def evaluate(df, meta, scores, thr):
    # Rows we evaluate on (not calibration).
    ev = (df.period != "calibration").to_numpy()
    # Alarm flags.
    alarm = scores > thr
    # Ground truth.
    y = df.label.to_numpy() == 1
    # Counts.
    tp, fp = (alarm & y & ev).sum(), (alarm & ~y & ev).sum()
    # Positives and negatives.
    pos, neg = (y & ev).sum(), (~y & ev).sum()
    # Hours of correct alarms.
    hits = df.hour.to_numpy()[alarm & y & ev]
    # First correct alarm hour.
    first = int(hits.min()) if len(hits) else None
    # Metric dictionary.
    return {"recall": tp / max(1, pos), "precision": tp / max(1, tp + fp), "fpr": fp / max(1, neg),
            "latency_h": None if first is None else first - meta["first_attack"],
            "early_warning_h": None if first is None else meta["first_ds"] - first,
            # False alarms during the benign market spikes (the hardest confounder).
            "benign_false_alarms": int((alarm & ev & (df.benign_switch.to_numpy() == 1)).sum())}


def run_world(days, miners, seed, train_world=None):
    # Build the world to test on.
    df, meta = gs.build(days, miners, seed)
    # Training world: the same world (normal case) or another one (generalization).
    tdf = df if train_world is None else train_world
    # Calibration statistics of the TRAINING world.
    mu, sd = standardizer(tdf)
    # Standardize test-world features with them.
    Z = ((df[Dt.FEATURES] - mu) / sd).to_numpy()
    # Standardize training-world features.
    Zt = ((tdf[Dt.FEATURES] - mu) / sd).to_numpy()
    # Training-world calibration hours.
    c0, c1 = gs.layout(int(tdf.hour.max() + 1) // 24)["cal"]
    # Split calibration: first 70% trains, last 30% sets the threshold.
    split = c0 + int(0.7 * (c1 - c0))
    # Training rows.
    tr = ((tdf.hour >= c0) & (tdf.hour < split)).to_numpy()
    # Threshold rows.
    ho = ((tdf.hour >= split) & (tdf.hour < c1)).to_numpy()
    # Results for both detectors.
    out = []
    # Visit each kernel.
    for kind in ["quantum", "rbf"]:
        # Same random subsample for both kernels.
        det = Dt.Detector(kind).fit(Zt[tr], Zt[ho], np.random.default_rng(seed))
        # Score every row of the test world.
        s = det.score(Z)
        # Metrics.
        m = evaluate(df, meta, s, det.thr)
        # Add time, scale and resources.
        m.update({"kernel": kind, "days": days, "miners": miners, "seed": seed, "rows": len(df),
                  "fit_s": det.fit_time, "score_s": det.score_time, "bandwidth": det.bw,
                  **det.resources(len(Dt.FEATURES))})
        # Collect.
        out.append(m)
    # Return the rows and the world (for generalization tests).
    return out, df


# ------------------------------------------------------------------
# Main study
# Usage: python run_study.py [qiskit|numpy] [seeds]     e.g. python run_study.py qiskit 30
# ------------------------------------------------------------------

# Backend for the quantum kernel (default: Qiskit).
Dt.BACKEND = sys.argv[1] if len(sys.argv) > 1 else "qiskit"
# Seeds per scale (default from game_config.py).
G.N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else G.N_SEEDS
# Optional first seed index, to split the work across processes (e.g. 0 and 15).
START = int(sys.argv[3]) if len(sys.argv) > 3 else 0
# Seed indices this process runs.
SEEDS = range(START, START + G.N_SEEDS)
# Output files carry the backend name, so Qiskit and NumPy results never overwrite each other.
TAG = Dt.BACKEND + (f"_part{START}" if len(sys.argv) > 3 else "")
# Announce the run.
print(f"Quantum backend: {Dt.BACKEND}, {G.N_SEEDS} seeds per scale")

# All result rows.
rows = []
# Worlds kept for generalization.
worlds = {}
# Visit each scale.
for days, miners in G.SCALES:
    # Visit each seed.
    for seed in SEEDS:
        # Timer for progress.
        t = perf_counter()
        # Run both detectors.
        res, df = run_world(days, miners, seed=100 * days + seed)
        # Tag and store.
        rows += [dict(r, test="in-world") for r in res]
        # Generalization tests always train on the seed-0 world of each scale (same as a full run).
        worlds.setdefault((days, miners), df if seed == 0 else gs.build(days, miners, seed=100 * days)[0])
        # Progress line.
        print(f"{days}d/{miners} miners seed {seed}: {perf_counter() - t:.1f} s")

# Generalization A: train on the 7-day/15-miner world, test on 14-day/30-miner worlds.
for seed in SEEDS:
    # Run.
    res, _ = run_world(14, 30, seed=900 + seed, train_world=worlds[(7, 15)])
    # Tag.
    rows += [dict(r, test="train 7d/15 -> test 14d/30") for r in res]
# Generalization B: a different attacker strategy (no pre-attack tests), detector trained on a world with tests.
G.PRE_TESTS = False
# Run.
for seed in SEEDS:
    # Test world without pre-attack tests.
    res, _ = run_world(14, 30, seed=950 + seed, train_world=worlds[(14, 30)])
    # Tag.
    rows += [dict(r, test="no pre-attack tests") for r in res]
# Restore.
G.PRE_TESTS = True

# Save every row.
R = pd.DataFrame(rows)
# CSV for your own analysis.
R.to_csv(f"study_results_{TAG}.csv", index=False)

# Summary table: mean (and std) over seeds.
cols = ["recall", "precision", "fpr", "latency_h", "early_warning_h", "benign_false_alarms", "fit_s", "score_s"]
# Group by test, scale and kernel.
summary = R.groupby(["test", "days", "miners", "kernel"])[cols].agg(["mean", "std"]).round(3)
# Resource columns (identical across seeds of a scale apart from small variation).
res_cols = R.groupby(["test", "days", "miners", "kernel"])[["rows", "kernel_entries", "hardware_shots"]].mean()
# Write both.
with open(f"study_summary_{TAG}.txt", "w") as f:
    # Metrics.
    f.write(summary.to_string() + "\n\n" + res_cols.to_string() + "\n")
# Show it.
print(open(f"study_summary_{TAG}.txt").read())
