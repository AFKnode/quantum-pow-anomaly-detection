# paired_stats.py
# Paired comparison of Quantum OC-SVM vs RBF OC-SVM over the 30 seeds in study_results.csv.
# "Paired" = both kernels ran on the SAME simulated world, so we compare them seed by seed.
# Test: Wilcoxon signed-rank (no normality assumption). 95% interval: bootstrap of the mean difference.

# sys reads the results file name.
import sys

# numpy for resampling.
import numpy as np
# pandas to read the results.
import pandas as pd
# Wilcoxon signed-rank test.
from scipy.stats import wilcoxon

# Results file: python paired_stats.py study_results_qiskit.csv
PATH = sys.argv[1] if len(sys.argv) > 1 else "study_results_qiskit.csv"
# Read every run.
R = pd.read_csv(PATH)
# Metrics to compare.
METRICS = ["recall", "precision", "fpr", "early_warning_h", "fit_s"]
# Random generator for the bootstrap.
rng = np.random.default_rng(0)
# Output lines.
out = []
# Visit each test setting and scale.
for (test, days, miners), g in R.groupby(["test", "days", "miners"]):
    # Header.
    out.append(f"\n{test} | {days} days, {miners} miners | n = {g.seed.nunique()} seeds")
    # Quantum rows indexed by seed.
    q = g[g.kernel == "quantum"].set_index("seed")
    # RBF rows indexed by seed.
    r = g[g.kernel == "rbf"].set_index("seed")
    # Visit each metric.
    for m in METRICS:
        # Seed-by-seed difference (quantum minus RBF), dropping seeds where it is undefined.
        d = (q[m] - r[m]).dropna().to_numpy()
        # Skip if almost nothing is left.
        if len(d) < 5:
            # Note it.
            out.append(f"  {m:16s} too few defined values")
            # Next metric.
            continue
        # Bootstrap the mean difference 5,000 times.
        boot = [rng.choice(d, len(d)).mean() for _ in range(5000)]
        # 95% interval.
        lo, hi = np.percentile(boot, [2.5, 97.5])
        # Wilcoxon p-value (all-zero differences give no test).
        p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        # One line.
        out.append(f"  {m:16s} quantum {q[m].mean():7.3f} | rbf {r[m].mean():7.3f} | diff {d.mean():+7.3f} "
                   f"[{lo:+.3f}, {hi:+.3f}] | p = {p:.4f}")
# Print and save.
print("\n".join(out))
# Save.
open(PATH.replace("study_results", "paired_stats").replace(".csv", ".txt"), "w").write("\n".join(out) + "\n")
