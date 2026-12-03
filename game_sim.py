# game_sim.py
# The ETC January 2019 attack as a game between miners and the attacker, played every hour.
#
# Players and choices
#   Attacker: rents hash power on the rental market (e.g. NiceHash) to mine a private chain,
#             then publishes it to replace honest blocks (the 15 DOCUMENTED reorgs).
#   Miner i : each hour, either MINE ETC honestly (earns mining revenue r per GH/s)
#             or SELL its hash on the rental market (earns the market price p per GH/s).
# Best response of miner i (its payoff rule):
#   sell  if  p / r  >  1 + lambda_i      (lambda_i = loyalty cost: future value it puts at risk)
#   mine  otherwise
# Market price rises with demand: p / r = normal_ratio * (1 + elasticity * demand / supply).
# So when the attacker rents, low-loyalty miners rationally switch to selling and vanish from ETC:
# the attack leaves a behavioural footprint. Benign market spikes cause the same switch without an attack.
#
# Output: one feature row per (miner, hour) with ground-truth labels kept apart from features.

# ceil rounds hour counts up.
from math import ceil

# numpy for random draws and arrays.
import numpy as np
# pandas for the output table.
import pandas as pd

# All parameters.
import game_config as G

# Seconds per hour.
HOUR = 3600


def layout(days):
    # Offsets (in hours, from attack time zero) of each reorg's start and its publication.
    starts = [(h - G.ANCHOR_HEIGHT) * G.BLOCK_TIME_S / HOUR for h, _, _, _ in G.REORGS]
    # The private chain is mined while the honest chain grows `depth` blocks.
    releases = [s + d * G.BLOCK_TIME_S / HOUR for s, (_, d, _, _) in zip(starts, G.REORGS)]
    # The attack period lasts until 2 hours after the last publication.
    during = ceil(max(releases)) + 2
    # The after period: 12 h for short studies, 24 h otherwise.
    after = 12 if days <= 7 else 24
    # Total hours studied.
    total = days * 24
    # Half of the remaining time is calibration ("normal" history), the rest is "before".
    cal = round(0.5 * (total - during - after))
    # Before period length.
    before = total - during - after - cal
    # Hour at which the attack period starts.
    t_att = cal + before
    # Return everything in absolute hours.
    return {"cal": (0, cal), "before": (cal, t_att), "during": (t_att, t_att + during),
            "after": (t_att + during, total), "total": total,
            "starts": [t_att + s for s in starts], "releases": [t_att + r for r in releases]}


def build(days, n_miners, seed, pre_tests=G.PRE_TESTS):
    # Seeded random generator.
    rng = np.random.default_rng(seed)
    # Time layout.
    L = layout(days)
    # Number of hours.
    T = L["total"]

    # ---- Players ----
    # Zipf hash shares: miner k gets weight 1 / k^s.
    w = 1.0 / np.arange(1, n_miners + 1) ** G.ZIPF_EXP
    # Normalize to sum to 1.
    share = w / w.sum()
    # Loyalty cost lambda_i (bigger miners are more loyal on average).
    lam = (G.LOYALTY_MEDIAN * rng.lognormal(0, G.LOYALTY_SIGMA, n_miners)
           * (share / share.mean()) ** G.LOYALTY_SIZE_EXP)

    # ---- Attacker demand per hour (fraction of the hour it is renting) ----
    demand_frac = np.zeros(T)
    # Private-mining windows of the documented reorgs.
    for s, r in zip(L["starts"], L["releases"]):
        # Visit every hour the window touches.
        for h in range(int(s), int(np.ceil(r))):
            # Overlap of [s, r] with [h, h+1].
            demand_frac[h] += max(0.0, min(r, h + 1) - max(s, h))
    # Cap at a full hour (windows can share an hour).
    demand_frac = np.minimum(demand_frac, 1.0)
    # Which hours had attacker rental (ground truth).
    attack_rent = demand_frac > 0
    # HYPOTHETICAL pre-attack tests: 1-hour rentals in the last 48 h before the attack.
    tests = []
    # Only when switched on.
    if pre_tests:
        # Number of tests.
        n_tests = 1 + (L["before"][1] - L["before"][0]) // 24
        # Candidate hours: the last 48 hours of "before".
        lo = max(L["before"][0], L["before"][1] - 48)
        # Pick distinct hours.
        tests = sorted(rng.choice(np.arange(lo, L["before"][1]), size=min(n_tests, L["before"][1] - lo),
                                  replace=False).tolist())
        # Mark them as full-hour attacker rentals.
        for h in tests:
            # Full hour.
            demand_frac[h] = 1.0
            # Ground truth.
            attack_rent[h] = True

    # ---- Benign market spikes (no attack) ----
    benign = np.ones(T)
    # Walk through the hours.
    h = 0
    # Until the end.
    while h < T:
        # A spike starts this hour with probability BENIGN_RATE.
        if rng.random() < G.BENIGN_RATE:
            # Its length.
            n = int(rng.integers(G.BENIGN_LEN[0], G.BENIGN_LEN[1] + 1))
            # Its price multiplier.
            benign[h:h + n] = rng.uniform(*G.BENIGN_MULT)
            # Skip past it.
            h += n
        # Next hour.
        h += 1

    # ---- Market price ratio p/r each hour ----
    # Attacker demand in GH/s (full rate while renting).
    demand = np.where(demand_frac > 0, G.ATTACKER_GHS, 0.0)
    # Price ratio from demand, benign spikes and noise.
    ratio = (G.RENT_RATIO_NORMAL * (1 + G.ELASTICITY * demand / G.MARKET_SUPPLY_GHS) * benign
             * (1 + rng.normal(0, G.PRICE_NOISE, T)))

    # ---- Each miner's best response every hour ----
    # sells[i, h] = True if p/r > 1 + lambda_i.
    sells = ratio[None, :] > 1 + lam[:, None]
    # Fraction of the hour each miner is NOT mining ETC.
    dark = np.where(sells, np.where(demand_frac > 0, demand_frac, 1.0)[None, :], 0.0)
    # Random benign outages (maintenance).
    for i in range(n_miners):
        # Visit each hour.
        for h in np.flatnonzero(rng.random(T) < G.P_OUTAGE):
            # Offline for 1-3 hours.
            dark[i, h:h + int(rng.integers(1, 4))] = 1.0

    # ---- Observed blocks ----
    # Expected blocks per miner-hour if fully active.
    rate = G.BLOCKS_PER_HOUR * share
    # Blocks actually found.
    n_blocks = rng.poisson(rate[:, None] * (1 - dark))
    # Empty blocks among them.
    n_empty = rng.binomial(n_blocks, G.P_EMPTY)
    # Largest number of a miner's blocks within 60 seconds, from random arrival times.
    burst = np.zeros_like(n_blocks)
    # Visit each miner-hour with at least 2 blocks.
    for i, h in zip(*np.nonzero(n_blocks > 1)):
        # Arrival times within the hour.
        t = np.sort(rng.uniform(0, HOUR, n_blocks[i, h]))
        # For each block, how many arrive within the next 60 s.
        burst[i, h] = int((np.searchsorted(t, t + 60, side="right") - np.arange(len(t))).max())
    # A single block is a burst of 1.
    burst[n_blocks == 1] = 1

    # ---- Reorgs: orphaned honest blocks and the attacker's published blocks ----
    orphaned = np.zeros_like(n_blocks)
    # Attacker (NEW entity) blocks seen per hour, and its burst.
    new_blocks, new_burst = np.zeros(T, int), np.zeros(T, int)
    # Attacker economics, for the game summary.
    econ = []
    # Visit each documented reorg.
    for (hgt, depth, length, ds), s, r in zip(G.REORGS, L["starts"], L["releases"]):
        # Hour of publication.
        hr = int(r)
        # Honest miners active at that time, weighted by hash share.
        p = share * (1 - dark[:, hr])
        # The `depth` replaced blocks are split among active miners.
        orphaned[:, hr] += rng.multinomial(depth, p / p.sum())
        # The attacker's `length` blocks arrive within seconds.
        new_blocks[hr] += length
        # They form one burst.
        new_burst[hr] = max(new_burst[hr], length)
        # Rental cost of this private run: hash * hours * market price.
        cost = G.ATTACKER_GHS * (r - s) * ratio[int(s)] * G.MINING_REVENUE
        # Store gain and cost.
        econ.append({"depth": depth, "length": length, "gain_usd": ds * G.PRICE_USD, "cost_usd": cost})

    # ---- Behaviour expected from calibration only ----
    c0, c1 = L["cal"]
    # Each miner's average blocks per hour in calibration.
    exp_blocks = n_blocks[:, c0:c1].mean(axis=1)
    # Each miner's average empty blocks per hour in calibration.
    exp_empty = n_empty[:, c0:c1].mean(axis=1)
    # Is the miner "low" this hour (under half its calibration average)?
    low = n_blocks < 0.5 * exp_blocks[:, None]
    # Co-dark: share of OTHER miners that are low in the same hour (coordination signal).
    codark = (low.sum(axis=0)[None, :] - low) / (n_miners - 1)

    # ---- Feature rows (miners) ----
    rows = []
    # Period name per hour.
    period = np.empty(T, dtype=object)
    # Fill it.
    for name, key in [("calibration", "cal"), ("before", "before"), ("during", "during"), ("after", "after")]:
        # Hours of this period.
        period[L[key][0]:L[key][1]] = name
    # Visit every miner-hour.
    for i in range(n_miners):
        # Visit each hour.
        for h in range(T):
            # Ground truth: renting to the attacker (dark at least half the hour because of attacker demand)
            # or losing blocks in a reorg.
            y = int((attack_rent[h] and sells[i, h] and dark[i, h] >= 0.5) or orphaned[i, h] > 0)
            # One row.
            rows.append((f"M{i:02d}", h, period[h],
                         np.log1p(n_blocks[i, h]) - np.log1p(exp_blocks[i]), np.log1p(burst[i, h]),
                         np.log1p(orphaned[i, h]), n_empty[i, h] - exp_empty[i], codark[i, h], y,
                         int(sells[i, h] and not attack_rent[h])))
    # Attacker / NEW entity rows (an address never seen in calibration).
    all_low = low.mean(axis=0)
    # Visit each hour.
    for h in range(T):
        # Its blocks compared with an expectation of zero.
        rows.append(("NEW", h, period[h], np.log1p(new_blocks[h]), np.log1p(new_burst[h]), 0.0, 0.0,
                     all_low[h], int(new_blocks[h] > 0), 0))
    # Build the table.
    df = pd.DataFrame(rows, columns=["entity", "hour", "period", "f_blocks", "f_burst", "f_orphaned",
                                     "f_empty", "f_codark", "label", "benign_switch"])
    # Hour of the first attack-related activity (first test, or first attacker rental).
    first_attack = int(np.flatnonzero(attack_rent)[0])
    # Hour the first double-spend reorg was published.
    first_ds = int([r for (_, _, _, ds), r in zip(G.REORGS, L["releases"]) if ds > 0][0])
    # Return data and metadata.
    return df, {"layout": L, "first_attack": first_attack, "first_ds": first_ds, "tests": tests,
                "share": share, "lam": lam, "mercenaries": int((lam < ratio[attack_rent].mean() - 1).sum()),
                "econ": pd.DataFrame(econ), "benign_hours": int((benign > 1).sum())}


# Quick check when run directly.
if __name__ == "__main__":
    # One small world.
    df, meta = build(7, 15, seed=1)
    # Period lengths.
    print({k: v for k, v in meta["layout"].items() if k in ("cal", "before", "during", "after")})
    # Key hours.
    print("first attack-related hour", meta["first_attack"], "first double spend", meta["first_ds"],
          "tests", meta["tests"], "benign spike hours", meta["benign_hours"])
    # Who rents to the attacker.
    print("mercenary miners:", meta["mercenaries"], "of 15; lambda:", np.round(np.sort(meta["lam"]), 2))
    # Attacker economics.
    e = meta["econ"]
    # Profit per reorg.
    print("attacker profit per reorg ($):", (e.gain_usd - e.cost_usd).round(0).tolist())
    # Labels.
    print("labelled rows:", int(df.label.sum()), "of", len(df), "| benign switch rows:", int(df.benign_switch.sum()))
