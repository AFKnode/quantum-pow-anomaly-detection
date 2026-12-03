# game_config.py
# Parameters of the ETC January 2019 rental game. Each is labelled:
#   DOCUMENTED = from a published source (named)   DERIVED = calculated from documented numbers
#   ASSUMED    = modelling choice without a source (change it to test sensitivity)

# DOCUMENTED (Coinbase blog, Jan 2019): reorgs as (common ancestor height, depth, length, double spend ETC).
REORGS = [(7245623, 4, 7, 0), (7248488, 5, 6, 0), (7249343, 57, 74, 600), (7254419, 32, 53, 4000),
          (7254568, 123, 140, 5000), (7255033, 60, 79, 9000), (7255204, 25, 35, 9000),
          (7255476, 37, 46, 15700), (7255542, 67, 85, 15700), (7255662, 62, 110, 24500),
          (7255998, 69, 86, 5000), (7261497, 44, 54, 26000), (7261603, 35, 44, 52800),
          (7261647, 8, 9, 0), (7261676, 37, 47, 52200)]
# Height of the first reorg's ancestor: time zero of the attack.
ANCHOR_HEIGHT = 7245623
# DERIVED: the last reorg ancestor is 16,053 blocks after the first, and Coinbase listed all 15 reorgs
# within 58.5 hours, so the average block time was at most 210,540 s / 16,053 = 13.1 s. We use 13.0 s.
BLOCK_TIME_S = 13.0
# DERIVED: blocks per hour = 3600 / 13.
BLOCKS_PER_HOUR = 3600 / BLOCK_TIME_S
# DOCUMENTED (ethereumclassic.org, "2018-02-22 rewards"): 4 ETC per block after block 5,000,000.
BLOCK_REWARD_ETC = 4.0
# DOCUMENTED (CryptoSlate, Jan 2019): price went from $5.50 to $4.90 during the attack. We use the midpoint.
PRICE_USD = 5.2
# DOCUMENTED (The Next Web): attacker hash power 3,263 GH/s, about 63% of the network.
ATTACKER_GHS = 3263
# DERIVED: honest hash power = 3263 / 0.63 - 3263 = about 1,916 GH/s.
HONEST_GHS = ATTACKER_GHS / 0.63 - ATTACKER_GHS
# DERIVED: mining revenue per GH/s per hour = blocks/h * reward * price / honest hash.
MINING_REVENUE = BLOCKS_PER_HOUR * BLOCK_REWARD_ETC * PRICE_USD / HONEST_GHS
# DOCUMENTED (crypto51 via Daily Hodl, Jan 2019): about $4,903 to rent the network's hash for 1 hour.
RENT_COST_1H_USD = 4903
# DERIVED: normal rental price relative to mining revenue = (4903 / 1916) / revenue (about 0.85).
RENT_RATIO_NORMAL = (RENT_COST_1H_USD / HONEST_GHS) / MINING_REVENUE
# DOCUMENTED (CriptoNoticias, Jan 2019): NiceHash offered about 8 TH/s on this algorithm.
MARKET_SUPPLY_GHS = 8000

# ASSUMED: price elasticity. Rental price ratio = normal * (1 + ELASTICITY * demand / supply).
ELASTICITY = 1.33
# ASSUMED: small random wobble of the rental price each hour (relative standard deviation).
PRICE_NOISE = 0.03
# ASSUMED: each miner's "loyalty cost" lambda: how much above mining revenue it needs to sell its hash.
# lambda = LOYALTY_MEDIAN * lognormal(0, LOYALTY_SIGMA) * (share / mean share) ** LOYALTY_SIZE_EXP
# (bigger miners care more about ETC's future price, so they are more loyal).
LOYALTY_MEDIAN = 0.5
# ASSUMED: spread of loyalty across miners.
LOYALTY_SIGMA = 0.8
# ASSUMED: how strongly loyalty grows with size.
LOYALTY_SIZE_EXP = 0.5
# ASSUMED: miner hash shares follow Zipf's law with this exponent.
ZIPF_EXP = 1.0
# ASSUMED: probability an honest block is empty.
P_EMPTY = 0.02

# ASSUMED (hypothetical, not documented): the attacker test-rents hash before the attack.
# Number of 1-hour tests = 1 + before_hours // 24, placed at random in the last 48 hours of "before".
PRE_TESTS = True
# ASSUMED benign confounder: rental price spikes caused by the wider market (e.g. ETH profitability),
# with no attack. Expected spikes per hour, their length range (hours), and price multiplier range.
BENIGN_RATE = 1 / 72
# Length of a benign spike in hours.
BENIGN_LEN = (1, 3)
# Price multiplier during a benign spike.
BENIGN_MULT = (1.35, 1.6)
# ASSUMED benign confounder: a miner goes offline (maintenance) with this probability per hour, for 1-3 h.
P_OUTAGE = 0.003

# Study scales: (days, miners). The attack itself (about 60 h, documented) is placed near the end.
SCALES = [(7, 15), (14, 30), (21, 60)]
# Seeds per scale.
N_SEEDS = 30
