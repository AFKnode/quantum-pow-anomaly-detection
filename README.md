# Can a Quantum Computer Spot a Blockchain Attack Better?

I study a real attack on the Ethereum Classic blockchain. I simulate it, and I test two alarms that try to notice it: a **classical** alarm and a **quantum** alarm (built with Qiskit).

> All results come from a **simulation** built around real, published facts. No real blockchain data was used.

---

## 1. What happened: Ethereum Classic, January 2019

**A blockchain** is a shared record of payments. **Miners** use computing power (**hash power**) to add new pages, called **blocks**. The rule is: **the longest version of the record wins.**

**A 51% attack:** someone with more than half of the hash power pays with their coins, secretly builds a longer record where that payment never happened, then publishes it. Everyone switches to it, and the attacker keeps the coins. This is a **double spend**, and replacing honest blocks is called a **reorg**.

| What | Fact | Source |
|---|---|---|
| Start of the attack | 5 January 2019, 19:58 UTC | Flipside Crypto |
| Reorgs | 15, and 12 of them stole money | Coinbase blog |
| Money double-spent | about 219,500 ETC (about $1.1 million) | Coinbase blog |
| The attacker's power | about 63% of the network | The Next Web |
| Cost to rent that power for 1 hour | about $4,900 | crypto51 (via The Daily Hodl) |
| Power for rent on NiceHash | about 8,000 GH/s | CriptoNoticias |
| Block reward / ETC price | 4 ETC / about $5 | ethereumclassic.org / CryptoSlate |

**The key point:** the attacker could **rent** the power cheaply instead of owning the machines. The first two reorgs were tiny and stole nothing, so they look like **test runs**.

---

## 2. Game theory: why miners help an attacker

Game theory studies decisions when **my best choice depends on what others do**.

| Part | In this project |
|---|---|
| **Players** | the miners and the attacker |
| **Choices** | a miner can **mine ETC** or **rent out** its power |
| **Payoffs** | money from mining, or money from renting |

Each miner has a **loyalty** value: how much *extra* money it needs before it leaves ETC. Big miners are more loyal, because they lose the most if ETC fails. Every hour, each miner follows its **best response**:

```
rent out my power   if   (rental price ÷ mining income)  >  1 + loyalty
keep mining ETC     otherwise
```

**Worked example with the real numbers:**
1. **Normal day:** renting pays about **0.85** of mining income, so everyone keeps mining.
2. **The attacker arrives** and wants 3,263 GH/s, but only about 8,000 GH/s is for rent. The price rises to about **1.31** times mining income.
3. A miner with loyalty **0.2** leaves (1.31 > 1.2). A miner with loyalty **0.5** stays (1.31 < 1.5).

So **low-loyalty miners leave ETC and, without knowing it, help the attacker.** They suddenly find fewer blocks, and several go quiet at once. That is the trace the alarms look for.

**The hard part:** rental prices also jump for **innocent reasons**, and then the same miners leave. The same behaviour can mean "attack" or "normal market".

**The attacker's payoff** = money double-spent − rental cost. In my model, the 3 reorgs that stole nothing **lost money** (about $200–$400 each), which supports the idea that they were tests.

---

## 3. Results

Both alarms learn what "normal" looks like from the first quiet days, then ring when an hour looks different. They differ only in how they measure whether two hours are similar.

I ran each world size **30 times**, with both alarms on the same worlds. **Bold** = clearly better (statistically).

| World | Alarm | Caught | Alarms right | False alarms | Warning before 1st theft |
|---|---|---|---|---|---|
| 7 days, 15 miners | Quantum | **69%** | **70%** | 3.3% | 20 h |
| | Classical | 46% | 64% | 2.8% | **31 h** |
| 14 days, 30 miners | Quantum | **47%** | **60%** | 1.6% | 18 h |
| | Classical | 29% | 45% | 1.9% | **40 h** |
| 21 days, 60 miners | Quantum | 29% | **40%** | **1.3%** | 17 h |
| | Classical | 22% | 26% | 1.6% | **48 h** |

- **Attacker changes tactics** (no test runs): quantum caught **53%**, classical 22%.
- **Learned in a small world, used in a bigger one:** both failed, with false alarms of 15% (classical) and 31% (quantum).
- **Cost:** the quantum alarm took 4.5–17 s to learn; the classical alarm took under 0.4 s.

### The fence each alarm draws

![The fences of both alarms](decision_boundary.png)

Using two of the five measurements: the classical fence is wide and misses attack hours with only a few lost blocks (caught **44%**). The quantum fence is tight and caught **86%**, but it also makes small "islands" of normal far from any real data. I chose this pair after trying all 10 pairs, so the picture shows the **shape** of each fence, not the final proof.

### What I learned
1. The **quantum alarm catches more** of the attack, and its alarms are right more often.
2. The **classical alarm warns earlier**, by 11 to 31 hours.
3. **Neither alarm can fully tell an attack from an innocent price jump.**
4. **Learning from too little history fails** for both alarms.
