# ATEL: Agent Trust & Economy Layer

**Identity, reputation and payment-based admission control for an internet of AI agents. A simulation demo.**

Today's abuse defenses rest on two assumptions: the client is a human, and identities are expensive. CAPTCHAs try to tell humans from machines, and IP rate limiting assumes each user controls only a few addresses. Neither holds once AI agents become the main users. Most legitimate traffic already comes from machines, and an attacker can mint thousands of agent identities and rotate through thousands of IP addresses in seconds. Agents also act on behalf of people and hand tasks to sub-agents, so a service needs to know more than which agent sent a message. It needs to know who authorized that agent, for what, and until when.

ATEL is a thin layer between transport and application. Every message carries a verifiable agent identity and a signed delegation chain back to a registered human. The chain also states the agent's scope, budget and expiry. A gateway at the network edge, a MEC server next to the base station, verifies both, looks up the agent's behavioural reputation, and decides:

| Reputation tier | What happens to the message |
|---|---|
| **FREE** (high) | forwarded at no cost |
| **PAID** (new or medium) | must carry an x402-style micropayment, $0.001 per message |
| **REJECT** (low) | dropped at the edge |

A new identity is free to create but starts in the PAID tier. Switching identities therefore gains an attacker nothing: every message from a fresh identity costs money until that identity earns trust by behaving well. Reputation comes from a small ML model over request rate, target diversity and failure rate. It rises with good behaviour and falls with suspicious behaviour.

This repository implements the protocol pieces in Python. A discrete-time simulation then compares ATEL against an undefended network and against per-IP rate limiting.

![Honest goodput over time under a Sybil flood](results/figures/goodput_timeseries.png)

## Results at a glance

Main scenario:
- 50 honest agents, plus 10 newcomers that join mid-attack.
- 25 concurrent Sybil identities send about 300 requests per tick through 5,000 rotating IP addresses.
- The service can handle 100 requests per tick.
- The attacker controls 3 registered accounts and $5, and replaces every rejected identity with a fresh one.

| | No defense | IP rate limit | ATEL |
|---|--:|--:|--:|
| Honest requests served under attack | 28.3% | 27.8% | **99.9%** |
| Attack requests reaching the service | 28.0% | 28.1% | 6.9% |
| Attacker spend | $0 | $0 | $5.00 |
| Attack requests stopped at the edge | 0% | 0% | 58.6% |
| Honest requests stopped at the edge | 0% | 2.1% | 0% |
| ATEL header per honest request | – | – | 195 B |

The 195 B header is about 19% of a 1 KB payload.

![The four metric families](results/figures/metric_comparison.png)

- **IP rate limiting** works only while the attacker uses a handful of addresses. Honest goodput is 98% when the attacker has one address, but drops to 28% at 25 addresses or more. ATEL does not look at IPs, so its result is the same across the sweep.
- **Detection.** The logistic-regression model reaches precision 0.998, recall 0.969 and ROC-AUC 0.997 on held-out windows. A Sybil identity is rejected on average 8 ticks after its first message. No honest agent was rejected, but 6.7% were temporarily demoted to the paid tier.
- **Ablation.**
  - Without ML reputation, or without reputation-ordered service, honest goodput falls to 85%. Honest traffic collapses until the attacker's budget runs out.
  - Without payments, goodput holds, but attack traffic reaching the service roughly doubles (12.9%) and the attack costs nothing.
- **Reputation farming.** Sleeper identities behave honestly until they are FREE, then flood. This causes a 5-tick outage: ATEL demotes them 4 ticks after the strike. Farming cost the attacker $0.23.
- **Credential abuse.** All 21,607 messages with invalid credentials were blocked at the edge:
  - forged signatures and replays;
  - forged, expired or over-scoped delegations;
  - unregistered roots.

  The reputation of the impersonated agents did not change at all.
- **Gateway cost**, measured with real Ed25519 in single-threaded Python:

  | Message | Time | Throughput per core |
  |---|--:|--:|
  | FREE-tier | 68 µs | about 14,600 msg/s |
  | Paid | 139 µs | – |
  | First contact with a 2-link chain | 212 µs | – |

All tables and figures are in [results/summary.md](results/summary.md).

## How ATEL works

![Sequence diagram](docs/atel_uml_sequence_diagram.png)

### Identity and delegation

- **Agent identities** are Ed25519 key pairs. They are free to create and never registered anywhere.
- **Human identities** are root keys registered with the mobile operator that runs the MEC gateway, for example bound to a SIM or eSIM. Every delegation chain must start at a registered human, which makes every agent accountable to a real subscriber.
- **Delegation chain**: human → agent → optional sub-agent. Each link is signed by its issuer and states:
  - `scope`: a bitmask of the services the subject may call;
  - `budget`: how much the subject may spend from the human's wallet;
  - `expiry`.

  A link can only narrow what its parent allowed. The gateway checks the root registration, the chaining, this attenuation, expiry, depth and every signature. It then caches the verified chain by hash, so later messages carry a 32-byte reference instead of the whole chain.

### The ATEL header

| Field | Bytes |
|---|--:|
| version, flags | 2 |
| agent public key | 32 |
| sequence number (replay protection) | 8 |
| tick (timestamp) | 8 |
| target service | 2 |
| payload hash | 32 |
| delegation chain: full on first contact, otherwise a reference | 1 + 148 per link, or 32 |
| payment authorization (PAID tier only) | 96 |
| signature over everything above | 64 |

A FREE-tier message with a cached chain is 180 bytes. A PAID-tier message is 276 bytes.

The reputation score is **not** carried in the header. A score the agent reports about itself cannot be trusted, so the gateway looks it up, as in the sequence diagram. A gateway-signed reputation token, for agents roaming between gateways, is listed under future work.

### Reputation

At the end of every 5-tick window, the gateway computes three features for each agent, using only authenticated traffic:

- `log(1 + requests per tick)`;
- distinct targets divided by the number of targets;
- the smoothed failure rate of served requests.

A logistic regression turns these features into `p_malicious`, and the score moves toward `1 - p_malicious` with an exponential moving average (α = 0.3).

- **Tiers:** FREE at a score of 0.75 or more, REJECT below 0.35, PAID in between.
- **New identities** start at 0.5, which is the PAID tier.
- **Low-rate agents** keep accumulating evidence until they have at least 3 attempts, so they are scored less often but are not ignored.

The model is trained on a separate calibration run that mixes honest casual and heavy agents with flooding and low-and-slow attackers.

### Payments

Payments follow the x402 pattern:

1. A PAID-tier message without a payment gets `402 Payment Required` with the price.
2. The agent retries with a signed `PaymentAuthorization`, which costs one extra round trip.
3. The gateway checks the signature, the nonce (against replay), every link's delegation budget and the human's wallet, then **reserves** the price.
4. The payment is **settled only if the message is actually served**. A message dropped for lack of capacity costs nothing.
5. Settled payments are sealed into hash-linked blocks on a simulated ledger.

Once agents learn that they are in the PAID tier, they attach a payment up front, so in steady state 402 challenges are rare: 4.5 per 1,000 honest requests.

### The gateway pipeline

Cheap checks come first, and the gateway only commits state after a signature verifies:

1. **Replay check.** The `seq` must exceed the agent's last authenticated `seq`.
2. **Delegation chain.** Structural checks (cached), expiry, and the target being in scope.
3. **Signatures.** The message, plus every chain link on first contact.
4. **Tier decision.** REJECT blocks, FREE admits, PAID runs the payment flow.
5. **Overload.** Admitted requests are served in descending reputation order, so trusted traffic is never crowded out by paid traffic.

Forged messages never update the reputation of the agent they claim to come from. Messages from the REJECT tier are still verified and observed, so a wrongly demoted agent can recover by behaving well.

### Design choices

The proposal marked several choices as open. These are the ones this implementation makes:

- **Reputation is looked up at the gateway, not carried in the message**, because a self-reported score cannot be trusted.
- **Human roots are operator-registered.** Agent identities stay free.
- **The ledger is simulated**: integer micro-dollar wallets and hash-linked blocks, with no real chain or testnet.
- **The model is plain logistic regression** on three features, as simple as possible while still being real ML.
- **Paid traffic is charged on serve and served after trusted traffic.**

## The simulation

**Time and capacity**
- Time advances in ticks of about 1 second. A run is 300 ticks, and the attack starts at tick 60.
- The services behind the gateway (20 endpoints) can serve 100 requests per tick in total. Excess admitted requests are dropped.

**Honest agents**
- 50 established agents belong to 35 registered humans:
  - 80% are casual: 0.3 to 1 request per tick, 1 to 3 favourite targets, 2–8% failures.
  - 20% are heavy: 1.5 to 3 requests per tick.
  - 30% act through a sub-agent, which gives a 2-link chain.
- They share 8 public IPs behind carrier-grade NAT.
- 10 more honest agents join while the attack is running.

**Attacker**
- 3 registered accounts and a $5 budget.
- 25 concurrent Sybil identities, each sending 12 requests per tick to random targets, with 60% application failures (scraping, credential stuffing).
- Each request comes from a random address in a pool of 5,000.
- A rejected identity is replaced at once (whitewashing).
- IP addresses are free (IPv6, botnets), which is configurable.

**Baselines**
- No defense.
- A per-IP token bucket allowing 12 requests per tick, burst 24. This is set just above the heaviest honest NAT address, so without an attack it blocks less than 1% of honest traffic.

**Scenarios**

| Scenario | What it shows |
|---|---|
| Main | Sybil flood with IP rotation and whitewashing, under all three defenses |
| IP pool sweep (1 to 10,000 addresses) | when IP rate limiting stops working |
| Budget sweep ($0 to $50) | what more money buys the attacker under ATEL |
| Ablation | ATEL without payments, without ML reputation, or without reputation-ordered service |
| Reputation farming | sleeper Sybils earn the FREE tier, then strike |
| Credential abuse | 30% of attack messages carry six kinds of invalid credentials |

**Metrics**

| Family | Measured as |
|---|---|
| Honest goodput under attack | overall, established agents, newcomers, per tick |
| Attacker cost | total spend, cost per delivered request, share of attack traffic reaching the service |
| Detection | ML precision, recall, F1 and AUC; time to reject; honest false positives; traffic stopped at the edge |
| Protocol overhead | header bytes, gateway CPU per message, 402 round trips, honest agents' spend |

**Crypto modes.** The main and credential-abuse runs use real Ed25519. Sweeps and the dashboard use a fast keyed-hash stand-in. Signatures only ever decide valid or invalid, so both modes give identical results, and a test enforces this. Every run is deterministic for a given seed.

### Limitations and future work

- **Mimicry Sybils.** An attacker whose identities behave like honest users forever cannot be told apart by behaviour alone. Their honest-looking load still consumes capacity, and farming makes it cheap: $0.23 here. A per-human quota, enforceable because roots are registered, is the natural fix.
- **Gateway CPU.** Fresh identities still cost signature verifications. Cheap pre-filters or per-human limits on new identities would bound this.
- **Single gateway.** Several MEC gateways would need shared reputation or gateway-signed reputation tokens.
- **Simulated environment.** The ledger is simulated, and the behaviour profiles are synthetic. A real x402 deployment would settle on-chain through a facilitator.
- **Static pricing.** Congestion pricing (a higher price while the paid lane is saturated) would make sustained flooding more expensive still.

## Running it

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dashboard,dev]"

.venv/bin/python -m atel.sim all            # every experiment, about 1 minute; writes results/
.venv/bin/python -m atel.sim all --quick    # half-size scenario, about 10 seconds
.venv/bin/python -m atel.sim compare        # or: train | sweep | ablation | farming | violations | overhead

.venv/bin/streamlit run dashboard/app.py    # interactive dashboard
.venv/bin/pytest                            # tests
```

Run `python -m atel.sim --help` for the remaining options: `--seed`, `--out`, `--crypto`.

The dashboard re-runs the chosen scenario under all three defenses whenever a setting changes. Its sidebar covers:
- attacker size, rate, IP pool and budget;
- price, thresholds and reputation window;
- switches for each ATEL mechanism.

## Project layout

```
src/atel/             protocol layer (what a MEC gateway would run)
  identity.py         key pairs, Ed25519 and the fast stand-in, operator registry
  delegation.py       signed delegation links, chain verification and attenuation
  message.py          ATEL header and its binary encoding
  ledger.py           payment authorizations, simulated ledger with hash-linked blocks
  reputation.py       behavioural features, logistic-regression model, EMA scores and tiers
  gateway.py          MEC gateway admission pipeline
src/atel/sim/         simulation
  config.py           parameters and scenario presets
  agents.py           honest agents, newcomers and the Sybil attacker
  defenses.py         no defense, per-IP rate limiting, ATEL (with ablation switches)
  engine.py           discrete-time loop
  metrics.py          per-tick counters and run summaries
  train.py            calibration run and model training
  experiments.py      scenario runners
  overhead.py         header sizes and Ed25519 benchmarks
  plots.py, report.py figures and results/summary.md
dashboard/app.py      Streamlit dashboard
tests/                unit tests and end-to-end checks
results/              generated figures, tables and the trained model
```

## License

MIT, see [LICENSE](LICENSE).
