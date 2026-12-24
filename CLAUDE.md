# CLAUDE.md

ATEL (Agent Trust & Economy Layer) is a demo project: a protocol layer between transport and application that admits AI-agent traffic by identity, delegation chain, ML reputation and x402-style micropayments, plus a simulation that compares it with no defense and per-IP rate limiting. `README.md` explains the design and results.

## Commands

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dashboard,dev]"   # Python >= 3.10
.venv/bin/pytest                                  # ~15 s, includes end-to-end and dashboard tests
.venv/bin/python -m atel.sim all                  # ~1 min, regenerates everything in results/
.venv/bin/python -m atel.sim all --quick --out /tmp/x   # ~10 s smoke run outside results/
.venv/bin/streamlit run dashboard/app.py          # run from the repo root (reads .streamlit/config.toml)
```

## Layout

- `src/atel/`: protocol only, no simulation concepts. Pipeline order and invariants are documented in `gateway.py`.
- `src/atel/sim/`: simulation. `config.py` holds every default; `experiments.py` the scenarios; `__main__.py` the CLI.
- `results/`: generated and committed (README embeds the figures). Each CLI subcommand updates its own section of `summary.json` and re-renders `summary.md`.

## Conventions

- Everything in the repo is in English: code, comments, docs, figure labels.
- Money is integer micro-dollars (`ledger.MICRO`); time is in ticks.
- Runs are deterministic per seed. `FastSimCrypto` and `Ed25519Crypto` must give identical results (`tests/test_sim_smoke.py` enforces it). `FastSimCrypto` is a simulation-only stand-in, never a real signature scheme.
- Agents sign a message only when it reaches the gateway (`AtelDefense.admit`), so `seq` follows arrival order; do not pre-sign before shuffling.
- Only authenticated messages may touch reputation features or the replay counter.
- After changing defaults in `config.py` or the model, re-run `python -m atel.sim all` and update the numbers quoted in `README.md`.

## Charts

Follow the dataviz skill. Palettes are validated with its `validate_palette` script:
- systems (ATEL, No defense, IP rate limit): categorical slots 1-3 `#257de0`, `#f47230`, `#00b894`;
- agent classes (honest, newcomer, attacker): slots 6-8 `#008a17`, `#6a4ce2`, `#ec4647`;
- reputation tiers (REJECT, PAID, FREE): the ordinal blue ramp `#84b9f3`, `#257de0`, `#0f4a96`.

Orange and aqua are below 3:1 contrast on white, so system charts keep direct labels. Thresholds and events are dashed reference lines in secondary ink, each named on the chart.
