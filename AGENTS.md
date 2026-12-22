# AGENTS.md

Replication of Ataei, Chen, Yang and Peyghami (2021), *Theory and Applications of
Financial Chaos Index*, arXiv:2101.02288: reciprocal pairwise comparison matrices and
tensors, the rank-1 consensus decomposition (Eq. 2.36), the Financial Chaos Index
FCIX_t (Eq. 2.43), kernel change-point segmentation, and the FCIX/VIX long-memory,
FCVAR and information-dynamics analysis of Section 3 (January 1990 - December 2019).

## Layout

* `src/` — flat library modules (`pcm`, `rpct`, `pipeline`, `changepoint`,
  `fractional`, `fcvar`, `entropy`, `dynamics`); every parameter lives in
  `src/config.py` with its meaning, unit and paper source.
* `exp/` — `exp1_rpcm_sensitivity` ... `exp6_information_dynamics`; each writes
  aggregate tables and `.png` figures to `results/`.
* `data/data_loader.py` — the only market-data path (S&P 500 membership history,
  QuantX Dataloader daily closes, VIX); caches go to `/tmp/fcix_cache/`.
* `tests/` — pytest; `tests/conftest.py` registers the `market_data` marker and the
  session fixture with a small cached slice of real data.
* `results/RESULTS.md` — paper comparison with verdicts, deviations, items not
  reproduced.

## Commands

```bash
pip install -r requirements.txt
cp .env.example .env                    # DATALOADER_API_KEY, MASSIVE_API_KEY
python -m pytest -m "not market_data"   # unit tests, no network
python -m pytest                        # full suite (needs the API keys)
python -m exp.exp1_rpcm_sensitivity     # ... through exp.exp6_information_dynamics
./reproduce.sh                          # tests and all experiments
```

All experiments run the paper's full configuration (there is no reduced mode); the
universe is every S&P 500 member of 1990-2019 with a complete price history on the
data provider.

## Conventions

* Parameters only in `src/config.py`; experiments call `src/` functions with their
  documented signatures.
* Market data only through `data/data_loader.py`; API keys only in an uncommitted
  `.env`, never in code, logs or results.
* Never commit price data, caches or any date-indexed series (returns, FCIX, VIX,
  residuals, impulse-response paths are fine only as aggregate summaries);
  `results/` holds aggregate tables and static figures only.
* Tests: unit tests on synthetic inputs; tests on real data are marked
  `market_data` and skipped without `DATALOADER_API_KEY`.
* Rerunning an experiment overwrites its files in `results/`; the numbers and
  verdicts in `results/RESULTS.md` must then be checked against the new files and
  updated by hand.
