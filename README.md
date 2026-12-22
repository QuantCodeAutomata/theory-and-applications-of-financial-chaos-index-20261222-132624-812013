# Theory and Applications of Financial Chaos Index

Masoud Ataei, Shengyuan Chen, Zijiang Yang, M. Reza Peyghami (2021). arXiv:2101.02288 [q-fin.ST], https://arxiv.org/abs/2101.02288

Replication of the Financial Chaos Index (FCIX): reciprocal pairwise comparison
matrices and tensors, the rank-1 consensus decomposition, FCIX-based market
segmentation and the FCIX/VIX long-memory, fractional cointegration and
information-dynamics analysis (January 1990 - December 2019).

## Method and experiments

| Experiment | Paper reference | Command |
|---|---|---|
| Exp 1 — eigenvalue condition numbers of perturbed 3x3 RPCMs | Section 2.1, Example 1 | `python -m exp.exp1_rpcm_sensitivity` |
| Exp 2 — RPCT construction, rank-1 consensus decomposition, lag selection (l = 1..10) | Section 2.2, Example 2, Eq. (2.36), Figures 2-4 | `python -m exp.exp2_lag_selection` |
| Exp 3 — daily/monthly FCIX and kernel change-point segmentation | Sections 2.3-2.4, Eq. (2.43), (2.49)-(2.51), Figures 5-6 | `python -m exp.exp3_fcix_segmentation` |
| Exp 4 — ADF/KPSS, ACF, PSD and Extended Local Whittle d of FCIX and VIX | Section 3.1, Figures 8-11 | `python -m exp.exp4_long_memory` |
| Exp 5 — FCVAR, rank tests, Cholesky-orthogonalized impulse responses | Section 3.2, Eq. (3.3), Table 1, Figures 12-15 | `python -m exp.exp5_fcvar` |
| Exp 6 — transfer entropy, self-entropy and stability of Eq. (3.12) | Section 3.3, Figure 16 | `python -m exp.exp6_information_dynamics` |

The consensus tensor of Eq. (2.36) is computed by alternating least squares that uses
the rank-1 structure of every frontal slice, A^(t) = r^(t) (1/r^(t))^T, so the
N x N x |T| tensor is never materialized.

## Layout

* `src/` — library modules: `pcm.py` (RPCMs, condition numbers), `rpct.py` (RPCTs and
  the rank-1 decomposition), `pipeline.py` (shared universe, panel, FCIX and VIX
  loading), `changepoint.py`, `fractional.py` (ELW), `fcvar.py`, `entropy.py` (ApEn,
  transfer entropy, self-entropy), `dynamics.py`, `config.py` (all parameters).
* `exp/` — one script per experiment; each writes its tables and figures to `results/`.
* `data/data_loader.py` — S&P 500 membership history, daily adjusted closes from the
  QuantX Dataloader and VIX; downloads are cached under `/tmp/fcix_cache/`, outside the repository.
* `tests/` — pytest suite; tests marked `market_data` use a small cached slice of the
  real data and are skipped without `DATALOADER_API_KEY`.
* `results/` — aggregate tables, figures and `RESULTS.md` (paper comparison,
  deviations, items not reproduced).

## Usage

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
python -m pytest -m "not market_data"   # unit tests
python -m pytest                        # all tests, including the market-data slice
python -m exp.exp1_rpcm_sensitivity
python -m exp.exp2_lag_selection
python -m exp.exp3_fcix_segmentation
python -m exp.exp4_long_memory
python -m exp.exp5_fcvar
python -m exp.exp6_information_dynamics
```

`./reproduce.sh` runs the tests and all experiments in this order. Every experiment
runs the paper's full configuration; the first market-data experiment downloads the
S&P 500 price panel and caches it for the others. Exp 2 takes about 5 minutes once
the panel is cached; the other experiments take a few minutes or less.

Data: the paper uses CRSP daily adjusted closes for 811 S&P 500 stocks; this
replication uses the QuantX Dataloader (Massive with its Yahoo Finance backstop), on
which 263 stocks have complete 1990-2019 histories. See `results/RESULTS.md`.
