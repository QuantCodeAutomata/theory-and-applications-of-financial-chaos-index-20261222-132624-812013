# Results: Theory and Applications of Financial Chaos Index

Masoud Ataei, Shengyuan Chen, Zijiang Yang, M. Reza Peyghami (2021),
*Theory and Applications of Financial Chaos Index*, arXiv:2101.02288,
https://arxiv.org/abs/2101.02288

All numbers below are taken from the files in `results/` written by the final runs
(`python -m exp.<name>`). Verdict rule: **reproduced** = within the paper's reported
range or within 10% of the paper's value with the same sign, and the qualitative
result holds; **not reproduced** = opposite sign, more than 50% away, or the
qualitative result fails; otherwise **partially reproduced**. Paper values read from
figures are rounded to the precision printed in the paper.

## Data used

* **Stocks.** The paper uses CRSP daily adjusted closes (via WRDS) of the N = 811
  stocks that appeared in the S&P 500 between January 1990 and December 2019 and have
  no missing prices (Example 2). This replication builds the same candidate list from
  historical S&P 500 membership intervals (1,203 tickers whose membership overlaps
  1990-2019, each requested with the identity date of the last day of its membership
  in the sample), loads dividend- and split-adjusted daily closes from the QuantX
  Dataloader (`POST /fetch-ohlcvs`, Massive market data with its Yahoo Finance
  backstop), and keeps the names with a complete price record over the whole sample.
  Realized panel: **N = 263 stocks**, 7,559 trading days from 1990-01-02 to
  2019-12-31, i.e. **|T| = 7,558** daily lag-1 return vectors and **360** months,
  equal to the paper's |T| (`exp3_summary.json`, `exp4_summary.json`).
* **VIX.** The paper does not name its VIX vendor. The daily CBOE VIX close (`^VIX`)
  is loaded through the Dataloader's Yahoo Finance source because the Massive index
  symbol `I:VIX` is not entitled. Aligned FCIX/VIX sample: 7,558 days,
  1990-01-03 to 2019-12-31; VIX mean 19.147 and max 80.860 equal the paper's
  19.146 and 80.860 (`exp6_summary.json`).

## Exp 1 — Sensitivity Analysis of Perron-Frobenius Eigenvalue for Perturbed RPCMs

Section 2.1, Example 1: cond(lambda = 3; A) = ||adj(3I - A)||_2 / 9 for the baseline
and four perturbed 3x3 RPCMs, with the Frobenius bound ||adj(3I - A)||_F / 9
(`exp1_condition_numbers.csv`, `exp1_condition_numbers.png`).

| Matrix | (alpha, beta, gamma) | cond (ours) | cond (paper) | Frobenius bound | lambda_max | Verdict |
|---|---|---|---|---|---|---|
| baseline | (1.001, 0.995, 1.005) | 1.000 | 1.000 | 1.000 | 3.000 | reproduced |
| perturbed 1 | (1.002, 0.980, 1.015) | 1.000 | 1.000 | 1.000 | 3.000 | reproduced |
| perturbed 2 | (0.950, 0.775, 1.015) | 1.015 | 1.015 | 1.015 | 3.005 | reproduced |
| perturbed 3 | (1.875, 0.205, 0.580) | 2.030 | 2.030 | 2.035 | 3.317 | reproduced |
| perturbed 4 | (5.225, 3.170, 0.001) | 417.709 | 417.709 | 418.091 | 9.584 | reproduced |

The condition number stays at 1 for local perturbations and explodes to 417.7 when
gamma -> 0, as in the paper; the Frobenius norm is an upper bound in every case. The
max-element expression (1/9) max(max(3, alpha, beta, gamma, alpha*gamma, beta/gamma),
1/min(...)) as given evaluates to 0.333 for the near-consistent matrices and 352.2
for perturbed 4, below the exact condition number, so in that form it is not an upper
bound; it is reported in the CSV for completeness, together with the bound
2||A||_F + ||B||_F from the decomposition adj(3I - A) = 2A + B.

## Exp 2 — RPCT Construction, Rank-1 Constrained Polyadic Decomposition, and Lag-Selection for the Constitution Criterion

Example 2, Figures 2-4: lag-l RPCTs for l = 1..10, rank-1 consensus decomposition
(Eq. 2.36), relative error epsilon(l), average inconsistency psi_bar(l) and the ApEn
regularity measure of psi(t) (`exp2_lag_statistics.csv`, `exp2_summary.json`,
`exp2_lag_selection.png`). N = 263; ALS converged for every lag.

| l | epsilon(l) % ours | paper | psi_bar(l) x1e-3 ours | paper | ApEn ours | paper |
|---|---|---|---|---|---|---|
| 1 | 2.74 | 2.8 | 0.373 | 0.4 | 1.052 | 1.04 |
| 2 | 3.84 | 4.0 | 0.728 | 0.8 | 0.949 | 0.94 |
| 3 | 4.67 | 4.9 | 1.072 | 1.1 | 0.842 | 0.86 |
| 4 | 5.38 | 5.6 | 1.407 | 1.5 | 0.747 | 0.76 |
| 5 | 5.99 | 6.3 | 1.738 | 1.9 | 0.689 | 0.70 |
| 6 | 6.52 | 6.9 | 2.062 | 2.2 | 0.660 | 0.67 |
| 7 | 7.01 | 7.5 | 2.379 | 2.6 | 0.627 | 0.63 |
| 8 | 7.46 | 8.0 | 2.695 | 2.9 | 0.604 | 0.61 |
| 9 | 7.89 | 8.5 | 3.010 | 3.3 | 0.571 | 0.59 |
| 10 | 8.29 | 8.9 | 3.323 | 3.6 | 0.555 | 0.56 |

| Metric | Ours | Paper | Verdict |
|---|---|---|---|
| epsilon(l), all ten lags | within -2.3% to -7.2% of the paper | Figure 2 | reproduced |
| psi_bar(l), all ten lags | within -2.5% to -8.8% of the paper | Figure 3 | reproduced |
| ApEn psi_ring(l), all ten lags | within -3.2% to +1.2% of the paper | Figure 4 | reproduced |
| log-log slope of epsilon(l) on l | 0.481 | 0.503 (sqrt law: 0.5) | reproduced |
| log-log slope of psi_bar(l) on l | 0.949 | 0.955 (linear law: 1) | reproduced |
| ApEn monotonically decreasing in l | yes | yes | reproduced |
| constitution lag (min psi_bar, max ApEn) | l = 1 | l = 1 | reproduced |

## Exp 3 — FCIX Construction and Stock Market Segmentation via Kernel Retrospective Change-Point Detection

Definition 7 / Eq. (2.43), Figures 5-6: daily FCIX_t from the lag-1 RPCT, monthly
means (360 months), and the Gaussian-kernel segmentation of Eqs. (2.49)-(2.51) solved
exactly by dynamic programming with K* = 5 change points
(`exp3_summary.json`, `exp3_regimes.csv`, `exp3_crisis_peaks.csv`,
`exp3_fcix_segmentation.png`).

Regimes:

| Regime | Ours | Paper (Figure 6) | Mean monthly FCIX x1e-3 |
|---|---|---|---|
| 1 | 1990-01 .. 1993-06 | 1990-1993 | 0.435 |
| 2 | 1993-07 .. 1998-07 | 1994-1998 | 0.345 |
| 3 | 1998-08 .. 2003-04 | 1999-2002 | 0.668 |
| 4 | 2003-05 .. 2007-10 | 2003-2007 | 0.198 |
| 5 | 2007-11 .. 2009-10 | 2008-2009 | 0.904 |
| 6 | 2009-11 .. 2019-12 | 2010-2019 | 0.201 |

Change points 1993-07, 1998-08, 2003-05, 2007-11, 2009-11 lie 6, 5, 4, 2 and 2 months
from the paper's regime boundaries (1994-01, 1999-01, 2003-01, 2008-01, 2010-01).
Verdict: **partially reproduced** (same number and order of regimes, alternating calm
and turbulent regimes from regime 2 on, the three late boundaries within a few months;
the two early boundaries fall about half a year earlier).

Crisis peaks of monthly FCIX (x1e-3; paper values read from Figure 5):

| Event | Peak month | Ours | Paper | Rank among 360 months | Verdict |
|---|---|---|---|---|---|
| Gulf War I | 1990-10 | 0.764 | ~1.35 | 29 | partially reproduced (-43%) |
| Russian crisis | 1998-10 | 0.985 | ~1.8 | 19 | partially reproduced (-45%) |
| Dot-com / 9-11 | 2002-07 | 1.531 | ~1.3-1.5 | 8 | reproduced |
| Lehman / TARP | 2008-10 | 2.333 | ~3.0 | 1 | partially reproduced (-22%) |
| Debt ceiling 2011 | 2011-10 | 0.394 | not given | 105 | not compared |
| Chinese market crash | 2016-01 | 0.418 | ~0.8 | 96 | partially reproduced (-48%) |

The global maximum of monthly FCIX is October 2008 (paper: Lehman/TARP is the largest
spike) — reproduced. The daily FCIX maximum is 6.42e-3 (2009-01-20) against the
paper's 7.3e-3 (-12%, partially reproduced) and the daily mean is 3.73e-4 against the
paper's 6e-4 (-38%, partially reproduced; the paper's own psi_bar(1) of Figure 3 is
4e-4, close to ours). The relative CPD error at l = 1 is 2.74% (paper 2.8%).

## Exp 4 — Univariate Fractional Integration and Long-Memory Analysis of Daily FCIX_t and VIX_t

Section 3.1, Figures 8-11: ADF and KPSS tests, ACF to lag 80, periodogram PSD in dB/Hz
and the extended local Whittle estimator with m = floor(|T|^0.65) = 331
(`exp4_long_memory.csv`, `exp4_summary.json`, `exp4_acf_psd.png`).

| Metric | FCIX ours | FCIX paper | Verdict | VIX ours | VIX paper | Verdict |
|---|---|---|---|---|---|---|
| ADF (H0 unit root), p-value | 4.8e-6 (reject) | reject | reproduced | 1.9e-5 (reject) | reject | reproduced |
| KPSS (H0 level stationarity), p-value | <= 0.01 (reject) | reject | reproduced | 0.012 (reject) | reject | reproduced |
| ELW d_hat (s.e.) | 0.564 (0.027) | 0.59 | reproduced | 0.857 (0.027) | 0.86 | reproduced |
| 0.5 <= d_hat < 1.5 | yes | yes | reproduced | yes | yes | reproduced |
| ACF lag 1 | 0.715 | 0.74 | reproduced | 0.980 | 0.98 | reproduced |
| ACF lag 20 | 0.504 | 0.56 | partially reproduced (-10.0%) | 0.821 | 0.79 | reproduced |
| ACF lag 40 | 0.451 | 0.49 | reproduced | 0.698 | 0.59 | partially reproduced (+18%) |
| ACF lag 80 | 0.372 | 0.41 | reproduced | 0.556 | 0.29 | not reproduced (+92%) |
| PSD at lowest frequency (dB/Hz) | -44.3 | -50.0 | partially reproduced | 43.9 | 44 | reproduced |
| PSD at frequency 1.0 (dB/Hz) | -89.5 | -80.0 | partially reproduced | -16.8 | -1 | not reproduced |

Both series show slow, hyperbolic ACF decay and spectral mass concentrated near
frequency zero, as in the paper.

Universe-size sensitivity of FCIX (random asset subsets, `exp4_universe_size.csv`):

| N | ACF lag 1 | ACF lag 20 | ACF lag 80 | ELW d | self-entropy (nats) | epsilon % |
|---|---|---|---|---|---|---|
| 32 | 0.365 | 0.226 | 0.173 | 0.451 | 0.151 | 2.66 |
| 64 | 0.440 | 0.290 | 0.202 | 0.476 | 0.197 | 2.63 |
| 128 | 0.617 | 0.426 | 0.319 | 0.538 | 0.351 | 2.70 |
| 263 | 0.715 | 0.504 | 0.372 | 0.564 | 0.467 | 2.74 |

The persistence of FCIX (ACF, d) and its self-entropy rise monotonically with the
number of stocks toward the paper's values for N = 811, while epsilon and the FCIX
level do not depend on N.

## Exp 5 — Fractional Cointegration (FCVAR) and Orthogonalized Impulse-Response Causal Analysis Between Daily FCIX_t and VIX_t

Section 3.2, Table 1, Figures 12-15: FCVAR of Eq. (3.3) with restricted constant rho
and unrestricted constant zeta, estimated by maximum likelihood on the raw daily
series; lag order k = 7 and rank r = 1 as in the paper
(`exp5_summary.json`, `exp5_lag_selection.csv`, `exp5_rank_tests.csv`, `exp5_oirf.csv`,
`exp5_fcvar.png`).

| Metric | Ours | Paper | Verdict |
|---|---|---|---|
| XCF at lag 0 (peak) | 0.601 (peak at lag 0) | 0.600 | reproduced |
| XCF at lag +80 | 0.346 | ~0.332-0.350 | reproduced |
| XCF at lag -80 | 0.391 | ~0.332-0.350 | partially reproduced |
| Lag order by AIC / BIC / HQC | 10 / 1 / 8 | 7 / 7 / 7 | not reproduced |
| Log-lik r = 0 / 1 / 2 | 38564.8 / 38636.8 / 38644.8 | 37657.9 / 37666.1 / 37666.2 | reproduced (within 2.6%) |
| LR trace r = 0 (p-value) | 160.1 (0.000) | 16.536 (0.002) | not reproduced (value); rejection of r = 0 reproduced |
| LR trace r = 1 (p-value) | 15.9 (0.001) | 0.211 (0.646) | not reproduced (r = 1 rejected here) |
| d_hat (s.e.) | 0.649 (0.018) | 0.542 (0.080) | partially reproduced (+20%) |
| b_hat (s.e.) | 0.645 (0.019) | 0.212 (0.115) | not reproduced |
| beta (normalized on FCIX, standardized series) | (1, -1.216) | (1, -1.199) | reproduced |
| alpha (raw units) | (0.0023, 281.1) | (0.482, 0.117) | not reproduced |
| rho | -0.061 | 0.598 | not reproduced |
| Cholesky P_11 | 0.00024 | 0.0003 | partially reproduced |
| Cholesky P_21 | 0.176 | 0.1336 | partially reproduced (+32%) |
| Cholesky P_22 | 1.486 | 1.4898 | reproduced |
| Share of equilibrium errors outside +/-3 sigma | 1.4% | not reported | not compared |

Orthogonalized impulse responses. The paper's curve labelled "VIX -> FCIX" starts at
~0.135 at t_0 and is in VIX units; it is the response of VIX (second variable) to a
one-standard-deviation orthogonalized FCIX shock (first variable of the Cholesky
ordering), whose impact effect is P_21. The curve labelled "FCIX -> VIX" (0 at t_0,
~1e-5 afterwards) is the response of FCIX to a VIX shock. The table uses the paper's
labels.

| Paper label | Quantity | Ours (ML d, b) | Ours (paper d = 0.542, b = 0.212) | Paper | Verdict (ML) |
|---|---|---|---|---|---|
| VIX -> FCIX | h = 0 | 0.176 | 0.182 | ~0.135 | partially reproduced (+30%) |
| VIX -> FCIX | h = 5 | 0.096 | 0.116 | ~0.085 | partially reproduced (+12%) |
| VIX -> FCIX | h = 10 | 0.248 | 0.236 | ~0.230 | reproduced |
| VIX -> FCIX | peak horizon | 49 | 23 | 10 | not reproduced |
| VIX -> FCIX | ApEn | 0.0146 | 0.121 | 0.160 | not reproduced (0.121 at the paper's d, b: partially) |
| FCIX -> VIX | h = 0 | 0 | 0 | 0.00 | reproduced |
| FCIX -> VIX | h = 5 | 1.92e-5 | 2.45e-5 | ~2.85e-5 | partially reproduced (-33%) |
| FCIX -> VIX | h = 10 | 1.65e-5 | 2.11e-5 | ~2.15e-5 | partially reproduced (-23%) |
| FCIX -> VIX | ApEn | 0.0198 | -0.0007 | 0.098 | not reproduced |
| ApEn(VIX -> FCIX) > ApEn(FCIX -> VIX) | | no | yes | yes | not reproduced at ML (holds at the paper's d, b) |

## Exp 6 — Information Dynamics (Self-Entropy and Transfer Entropy) and Coupled Dynamical System Stability Analysis of FCIX_t and VIX_t

Section 3.3, Figure 16, Eqs. (3.8)-(3.13): Shannon transfer entropy with the
RTransferEntropy defaults (Markov orders 1, quantile cut points 5% / 95%, bits),
linear-Gaussian self-entropy of the ITS approach (AR order by BIC, nats), theta = ApEn
of the "VIX -> FCIX" OIRF of Exp 5, critical points and Jacobian eigenvalues of
Eq. (3.12) (`exp6_information_flows.csv`, `exp6_stability.csv`, `exp6_summary.json`,
`exp6_phase_portrait.png`).

| Quantity | Ours | Paper | Verdict |
|---|---|---|---|
| alpha = T_FCIX->VIX | 0.00507 | 0.005 | reproduced |
| beta = T_VIX->FCIX | 0.0208 | 0.022 | reproduced |
| beta / alpha | 4.09 | 4.4 | reproduced (-7%) |
| gamma = S_FCIX | 0.467 | 0.678 | partially reproduced (-31%) |
| delta = S_VIX | 1.641 | 1.671 | reproduced |
| theta = ApEn(iVrF) | 0.0146 | 0.160 | not reproduced |
| F_1 = alpha / (gamma + theta) | 0.0105 | 0.006 | not reproduced (+76%) |
| V_1 = delta / beta | 79.05 | 75.954 | reproduced (+4.1%) |
| (F_1, V_1) from the paper's inputs | (0.00597, 75.954) | (0.006, 75.954) | reproduced |
| Dim(E^S), Dim(E^U), Dim(E^C) at (F_1, V_1), Jacobian of Eq. (3.12) | 0, 2, 0 | 0, 2, 0 | reproduced |

The flow from VIX to FCIX is about four times the reverse flow, as in the paper. On
first differences the transfer entropies are 0.0048 and 0.0065
(`exp6_information_flows.csv`), so the asymmetry is weaker there; the paper does not
state whether levels or differences were used. V_1 lies close to the VIX maximum
(80.86) and far above its mean (19.15), as the paper notes; F_1 is above the FCIX
maximum here (6.4e-3) because theta is much smaller than the paper's.

The Jacobian of Eq. (3.12) is diagonal, J = diag(2(gamma + theta)F - alpha,
2 beta V - delta), with eigenvalues (alpha, delta) at (F_1, V_1): an unstable node
(source) with Dim(E^U) = 2, the dimensions reported in the paper. The Jacobian as
printed in Eq. (3.13), with theta in the off-diagonal entries, gives a saddle
(eigenvalues -0.010 and 1.686) with the paper's inputs; both versions are listed in
`exp6_stability.csv`.

## Deviations from the paper

* **Data source.** The paper uses CRSP (via WRDS) for stock prices; this replication
  uses the QuantX Dataloader (Massive market data with the Yahoo Finance backstop).
  Massive daily stock bars start in September 2003, so every series that covers
  1990-2019 comes from the Yahoo Finance backstop: all 263 panel stocks have
  `data_source = yahoo` (`panel_data_source_counts` in `exp3_summary.json`). VIX is
  taken from Yahoo Finance (`^VIX`) through the Dataloader, since the paper does not
  name its source and the Massive index symbol is not entitled.
* **Universe size (263 instead of 811 stocks).** Of the 1,203 historical S&P 500
  tickers, 411 requests returned no data from either Massive or Yahoo Finance (mostly
  names delisted or acquired before Massive's coverage begins), and 527 loaded names
  do not cover the whole 1990-2019 sample; 265 names have complete histories. Two of
  them, NVR (adjusted-close ratio 27.3 on 1993-10-01) and RRC (ratio 0.33 on
  1990-04-10), are dropped because a one-day price ratio outside [1/3, 3] indicates a
  security change or an unadjusted split; the paper does not specify such a filter,
  and two of 265 stocks cannot move the cross-sectional statistics materially. The
  S&P 500 membership history comes from a public list of S&P 500 ticker intervals
  (fja05680/sp500 on GitHub) because the data providers serve no index membership;
  that list starts on 1996-01-02, so names that left the index between 1990 and 1995
  are missing from the candidate list. The paper's CRSP sample
  contains delisted firms whose histories are not available here. The universe-size
  sensitivity of Exp 4 shows that FCIX persistence (ACF, d) and the FCIX
  self-entropy rise monotonically with N toward the paper's values; the smaller
  universe is therefore the identified cause of the lower FCIX ACF (Exp 4), the lower
  FCIX self-entropy gamma (Exp 6) and the lower F_1 inputs. The FCIX level (mean,
  crisis peaks) does not change with N in that check, so the lower crisis peaks of
  Exp 3 are not explained by universe size; their cause was not identified.
* **Rank-1 decomposition algorithm.** The paper does not specify the algorithm or
  tolerance for Eq. (2.36). It is solved by alternating least squares on the
  factorized slices A^(t) = r^(t) (1/r^(t))^T, which never materializes the
  N x N x |T| tensor; every block update is the exact minimizer and keeps x, y > 0,
  z >= 0, so the positivity constraints never bind. Stopping rule: relative change of
  the objective below 1e-12 or 500 sweeps (not specified in the paper).
* **psi(t) normalization.** lambda_max of the consensus slice z_t x y^T is
  z_t <y, x>, which is invariant to the scaling of (x, y, z); psi(t) =
  (lambda_max - N)/(N - 1) is computed from it (Eq. 2.43).
* **Approximate entropy.** Eqs. (2.31)-(2.32) do not give the block length or the
  tolerance; Pincus' ApEn(m, r) = Phi^m(r) - Phi^{m+1}(r) with m = 2 and r = 0.2 times
  the standard deviation is used throughout.
* **Kernel change-point detection.** The paper does not give the RBF bandwidth gamma
  of Eq. (2.49) or how K* was chosen; gamma is the median heuristic (1 / median of the
  pairwise squared distances), K* = 5 follows the six regimes of Figure 6, and the
  minimum segment length is 2 months.
* **Exp 4 test settings.** The paper does not report the ADF/KPSS deterministic terms
  or lag rules: ADF with a constant and AIC lags, KPSS with a level-stationarity null
  (statsmodels defaults). The PSD is the raw periodogram (scipy) on normalized
  frequency; the paper does not specify the estimator. Welch estimates with 256 and
  1024-point segments were checked on the same series; none matches both ends of the
  paper's PSD ranges for both series, so the cause of the PSD gaps (VIX at frequency
  1.0, FCIX at both ends) was not identified. The cause of the VIX ACF gap at lags 40
  and 80 was not identified (VIX matches the paper's mean and maximum exactly).
* **FCVAR.** The paper uses the FCVAR MATLAB program of Nielsen and Popiel (2016);
  here the FCVAR of Eq. (3.3) (with L_b = 1 - Delta^b, restricted constant rho and
  unrestricted constant zeta, no level parameter, raw series) is estimated by a
  Python implementation of the concentrated likelihood (reduced-rank regression for
  fixed (d, b), maximization over 0 < b <= d). Our likelihood has a ridge along
  d = b and its maximum (d = 0.649, b = 0.645) lies above the likelihood at the
  paper's (d, b) = (0.542, 0.212) (log-lik 38559.3 at k = 7, r = 1, against 38636.8).
  Since b >= 1/2 at our estimate, the trace-test p-values are simulated (fractional
  Dickey-Fuller limit, 2000 draws) instead of the paper's tabulated p-values. The
  paper's alpha, rho and beta = (1, -1.199) are on the scale of standardized series
  while its Cholesky factor is on the raw scale; beta is therefore compared after
  rescaling to standardized units. A fit of the same model to standardized series
  gives a negative log-likelihood, far from the paper's Table 1 values, and a
  degenerate (d, b) at the edge of the parameter space, so Table 1 refers to the raw
  series and standardization does not explain the alpha, rho and (d, b) gaps. The
  OIRFs and their ApEn are also reported at the paper's (d, b); there the
  "VIX -> FCIX" curve and its ApEn (0.121 vs 0.160) move toward the paper, which identifies the (d, b) estimate as the main driver of the
  OIRF and ApEn gaps. Why our likelihood favours b close to d (the paper's sample of
  811 stocks, the program's initial-value handling, or another difference) was not
  identified.
* **Information dynamics.** The paper does not give the RTransferEntropy or ITS
  settings; the RTransferEntropy defaults (lx = ly = 1, quantiles 5% and 95%, Shannon,
  bits) and a linear-Gaussian self-entropy with BIC-selected AR order (up to 20) are
  used, on the level series. theta is the ApEn of the "VIX -> FCIX" OIRF of the
  estimated FCVAR, so the theta and F_1 gaps follow from the (d, b) gap of Exp 5.
* **Equation (3.13).** The Jacobian printed in Eq. (3.13) has theta in the
  off-diagonal entries, which Eq. (3.12) does not produce; the stability analysis uses
  the Jacobian derived from Eq. (3.12) and also reports the printed version.
* **Example 1 max-element bound.** As given, the max-element expression is not an
  upper bound on the condition number (see Exp 1); it is reported without being used
  as a bound.

## Not reproduced

* The paper's 811-stock CRSP panel: the histories of S&P 500 members delisted before
  2003 are not available from the data providers, so every result is computed on the
  263 stocks with complete 1990-2019 histories.
* Table 1's decision of cointegration rank r = 1 (our trace test also rejects r = 1)
  and the selection of lag order 7 by all three information criteria; the FCVAR is
  nevertheless estimated at the paper's k = 7 and r = 1.
* The OIRF peaks at day 10 and the OIRF ApEn values 0.160 / 0.098 (Figures 14-15) at
  the maximum-likelihood (d, b), and therefore theta = 0.160 and F_1 = 0.006 of
  Section 3.3.
