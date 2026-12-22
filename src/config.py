"""Experiment parameters for the replication of "Theory and Applications of Financial Chaos Index".

All values are module-level constants; each comment gives meaning, unit and source.
"""

# ---------------------------------------------------------------------------
# Data (Example 2, Section 2.2; Sections 2.3 and 3)
# ---------------------------------------------------------------------------
SAMPLE_START = "1990-01-01"  # first calendar day of the sample (date); Example 2: "January 1990"
SAMPLE_END = "2019-12-31"  # last calendar day of the sample (date); Example 2: "December 2019"
N_ASSETS_PAPER = 811  # number of S&P 500 stocks with no missing prices (count); Example 2
T_DAILY_PAPER = 7558  # number of daily lag-1 return vectors (count); Example 2
T_MONTHLY_PAPER = 360  # number of monthly FCIX observations (count); Example 2
SP500_MEMBERSHIP_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/S%26P%20500%20Ticker%20Intervals.csv"
)  # historical S&P 500 membership intervals (public dataset starting 1996-01-02); the paper uses CRSP, not specified otherwise
PRICE_DECIMALS = 8  # rounding of adjusted OHLC prices returned by the loader (decimal places); not specified in the paper
ADJUST_DIVIDENDS = True  # dividend-adjusted closes ("adjusted closing price", Eq. 2.40)
MAX_DAILY_CLOSE_RATIO = 3.0  # names with a daily adjusted-close ratio outside [1/3, 3] are treated as security changes or unadjusted splits and dropped (ratio); not specified in the paper
VIX_TICKER = "^VIX"  # CBOE Volatility Index symbol (Yahoo Finance notation); Section 3, vendor not specified in the paper
CACHE_ROOT = "/tmp/fcix_cache"  # on-disk cache outside the repository (path); not part of the method

# ---------------------------------------------------------------------------
# Experiment 1: sensitivity of the Perron-Frobenius eigenvalue (Example 1, Section 2.1)
# ---------------------------------------------------------------------------
EXP1_N = 3  # matrix order N (count); Example 1
EXP1_BASELINE = (1.001, 0.995, 1.005)  # baseline triplet (alpha, beta, gamma); Example 1
EXP1_PERTURBED = (
    (1.002, 0.980, 1.015),
    (0.950, 0.775, 1.015),
    (1.875, 0.205, 0.580),
    (5.225, 3.170, 0.001),
)  # perturbed triplets (alpha, beta, gamma); Example 1
EXP1_PAPER_COND = (1.000, 1.000, 1.015, 2.030, 417.709)  # reported cond(lambda=3; A), baseline first; Example 1

# ---------------------------------------------------------------------------
# Experiment 2: RPCT lag selection (Example 2, Figures 2-4)
# ---------------------------------------------------------------------------
EXP2_LAGS = tuple(range(1, 11))  # lag parameter l of Eq. (2.40) (business days); Example 2: 1 through 10
EXP2_PAPER_EPS = (2.8, 4.0, 4.9, 5.6, 6.3, 6.9, 7.5, 8.0, 8.5, 8.9)  # epsilon(l) in percent; Figure 2
EXP2_PAPER_PSIBAR = (0.4, 0.8, 1.1, 1.5, 1.9, 2.2, 2.6, 2.9, 3.3, 3.6)  # psi_bar(l) x 1e-3; Figure 3
EXP2_PAPER_APEN = (1.04, 0.94, 0.86, 0.76, 0.70, 0.67, 0.63, 0.61, 0.59, 0.56)  # regularity measure; Figure 4

# Rank-1 constrained polyadic decomposition, Eq. (2.36)
CPD_MAX_ITER = 500  # maximum alternating least-squares sweeps (count); not specified in the paper
CPD_TOL = 1e-12  # relative change of the objective that stops the sweeps (unitless); not specified in the paper

# Approximate entropy, Eqs. (2.31)-(2.32) (Pincus, 1991)
APEN_M = 2  # block length l of Eq. (2.31) (samples); not specified in the paper (Pincus 1991 default)
APEN_R_FACTOR = 0.2  # resolution r as a multiple of the sample standard deviation (unitless); not specified in the paper (Pincus 1991 default)

# ---------------------------------------------------------------------------
# Experiment 3: FCIX and kernel change-point segmentation (Sections 2.3-2.4, Figures 5-6)
# ---------------------------------------------------------------------------
FCIX_LAG = 1  # constitution criterion lag l (business days); Section 2.3
EXP3_N_BKPS = 5  # number of change points K* (count); Figure 6 shows six regimes
EXP3_MIN_SIZE = 2  # minimum segment length (months); not specified in the paper
EXP3_JUMP = 1  # grid of admissible change points (months); exact dynamic programming, Eqs. (2.50)-(2.51)
EXP3_GAMMA = None  # RBF bandwidth gamma of Eq. (2.49); not specified in the paper, None = median heuristic of ruptures
EXP3_CRISES = (
    ("Gulf War I", ("1990-08", "1991-02"), 1.35),
    ("Russian crisis", ("1998-08", "1998-10"), 1.8),
    ("Dot-com / 9-11", ("2000-03", "2002-10"), 1.5),
    ("Lehman / TARP", ("2008-09", "2009-03"), 3.0),
    ("Debt ceiling 2011", ("2011-07", "2011-10"), None),
    ("Chinese market crash", ("2015-08", "2016-02"), 0.8),
)  # (event, month window, approximate monthly FCIX peak x 1e-3 read from Figure 5); windows are calendar dates of the events labelled in Figure 5
EXP3_PAPER_REGIMES = ("1990-1993", "1994-1998", "1999-2002", "2003-2007", "2008-2009", "2010-2019")  # Figure 6

# ---------------------------------------------------------------------------
# Experiment 4: univariate fractional integration (Section 3.1, Figures 8-11)
# ---------------------------------------------------------------------------
EXP4_ACF_LAGS = 80  # maximum ACF lag (business days); Figures 8-9
EXP4_ELW_EXPONENT = 0.65  # bandwidth m = |T|^0.65 of the extended local Whittle estimator; Section 3.1
EXP4_ELW_BOUNDS = (-1.5, 2.5)  # search interval for d (unitless); Section 3.1 states d in (-1.5, inf)
EXP4_ADF_REGRESSION = "c"  # ADF deterministic terms; not specified in the paper
EXP4_ADF_AUTOLAG = "AIC"  # ADF lag selection; not specified in the paper
EXP4_KPSS_REGRESSION = "c"  # KPSS null of level stationarity; not specified in the paper
EXP4_PAPER_ACF_FCIX = {1: 0.74, 20: 0.56, 40: 0.49, 80: 0.41}  # Figure 8
EXP4_PAPER_ACF_VIX = {1: 0.98, 20: 0.79, 40: 0.59, 80: 0.29}  # Figure 9
EXP4_PAPER_D = {"FCIX": 0.59, "VIX": 0.86}  # ELW estimates; Section 3.1
EXP4_SUBSET_SIZES = (32, 64, 128)  # asset-subset sizes of the universe-size sensitivity of FCIX_t (count); not in the paper
EXP4_SUBSET_REPS = 3  # random subsets per size (count); not in the paper
EXP4_SUBSET_SEED = 0  # seed of the subset draws (integer); not in the paper

# ---------------------------------------------------------------------------
# Experiment 5: FCVAR and orthogonalized impulse responses (Section 3.2, Table 1, Figures 12-15)
# ---------------------------------------------------------------------------
EXP5_XCF_LAGS = 80  # cross-correlation lags (business days); Figure 13
EXP5_P_MAX = 10  # largest lag order searched by AIC/BIC/HQC (count); not specified in the paper
EXP5_P_PAPER = 7  # lag order selected in the paper (count); Section 3.2
EXP5_RANK_PAPER = 1  # cointegration rank selected in the paper (count); Table 1
EXP5_P = 7  # lag order of the estimated FCVAR (count); Section 3.2 (selected by AIC, BIC and HQC in the paper)
EXP5_RANK = 1  # cointegration rank of the estimated FCVAR (count); Table 1
EXP5_DB_GRID_STEP = 0.1  # step of the (d, b) starting grid of the profile likelihood (unitless); not specified in the paper
EXP5_IRF_HORIZON = 80  # OIRF horizon (business days); Section 3.2
EXP5_PAPER_LOGLIK = (37657.897, 37666.060, 37666.165)  # log-likelihoods for r = 0, 1, 2; Table 1
EXP5_PAPER_LR = (16.536, 0.211)  # LR trace statistics for r = 0, 1; Table 1
EXP5_PAPER_D = 0.542  # d estimate; Section 3.2
EXP5_PAPER_B = 0.212  # b estimate; Section 3.2
EXP5_PAPER_BETA = (1.000, -1.199)  # cointegrating vector; Section 3.2
EXP5_PAPER_ALPHA = (0.482, 0.117)  # adjustment coefficients; Section 3.2
EXP5_PAPER_RHO = 0.598  # restricted constant; Section 3.2
EXP5_PAPER_CHOL = ((0.0003, 0.0), (0.1336, 1.4898))  # Cholesky factor P of Sigma; Section 3.2
EXP5_PAPER_XCF0 = 0.600  # cross-correlation at lag 0; Figure 13
EXP5_PAPER_APEN_OIRF = {"FCIX->VIX": 0.098, "VIX->FCIX": 0.160}  # ApEn of the OIRFs; Section 3.2

# ---------------------------------------------------------------------------
# Experiment 6: information dynamics (Section 3.3, Figure 16, Eqs. 3.8-3.13)
# ---------------------------------------------------------------------------
EXP6_TE_LAG = 1  # Markov orders lx = ly of the transfer entropy (samples); RTransferEntropy default, not specified in the paper
EXP6_TE_QUANTILES = (5.0, 95.0)  # quantile cut points for symbolic encoding (percent); RTransferEntropy default
EXP6_SE_P_MAX = 20  # largest AR order for the linear self-entropy (samples); not specified in the paper
EXP6_PAPER = {"alpha": 0.005, "beta": 0.022, "gamma": 0.678, "delta": 1.671, "theta": 0.160}  # Figure 16, Section 3.3
EXP6_PAPER_CRITICAL_POINT = (0.006, 75.954)  # (F1, V1); Section 3.3
