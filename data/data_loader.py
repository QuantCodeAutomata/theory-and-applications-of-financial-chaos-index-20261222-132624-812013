"""OHLCV bars from the QuantX Dataloader REST API, one tidy table per load."""

import hashlib
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15  # tickers per request; batches are split by ticker, never by date
MAX_PARALLEL = 4  # concurrent requests
RETRY_STATUSES = {429, 503, 504}
CACHE_DIR = Path("/tmp/fcix_cache/ohlcv")  # outside the repository


class DataloaderError(RuntimeError):
    """A failed Dataloader request or a load in which no ticker succeeded."""


def _headers() -> dict[str, str]:
    load_dotenv()
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not dataloader_key or not massive_key:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    return {
        "Authorization": f"Bearer {dataloader_key}",
        "X-Massive-Api-Key": massive_key,
    }


def _request(method: str, route: str, body: dict | None = None) -> dict:
    headers = _headers()
    if route != "/fetch-ohlcvs":
        del headers["X-Massive-Api-Key"]  # the Massive key goes to fetch-ohlcvs only
    for attempt in range(3):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        response = requests.request(
            method, API_ROOT + route, json=body, headers=headers, timeout=900
        )
        if response.status_code not in RETRY_STATUSES or attempt == 2:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:200]}
        raise DataloaderError(
            f"{route}: HTTP {response.status_code} {error.get('code', '')}: "
            f"{error.get('error', '')} {error.get('details', '')}"
        )
    return response.json()


def _bars_of(answer: dict, request: dict, batch: int) -> pd.DataFrame:
    """The wide table of one answer: inline rows, or one CSV export when stored."""
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": f"batch{batch}",  # a file label: the export holds every ticker
        "dataset_name": "ohlcv",
        "timeframe": request["timeframe"],
        "start_date": request["start_date"],
        "end_date": request["end_date"],
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    # A signed link: plain GET without credentials; never log or store it.
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy(wide: pd.DataFrame, details: list[dict]) -> pd.DataFrame:
    """Wide columns (one ticker: open..; several: AAPL_open..; stored CSV export:
    aapl_open.. by alias) to rows of timestamp, date, ticker, open..volume."""
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    frames = []
    for detail in details:
        if detail.get("error"):
            continue
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        columns = {}
        for field in FIELDS:
            for name in (f"{ticker}_{field}", f"{alias}_{field}", f"{ticker.lower()}_{field}", field):
                if name in wide.columns:
                    columns[name] = field
                    break
            else:
                raise DataloaderError(f"{ticker}: no {field} column in the answer")
        bars = wide[list(columns)].rename(columns=columns)
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "timestamp", stamps)
        frames.append(bars.dropna(subset=["close"]))  # an absent bar is not a zero bar
    bars = pd.concat(frames, ignore_index=True)
    # Daily bars are stamped at midnight New York time, stored in UTC.
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    bars.insert(1, "date", local.dt.normalize().dt.tz_localize(None))
    return bars.sort_values(["ticker", "timestamp"], ignore_index=True)


def _load_batch(request: dict, batch: int) -> tuple[pd.DataFrame, list[dict], dict]:
    answer = _request("POST", "/fetch-ohlcvs", request)
    details = answer["result"].get("ticker_details") or []
    loaded = [d for d in details if not d.get("error")]
    wide = _bars_of(answer, request, batch) if loaded else pd.DataFrame()
    bars = _tidy(wide, details) if loaded else pd.DataFrame()
    notes = {
        "result_id": answer["result"].get("result_id") or answer.get("result_id"),
        "meta": answer.get("meta"),
        "normalization_warnings": answer.get("normalization_warnings"),
    }
    return bars, details, notes


def load_ohlcv(
    tickers: list[str],
    start_date: str,
    end_date: str,
    timeframe: str = "1d",
    *,
    adjust_dividends: bool = True,
    identity_date: str | None = None,
    yahoo_backstop: bool = True,
    price_decimals: int = 4,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Bars for ``tickers`` over the full inclusive window, and load metadata.

    Returns rows of timestamp (UTC), date, ticker, open, high, low, close,
    volume, sorted by ticker and time, plus metadata with every ticker's
    ``ticker_details`` entry. Tickers that failed are listed under ``failed``;
    the load fails only when no ticker loads.
    """
    request = {
        "timeframe": timeframe,
        "start_date": start_date,
        "end_date": end_date,
        "source": "massive",
        "adjust_dividends": adjust_dividends,
        "yahoo_backstop": yahoo_backstop,
        "price_decimals": price_decimals,
    }
    if identity_date:
        request["identity_date"] = identity_date
    tickers = list(dict.fromkeys(tickers))
    key = hashlib.sha256(
        json.dumps({**request, "tickers": sorted(tickers)}, sort_keys=True).encode()
    ).hexdigest()[:16]
    bars_path, meta_path = CACHE_DIR / f"{key}.csv.gz", CACHE_DIR / f"{key}.json"
    if use_cache and bars_path.exists() and meta_path.exists():
        bars = pd.read_csv(bars_path, parse_dates=["timestamp", "date"])
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        return bars, json.loads(meta_path.read_text())

    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        results = list(pool.map(
            lambda item: _load_batch({**request, "tickers": item[1]}, item[0]),
            enumerate(batches),
        ))
    frames = [bars for bars, _, _ in results if not bars.empty]
    details = [detail for _, batch_details, _ in results for detail in batch_details]
    failed = {d["ticker"]: d["error"].get("message") for d in details if d.get("error")}
    if not frames:
        raise DataloaderError(f"No ticker loaded: {failed}")
    bars = pd.concat(frames, ignore_index=True)
    meta = {
        "request": request,
        "ticker_details": details,
        "failed": failed,
        "warnings": {d["ticker"]: d["warnings"] for d in details if d.get("warnings")},
        "non_massive_source": {
            d["ticker"]: d["data_source"]
            for d in details
            if d.get("data_source") not in (None, "massive")
        },
        "batches": [notes for _, _, notes in results],
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    bars.to_csv(bars_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return bars, meta


# ---------------------------------------------------------------------------
# Study-specific loaders: S&P 500 membership, constituent close panel, VIX
# ---------------------------------------------------------------------------

MEMBERSHIP_CACHE = Path("/tmp/fcix_cache/sp500_ticker_intervals.csv")


def load_sp500_membership(url: str, use_cache: bool = True) -> pd.DataFrame:
    """Historical S&P 500 membership intervals (ticker, company, start_date, end_date).

    ``end_date`` is NaT for names still in the index at the time the file was built.
    """
    if use_cache and MEMBERSHIP_CACHE.exists():
        text = MEMBERSHIP_CACHE.read_text()
    else:
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        text = response.text
        MEMBERSHIP_CACHE.parent.mkdir(parents=True, exist_ok=True)
        MEMBERSHIP_CACHE.write_text(text)
    table = pd.read_csv(io.StringIO(text))
    expected = {"ticker", "start_date", "end_date"}
    if not expected <= set(table.columns):
        raise DataloaderError(f"membership file lacks columns {expected - set(table.columns)}")
    table["start_date"] = pd.to_datetime(table["start_date"])
    table["end_date"] = pd.to_datetime(table["end_date"])
    return table


def sp500_candidates(membership: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Tickers whose S&P 500 membership overlaps [start, end], with the identity date.

    The identity date is the last day of the ticker's membership inside the window,
    so that the ticker identifies the security that was in the index.
    """
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    end_dates = membership["end_date"].fillna(hi)
    overlap = membership[(membership["start_date"] <= hi) & (end_dates >= lo)].copy()
    overlap["identity_date"] = end_dates.loc[overlap.index].clip(upper=hi)
    # A ticker with several membership spells keeps its latest spell inside the window.
    overlap = overlap.sort_values("identity_date").groupby("ticker", as_index=False).last()
    return overlap[["ticker", "start_date", "identity_date"]].reset_index(drop=True)


def load_constituent_closes(
    candidates: pd.DataFrame,
    start: str,
    end: str,
    *,
    adjust_dividends: bool = True,
    price_decimals: int = 8,
) -> tuple[pd.DataFrame, dict]:
    """Wide panel of adjusted closes (date x ticker) for all candidate tickers.

    Tickers are requested in groups that share one identity date. Returns the panel
    (NaN where a ticker has no bar) and the merged load metadata.
    """
    def _group(item: tuple) -> tuple:
        identity, group = item
        try:
            bars, meta = load_ohlcv(
                group["ticker"].tolist(), start, end, "1d",
                adjust_dividends=adjust_dividends,
                identity_date=pd.Timestamp(identity).strftime("%Y-%m-%d"),
                price_decimals=price_decimals,
            )
        except DataloaderError as error:  # every ticker of this group failed
            return None, [], {t: str(error)[:200] for t in group["ticker"]}
        return bars[["date", "ticker", "close"]], meta["ticker_details"], meta["failed"]

    # One request per chunk of BATCH_SIZE tickers sharing an identity date, so that a
    # failed request (for example a gateway timeout) loses only its own chunk and the
    # cache holds one file per chunk.
    chunks = [
        (identity, group.iloc[i:i + BATCH_SIZE])
        for identity, group in candidates.groupby("identity_date")
        for i in range(0, len(group), BATCH_SIZE)
    ]
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        outcomes = list(pool.map(_group, chunks))
    # Chunks whose request failed as a whole are retried once, sequentially.
    for position, (bars, _, group_failed) in enumerate(outcomes):
        if bars is None:
            outcomes[position] = _group(chunks[position])
    frames = [bars for bars, _, _ in outcomes if bars is not None]
    details = [d for _, group_details, _ in outcomes for d in group_details]
    failed = {t: msg for _, _, group_failed in outcomes for t, msg in group_failed.items()}
    if not frames:
        raise DataloaderError("no constituent loaded")
    long = pd.concat(frames, ignore_index=True).drop_duplicates(["date", "ticker"])
    panel = long.pivot(index="date", columns="ticker", values="close").sort_index()
    meta = {
        "ticker_details": details,
        "failed": failed,
        "non_massive_source": {
            d["ticker"]: d.get("data_source") for d in details
            if not d.get("error") and d.get("data_source") not in (None, "massive")
        },
        "warnings": {d["ticker"]: d["warnings"] for d in details if d.get("warnings")},
    }
    return panel, meta


def complete_history_panel(panel: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Columns of ``panel`` with a positive close on every trading day of [start, end].

    The trading calendar is the union of dates on which any ticker has a bar.
    """
    window = panel.loc[pd.Timestamp(start):pd.Timestamp(end)]
    calendar = window.dropna(how="all")
    complete = calendar.columns[(calendar.notna() & (calendar > 0)).all(axis=0)]
    return calendar[complete]


def load_study_panel(
    membership_url: str, start: str, end: str, *, adjust_dividends: bool = True, price_decimals: int = 8,
    max_daily_ratio: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Adjusted-close panel of the S&P 500 names with no missing price in [start, end].

    Universe rule of Example 2: every ticker that appeared in the S&P 500 during the
    sample and has a close on every trading day. When ``max_daily_ratio`` is given,
    names with a daily close ratio above it or below its reciprocal are dropped: such
    a jump marks a change of the underlying security or an unadjusted split, which a
    security-level (CRSP) history would not contain. Returns the complete panel and the
    load metadata extended with the candidate and complete-panel counts.
    """
    membership = load_sp500_membership(membership_url)
    candidates = sp500_candidates(membership, start, end)
    panel, meta = load_constituent_closes(
        candidates, start, end, adjust_dividends=adjust_dividends, price_decimals=price_decimals,
    )
    complete = complete_history_panel(panel, start, end)
    jump_excluded: dict[str, str] = {}
    if max_daily_ratio is not None:
        ratio = (complete / complete.shift(1)).iloc[1:]
        bad = (ratio > max_daily_ratio) | (ratio < 1.0 / max_daily_ratio)
        for ticker in complete.columns[bad.any()]:
            day = bad.index[bad[ticker]][0]
            jump_excluded[ticker] = f"daily close ratio {ratio.at[day, ticker]:.4f} on {day.date()}"
        complete = complete.drop(columns=list(jump_excluded))
    if complete.shape[1] < 2 or len(complete) < 2:
        raise DataloaderError(f"complete panel too small: {complete.shape}")
    meta.update({
        "n_candidates": int(len(candidates)),
        "n_loaded": int(panel.shape[1]),
        "n_complete": int(complete.shape[1] + len(jump_excluded)),
        "jump_excluded": jump_excluded,
        "n_assets": int(complete.shape[1]),
        "n_dates": int(len(complete)),
        "first_date": str(complete.index.min().date()),
        "last_date": str(complete.index.max().date()),
    })
    return complete, meta


def load_vix(start: str, end: str, use_cache: bool = True) -> pd.Series:
    """Daily CBOE VIX closes indexed by trading date.

    Massive rejects the index symbol I:VIX as not entitled, so the series is loaded
    through the Dataloader's Yahoo Finance source.
    """
    path = CACHE_DIR / f"vix_{start}_{end}.csv"
    if use_cache and path.exists():
        vix = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        vix.name = "VIX"
        return vix
    # Market data: QuantX Dataloader — https://quantx.limex.pro/
    #
    # Price history in this project is loaded through the QuantX Dataloader, a
    # research-ready market-data service available through a REST API and as an
    # MCP server for AI agents. It is built on market data from Massive
    # (https://massive.com/) and prepares every stock history for backtesting:
    #   - prices adjusted for dividends, ready for total-return research;
    #   - one continuous history when a company changes its ticker;
    #   - clean separation when a ticker has belonged to different companies;
    #   - careful corporate-action handling and fine-grained data polishing.
    #
    # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
    # MASSIVE_API_KEY at https://massive.com/.
    answer = _request("POST", "/fetch-ohlcvs", {
        "tickers": ["^VIX"], "timeframe": "1d", "source": "yahoo",
        "start_date": start, "end_date": end, "price_decimals": 4,
    })
    result = answer["result"]
    rows = result["ohlcv_df"]["rows"] if not result.get("data_stored") else None
    if not rows:
        raise DataloaderError("VIX request returned no rows")
    table = pd.DataFrame(rows)
    stamp = "Date" if "Date" in table.columns else "timestamp"
    if stamp not in table.columns or "close" not in table.columns:
        raise DataloaderError(f"VIX answer has unexpected columns {list(table.columns)}")
    dates = pd.to_datetime(table[stamp], utc=True).dt.tz_localize(None).dt.normalize()
    vix = pd.Series(table["close"].astype(float).to_numpy(), index=dates, name="VIX").sort_index()
    if (vix <= 0).any():
        raise DataloaderError("VIX contains non-positive values")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    vix.to_csv(path)
    return vix
