import os, json
import numpy as np
import pandas as pd
import kagglehub
import yfinance as yf
from math import sqrt, erf

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 120)

ROOT_PATH = kagglehub.dataset_download(
    "shankerabhigyan/s-and-p500-options-spy-implied-volatility-2019-24"
)
SPOT_DIR = r"C:\Users\micha\PycharmProjects\magisterka\dane"
YEARS = [2019, 2020, 2021, 2022, 2023, 2024]

OVERWRITE_CLEAN = False
OVERWRITE_MERGED = False
OVERWRITE_SELECTION = False
OVERWRITE_HEDGES = False


def _safe_to_parquet(df: pd.DataFrame, path: str, overwrite: bool):
    if os.path.exists(path) and not overwrite:
        return
    df.to_parquet(path, index=False)

def _ensure_datetime_norm(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    df[col] = pd.to_datetime(df[col], errors="coerce").dt.normalize()
    return df

def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.vectorize(erf)(x / sqrt(2.0)))

def _bsm_delta(S, K, T, r=0.0, q=0.0, sigma=None, option_type="put"):

    S = np.asarray(S, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    out = np.full_like(S, np.nan, dtype=float)
    m = (
        (S > 0) & (K > 0) & (T > 0) & (sigma > 0) &
        np.isfinite(S) & np.isfinite(K) & np.isfinite(T) & np.isfinite(sigma)
    )
    if not np.any(m):
        return out

    Sm, Km, Tm, sigm = S[m], K[m], T[m], sigma[m]
    d1 = (np.log(Sm / Km) + (r - q + 0.5 * sigm**2) * Tm) / (sigm * np.sqrt(Tm))
    Nd1 = _norm_cdf(d1)

    disc_q = np.exp(-q * Tm)
    if option_type.lower() == "call":
        out[m] = disc_q * Nd1
    else:
        out[m] = disc_q * (Nd1 - 1.0)
    return out

def _quantiles(x: pd.Series) -> dict:
    x = pd.to_numeric(x, errors="coerce").astype(float)
    return {
        "n": int(x.notna().sum()),
        "p1": float(np.nanpercentile(x, 1)),
        "p5": float(np.nanpercentile(x, 5)),
        "p50": float(np.nanpercentile(x, 50)),
        "p95": float(np.nanpercentile(x, 95)),
        "p99": float(np.nanpercentile(x, 99)),
        "min": float(np.nanmin(x)),
        "max": float(np.nanmax(x)),
    }


def collapse_by_date_contract(df: pd.DataFrame) -> pd.DataFrame:

    d = df.copy()
    d["date"] = pd.to_datetime(d["date"], errors="coerce").dt.normalize()

    if "contractID" not in d.columns:
        if "contractSymbol" in d.columns:
            d = d.rename(columns={"contractSymbol": "contractID"})
        else:
            raise ValueError("Brak kolumny contractID/contractSymbol.")

    num_cols = d.select_dtypes(include=[np.number]).columns.tolist()
    key_cols = ["date", "contractID"]
    keep_extra = [c for c in ["option_type", "expiration"] if c in d.columns]
    keep_cols = [c for c in d.columns if (c in key_cols) or (c in num_cols) or (c in keep_extra)]
    d = d[keep_cols].copy()

    agg = {}
    for c in d.columns:
        if c in key_cols:
            continue
        agg[c] = "median" if c in num_cols else "first"

    out = d.groupby(key_cols, as_index=False).agg(agg)

    for c in ["bid", "ask"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    if "bid" in out.columns and "ask" in out.columns:
        out = out[(out["bid"] > 0) & (out["ask"] > 0)].copy()
        out["ask"] = np.maximum(out["ask"], out["bid"])
        out["mid"] = (out["bid"] + out["ask"]) / 2.0
        out["spread"] = out["ask"] - out["bid"]
        out["rel_spread"] = out["spread"] / out["mid"]
        out.loc[~np.isfinite(out["rel_spread"]), "rel_spread"] = np.nan

    return out

def clean_options_year(
    root_path: str,
    year: int,
    rel_spread_max: float = 0.5,
    oi_min: int = 20,
    save: bool = True,
    overwrite: bool = False,
) -> pd.DataFrame:
    out_path = os.path.join(root_path, f"spy_options_{year}_clean.parquet")
    if save and os.path.exists(out_path) and not overwrite:
        print(f"[{year}] Clean parquet już istnieje, używam: {out_path}")
        return pd.read_parquet(out_path)

    yy = int(str(year)[-2:])
    json_path = os.path.join(root_path, f"spy_options_data_{yy}.json")
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"[{year}] Nie znaleziono pliku: {json_path}")

    print(f"[{year}] Wczytuję JSON: {json_path}")
    with open(json_path, "r") as f:
        raw = json.load(f)

    df = pd.DataFrame([opt for day in raw for opt in day])

    df = df.rename(columns={"type": "option_type", "implied_volatility": "iv"})
    if "delta" in df.columns and "delta_data" not in df.columns:
        df = df.rename(columns={"delta": "delta_data"})
    if "option_type" in df.columns:
        df["option_type"] = df["option_type"].astype(str).str.lower()

    num_cols = [
        "strike", "iv", "delta_data", "gamma", "theta", "vega", "rho",
        "bid", "ask", "last", "mark", "volume", "open_interest"
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if "expiration" in df.columns:
        df["expiration"] = pd.to_datetime(df["expiration"], errors="coerce")

    mask_quotes = (
        df["bid"].notna() & df["ask"].notna() &
        (df["bid"] > 0) & (df["ask"] > 0) & (df["ask"] >= df["bid"])
    )
    fdf = df[mask_quotes].copy()

    fdf["mid"] = (fdf["bid"] + fdf["ask"]) / 2.0
    fdf["spread"] = fdf["ask"] - fdf["bid"]
    fdf["rel_spread"] = fdf["spread"] / fdf["mid"]
    fdf.loc[~np.isfinite(fdf["rel_spread"]), "rel_spread"] = np.nan

    before = len(fdf)
    fdf = fdf[fdf["rel_spread"] <= rel_spread_max].copy()
    print(f"[{year}] rel_spread <= {rel_spread_max}: {before} -> {len(fdf)}")

    if "open_interest" not in fdf.columns:
        raise ValueError(f"[{year}] Brak kolumny 'open_interest'.")

    before = len(fdf)
    fdf = fdf[fdf["open_interest"] >= oi_min].copy()
    print(f"[{year}] open_interest >= {oi_min}: {before} -> {len(fdf)}")

    fdf["date"] = fdf["date"].dt.normalize()
    fdf["expiration"] = fdf["expiration"].dt.normalize()

    # time-to-maturity w dniach sesyjnych (business days)
    fdf["ttm_days"] = np.busday_count(
        fdf["date"].values.astype("datetime64[D]"),
        fdf["expiration"].values.astype("datetime64[D]"),
    )
    fdf["ttm_years"] = fdf["ttm_days"] / 252.0

    before = len(fdf)
    fdf = fdf[fdf["ttm_days"] > 0].copy()
    print(f"[{year}] ttm_days > 0: {before} -> {len(fdf)}")

    if "contractID" in fdf.columns and fdf.duplicated(["date", "contractID"]).any():
        dup_n = int(fdf.duplicated(["date", "contractID"]).sum())
        print(f"[{year}] DEDUP clean: dup(date,contractID)={dup_n} -> collapse median/first")
        fdf = collapse_by_date_contract(fdf)

    if save:
        _safe_to_parquet(fdf, out_path, overwrite=overwrite)
        print(f"[{year}] Zapisano clean do: {out_path}")

    return fdf

def build_spy_spot_for_year(year: int, out_dir: str, overwrite: bool = False) -> str:
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"spy_spot_{year}.parquet")
    if os.path.exists(out_path) and not overwrite:
        print(f"[{year}] SPY spot już istnieje, używam: {out_path}")
        return out_path

    start = f"{year}-01-01"
    end = f"{year + 1}-01-01"
    print(f"[{year}] Pobieram SPY z Yahoo Finance: {start} -> {end}")
    spy = yf.download("SPY", start=start, end=end, auto_adjust=False, progress=False)
    if spy.empty:
        raise ValueError(f"[{year}] Brak danych SPY z Yahoo.")

    if "Close" in spy.columns:
        spot = spy[["Close"]].reset_index().rename(columns={"Close": "spot"})
    elif "Adj Close" in spy.columns:
        spot = spy[["Adj Close"]].reset_index().rename(columns={"Adj Close": "spot"})
    else:
        raise KeyError(f"[{year}] Brak 'Close'/'Adj Close'.")

    if "Date" in spot.columns:
        spot = spot.rename(columns={"Date": "date"})

    spot = _ensure_datetime_norm(spot, "date")
    spot = spot[["date", "spot"]].drop_duplicates().sort_values("date")
    spot.to_parquet(out_path, index=False)
    print(f"[{year}] Zapisano SPY spot do: {out_path}")
    return out_path

def merge_options_with_spot(
    root_path: str,
    year: int,
    spot_dir: str,
    overwrite: bool = False
) -> tuple[pd.DataFrame, str]:
    out_merged = os.path.join(root_path, f"spy_options_{year}_merged.parquet")
    if os.path.exists(out_merged) and not overwrite:
        print(f"[{year}] Merged parquet już istnieje, używam: {out_merged}")
        return pd.read_parquet(out_merged), out_merged

    opts_path = os.path.join(root_path, f"spy_options_{year}_clean.parquet")
    if not os.path.exists(opts_path):
        raise FileNotFoundError(f"[{year}] Brak pliku opcyjnego clean: {opts_path}")

    opts = pd.read_parquet(opts_path)
    opts = _ensure_datetime_norm(opts, "date")

    spot_path = os.path.join(spot_dir, f"spy_spot_{year}.parquet")
    if not os.path.exists(spot_path):
        spot_path = build_spy_spot_for_year(year, out_dir=spot_dir, overwrite=False)

    spot = pd.read_parquet(spot_path)
    if "date" not in spot.columns or "spot" not in spot.columns:
        if len(spot.columns) == 2:
            spot.columns = ["date", "spot"]
        else:
            raise ValueError(f"[{year}] Nie można zidentyfikować kolumn 'date' i 'spot' w SPY spot.")

    spot = _ensure_datetime_norm(spot, "date")
    spot = spot[["date", "spot"]].drop_duplicates()

    merged = opts.merge(spot, on="date", how="left")
    merged = merged[merged["spot"].notna()].copy()

    merged["moneyness"] = merged["strike"] / merged["spot"]
    merged = merged[np.isfinite(merged["moneyness"])].copy()
    merged["log_moneyness"] = np.log(merged["moneyness"])

    if "contractID" in merged.columns:
        dup_n = int(merged.duplicated(["date", "contractID"]).sum())
        if dup_n > 0:
            print(f"[{year}] DEDUP merge: dup(date,contractID)={dup_n} -> collapse median/first")
            merged = collapse_by_date_contract(merged)
            merged["moneyness"] = merged["strike"] / merged["spot"]
            merged["log_moneyness"] = np.log(merged["moneyness"])

    _safe_to_parquet(merged, out_merged, overwrite=overwrite)
    print(f"[{year}] Zapisano merged do: {out_merged}")
    return merged, out_merged


def build_quotes_lookup(merged: pd.DataFrame) -> pd.DataFrame:
    m = merged.copy()
    m["date"] = pd.to_datetime(m["date"], errors="coerce").dt.normalize()

    cols = ["date", "contractID", "bid", "ask", "mid", "iv", "vega", "ttm_days"]
    cols = [c for c in cols if c in m.columns]
    m = m[cols].copy()

    if m.duplicated(["date", "contractID"]).any():
        m = collapse_by_date_contract(m)

    if "bid" in m.columns and "ask" in m.columns:
        m["ask"] = np.maximum(m["ask"], m["bid"])
        m["mid"] = (m["bid"] + m["ask"]) / 2.0

    return m.set_index(["date", "contractID"]).sort_index()

def select_daily_hedge_option(
    root_path: str,
    year: int,
    option_type: str = "put",
    ttm_min: int = 10,
    ttm_max: int = 60,
    ttm_target: int = 30,
    moneyness_min: float = 0.95,
    moneyness_max: float = 1.05,
    oi_min: int = 100,
    vol_min: int = 0,
    rel_spread_max: float = 0.25,
    r: float = 0.0,
    q: float = 0.0,
    delta_target: float | None = -0.5,
    save: bool = True,
    overwrite: bool = False,
) -> pd.DataFrame:
    option_type = option_type.lower()
    if option_type not in {"call", "put"}:
        raise ValueError("option_type musi być 'call' albo 'put'.")

    merged_path = os.path.join(root_path, f"spy_options_{year}_merged.parquet")
    if not os.path.exists(merged_path):
        raise FileNotFoundError(f"[{year}] Brak merged: {merged_path}")

    out_path = os.path.join(root_path, f"spy_hedge_selection_{year}_{option_type}.parquet")
    if os.path.exists(out_path) and (not overwrite):
        print(f"[{year}] Selection już istnieje, używam: {out_path}")
        return pd.read_parquet(out_path)

    df = pd.read_parquet(merged_path).copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if "option_type" in df.columns:
        df["option_type"] = df["option_type"].astype(str).str.lower()

    need = [
        "date", "contractID", "option_type", "expiration", "strike", "spot",
        "ttm_days", "iv", "bid", "ask", "mid", "open_interest", "volume",
        "rel_spread", "moneyness"
    ]
    missing_cols = [c for c in need if c not in df.columns]
    if missing_cols:
        raise ValueError(f"[{year}] merged nie ma kolumn: {missing_cols}")

    base = df[
        (df["option_type"] == option_type) &
        (df["ttm_days"].between(ttm_min, ttm_max)) &
        (df["moneyness"].between(moneyness_min, moneyness_max)) &
        (df["open_interest"] >= oi_min) &
        (df["volume"] >= vol_min) &
        (df["rel_spread"] <= rel_spread_max)
    ].copy()

    print(f"[{year}] Selekcja base: {base.shape} (type={option_type}, TTM[{ttm_min},{ttm_max}], mon[{moneyness_min},{moneyness_max}])")
    if base.empty:
        raise ValueError(f"[{year}] Po filtrach selekcji nic nie zostało.")

    iv_med = float(pd.to_numeric(base["iv"], errors="coerce").median())
    iv_scale = 1.0 if (np.isfinite(iv_med) and iv_med <= 3.0) else 0.01
    base["iv_used"] = pd.to_numeric(base["iv"], errors="coerce") * iv_scale

    T = pd.to_numeric(base["ttm_days"], errors="coerce").to_numpy() / 252.0
    base["delta_bsm"] = _bsm_delta(
        S=pd.to_numeric(base["spot"], errors="coerce").to_numpy(),
        K=pd.to_numeric(base["strike"], errors="coerce").to_numpy(),
        T=T,
        r=r,
        q=q,
        sigma=pd.to_numeric(base["iv_used"], errors="coerce").to_numpy(),
        option_type=option_type
    )
    base = base[np.isfinite(base["delta_bsm"])].copy()
    base["delta_used"] = base["delta_bsm"]

    ttm_mean = (
        base.groupby(["date", "expiration"], sort=False)["ttm_days"]
        .mean()
        .reset_index(name="ttm_mean")
    )
    ttm_mean["diff"] = (ttm_mean["ttm_mean"] - ttm_target).abs()

    best_exp = (
        ttm_mean.sort_values(["date", "diff", "expiration"], ascending=[True, True, True])
        .drop_duplicates(subset=["date"], keep="first")[["date", "expiration"]]
    )

    base_exp = base.merge(best_exp, on=["date", "expiration"], how="inner")
    if base_exp.empty:
        raise ValueError(f"[{year}] Po wyborze expiry nic nie zostało.")

    base_exp["atm_dist"] = (base_exp["strike"] - base_exp["spot"]).abs()
    if delta_target is not None:
        base_exp["delta_dist"] = (base_exp["delta_used"] - float(delta_target)).abs()
        sort_cols = ["date", "delta_dist", "atm_dist", "open_interest", "rel_spread", "strike"]
        asc =       [True,  True,        True,       False,         True,        True]
    else:
        sort_cols = ["date", "atm_dist", "open_interest", "rel_spread", "strike"]
        asc =       [True,  True,       False,         True,        True]

    base_exp = base_exp.sort_values(sort_cols, ascending=asc)
    sel = base_exp.drop_duplicates(subset=["date"], keep="first").copy()
    sel = sel.sort_values("date").reset_index(drop=True)
    sel["sel_id"] = np.arange(len(sel))

    if sel["date"].duplicated().any():
        raise ValueError(f"[{year}] selection ma duplikaty date (musi być 1 kontrakt/dzień).")

    print(f"[{year}] Wybrano 1 kontrakt / dzień: {sel.shape} (dni={sel['date'].nunique()})")

    if save:
        sel.to_parquet(out_path, index=False)
        print(f"[{year}] Zapisano selection do: {out_path}")

    return sel

def compute_spy_hedge_with_rolling_options_for_year(
    root_path: str,
    year: int,
    option_type: str = "put",
    n_spy: float = 1.0,
    contract_multiplier: int = 100,
    rebalance_every_n: int = 1,
    eps_delta: float = 1e-6,
    save: bool = True,
    overwrite: bool = False,
) -> pd.DataFrame:

    option_type = option_type.lower()
    out_path = os.path.join(root_path, f"spy_hedged_{year}_{option_type}_rolling.parquet")
    if os.path.exists(out_path) and save and not overwrite:
        print(f"[{year}] Rolling hedge output już istnieje, używam: {out_path}")
        return pd.read_parquet(out_path)

    merged_path = os.path.join(root_path, f"spy_options_{year}_merged.parquet")
    sel_path = os.path.join(root_path, f"spy_hedge_selection_{year}_{option_type}.parquet")
    if not os.path.exists(merged_path):
        raise FileNotFoundError(f"[{year}] Brak merged: {merged_path}")
    if not os.path.exists(sel_path):
        raise FileNotFoundError(f"[{year}] Brak selection: {sel_path}")

    merged = pd.read_parquet(merged_path).copy()
    merged["date"] = pd.to_datetime(merged["date"]).dt.normalize()

    if "contractID" in merged.columns:
        dup_n = int(merged.duplicated(["date", "contractID"]).sum())
        dup_rate = float(merged.duplicated(["date", "contractID"]).mean())
    else:
        dup_n, dup_rate = 0, 0.0
    print(f"[{year}] dup(date,contractID) in merged: {dup_n} ({dup_rate:.4%})")

    lu = build_quotes_lookup(merged)

    sel = pd.read_parquet(sel_path).copy()
    sel["date"] = pd.to_datetime(sel["date"]).dt.normalize()
    sel = sel.sort_values("date").reset_index(drop=True)

    if "delta_used" not in sel.columns:
        raise ValueError(f"[{year}] selection nie ma delta_used.")
    if sel["date"].duplicated().any():
        raise ValueError(f"[{year}] selection ma duplikaty date (musi być 1 kontrakt/dzień).")
    if len(sel) < 3:
        raise ValueError(f"[{year}] za mało dni w selection.")

    M = float(contract_multiplier)
    nS = float(n_spy)

    cash = 0.0
    qpos = 0.0
    curr_id = None
    rows = []

    def _exec_price(bid: float, ask: float, qty: float) -> float:
        return float(ask) if qty > 0 else float(bid)

    for i in range(len(sel) - 1):
        date_t = sel.at[i, "date"]
        date_n = sel.at[i + 1, "date"]

        spot_t = float(sel.at[i, "spot"])
        spot_n = float(sel.at[i + 1, "spot"])

        target_id = sel.at[i, "contractID"]
        bid_t = float(sel.at[i, "bid"])
        ask_t = float(sel.at[i, "ask"])
        mid_t = float(sel.at[i, "mid"])
        delta_t = float(sel.at[i, "delta_used"])

        do_rebal = (rebalance_every_n == 1) or (i % rebalance_every_n == 0)

        q_target = qpos
        if do_rebal:
            if (not np.isfinite(delta_t)) or (abs(delta_t) <= eps_delta):
                do_rebal = False
            else:
                q_target = -nS / (M * delta_t)

        traded = 0
        trade_value_abs = 0.0

        if do_rebal:
            if (curr_id is not None) and (curr_id != target_id) and (abs(qpos) > 0):
                try:
                    old = lu.loc[(date_t, curr_id)]
                    old_bid = float(old["bid"])
                    old_ask = float(old["ask"])
                    old_mid = float(old["mid"])
                except KeyError:
                    do_rebal = False
                else:
                    close_qty = -qpos
                    px = _exec_price(old_bid, old_ask, close_qty)
                    cash -= close_qty * M * px
                    traded = 1
                    trade_value_abs += abs(close_qty) * M * old_mid
                    qpos = 0.0
                    curr_id = None

            if do_rebal:
                if curr_id is None:
                    curr_id = target_id
                dq = q_target - qpos
                if abs(dq) > 0:
                    px = _exec_price(bid_t, ask_t, dq)
                    cash -= dq * M * px
                    traded = 1
                    trade_value_abs += abs(dq) * M * mid_t
                    qpos = q_target

        if curr_id is None or abs(qpos) == 0:
            opt_mid_t = 0.0
        else:
            if curr_id == target_id:
                opt_mid_t = mid_t
            else:
                try:
                    opt_mid_t = float(lu.loc[(date_t, curr_id)]["mid"])
                except KeyError:
                    opt_mid_t = np.nan

        V_post = cash + nS * spot_t + qpos * M * (opt_mid_t if np.isfinite(opt_mid_t) else 0.0)

        stale_next = 0
        if curr_id is None or abs(qpos) == 0:
            opt_mid_n = 0.0
        else:
            try:
                opt_mid_n = float(lu.loc[(date_n, curr_id)]["mid"])
            except KeyError:
                opt_mid_n = opt_mid_t
                stale_next = 1

        V_pre_next = cash + nS * spot_n + qpos * M * (opt_mid_n if np.isfinite(opt_mid_n) else 0.0)

        pnl_hedged = V_pre_next - V_post
        pnl_unhedged = nS * (spot_n - spot_t)

        rows.append({
            "date": date_t,
            "date_next": date_n,
            "spot_t": spot_t,
            "spot_next": spot_n,
            "dS": spot_n - spot_t,
            "contractID": curr_id,
            "q_contracts": qpos,
            "cash": cash,
            "mid_t": opt_mid_t,
            "mid_next": opt_mid_n,
            "V_post": V_post,
            "V_next_pre": V_pre_next,
            "pnl_hedged": pnl_hedged,
            "pnl_unhedged": pnl_unhedged,
            "traded": traded,
            "trade_value_abs": trade_value_abs,
            "stale_next_quote": stale_next,
        })

    out = pd.DataFrame(rows)
    out["pnl_unhedged_cum"] = out["pnl_unhedged"].cumsum()
    out["pnl_hedged_cum"] = out["pnl_hedged"].cumsum()

    std_u = out["pnl_unhedged"].std(ddof=1)
    std_h = out["pnl_hedged"].std(ddof=1)
    he = 1.0 - (std_h**2) / (std_u**2) if std_u > 0 else np.nan

    print("\n" + "=" * 70)
    print(f"[{year}] SPY HEDGED BY {option_type.upper()} (ROLLING, bid/ask exec, mid mtm) [delta_used]")
    print("=" * 70)
    print(f"[{year}] n_steps: {out.shape[0]}")
    print(f"[{year}] Std(PnL unhedged): {std_u:.6f}")
    print(f"[{year}] Std(PnL hedged)  : {std_h:.6f}")
    print(f"[{year}] HE = 1 - Var(H)/Var(U): {he:.2%}")
    print(f"[{year}] Cum PnL unhedged: {out['pnl_unhedged_cum'].iloc[-1]:.6f}")
    print(f"[{year}] Cum PnL hedged  : {out['pnl_hedged_cum'].iloc[-1]:.6f}")
    print(f"[{year}] % traded days    : {out['traded'].mean():.2%}")
    print(f"[{year}] % stale next-quote: {out['stale_next_quote'].mean():.2%}")

    if save:
        out.to_parquet(out_path, index=False)
        print(f"[{year}] Zapisano: {out_path}")

    return out

def run_sanity_checks_for_year(root_path: str, year: int, option_type: str = "put"):
    sel_path = os.path.join(root_path, f"spy_hedge_selection_{year}_{option_type}.parquet")
    sel = pd.read_parquet(sel_path).copy()
    sel["date"] = pd.to_datetime(sel["date"]).dt.normalize()
    sel = sel.sort_values("date").reset_index(drop=True)

    print("\n" + "=" * 80)
    print(f"SANITY {year} | selection={option_type}")
    print("=" * 80)

    if "delta_data" in sel.columns:
        print("delta (data) quantiles:", _quantiles(sel["delta_data"]))
    if "delta_bsm" in sel.columns:
        print("delta (bsm)  quantiles:", _quantiles(sel["delta_bsm"]))
    if "delta_used" in sel.columns:
        print("delta (used) quantiles:", _quantiles(sel["delta_used"]))

    if ("delta_data" in sel.columns) and ("delta_bsm" in sel.columns):
        d0 = pd.to_numeric(sel["delta_data"], errors="coerce").to_numpy()
        d1 = pd.to_numeric(sel["delta_bsm"], errors="coerce").to_numpy()
        ok = np.isfinite(d0) & np.isfinite(d1)
        if ok.sum() > 10:
            corr = float(np.corrcoef(d0[ok], d1[ok])[0, 1])
            diff = pd.Series(d1[ok] - d0[ok])
            print(f"corr(delta_data, delta_bsm): {corr:.4f}")
            print("delta_bsm - delta_data quantiles:", _quantiles(diff))

    if "delta_data" in sel.columns and "moneyness" in sel.columns:
        x = pd.to_numeric(sel["delta_data"], errors="coerce").to_numpy()
        m = pd.to_numeric(sel["moneyness"], errors="coerce").to_numpy()
        ok = np.isfinite(x) & np.isfinite(m)
        if ok.sum() > 10:
            print("corr(delta_data, moneyness):", float(np.corrcoef(x[ok], m[ok])[0, 1]))


def main():
    for year in YEARS:
        print("\n" + "=" * 60)
        print(f"PRZETWARZANIE ROKU: {year}")
        print("=" * 60)

        clean_options_year(
            root_path=ROOT_PATH,
            year=year,
            rel_spread_max=0.5,
            oi_min=20,
            save=True,
            overwrite=OVERWRITE_CLEAN,
        )

        merge_options_with_spot(
            root_path=ROOT_PATH,
            year=year,
            spot_dir=SPOT_DIR,
            overwrite=OVERWRITE_MERGED,
        )

        sel = select_daily_hedge_option(
            root_path=ROOT_PATH,
            year=year,
            option_type="put",
            ttm_min=10,
            ttm_max=60,
            ttm_target=30,
            moneyness_min=0.95,
            moneyness_max=1.05,
            oi_min=100,
            vol_min=0,
            rel_spread_max=0.25,
            r=0.0,
            q=0.0,
            delta_target=-0.5,   # None => bez target delta
            save=True,
            overwrite=OVERWRITE_SELECTION,
        )

        print(f"\n[{year}] Selection head:")
        show_cols = [
            "date", "expiration", "spot", "strike", "ttm_days", "moneyness", "contractID",
            "delta_data", "delta_bsm", "delta_used", "iv", "iv_used", "bid", "ask", "mid",
            "open_interest", "rel_spread"
        ]
        show_cols = [c for c in show_cols if c in sel.columns]
        print(sel[show_cols].head())

        run_sanity_checks_for_year(ROOT_PATH, year, option_type="put")

    summary = []
    for year in YEARS:
        df = compute_spy_hedge_with_rolling_options_for_year(
            root_path=ROOT_PATH,
            year=year,
            option_type="put",
            n_spy=1.0,
            contract_multiplier=100,
            rebalance_every_n=1,
            save=True,
            overwrite=OVERWRITE_HEDGES,
        )

        std_u = df["pnl_unhedged"].std(ddof=1)
        std_h = df["pnl_hedged"].std(ddof=1)
        he = 1.0 - (std_h**2) / (std_u**2) if std_u > 0 else np.nan

        summary.append({
            "year": year,
            "n_steps": int(df.shape[0]),
            "std_unhedged": float(std_u),
            "std_hedged": float(std_h),
            "HE_var": float(he),
            "cum_unhedged": float(df["pnl_unhedged_cum"].iloc[-1]),
            "cum_hedged": float(df["pnl_hedged_cum"].iloc[-1]),
            "pct_traded": float(df["traded"].mean()),
            "pct_stale_next_quote": float(df["stale_next_quote"].mean()),
            "avg_trade_value_abs": float(df["trade_value_abs"].mean()),
        })

    summ = pd.DataFrame(summary).sort_values("year")
    print("\n=== PODSUMOWANIE: SPY hedged by options (ROLLING, bid/ask) ===")
    print(summ.to_string(index=False))
    print("\nŚrednie HE (po latach) [var]:", float(summ["HE_var"].mean()))

if __name__ == "__main__":
    main()
