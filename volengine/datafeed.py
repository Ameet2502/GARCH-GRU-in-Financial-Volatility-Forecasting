"""Daily data refresh from FRED (public CSV endpoint, no key needed).

History is append-only: rows already on disk are never rewritten. If FRED has
revised a value we already hold by more than the tolerance, the update stops
and reports it, because a silent revision would change past forecasts.
"""
from __future__ import annotations

import io
import os
import urllib.request

import pandas as pd

from .audit import HashChainLog, file_sha256
from .config import Config

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"


def fetch_fred(series_id: str, timeout: int = 30) -> pd.Series:
    req = urllib.request.Request(FRED_URL.format(sid=series_id), headers={"User-Agent": "volengine/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        df = pd.read_csv(io.BytesIO(resp.read()))
    df[df.columns[0]] = pd.to_datetime(df[df.columns[0]])
    s = pd.to_numeric(df.set_index(df.columns[0])[series_id], errors="coerce").dropna()
    s.name = series_id
    return s


def _write_csv(s: pd.Series, path: str) -> None:
    """Write beside the file, then swap: a forecast never reads a half-written CSV."""
    tmp = f"{path}.tmp"
    s.to_csv(tmp)
    os.replace(tmp, path)


def _merge(old: pd.Series, new: pd.Series, rel_tol: float) -> tuple[pd.Series, int, list[str]]:
    common = old.index.intersection(new.index)
    diff = ((new.loc[common] - old.loc[common]).abs() / old.loc[common].abs().clip(lower=1e-9))
    revised = [f"{d.date()}: {old[d]} -> {new[d]}" for d in diff[diff > rel_tol].index]
    added = new.loc[new.index > old.index.max()]
    return pd.concat([old, added]).sort_index(), int(len(added)), revised


def update_all(cfg: Config, fetch=fetch_fred, rel_tol: float = 0.005) -> dict:
    d = cfg["data"]
    log = HashChainLog(os.path.join(cfg.resolve(cfg["governance"]["logs_dir"]), "data_updates.jsonl"))
    report = {}
    targets = {sid: os.path.join(cfg.resolve(d["macro_dir"]), f"{sid}.csv") for sid in d["macro_series"]}
    targets["SP500"] = cfg.resolve(d["prices_csv"])
    for sid, path in targets.items():
        try:
            new = fetch(sid)
        except Exception as exc:  # noqa: BLE001 - one failed series must not stop the others
            report[sid] = {"status": "FETCH_FAILED", "error": str(exc)}
            continue
        if sid == "SP500":
            cur = pd.read_csv(path, parse_dates=[d["prices_date_col"]]).set_index(d["prices_date_col"])[d["prices_close_col"]]
        else:
            cur = pd.read_csv(path, parse_dates=[0]).set_index("observation_date")[sid].dropna()
        merged, added, revised = _merge(cur.astype(float), new.astype(float), rel_tol)
        if revised:
            report[sid] = {"status": "REVISION_DETECTED", "revised": revised[:10], "n_revised": len(revised)}
            continue
        if added:
            before = file_sha256(path)
            if sid == "SP500":
                _write_csv(merged.rename(d["prices_close_col"]).rename_axis(d["prices_date_col"]), path)
            else:
                _write_csv(merged.rename(sid).rename_axis("observation_date"), path)
            report[sid] = {"status": "UPDATED", "rows_added": added, "last_date": str(merged.index.max().date()),
                           "sha256_before": before, "sha256_after": file_sha256(path)}
        else:
            report[sid] = {"status": "UP_TO_DATE", "last_date": str(cur.index.max().date())}
    log.append("data_update", report)
    return report
