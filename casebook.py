"""casebook.py - back-test on real failures with FULL statements (all signals can run).

Each case is a JSON file in case_data/ with the statements as originally reported and the sources used.
The engine scores each year using only data up to that year, so a score is what an analyst would have seen then."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import engine
import template_io as T

DIR = Path(__file__).parent / "case_data"


def load_all() -> dict:
    out = {}
    try:
        from casebook_data import CASES
        items = CASES
    except ImportError:
        items = [json.loads(f.read_text()) for f in sorted(DIR.glob("*.json"))]
    for d in items:
        rows = {int(y): {k: (float(v) if v is not None else np.nan) for k, v in r.items() if k in T.KEYS} for y, r in d["years"].items()}
        fin = T.to_engine_frame({"company": d["name"], "ticker": d["ticker"], "sector": "Other non-financial", "unit": d["unit"]}, rows)
        out[d["name"]] = {"meta": d, "fin": fin}
    return out


def score_years(case: dict) -> list:
    """[{year, ews, status, signals(DataFrame), pillars}] scored with only data up to each year."""
    fin = case["fin"]
    res = []
    for y in sorted(fin["year"].unique()):
        r = list(engine.score_all(fin[fin["year"] <= y]).values())[0]
        res.append({"year": int(y), "ews": r["ews"], "status": r["status"], "scope": r["scope"], "signals": r["signals"], "pillars": r["pillars"]})
    return res


def matrix(res: list):
    """(values, verdicts) DataFrames: rows = signals, columns = years."""
    names = []
    for r in res:
        for s in r["signals"]["Signal"]:
            if s not in names:
                names.append(s)
    order = {n: i for i, (n, _) in enumerate(engine.DISTRESS_MODELS + engine.US_DISTRESS_MODELS + engine.QUALITY_TESTS + engine.CASH_RULES)}
    names.sort(key=lambda n: order.get(n, 99))
    val = pd.DataFrame(index=names, columns=[r["year"] for r in res], dtype=object)
    ver = val.copy()
    for r in res:
        s = r["signals"].set_index("Signal")
        for n in s.index:
            val.loc[n, r["year"]] = s.loc[n, "Value"]
            ver.loc[n, r["year"]] = s.loc[n, "Verdict"]
    return val, ver


RANK = {"Monitor": 0, "Watchlist": 1, "Investigate": 2}


def summarise(case: dict, res: list) -> dict:
    ev = int(case["meta"]["event_year"])
    pre = [r for r in res if r["year"] < ev and r["ews"] is not None]
    if not pre:
        pre = [r for r in res if r["ews"] is not None]
    last = pre[-1]
    first_flag = next((r for r in pre if RANK.get(r["status"], 0) >= 1), None)
    sig = last["signals"]
    fired = sig[sig["Verdict"].isin(["Distress", "Flag"])]["Signal"].tolist()
    forensic = [s for s in fired if s in {n for n, _ in engine.QUALITY_TESTS}]
    distress = [s for s in fired if s in {n for n, _ in engine.DISTRESS_MODELS + engine.US_DISTRESS_MODELS}]
    n_dis = int((sig["Pillar"].eq("Distress") & sig["Verdict"].notna()).sum())
    return {"last_year": last["year"], "ews": last["ews"], "status": last["status"], "first_flag_year": None if first_flag is None else first_flag["year"],
            "lead_years": None if first_flag is None else ev - first_flag["year"], "event_year": ev,
            "distress_fired": distress, "forensic_fired": forensic, "distress_run": n_dis,
            "n_signals": int(sig["Risk"].notna().sum()), "n_total": int(len(sig))}
