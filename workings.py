"""workings.py - show the arithmetic behind every model score (term, input, weight, contribution).

Pure functions on the same history frame the engine scores, so the displayed arithmetic can be
checked against engine.calculate_forensic_models (tests/test_engine.py does exactly that)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import engine as E

_v, _r = E._v, E._ratio


def _linear(name, formula, const, terms, cutoff_text):
    """terms = [(label, ratio_text, input_value, weight)]"""
    rows = [{"Term": lab, "Defined as": txt, "Input": val, "Weight": w, "Contribution": (val * w if pd.notna(val) else np.nan)}
            for lab, txt, val, w in terms]
    if const is not None:
        rows.append({"Term": "Constant", "Defined as": "", "Input": np.nan, "Weight": np.nan, "Contribution": const})
    df = pd.DataFrame(rows)
    ok = df["Contribution"].notna().all()
    return {"model": name, "formula": formula, "table": df, "score": float(df["Contribution"].sum()) if ok else np.nan, "cutoff": cutoff_text}


def model_workings(g: pd.DataFrame) -> dict:
    """{model name: workings dict} for the latest year of `g` (already trimmed by engine.prepare_history)."""
    g = g.sort_values("year").drop_duplicates("year", keep="last")
    x = g.iloc[-1]
    p = g.iloc[-2] if len(g) >= 2 else None
    TA, TL, CA, CL = _v(x, "total_assets"), _v(x, "total_liabilities"), _v(x, "current_assets"), _v(x, "current_liabilities")
    WC = CA - CL if pd.notna(CA) and pd.notna(CL) else np.nan
    RE, EBIT, NI, CFO, REV = _v(x, "retained_earnings"), _v(x, "ebit"), _v(x, "net_income"), _v(x, "cfo"), _v(x, "revenue")
    EQ = E._equity(x)
    EBT = _v(x, "pretax_income")
    out = {}
    d = lambda a, b: _r(a, b)
    out["Altman Z' (Private Manufacturing)"] = _linear(
        "Altman Z' (Private Manufacturing)", "Z' = 0.717 X1 + 0.847 X2 + 3.107 X3 + 0.420 X4 + 0.998 X5", None,
        [("X1 working capital / assets", "(CA - CL) / TA", d(WC, TA), .717), ("X2 retained earnings / assets", "RE / TA", d(RE, TA), .847),
         ("X3 EBIT / assets", "EBIT / TA", d(EBIT, TA), 3.107), ("X4 book equity / liabilities", "Equity / TL", d(EQ, TL), .420),
         ("X5 sales / assets", "Revenue / TA", d(REV, TA), .998)], "Safe above 2.9 · Grey 1.23 to 2.9 · Distress below 1.23")
    out["Altman Z'' (Non-manufacturing)"] = _linear(
        "Altman Z'' (Non-manufacturing)", "Z'' = 6.56 X1 + 3.26 X2 + 6.72 X3 + 1.05 X4", None,
        [("X1 working capital / assets", "(CA - CL) / TA", d(WC, TA), 6.56), ("X2 retained earnings / assets", "RE / TA", d(RE, TA), 3.26),
         ("X3 EBIT / assets", "EBIT / TA", d(EBIT, TA), 6.72), ("X4 book equity / liabilities", "Equity / TL", d(EQ, TL), 1.05)],
        "Safe above 2.6 · Grey 1.1 to 2.6 · Distress below 1.1")
    out["Zmijewski X-Score"] = _linear(
        "Zmijewski X-Score", "X = -4.336 - 4.513 ROA + 5.679 TL/TA + 0.004 CA/CL", -4.336,
        [("Return on assets", "Net income / TA", d(NI, TA), -4.513), ("Leverage", "TL / TA", d(TL, TA), 5.679), ("Liquidity", "CA / CL", d(CA, CL), .004)],
        "Distress if X > 0 (predicted failure probability above 50%)")
    out["Springate S-Score"] = _linear(
        "Springate S-Score", "S = 1.03 A + 3.07 B + 0.66 C + 0.4 D", None,
        [("A working capital / assets", "(CA - CL) / TA", d(WC, TA), 1.03), ("B EBIT / assets", "EBIT / TA", d(EBIT, TA), 3.07),
         ("C pre-tax profit / current liabilities", "EBT / CL", d(EBT, CL), .66), ("D sales / assets", "Revenue / TA", d(REV, TA), .4)],
        "Distress if S < 0.862")
    out["Grover G-Score"] = _linear(
        "Grover G-Score", "G = 1.650 X1 + 3.404 X3 - 0.016 ROA + 0.057", .057,
        [("X1 working capital / assets", "(CA - CL) / TA", d(WC, TA), 1.650), ("X3 EBIT / assets", "EBIT / TA", d(EBIT, TA), 3.404),
         ("ROA", "Net income / TA", d(NI, TA), -.016)], "Safe at or above 0.01 · Grey -0.02 to 0.01 · Distress at or below -0.02")
    out["Sloan Accrual Ratio"] = _linear(
        "Sloan Accrual Ratio", "Accruals = (Net income - CFO) / total assets", None,
        [("Net income - CFO", "(NI - CFO) / TA", d(NI - CFO if pd.notna(NI) and pd.notna(CFO) else np.nan, TA), 1.0)],
        "Clear up to 5% · Watch 5-10% · Flag above 10%")
    ot = E.ohlson_terms(x, p)
    if ot:
        out["Ohlson O-Score"] = _linear("Ohlson O-Score", "O = -1.32 - 0.407 SIZE + 6.03 TLTA - 1.43 WCTA + 0.0757 CLCA - 1.72 OENEG - 2.37 NITA - 1.83 FUTL + 0.285 INTWO - 0.521 CHIN",
                                        ot[0], ot[1], "Probability = 1 / (1 + e^-O). Safe up to 3.8% · Grey 3.8% to 50% · Distress above 50%")
    ft = E.fulmer_terms(x)
    if ft:
        out["Fulmer H-Score"] = _linear("Fulmer H-Score", "H = 5.528 V1 + 0.212 V2 + 0.073 V3 + 1.270 V4 - 0.120 V5 + 2.335 V6 + 0.575 V7 + 1.083 V8 + 0.894 V9 - 6.075",
                                        ft[0], ft[1], "Distress if H < 0")
    if p is not None:
        out.update(_beneish(x, p))
        out.update(_piotroski(x, p))
        mt = E.montier_tests(x, p)
        if mt:
            df = pd.DataFrame([{"Test": t["test"], "Measured as": t["formula"], "Prior year": t["prior"], "This year": t["current"], "Red flag?": "Yes" if t["flag"] else "No"} for t in mt])
            out["Montier C-Score"] = {"model": "Montier C-Score", "formula": "C = number of the six red flags present (0 to 6)", "table": df,
                                      "score": float(sum(t["flag"] for t in mt)), "cutoff": "Clear up to 2 · Watch 3 · Flag 4 or more"}
    return out


def _beneish(x, p):
    need = ["receivables", "revenue", "cogs", "total_assets", "depreciation", "ppe_net", "sga", "total_debt", "current_assets", "net_income", "cfo"]
    if any(pd.isna(_v(x, c)) or pd.isna(_v(p, c)) for c in need):
        return {}
    REV, pREV, COGS, pCOGS, TA, pTA = _v(x, "revenue"), _v(p, "revenue"), _v(x, "cogs"), _v(p, "cogs"), _v(x, "total_assets"), _v(p, "total_assets")
    CA, PPE, DEP, SGA, DEBT = _v(x, "current_assets"), _v(x, "ppe_net"), _v(x, "depreciation"), _v(x, "sga"), _v(x, "total_debt")
    pCA, pPPE, pDEP, pSGA, pDEBT = _v(p, "current_assets"), _v(p, "ppe_net"), _v(p, "depreciation"), _v(p, "sga"), _v(p, "total_debt")
    dsri = _r(_r(_v(x, "receivables"), REV), _r(_v(p, "receivables"), pREV))
    gmi = _r(_r(pREV - pCOGS, pREV), _r(REV - COGS, REV))
    aqi = _r(1 - _r(CA + PPE, TA), 1 - _r(pCA + pPPE, pTA))
    sgi = _r(REV, pREV)
    depi = _r(_r(pDEP, pDEP + pPPE), _r(DEP, DEP + PPE))
    sgai = _r(_r(SGA, REV), _r(pSGA, pREV))
    lvgi = _r(_r(DEBT, TA), _r(pDEBT, pTA))
    tata = _r(_v(x, "net_income") - _v(x, "cfo"), TA)
    t = [("DSRI receivables / sales index", "(Rec/Sales) now ÷ prior", dsri, .920), ("GMI gross-margin index", "prior margin ÷ current margin", gmi, .528),
         ("AQI asset-quality index", "non-current, non-PPE assets share, now ÷ prior", aqi, .404), ("SGI sales-growth index", "Sales now ÷ prior", sgi, .892),
         ("DEPI depreciation index", "prior dep. rate ÷ current dep. rate", depi, .115), ("SGAI SG&A index", "(SGA/Sales) now ÷ prior", sgai, -.172),
         ("TATA total accruals / assets", "(NI - CFO) / TA", tata, 4.679), ("LVGI leverage index", "(Debt/TA) now ÷ prior", lvgi, -.327)]
    r = _linear("Beneish M-Score", "M = -4.84 + 0.920 DSRI + 0.528 GMI + 0.404 AQI + 0.892 SGI + 0.115 DEPI - 0.172 SGAI + 4.679 TATA - 0.327 LVGI", -4.84, t,
                "Clear at or below -2.22 · Watch -2.22 to -1.78 · Flag above -1.78")
    return {"Beneish M-Score": r}


def _piotroski(x, p):
    c = {k: _v(x, k) for k in ["net_income", "total_assets", "cfo", "total_debt", "current_liabilities", "current_assets", "shares_outstanding", "revenue", "cogs"]}
    q = {k: _v(p, k) for k in c}
    if any(pd.isna(v) for v in list(c.values()) + list(q.values())) or c["total_assets"] <= 0 or q["total_assets"] <= 0:
        return {}
    roa0, roa1 = q["net_income"] / q["total_assets"], c["net_income"] / c["total_assets"]
    lev0, lev1 = q["total_debt"] / q["total_assets"], c["total_debt"] / c["total_assets"]
    cr0, cr1 = _r(q["current_assets"], q["current_liabilities"]), _r(c["current_assets"], c["current_liabilities"])
    gm0, gm1 = _r(q["revenue"] - q["cogs"], q["revenue"]), _r(c["revenue"] - c["cogs"], c["revenue"])
    at0, at1 = _r(q["revenue"], q["total_assets"]), _r(c["revenue"], c["total_assets"])
    if any(pd.isna(v) for v in (cr0, cr1, gm0, gm1, at0, at1)):
        return {}
    rows = [("Profitable", "ROA > 0", roa1, 0.0, roa1 > 0), ("Positive operating cash flow", "CFO / TA > 0", c["cfo"] / c["total_assets"], 0.0, c["cfo"] / c["total_assets"] > 0),
            ("ROA improved", "ROA vs prior year", roa1, roa0, roa1 > roa0), ("Cash earnings above accounting earnings", "CFO vs net income", c["cfo"], c["net_income"], c["cfo"] > c["net_income"]),
            ("Leverage fell", "Debt / TA vs prior", lev1, lev0, lev1 < lev0), ("Liquidity improved", "Current ratio vs prior", cr1, cr0, cr1 > cr0),
            ("No new shares issued", "Shares vs prior", c["shares_outstanding"], q["shares_outstanding"], c["shares_outstanding"] <= q["shares_outstanding"]),
            ("Gross margin improved", "Gross margin vs prior", gm1, gm0, gm1 > gm0), ("Asset turnover improved", "Revenue / TA vs prior", at1, at0, at1 > at0)]
    df = pd.DataFrame([{"Test": a, "Measured as": b, "This year": cu, "Compare with": pr, "Passed?": "Yes" if ok else "No"} for a, b, cu, pr, ok in rows])
    return {"Piotroski F-Score": {"model": "Piotroski F-Score", "formula": "F = number of the nine tests passed (0 to 9)", "table": df,
                                   "score": float(sum(r[4] for r in rows)), "cutoff": "Clear at 7 or more · Watch 4-6 · Flag 3 or less"}}


def pillar_walkthrough(signals: pd.DataFrame, pillars: dict, ews):
    """Tables that show how verdicts become pillar scores and the final score."""
    tabs = {}
    for p in E.PILLARS:
        s = signals[signals["Pillar"] == p]
        df = pd.DataFrame({"Signal": s["Signal"], "Value": s["Value"], "Verdict": s["Verdict"].fillna("n/a"),
                           "Risk points": s["Risk"]})
        used = df["Risk points"].notna().sum()
        tot = df["Risk points"].sum()
        tabs[p] = (df, int(used), float(tot), pillars.get(p))
    avail = {p: v for p, v in pillars.items() if v is not None}
    wsum = sum(E.PILLARS[p] for p in avail)
    final = pd.DataFrame([{"Pillar": p, "Pillar score (0-100)": v, "Weight": E.PILLARS[p], "Weight used": E.PILLARS[p] / wsum,
                           "Contribution": v * E.PILLARS[p] / wsum} for p, v in avail.items()])
    return tabs, final
