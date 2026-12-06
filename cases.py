"""cases.py - the three course cases as data, plus the arithmetic for the Backtest page.

All figures are INR crore. They were read from public financial summaries (sources are listed per case)
and are rounded as the source rounds them; they are an illustration of what the tests would have shown,
not audited statements. Screener-level summaries have no current assets / receivables amounts, so only
the tests that need the lines below could be run (see CASE_NOTES)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import engine
import template_io as T

CCD = {
    "years": [2015, 2016, 2017, 2018, 2019, 2020],
    "revenue": [2691, 3028, 2761, 4142, 3889, 2796], "pretax_income": [-141, 35, 137, 225, 179, 1870],
    "interest_expense": [326, 359, 317, 349, 353, 519], "depreciation": [257, 252, 227, 260, 270, 430],
    "net_income": [-65, -10, 82, 148, 147, 1849], "total_equity": [546, 2166, 2264, 2377, 2529, 4303],
    "total_debt": [4234, 3688, 4449, 5050, 7214, 3013], "total_assets": [6011, 7015, 8000, 8840, 11239, 9520],
    "cfo": [469, 318, 368, 534, 375, 611],
}
KORE = {
    "years": [2022, 2023, 2024, 2025, 2026],
    "revenue": [17, 21, 104, 328, 408], "pretax_income": [3, 4, 16, 42, 50], "interest_expense": [0, 0, 0, 0, 1],
    "depreciation": [0, 0, 0, 5, 7], "net_income": [2, 3, 11, 32, 37], "total_equity": [3, 6, 75, 106, 142],
    "total_debt": [0, 2, 1, 7, 6], "total_assets": [14, 36, 153, 246, 310], "cfo": [1, 0, -8, 13, 43],
    "debtor_days": [40, 235, 173, 156, 166],
}
DHENU = {  # balance sheet only (INR million / 10); no income statement could be read
    "years": [2021, 2022, 2023, 2024, 2025],
    "total_assets": [3.45, 3.023, 3.067, 3.039, 1003.0], "total_liabilities": [0.046, 0.039, 0.034, 0.05, 1000.4],
    "total_debt": [0.0, 0.0, 0.0, 0.0, 1000.0], "total_equity": [3.403, 2.984, 3.033, 2.988, 2.593],
    "receivables": [1.222, 1.192, 1.188, 0.0, 800.2], "current_assets": [1.255, 1.229, 1.2, 0.014, 800.2],
    "current_liabilities": [0.046, 0.039, 0.034, 0.05, 0.384], "cash": [0.018, 0.022, 0.012, 0.014, 0.025],
}

CASES = {
    "Coffee Day Enterprises (CCD)": {
        "data": CCD, "event_year": 2019,
        "story": "July 2019: the founder's death put the group's debt and lender pressure in the spotlight. The question for a credit analyst: were the warning signs visible in the accounts beforehand?",
        "source": "Screener.in consolidated annual figures, FY2015-FY2020 (fetched December 2026).",
        "limits": "Screener shows no current assets, current liabilities, receivables or inventory amounts, so the distress models and most earnings-quality tests cannot run; the Cash & leverage pillar (4 tests) and Sloan accruals can.",
    },
    "Kore Digital": {
        "data": KORE, "event_year": 2026,
        "story": "Course slide: SEBI alleged revenue inflation through questioned subsidiaries ('Is revenue real?'). The slides quote the misstatement as about ₹400 crore in FY25-26 and ₹541 crore in the summary table. A credit analyst should check cash flow vs revenue, debtor days and customer concentration.",
        "source": "Screener.in annual figures (FY2022-23 standalone, FY2024-26 consolidated) and debtor days; S&P Global operating cash flow via StockAnalysis for cross-check.",
        "limits": "Receivable amounts are derived from debtor days x revenue / 365. Customer concentration, GST and bank-trail checks cannot be done from statements.",
    },
    "Dhenu Buildcon Infra": {
        "data": DHENU, "event_year": 2026,
        "story": "Course slide: SEBI's interim order alleges round-tripping, about ₹25 crore circulated to look like ₹1,000 crore of unsecured loans, with ~₹840 crore later converted into equity ('Is capital real?').",
        "source": "S&P Global balance sheet via StockAnalysis (INR million converted to crore), FY2021-FY2025.",
        "limits": "No income statement could be read, so only balance-sheet tests run. The source of funds, bank trail and related parties are outside any financial statement.",
    },
}


def _fin(data: dict, name: str) -> pd.DataFrame:
    rows = []
    for i, y in enumerate(data["years"]):
        d = {k: (v[i] if k not in ("years",) else None) for k, v in data.items() if isinstance(v, list) and k != "years"}
        ebit = d.get("pretax_income", np.nan) + d.get("interest_expense", 0) if "pretax_income" in d else np.nan
        d.update(ebit=ebit, ticker="CASE", ticker_key="CASE", company=name, sector="Other non-financial", year=y,
                 total_liabilities=d["total_assets"] - d["total_equity"] if "total_liabilities" not in d else d["total_liabilities"],
                 receivables=(d["debtor_days"] * d["revenue"] / 365 if "debtor_days" in d else d.get("receivables", np.nan)))
        rows.append(d)
    df = pd.DataFrame(rows)
    for k in T.KEYS + ["market_cap", "gross_profit", "working_capital"]:
        if k not in df.columns:
            df[k] = np.nan
    return df


def evaluate(name: str) -> pd.DataFrame:
    """Year-by-year tests for one case."""
    data = CASES[name]["data"]
    fin = _fin(data, name)
    out = []
    prev = None
    for _, r in fin.iterrows():
        y = int(r["year"])
        row = {"FY": y}
        if "revenue" in r and pd.notna(r.get("revenue")):
            res = engine.score_all(fin, as_of=y)["CASE"]
            sig = res["signals"].set_index("Signal") if len(res["signals"]) else pd.DataFrame()
            g = lambda n, col="Value": (sig.loc[n, col] if n in sig.index else np.nan)
            row.update({
                "Revenue": r["revenue"],
                "Revenue growth": r["revenue"] / prev["revenue"] - 1 if prev is not None and prev["revenue"] > 0 else np.nan,
                "Debtor days": r["debtor_days"] if "debtor_days" in r and pd.notna(r["debtor_days"]) else np.nan,
                "CFO / net income": g("CFO / Net income"), "Debt / equity": g("Debt / Equity"),
                "Interest cover": g("Interest cover (EBIT / interest)"), "Debt / EBITDA": g("Debt / EBITDA"),
                "Accruals / assets": g("Sloan Accrual Ratio"),
                "Cash & leverage pillar": res["pillars"].get("Cash & leverage") if res["pillars"] else np.nan,
                "_verdicts": {n: sig.loc[n, "Verdict"] for n in sig.index if n in ("CFO / Net income", "Debt / Equity", "Interest cover (EBIT / interest)", "Debt / EBITDA")} if len(sig) else {},
            })
        else:                                                   # balance-sheet-only case
            ta, eq, debt, rec = r["total_assets"], r["total_equity"], r["total_debt"], r["receivables"]
            row.update({"Total assets": ta, "Asset growth": ta / prev["total_assets"] - 1 if prev is not None else np.nan,
                        "Debt": debt, "Equity": eq, "Debt / equity": debt / eq if eq > 0 else np.nan, "Debt / assets": debt / ta,
                        "Receivables": rec, "Receivables / assets": rec / ta, "Current ratio": r["current_assets"] / r["current_liabilities"]})
        out.append(row)
        prev = r
    return pd.DataFrame(out)


def conversion_test(debt, equity, ebit, interest, assets, converted, interest_after):
    """The slide's loan-to-equity conversion: ratios before and after, with no change in operating profit."""
    d2, e2 = debt - converted, equity + converted
    rows = [("Debt / equity", debt / equity, d2 / e2), ("Debt / assets", debt / assets, d2 / assets),
            ("Interest cover (EBIT / interest)", ebit / interest, ebit / interest_after if interest_after else np.nan),
            ("Equity / assets", equity / assets, e2 / assets)]
    return pd.DataFrame(rows, columns=["Ratio", "Before conversion", "After conversion"])
