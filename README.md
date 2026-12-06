# Nifty 50 Credit Early-Warning (Streamlit)

Decision support for a credit analyst: **Monitor / Watchlist / Investigate** for listed Indian companies.

    pip install -r requirements.txt      # app only (requirements-dev.txt adds tests and the PDF/AI tools)
    streamlit run app.py

## Pages (top menu)
- **Company**: the front door. Pick a Nifty 50 name or type ANY NSE/BSE ticker (`RELIANCE`, `DMART`, BSE-only `500325.BO`) or US ticker (`AAPL`; `US:INFY` forces the US listing); statements are fetched live from Yahoo Finance, checked and scored. Or switch to **Excel sheet** and upload the standard template.
- **Portfolio**: the Nifty 50 priority queue, or **My watchlist** of any tickers you add.
- **Market**: share prices vs fundamentals; shows where the two disagree.
- **Backtest**: nine real failures scored year by year with full statements (Enron, WorldCom, Sunbeam, Sears, Bed Bath & Beyond, Satyam, Jet Airways, Reliance Communications, Educomp), the course cases with partial data (Coffee Day, Kore Digital, Dhenu Buildcon) and a loan-to-equity calculator. Data and sources are in `case_data/*.json`.
- **About**: method, how AI is used and checked, data and limits, Nifty 50 refresh.
`Nifty50_Early_Warning_Dashboard.html` is a static snapshot of the Nifty 50 view.

## Excel route (optional)
    python convert_report.py blank                                   # empty template to type into
    python convert_report.py yf ABC --sector FMCG                    # Yahoo Finance, latest 4 years
    python convert_report.py screener export.xlsx --ticker ABC       # Screener.in export
    python convert_report.py master MAXHEALTH                        # example from the bundled workbook
Open the .xlsx, check it against the report, upload it on *Company > Excel sheet*.
- Up to **4 fiscal years** (what Yahoo Finance serves). Beneish, Piotroski and the trend flags need two consecutive years.
- The upload checks the file first (balance sheet balances, units consistent, EBIT reconciles, ...) and shows errors before the score.
- Banks, insurers and NBFCs are accepted but not scored (Yahoo's sector is used to detect them).
- A command-line PDF reader (`convert_report.py pdf`, needs `requirements-dev.txt` and an Anthropic key) still exists but is not part of the app.

## Yahoo Finance inside the app
Unofficial and free: 4 annual statements, some gaps, may rate-limit. A failed fetch is never cached; the app says so in plain words. Eyeball a company's numbers before relying on them.

## Put it online (no terminal for viewers): Streamlit Community Cloud
1. Create a GitHub repo and upload every file of this folder.
2. share.streamlit.io > sign in with GitHub > New app > pick the repo, main file `app.py`, Python 3.12 > Deploy.
3. You get a permanent `https://<name>.streamlit.app` link anyone can open. Edit a file on GitHub and it redeploys.
4. the app needs no API key at all.

## Method (14 signals)
5 distress models (Altman Z', Z'', Zmijewski, Springate, Grover; US-dollar companies add Ohlson O and Fulmer H, 16 signals in all), 4 earnings-quality tests (Beneish M, Piotroski F, Montier C, Sloan), 5 cash/leverage rules. Each signal scores 0 / 0.5 / 1 against its published cut-off; signals average into three pillars (weights 0.40 / 0.30 / 0.30) giving 0-100. Monitor <25, Watchlist 25-45, Investigate >=45. The Company page shows every input and step ("Signals" tab) and DSO, DIO, DPO, cash conversion cycle and NWC ("Financials" tab).

## Refresh
    python build_dashboard.py        # rebuild the static HTML snapshot
    pytest

## Disclose in the report
- Ohlson O-score (size term: assets in US$ thousand over the US GNP price index, 1968 = 100) and Fulmer H (log terms in US$ thousand) run for US-dollar reporters only; there is no faithful rupee version. Both were fitted on 1960s-80s US industrial firms. Fulmer needs positive EBIT, interest and equity. Fulmer's 'cash flow' is net income + depreciation. Original Altman Z and Kaplan-Zingales need market prices and are not computed.
- Montier C uses his six tests (flag at 4+); his asset-growth test has no published cut-off, so "assets grew faster than sales" is used. It flags about half the Nifty 50, so it discriminates weakly.
- Zmijewski's current-ratio term has a different sign in some sources; the effect is negligible.
- Notes are rule-based text generated from the scores; no AI is called in the app.
- Backtest: nine full-statement cases chosen after the outcome (no false-positive rate; the Nifty 50 share is shown as a rough base rate). 8 of 9 reached Watchlist or worse before the event; Satyam did not because its reported statements were fabricated. No threshold was tuned to these cases. Statements are as originally reported; a few lines (e.g. receivables for retailers, COGS for airlines) are absent and those tests show as not computed.
- Course cases: CCD and Kore data are Screener-level (only the cash/leverage pillar and Sloan can run). Dhenu's alleged round-tripping is not visible in statements, only the leverage jump is. Three cases picked after the event illustrate, not validate.
- Statements may be in different units or currencies; check each company's numbers by eye. Banks, insurers and NBFCs are not scored.
- Screening signals, not proof of distress or fraud.
