"""
Credit Early-Warning - Streamlit app.

    streamlit run app.py

Pages (top menu)
  Company     check ANY listed company: a Nifty 50 name, any NSE/BSE ticker (Yahoo Finance) or an Excel sheet
  Portfolio   the Nifty 50 priority queue, or your own watchlist
  Market      share prices as a second opinion on the fundamentals
  About       method, how AI is used and checked, data and limits
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ai_notes
import casebook
import cases
import convert_report
import engine
import template_io as T
import ui
import workings
import yahoo_data

ROOT = Path(__file__).resolve().parent
WORKBOOK = ROOT / "Nifty50_Master_Financial_Database.xlsx"
UNIVERSE = ROOT / "nifty50_universe.csv"

st.set_page_config(page_title="Credit Early-Warning", page_icon="📉", layout="wide")
ui.inject()

GLYPH = {"Safe": "✓ Safe", "Clear": "✓ Clear", "Grey": "▲ Grey", "Watch": "▲ Watch", "Distress": "◆ Distress", "Flag": "◆ Flag"}
STATUS_TXT = {"Investigate": "◆ Investigate", "Watchlist": "▲ Watchlist", "Monitor": "✓ Monitor"}
COLOR = {"Investigate": "#dc3c3d", "Watchlist": "#f0a400", "Monitor": "#12a150"}
SHAPE = {"Investigate": "diamond", "Watchlist": "triangle-up", "Monitor": "circle"}
BLUE = "#257de0"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def build_view(fin: pd.DataFrame, uni: pd.DataFrame | None = None, source: str = "") -> dict:
    max_year = int(fin["year"].max())
    res = engine.score_all(fin)
    if uni is not None:
        res = engine.apply_company_names(res, uni)
    prior = engine.score_all(fin, as_of=max_year - 1)
    pmap = engine.prior_scores(res, prior)
    df = engine.results_frame(res, prior)
    return dict(fin=fin, res=res, pmap=pmap, df=df, hist=engine.ews_history(fin), cache={}, max_year=max_year,
                source=source, sc=df[df["Scope"] == "Scored"].reset_index(drop=True))


@st.cache_resource(show_spinner="Scoring the Nifty 50 ...")
def load_master(token):
    book = engine.load_master_workbook(WORKBOOK)[0]
    cached = yahoo_data.load_cache()
    fin = cached[0] if cached else book
    uni = pd.read_csv(UNIVERSE)
    src = f"Yahoo Finance, refreshed {cached[1]['fetched_at']}" if cached else "bundled workbook (Yahoo Finance extract)"
    v = build_view(fin, uni, src)
    v["sector_of"] = dict(zip(book.ticker_key, book.sector))
    v["uni"] = uni
    return v


def _token():
    c = yahoo_data.CACHE_META
    return (WORKBOOK.stat().st_mtime, c.stat().st_mtime if c.exists() else 0)


@st.cache_resource(show_spinner="Scoring your watchlist ...")
def watch_view(keys: tuple, _fins):
    return build_view(pd.concat(_fins, ignore_index=True), None, "your watchlist")


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_company_cached(text: str) -> dict:
    return yahoo_data.fetch_company(text)          # failures raise, and are therefore never cached


@st.cache_data(ttl=3600, show_spinner=False)
def cached_prices(sym: str, period: str) -> pd.Series:
    s = yahoo_data.price_history(sym, period)
    if not len(s):
        raise LookupError("no prices")
    return s


@st.cache_data(ttl=3600, show_spinner=False)
def market_data(symbols: tuple):
    close, bench = engine.fetch_close_prices(list(symbols))
    if not len(close.columns):
        raise RuntimeError("Yahoo Finance returned no prices")
    return engine.market_metrics(close, bench), pd.Timestamp.now().strftime("%d %b %Y, %H:%M")


@st.cache_data(show_spinner=False)
def blank_template_bytes():
    b = io.BytesIO(); T.make_template(b); return b.getvalue()


@st.cache_data(show_spinner=False)
def example_template_bytes(ticker):
    meta, data, notes = convert_report.from_master(ticker, WORKBOOK)
    b = io.BytesIO(); T.make_template(b, meta, data, notes); return b.getvalue()


M = load_master(_token())
NIFTY_LABEL = {f"{r['Company']} · {r['ticker']}": r["ticker"] for _, r in M["df"].iterrows()}


def r1(v, nd=1):
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def note_for(V, t):
    r = V["res"][t]
    ev = ai_notes.build_evidence(r, V["pmap"].get(t))
    note, meta = ai_notes.resolve_note(t, ev, V["cache"])
    return note, meta, ev


def score_upload(fin, meta, checks, notes):
    res = engine.score_all(fin)
    t = next(iter(res))
    r = res[t]
    yrs = sorted(int(y) for y in fin["year"].dropna().unique())
    pr = None
    if len(yrs) >= 2:
        pres = engine.score_all(fin, as_of=yrs[-2]).get(t)
        if pres and pres["ews"] is not None and yrs[-2] < (r["year"] or 0):
            pr = pres["ews"]
    return dict(fin=fin, meta=meta, checks=checks, notes=notes, r=r, t=t, prior=pr)


def rule_pack(r, prior):
    ev = ai_notes.build_evidence(r, prior)
    note = ai_notes.template_note(ev)
    return note, {"source": "rule-based", "model": None, "generated_on": None, "verification": ai_notes.verify_note(note, ev), "stale": False}, ev


# --------------------------------------------------------------------------- #
# charts and tables
# --------------------------------------------------------------------------- #
def band_chart(ews, prior):
    mx = max(60, int(np.ceil((ews + 6) / 10) * 10))
    fig = go.Figure()
    for x0, x1, col, lab in [(0, engine.BAND_AMBER, "rgba(18,161,80,.22)", "Monitor"), (engine.BAND_AMBER, engine.BAND_RED, "rgba(240,164,0,.28)", "Watchlist"),
                             (engine.BAND_RED, mx, "rgba(220,60,61,.22)", "Investigate")]:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=0, y1=1, fillcolor=col, line_width=0)
        fig.add_annotation(x=(x0 + x1) / 2, y=0.5, text=lab, showarrow=False, font=dict(size=12))
    fig.add_vline(x=ews, line_width=3, line_color="#14202b")
    fig.add_annotation(x=ews, y=1.3, text=f"<b>{ews:.1f}</b>", showarrow=False)
    if prior is not None and not pd.isna(prior):
        fig.add_vline(x=prior, line_width=2, line_dash="dot", line_color="#667085")
        fig.add_annotation(x=prior, y=-0.35, text=f"last year {prior:.1f}", showarrow=False, font=dict(size=11, color="#667085"))
    fig.update_xaxes(range=[0, mx], showgrid=False, zeroline=False)
    fig.update_yaxes(visible=False, range=[0, 1])
    fig.update_layout(height=130, margin=dict(l=0, r=0, t=26, b=26), showlegend=False)
    return fig


def verdict_style(df, cols):
    def f(v):
        s = str(v)
        if s.startswith("✓"): return "background-color: rgba(18,161,80,.16)"
        if s.startswith("▲"): return "background-color: rgba(240,164,0,.22)"
        if s.startswith("◆"): return "background-color: rgba(220,60,61,.18)"
        return ""
    return df.style.map(f, subset=cols)


def signal_table(sig, pillar):
    d = sig[sig["Pillar"] == pillar].copy()
    d["Value"] = d.apply(lambda r: r["Note"] if pd.isna(r["Value"]) and r["Note"] else ("—" if pd.isna(r["Value"]) else f"{r['Value']:.3f}"), axis=1)
    d["Verdict"] = d["Verdict"].map(lambda v: GLYPH.get(v, "n/a") if v else "n/a")
    return verdict_style(d[["Signal", "Value", "Verdict", "Rule"]], ["Verdict"]), len(d)


def distress_strip(sig, conflict):
    d = sig[sig["Pillar"] == "Distress"]
    rows = []
    for _, r in d.iterrows():
        v = r["Verdict"]
        rows.append({"Model": r["Signal"], "Safe": "✓" if v == "Safe" else "", "Grey": "▲" if v == "Grey" else "",
                     "Distress": "◆" if v == "Distress" else "", "Score": "n/a" if pd.isna(r["Value"]) else f"{r['Value']:.3f}"})
    df = pd.DataFrame(rows)

    def colour(v):
        return {"✓": "background-color: rgba(18,161,80,.25)", "▲": "background-color: rgba(240,164,0,.32)", "◆": "background-color: rgba(220,60,61,.28)"}.get(v, "")
    if conflict and conflict.get("n_models"):
        k = conflict
        if k["conflict"]:
            ui.callout(f"<b>The models disagree:</b> {k['n_distress']} say Distress, {k['n_safe']} say Safe, {k['n_grey']} Grey. Check the inputs before acting.", "warn")
        elif k["n_distress"]:
            ui.callout("<b>The models agree:</b> distress.", "bad")
        else:
            ui.callout(f"<b>The models agree:</b> {k['n_safe']} Safe" + (f", {k['n_grey']} Grey." if k["n_grey"] else "."), "ok")
    st.dataframe(df.style.map(colour, subset=["Safe", "Grey", "Distress"]), hide_index=True, width="stretch", height=ui.table_height(len(df)))
    st.caption("Grey is a zone between safe and distressed, not a missing value. n/a means a required input is missing.")


def mini_bar(g, col, title):
    d = g[["year", col]].dropna()
    fig = go.Figure(go.Bar(x=d["year"].astype(int).astype(str), y=d[col], marker_color=BLUE, hovertemplate="FY%{x}: %{y:,.0f}<extra></extra>"))
    fig.update_layout(title=dict(text=title, font=dict(size=13)), height=210, margin=dict(l=0, r=0, t=34, b=0), yaxis=dict(tickformat=","))
    return fig


def history_chart(hist_c, hist_all, name, ref_name="Nifty 50 median"):
    med = hist_all.groupby("Year")["EWS"].median()
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=engine.BAND_AMBER, fillcolor="rgba(18,161,80,.08)", line_width=0)
    fig.add_hrect(y0=engine.BAND_AMBER, y1=engine.BAND_RED, fillcolor="rgba(240,164,0,.12)", line_width=0)
    fig.add_hrect(y0=engine.BAND_RED, y1=100, fillcolor="rgba(220,60,61,.08)", line_width=0)
    fig.add_trace(go.Scatter(x=med.index.astype(str), y=med.values, mode="lines", name=ref_name, line=dict(color="#9aa3ad", dash="dot")))
    fig.add_trace(go.Scatter(x=hist_c["Year"].astype(str), y=hist_c["EWS"], mode="lines+markers+text", name=name, line=dict(color=BLUE, width=3),
                             text=[f"{v:.1f}" for v in hist_c["EWS"]], textposition="top center"))
    top = max(60, float(max(hist_c["EWS"].max(), med.max())) + 10)
    fig.update_yaxes(range=[0, top], title="Early-warning score")
    fig.update_xaxes(type="category")
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.2))
    return fig


def note_card(note, meta, ev, title="Analyst note"):
    with st.container(border=True):
        ver = meta["verification"]
        a, b = st.columns([3, 2])
        a.markdown(f"**{title}**")
        b.caption("Generated from the scores" + (f" · ✓ {ver['n_ok']} of {ver['n_checked']} figures match the data" if ver["ok"] else " · ✗ check failed"))
        st.markdown(f"##### {note['headline']}")
        st.write(note["assessment"])
        st.markdown("**Check next**")
        for x in note["investigate"]:
            st.markdown(f"- {x}")
        ui.callout(f"<b>Next step.</b> {ui.esc(note['action'])}")
        with st.expander("Data this note was written from"):
            st.json(ev, expanded=False)


# --------------------------------------------------------------------------- #
# the company view
# --------------------------------------------------------------------------- #
def peer_table(r):
    sc = M["sc"]
    pct = float((sc["EWS"] < r["ews"]).mean() * 100)
    st.markdown(f"**Against the Nifty 50.** Riskier than {pct:.0f}% of the {len(sc)} scored companies (median score {sc['EWS'].median():.1f}).")
    rows = []
    for name in ["EBIT margin", "CFO / Net income", "Debt / Equity", "Receivables / Revenue"]:
        mine = r["metrics"].get(name)
        vals = [M["res"][t]["metrics"].get(name) for t in sc["ticker"]]
        peers = sc[sc["Sector"] == r["sector"]]["ticker"]
        pv = [M["res"][t]["metrics"].get(name) for t in peers]
        rows.append({"Metric": name, "This company": r1(mine, 2), "Nifty 50 median": r1(np.nanmedian(vals), 2),
                     "Sector median": (r1(np.nanmedian(pv), 2) + f" (n={len(peers)})") if len(peers) >= 3 else f"too few peers (n={len(peers)})"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=ui.table_height(len(rows)))


def numbers_table(g):
    d = g.sort_values("year").set_index("year").reindex(columns=T.KEYS).T
    d.index = [T.LABEL[k] for k in d.index]
    d.columns = [f"FY{int(c)}" for c in d.columns]
    st.dataframe(d.style.format("{:,.1f}", na_rep="—"), width="stretch", height=ui.table_height(len(d)))


def price_panel(sym, key):
    per = st.segmented_control("Period", ["1y", "5y", "max"], default="5y", key=f"per_{key}")
    try:
        px = cached_prices(sym, per or "5y")
    except BaseException:
        st.caption("Yahoo Finance returned no price history for this ticker right now.")
        return
    fig = go.Figure(go.Scatter(x=px.index, y=px.values, mode="lines", line=dict(color=BLUE, width=2), hovertemplate="%{x|%d %b %Y}: %{y:,.1f}<extra></extra>"))
    fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch", key=f"px_{key}")
    st.caption(f"{len(px):,} daily closes, {px.index[0]:%d %b %Y} to {px.index[-1]:%d %b %Y}, adjusted for splits and dividends.")


def _fmt(df, cols4=(), cols1=()):
    f = {c: "{:,.4f}" for c in cols4}
    f.update({c: "{:,.1f}" for c in cols1})
    return df.style.format(f, na_rep="—")


def build_up(r):
    tabs, final = workings.pillar_walkthrough(r["signals"], r["pillars"], r["ews"])
    st.markdown("#### Step 1: each signal gets a risk point")
    st.caption("Each signal compares its value with a published cut-off: 0 points if clear, 0.5 if borderline (watch or grey), 1 if flagged.")
    for p, (df, used, tot, pv) in tabs.items():
        label = f"{p} pillar = {pv:.1f}" if pv is not None else f"{p} pillar: too few signals to score"
        with st.expander(label, expanded=(p == "Distress")):
            st.dataframe(df.style.format({"Value": "{:,.3f}", "Risk points": "{:.1f}"}, na_rep="—"), hide_index=True, width="stretch", height=ui.table_height(len(df)))
            if pv is not None:
                ui.callout(f"<b>{p} = (sum of risk points ÷ signals computed) × 100</b> = ({tot:.1f} ÷ {used}) × 100 = <b>{pv:.1f}</b>")
            else:
                st.caption(f"Only {used} signals could be computed; at least {engine.MIN_SIGNALS[p]} are needed, so this pillar is left out.")
    st.markdown("#### Step 2: pillars combine into the early-warning score")
    st.dataframe(final.style.format({"Pillar score (0-100)": "{:.1f}", "Weight": "{:.0%}", "Weight used": "{:.1%}", "Contribution": "{:.2f}"}), hide_index=True,
                 width="stretch", height=ui.table_height(len(final) + 1))
    parts = " + ".join(f"{row['Weight used']:.3f} × {row['Pillar score (0-100)']:.1f}" for _, row in final.iterrows())
    ui.callout(f"<b>Early-warning score</b> = {parts} = <b>{r['ews']:.1f}</b> → {STATUS_TXT[r['status']]} "
               f"(Monitor below {engine.BAND_AMBER:.0f}, Watchlist {engine.BAND_AMBER:.0f}–{engine.BAND_RED:.0f}, Investigate {engine.BAND_RED:.0f} or more). "
               "Weights are renormalised over the pillars that could be computed.")


def model_tables(g, r):
    gg = engine.prepare_history(g)[0]
    W = workings.model_workings(gg)
    st.caption("The arithmetic of every model for the latest year, using the published coefficients. Open one to see each input.")
    verdict = dict(zip(r["signals"]["Signal"], r["signals"]["Verdict"]))
    usd = str(g["currency"].iloc[-1]).upper() == "USD" if "currency" in g.columns else False
    order = [m for m, _ in engine.DISTRESS_MODELS + (engine.US_DISTRESS_MODELS if usd else []) + engine.QUALITY_TESTS]
    for m in order:
        w = W.get(m)
        if not w:
            with st.expander(f"{m}: not computed"):
                st.write("A required input is missing for this company or the prior year is not available. Missing inputs are never filled in.")
                st.caption(engine.RULE_TEXT[m])
            continue
        v = verdict.get(m)
        with st.expander(f"{m} = {w['score']:.3f}" + (f"  →  {GLYPH.get(v, v)}" if v else "")):
            st.markdown(f'<div class="eq">{ui.esc(w["formula"])}</div>', unsafe_allow_html=True)
            t = w["table"]
            numc = [c for c in t.columns if t[c].dtype.kind == "f"]
            st.dataframe(t.style.format({c: "{:,.4f}" for c in numc}, na_rep="—"), hide_index=True, width="stretch", height=ui.table_height(len(t)))
            if "Contribution" in t.columns:
                st.markdown(f"**Sum of contributions = {w['score']:.3f}**")
            else:
                st.markdown(f"**Flags / passes counted = {w['score']:.0f}**")
            st.caption("Cut-off: " + w["cutoff"])


def wc_view(wc, key):
    cols = ["DSO (days)", "DIO (days)", "DPO (days)", "Cash conversion cycle (days)"]
    if wc[["DSO (days)", "DIO (days)", "DPO (days)"]].notna().sum().sum() == 0 and wc["Net working capital (CA - CL)"].notna().sum() == 0:
        st.caption("Receivables, inventory, payables and current items are missing, so the working-capital cycle cannot be shown.")
        return
    wc = wc.sort_values("Year")
    last = wc.iloc[-1]
    prev = wc.iloc[-2] if len(wc) > 1 else None
    tiles = []
    for lab, col, fmtf, good_down in [("DSO", "DSO (days)", "{:.0f} days", True), ("DIO", "DIO (days)", "{:.0f} days", True), ("DPO", "DPO (days)", "{:.0f} days", False),
                                      ("Cash conversion cycle", "Cash conversion cycle (days)", "{:.0f} days", True), ("Net working capital", "Net working capital (CA - CL)", "{:,.0f}", False)]:
        v = last[col]
        if pd.isna(v):
            tiles.append((lab, "—", "not available", None))
            continue
        sub = "no prior year"
        tone = None
        if prev is not None and pd.notna(prev[col]):
            d = v - prev[col]
            sub = f"{d:+,.0f} vs FY{int(prev['Year'])}"
            if "days" in col and abs(d) >= 5:
                tone = ("Watchlist" if (d > 0) == good_down else None) if col != "DPO (days)" else None
        tiles.append((lab, fmtf.format(v), sub, tone))
    ui.kpis(tiles[:4])
    t = wc.set_index("Year").T.astype(float)
    t.columns = [f"FY{c}" for c in t.columns]
    disp = t.copy().astype(object)
    for idx in t.index:
        f = "{:,.0f}" if ("days" in idx or "Net working" in idx or ("NWC" in idx and "/" not in idx)) else "{:.1%}"
        disp.loc[idx] = [("—" if pd.isna(v) else f.format(v)) for v in t.loc[idx]]
    st.dataframe(disp, width="stretch", height=ui.table_height(len(t)))
    fig = go.Figure()
    for c in cols:
        if wc[c].notna().any():
            fig.add_trace(go.Scatter(x=[f"FY{y}" for y in wc["Year"]], y=wc[c], mode="lines+markers", name=c.replace(" (days)", ""), line=dict(width=4 if "Cash" in c else 2)))
    fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.2), yaxis_title="days")
    st.plotly_chart(fig, width="stretch", key=f"wc_{key}")
    st.caption("DSO = receivables ÷ revenue × 365 · DIO = inventory ÷ cost of goods sold × 365 · DPO = trade payables ÷ cost of goods sold × 365 · "
               "Cash conversion cycle = DSO + DIO − DPO · Net working capital = current assets − current liabilities (units as in the statements) · "
               "Operating NWC = receivables + inventory − payables. A rising DSO or DIO ties up cash; a rising DPO means suppliers are funding the business.")


def working_capital_panel(g, key):
    st.markdown("#### Working capital and the cash conversion cycle")
    wc_view(engine.working_capital(g), key)


def render_company(r, prior, g, hist_c, pack, key, hist_all, ref_name, checks=None, sym=None, template=None, source_note=""):
    meta_txt = f"{r['ticker']} · {r['sector']} · FY{r['year']}"
    if r["scope"] != "Scored":
        ui.hero(r["company"], meta_txt, None, None, "—", "")
        if r["scope"].startswith("Out of scope"):
            ui.callout("<b>Not scored.</b> Manufacturing-style distress models and working-capital ratios do not describe a bank, insurer or lender, "
                       "so this firm is left out rather than given a misleading number.", "warn")
        else:
            ui.callout(f"<b>Not scored.</b> {ui.esc(r.get('action') or 'Too few signals could be computed.')}", "warn")
        if checks:
            with st.expander("Checks on the numbers"):
                _checks(checks)
        return
    delta = None if prior is None or pd.isna(prior) else r["ews"] - prior
    ui.hero(r["company"], meta_txt, r["ews"], r["status"], f"{r['confidence']['label']} ({r['confidence']['pct']:.0f}%)",
            "no prior year to compare" if delta is None else f"{delta:+.1f} vs last year")
    tabs = st.tabs(["Summary", "Signals", "Working capital", "Financials", "Data & checks"])
    with tabs[0]:
        ui.callout(f"<b>Suggested action.</b> {ui.esc(r['action'])}")
        if r.get("data_note"):
            ui.callout(ui.esc(r["data_note"]), "warn")
        ctx = engine.SECTOR_CONTEXT.get(r["sector"])
        if ctx:
            st.caption(f"Sector context: {ctx}")
        note, nmeta, ev = pack
        note_card(note, nmeta, ev)
        l, rr = st.columns(2, gap="large")
        with l:
            st.markdown("#### Where the score comes from")
            st.plotly_chart(band_chart(r["ews"], prior), width="stretch", key=f"band_{key}")
            p = r["pillars"]
            names = list(engine.PILLARS)
            fig = go.Figure(go.Bar(y=[f"{n} ({int(engine.PILLARS[n] * 100)}%)" for n in names][::-1], x=[p.get(n) or 0 for n in names][::-1],
                                   orientation="h", marker_color=BLUE, text=[r1(p.get(n)) for n in names][::-1], textposition="outside"))
            fig.update_xaxes(range=[0, 115], title="Share of signals that are adverse (0–100)")
            fig.update_layout(height=210, margin=dict(l=0, r=10, t=0, b=0))
            st.plotly_chart(fig, width="stretch", key=f"pil_{key}")
        with rr:
            st.markdown("#### Breaks and outliers")
            items = [f"**{t['flag']}.** {t['text']}" for t in r["trend"]] + [f"**Peer outlier.** {o['text']}" for o in r["outliers"]]
            if items:
                for i in items:
                    st.markdown(f"▲ {i}")
            else:
                st.markdown("✓ No year-on-year breaks and no adverse peer outliers.")
    with tabs[1]:
        sub = st.tabs(["How the score is built", "Model workings", "Signal summary"])
        with sub[0]:
            build_up(r)
        with sub[1]:
            model_tables(g, r)
        with sub[2]:
            st.markdown("#### Do the distress models agree?")
            distress_strip(r["signals"], r["conflict"])
            a, b = st.columns(2, gap="large")
            with a:
                st.markdown("#### Are profits backed by cash?")
                sty, n = signal_table(r["signals"], "Earnings quality")
                st.dataframe(sty, hide_index=True, width="stretch", height=ui.table_height(n))
            with b:
                st.markdown("#### Can it carry its debt?")
                sty, n = signal_table(r["signals"], "Cash & leverage")
                st.dataframe(sty, hide_index=True, width="stretch", height=ui.table_height(n))
    with tabs[2]:
        working_capital_panel(g, key)
    with tabs[3]:
        usd = str(g["currency"].iloc[-1]).upper() == "USD" if "currency" in g.columns else r["ticker"] in engine.DATA_ISSUES
        cols = st.columns(4)
        for col, (k, t) in zip(cols, [("revenue", "Revenue"), ("net_income", "Net income"), ("cfo", "Operating cash flow"), ("total_debt", "Total debt")]):
            col.plotly_chart(mini_bar(g, k, t + (" (USD m)" if usd else " (₹ cr)")), width="stretch", key=f"{k}_{key}")
        if len(hist_c) >= 2:
            st.markdown("#### Score over time")
            st.plotly_chart(history_chart(hist_c, hist_all, r["company"], ref_name), width="stretch", key=f"hist_{key}")
            st.caption("Each year is scored using only the data available at that date.")
        else:
            st.caption("Only one scorable year, so there is no score history. Yahoo Finance gives up to four years.")
        peer_table(r)
        if sym:
            st.markdown("#### Share price")
            price_panel(sym, key)
    with tabs[4]:
        if source_note:
            st.caption(source_note)
        if checks:
            st.markdown("#### Checks on the numbers")
            _checks(checks)
        st.markdown("#### Standardised numbers used for the score")
        numbers_table(g)
        st.caption("₹ crore (shares as a count). Missing lines are never imputed; a model that needs one shows n/a.")
        if template:
            st.download_button("Download as an Excel template", template, f"{r['ticker']}_template.xlsx", XLSX)


def _checks(checks):
    lv = {"error": lambda m: ui.callout(m, "bad"), "warn": lambda m: ui.callout(m, "warn"), "info": lambda m: ui.callout(m, "ok")}
    for c in sorted(checks, key=lambda c: ["error", "warn", "info"].index(c["level"])):
        lv[c["level"]](f"<b>{ui.esc(c['check'])}.</b> {ui.esc(c['detail'])}")


# --------------------------------------------------------------------------- #
# Company page (front door)
# --------------------------------------------------------------------------- #
def go_open(label):
    st.session_state["_open"] = label


def page_company():
    ui.header("Check any listed company",
              "Pick a Nifty 50 name or type any NSE, BSE or US ticker. Statements come from Yahoo Finance, are checked, then scored on 14 signals "
              "(16 for US companies) with a plain-language note on what to investigate.")
    src = st.segmented_control("Source", ["Yahoo Finance", "Excel sheet"], default="Yahoo Finance", key="src", label_visibility="collapsed")
    if src == "Excel sheet":
        excel_flow()
    else:
        yahoo_flow()


def yahoo_flow():
    if "_open" in st.session_state:                           # set by 'Open company' on the Portfolio page
        st.session_state["company_pick"] = st.session_state.pop("_open")
    with st.container(key="finder"):
        choice = st.selectbox("Company or ticker", list(NIFTY_LABEL), index=None, accept_new_options=True, key="company_pick",
                              placeholder="Search the Nifty 50, or type any ticker such as DMART, 500325.BO or AAPL",
                              label_visibility="collapsed")
        st.caption("NSE tickers work as typed (RELIANCE). BSE-only listing: add .BO. US stocks: type the ticker (AAPL, F); use US:INFY to force the US listing when an Indian one shares the name.")
        slot = st.container()
    if not choice:
        ui.empty("Choose a company above to see its early-warning score.")
        ui.chips([("14 signals", "5 distress models, 4 earnings-quality tests, 5 cash and leverage tests"),
                  ("Show-your-working score", "Every model's inputs, weights and arithmetic, then how they combine into one score"),
                  ("Share price", "Up to the full price history, from the same Yahoo Finance source")])
        return
    if choice in NIFTY_LABEL:
        t = NIFTY_LABEL[choice]
        r = M["res"][t]
        g = M["fin"][M["fin"].ticker_key == t].sort_values("year")
        hc = M["hist"][M["hist"]["ticker"] == t].sort_values("Year")
        pack = note_for(M, t) if r["scope"] == "Scored" else None
        render_company(r, M["pmap"].get(t), g, hc, pack, f"n_{t}", M["hist"], "Nifty 50 median", sym=t + ".NS",
                       template=example_template_bytes(t) if r["scope"] == "Scored" else None,
                       source_note=f"Nifty 50 data: {M['source']}.")
        return
    with st.spinner(f"Fetching {choice} from Yahoo Finance ..."):
        try:
            ex = fetch_company_cached(choice)
        except yahoo_data.FetchError as e:
            ui.callout(ui.esc(str(e)), "bad")
            return
        except BaseException as e:
            ui.callout("Could not reach Yahoo Finance right now. Wait a minute and try again. " + ui.esc(str(e))[:120], "bad")
            return
    meta = dict(ex["meta"])
    meta["sector"] = slot.selectbox("Sector (detected from Yahoo; change it if wrong)", T.SECTORS, index=T.SECTORS.index(meta["sector"]), key=f"sec_{ex['symbol']}")
    fin = T.to_engine_frame(meta, ex["data"])
    checks = T.validate(meta, ex["data"], fin)
    v = score_upload(fin, meta, checks, ex["notes"])
    r = v["r"]
    g = v["fin"].sort_values("year")
    hc = engine.ews_history(v["fin"]) if r["scope"] == "Scored" else pd.DataFrame(columns=["Year", "EWS"])
    buf = io.BytesIO(); T.make_template(buf, meta, ex["data"], ex["notes"])
    render_company(r, v["prior"], g, hc, rule_pack(r, v["prior"]) if r["scope"] == "Scored" else None, f"y_{ex['symbol']}", M["hist"], "Nifty 50 median",
                   checks=checks, sym=ex["symbol"], template=buf.getvalue(),
                   source_note="Fetched live from Yahoo Finance (unofficial, free; up to four annual statements, some lines may be missing).")
    if r["scope"] == "Scored":
        c = st.columns([1, 4])
        if c[0].button("Add to my watchlist", key=f"add_{ex['symbol']}"):
            st.session_state.setdefault("watch", {})[meta["ticker"]] = dict(fin=fin, symbol=ex["symbol"])
            st.toast(f"{meta['company']} added to your watchlist")


def excel_flow():
    with st.expander("Need the template?"):
        st.markdown("Download the blank Excel sheet (about 20 lines, up to four years), fill it from the annual report and upload it below. "
                    "`convert_report.py` can also fill it from Yahoo Finance or a Screener export (see the README).")
        c1, c2 = st.columns(2)
        c1.download_button("Download blank template", blank_template_bytes(), "blank_template.xlsx", XLSX)
        ex = c2.selectbox("…or a filled example", ["(choose a Nifty 50 company)"] + list(M["sc"]["ticker"]), label_visibility="collapsed")
        if ex != "(choose a Nifty 50 company)":
            c2.download_button(f"Download {ex} example", example_template_bytes(ex), f"{ex}_template.xlsx", XLSX)
    with st.container(key="finder"):
        files = st.file_uploader("Template file(s)", type=["xlsx"], accept_multiple_files=True, label_visibility="collapsed")
    if not files:
        ui.empty("Upload one or more filled templates to see the score, the checks on your numbers and what to investigate.")
        return
    scored = {}
    for f in files:
        try:
            fin, meta, checks, notes = T.load_template(f)
        except Exception as e:
            ui.callout(f"<b>{ui.esc(f.name)}:</b> {ui.esc(e)}", "bad")
            continue
        scored[f.name] = score_upload(fin, meta, checks, notes)
    if not scored:
        return
    if len(scored) > 1:
        rows = [{"File": n, "Company": v["r"]["company"], "FY": v["r"]["year"], "Score": v["r"]["ews"], "Status": STATUS_TXT.get(v["r"]["status"], v["r"]["scope"]),
                 "Checks to review": sum(c["level"] in ("error", "warn") for c in v["checks"])} for n, v in scored.items()]
        bdf = pd.DataFrame(rows).sort_values("Score", ascending=False, na_position="last")
        st.markdown("#### Batch summary")
        st.dataframe(bdf, hide_index=True, width="stretch", height=ui.table_height(len(bdf)),
                     column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f")})
        st.download_button("Download summary (CSV)", bdf.to_csv(index=False), "uploaded_company_scores.csv", "text/csv")
        pick = st.selectbox("Open a company", list(scored), format_func=lambda n: f"{scored[n]['r']['company']} ({n})")
    else:
        pick = next(iter(scored))
    v = scored[pick]
    r = v["r"]
    g = v["fin"].sort_values("year")
    hc = engine.ews_history(v["fin"]) if r["scope"] == "Scored" else pd.DataFrame(columns=["Year", "EWS"])
    render_company(r, v["prior"], g, hc, rule_pack(r, v["prior"]) if r["scope"] == "Scored" else None, f"u_{pick}", M["hist"], "Nifty 50 median",
                   checks=v["checks"], source_note="Numbers from your uploaded Excel sheet.")


# --------------------------------------------------------------------------- #
# Portfolio page
# --------------------------------------------------------------------------- #
def watch_manager():
    W = st.session_state.setdefault("watch", {})
    with st.container(key="finder"):
        txt = st.text_input("Add companies (tickers, comma separated)", placeholder="DMART, ZOMATO, PIDILITIND", key="watch_txt")
        c = st.columns([1, 1, 4])
        add = c[0].button("Add", type="primary", disabled=not txt.strip())
        if W and c[1].button("Clear all"):
            W.clear(); st.rerun()
    if add:
        bad = []
        bar = st.progress(0.0, text="Fetching ...")
        items = [x.strip() for x in txt.split(",") if x.strip()]
        for i, x in enumerate(items, 1):
            try:
                ex = fetch_company_cached(x)
                fin = T.to_engine_frame(ex["meta"], ex["data"])
                W[ex["meta"]["ticker"]] = dict(fin=fin, symbol=ex["symbol"])
            except Exception as e:
                bad.append(f"{x}: {e}")
            bar.progress(i / len(items), text=f"{i}/{len(items)}: {x}")
        bar.empty()
        for b in bad:
            ui.callout(ui.esc(b), "bad")
        st.session_state["watch_txt"] = ""
        if not bad:
            st.rerun()
    return W


def universe_view(which):
    if which == "My watchlist":
        W = watch_manager()
        if not W:
            ui.empty("Your watchlist is empty. Add tickers above, or use 'Add to my watchlist' on any company page.")
            return None, None
        keys = tuple(sorted(W))
        return watch_view(keys, [W[k]["fin"] for k in keys]), {k: W[k]["symbol"] for k in keys}
    return M, {t: t + ".NS" for t in M["sc"]["ticker"]}


def page_portfolio():
    ui.header("Portfolio early-warning", "Where to look first. Companies are ranked by early-warning score; open one for the full brief.")
    which = st.segmented_control("Universe", ["Nifty 50", "My watchlist"], default="Nifty 50", key="uni_pick", label_visibility="collapsed") or "Nifty 50"
    V, _ = universe_view(which)
    if V is None:
        return
    SC = V["sc"]
    k = SC["Status"].value_counts()
    n_out = int((V["df"]["Scope"] != "Scored").sum())
    ui.kpis([("◆ Investigate", int(k.get("Investigate", 0)), "open a credit review", "Investigate"),
             ("▲ Watchlist", int(k.get("Watchlist", 0)), "re-score next quarter", "Watchlist"),
             ("✓ Monitor", int(k.get("Monitor", 0)), "routine review", "Monitor"),
             ("Not scored", n_out, "banks, insurers, NBFCs, thin data", "neutral")])
    if not len(SC):
        ui.empty("No company in this list could be scored.")
        return

    st.markdown("### Priority queue")
    flt = st.segmented_control("Show", ["Needs attention", "All", "Investigate", "Watchlist", "Monitor"], default="Needs attention",
                               key=f"flt_{which}", label_visibility="collapsed") or "Needs attention"
    q = SC if flt == "All" else SC[SC["Status"].isin(["Investigate", "Watchlist"])] if flt == "Needs attention" else SC[SC["Status"] == flt]
    q = q.reset_index(drop=True)
    if not len(q):
        st.caption("Nothing in this view.")
    else:
        show = pd.DataFrame({"Company": q["Company"], "Sector": q["Sector"], "Score": q["EWS"], "Status": q["Status"].map(STATUS_TXT),
                             "vs last year": q["Δ EWS"], "Models": q["Conflict"].map({True: "split", False: "agree"}), "Main driver": q["Top drivers"].str.split(";").str[0]})
        ev = st.dataframe(show, hide_index=True, width="stretch", height=ui.table_height(len(show)), on_select="rerun",
                          selection_mode="single-row", key=f"queue_{which}_{flt}",
                          column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
                                         "vs last year": st.column_config.NumberColumn(format="%+.1f"),
                                         "Main driver": st.column_config.TextColumn(width="large")})
        sel = ev.selection.rows
        if sel:
            row = q.iloc[sel[0]]
            label = next((lab for lab, tk in NIFTY_LABEL.items() if tk == row["ticker"]), row["ticker"])
            if st.button(f"Open {row['Company']} →", type="primary", on_click=go_open, args=(label,)):
                st.switch_page(PG_COMPANY)
        else:
            st.caption("Select a row to open that company's brief.")

    t1, t2, t3 = st.tabs(["Where the risk sits", "What stands out", "Movers and sectors"])
    with t1:
        d = SC.dropna(subset=["Distress pillar", "Earnings quality pillar"])
        fig = go.Figure()
        pos = ["top right", "bottom right", "top left", "bottom left", "top center", "bottom center"]
        for stt in ["Monitor", "Watchlist", "Investigate"]:
            s = d[d["Status"] == stt]
            lab = s["Company"].str.replace(r" (Ltd|Limited|Corporation of India|Industries|Corporation)\b.*", "", regex=True).str.slice(0, 16).where(s["Status"] != "Monitor", "")
            fig.add_trace(go.Scatter(x=s["Distress pillar"], y=s["Earnings quality pillar"], mode="markers+text", name=STATUS_TXT[stt], text=lab,
                                     textposition=[pos[i % len(pos)] for i in range(len(s))], textfont=dict(size=10), customdata=s[["Company", "EWS"]],
                                     marker=dict(size=12, color=COLOR[stt], symbol=SHAPE[stt], line=dict(width=1.5, color="white")),
                                     hovertemplate="%{customdata[0]}<br>score %{customdata[1]:.1f}<br>distress %{x:.0f} · quality %{y:.0f}<extra></extra>"))
        fig.update_xaxes(title="Distress pillar (5 models)", range=[-4, 106])
        fig.update_yaxes(title="Earnings-quality pillar (4 tests)", range=[-4, 106])
        fig.update_layout(height=500, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.14))
        st.plotly_chart(fig, width="stretch", key=f"scatter_{which}")
        st.caption("Top-right means both pillars are adverse. Watchlist and Investigate names are labelled.")
    with t2:
        allv = [note_for(M, t)[1]["verification"] for t in SC["ticker"]]
        tot, ok = sum(v["n_checked"] for v in allv), sum(v["n_ok"] for v in allv)
        st.markdown(f"""
The written notes are built from a small evidence record per company, and every figure in a note is checked against that record.
1. **Evidence.** The engine builds a JSON record per company: score, pillars, every signal, conflicts, trend breaks, outliers, working-capital changes, confidence, sector context.
2. **Note.** A writer turns the record into a headline, an assessment and what to check next. It may use only numbers in the record and must state the status exactly.
3. **Verifier.** A script matches every figure in the note to the record and checks the status word. A note that fails is replaced by a plain rule-based summary.
4. **Display.** The badge shows how many figures matched.
5. **Optional language-model writer.** `generate_ai_notes.py` can have a language model write the notes from the same record; its output must pass the same verifier. The app itself needs no key.

**This build:** {sum(v['ok'] for v in allv)} of {len(allv)} Nifty 50 notes verified · {ok} of {tot} figures matched.
""")
        ui.callout("<b>What the verifier does not catch:</b> it confirms a figure exists in the record, not that it is attached to the right metric.", "warn")
        with st.expander("Instructions given to a language-model writer"):
            st.code(ai_notes.SYSTEM_PROMPT, language=None)
    with t3:
        a, b = st.columns(2, gap="large")
        mv = SC.dropna(subset=["Δ EWS"]).sort_values("Δ EWS", ascending=False)
        with a:
            st.markdown("#### Biggest moves since last year")
            if len(mv):
                st.markdown("**Deteriorating**")
                for _, r in mv.head(3).iterrows():
                    st.markdown(f"▲ {r['Company']}: {r['Prior-year EWS']:.1f} → {r['EWS']:.1f} ({r['Δ EWS']:+.1f})")
                st.markdown("**Improving**")
                for _, r in mv.tail(3).iloc[::-1].iterrows():
                    st.markdown(f"▼ {r['Company']}: {r['Prior-year EWS']:.1f} → {r['EWS']:.1f} ({r['Δ EWS']:+.1f})")
            else:
                st.caption("No prior-year scores to compare.")
        with b:
            st.markdown("#### Average score by sector")
            g = SC.groupby("Sector")["EWS"].agg(["mean", "count"]).query("count >= 2").sort_values("mean")
            if len(g):
                fig = go.Figure(go.Bar(y=g.index, x=g["mean"], orientation="h", marker_color=BLUE,
                                       text=[f"{m:.1f} (n={c})" for m, c in zip(g["mean"], g["count"])], textposition="outside"))
                fig.update_xaxes(range=[0, g["mean"].max() * 1.4])
                fig.update_layout(height=70 + 34 * len(g), margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig, width="stretch", key=f"sector_{which}")
                st.caption("Sectors with two or more scored companies. Higher means more adverse signals.")
            else:
                st.caption("No sector has two or more scored companies.")


# --------------------------------------------------------------------------- #
# Market page
# --------------------------------------------------------------------------- #
READING = {"Market is pricing stress that the fundamentals do not show yet": "Market stressed, fundamentals fine",
           "Fundamentals look weak but the market is calm (possible complacency)": "Fundamentals weak, market calm",
           "Fundamentals and market agree: stress": "Both point to stress"}
MKT_COLOR = {"Calm": "#12a150", "Watch": "#f0a400", "Stress": "#dc3c3d"}


def page_market():
    ui.header("Market check", "Share prices as a second opinion on the fundamentals. Where the two disagree is the best place to start looking.")
    which = st.segmented_control("Universe", ["Nifty 50", "My watchlist"], default="Nifty 50", key="mkt_uni", label_visibility="collapsed") or "Nifty 50"
    V, syms = universe_view(which) if which == "Nifty 50" else (None, None)
    if which == "My watchlist":
        W = st.session_state.get("watch", {})
        if not W:
            ui.empty("Your watchlist is empty. Add companies on the Portfolio page.")
            return
        keys = tuple(sorted(W))
        V, syms = watch_view(keys, [W[k]["fin"] for k in keys]), {k: W[k]["symbol"] for k in keys}
    SC = V["sc"]
    sym_of = {t: syms[t] for t in SC["ticker"] if t in syms}
    key = tuple(sorted(sym_of.values()))
    with st.spinner("Downloading one year of prices from Yahoo Finance ..."):
        try:
            mm, when = market_data(key)
        except BaseException:
            ui.callout("Yahoo Finance returned no prices. It may be limiting this connection. Nothing was saved, so trying again is safe.", "bad")
            if st.button("Try again", type="primary"):
                market_data.clear(); st.rerun()
            return
    back = {s.replace(".NS", ""): t for t, s in sym_of.items()}
    mm = mm.assign(ticker=mm["ticker"].map(lambda s: back.get(s, s)))
    d = mm.merge(SC[["ticker", "Company", "Status", "EWS"]], on="ticker")
    if not len(d):
        ui.empty("No prices matched the companies in this list.")
        return
    d["Reading"] = [READING.get(engine.divergence(V["res"][t]["band"], m) or "", "") for t, m in zip(d["ticker"], d["Market stress"])]
    n = lambda txt: int((d["Reading"] == txt).sum())
    ui.kpis([("Companies priced", len(d), f"fetched {when}", "neutral"),
             ("Both point to stress", n("Both point to stress"), "fundamentals and market agree", "Investigate"),
             ("Market ahead", n("Market stressed, fundamentals fine"), "price stress, fundamentals fine", "Watchlist"),
             ("Market complacent?", n("Fundamentals weak, market calm"), "weak fundamentals, calm price", "Watchlist")])
    c = st.columns([5, 1])
    c[1].button("Refresh prices", on_click=market_data.clear, width="stretch")

    t1, t2, t3 = st.tabs(["Where they disagree", "Chart", "All companies"])
    with t1:
        for lab, title in [("Market stressed, fundamentals fine", "The market is worried, the statements are not (yet)"),
                           ("Fundamentals weak, market calm", "Weak fundamentals, but the market is calm"),
                           ("Both point to stress", "Both agree: stress")]:
            s = d[d["Reading"] == lab].sort_values("EWS", ascending=False)
            st.markdown(f"#### {title}")
            if len(s):
                ui.chips([(r["Company"], f"score {r['EWS']:.1f} · {r['Drawdown from 52w high'] * 100 + 0:.0f}% from 52-week high") for _, r in s.iterrows()])
            else:
                st.caption("None.")
    with t2:
        fig = go.Figure()
        for stress in ["Calm", "Watch", "Stress"]:
            s = d[d["Market stress"] == stress]
            lab = [r["Company"][:16] if r["Reading"] else "" for _, r in s.iterrows()]
            fig.add_trace(go.Scatter(x=s["EWS"], y=(s["Drawdown from 52w high"] * 100).round(1) + 0.0, mode="markers+text", name=f"Market: {stress}", text=lab,
                                     textposition="top center", textfont=dict(size=10), customdata=s[["Company", "Reading"]],
                                     marker=dict(size=11, color=MKT_COLOR[stress], line=dict(width=1.5, color="white")),
                                     hovertemplate="%{customdata[0]}<br>score %{x:.1f} · %{y:.0f}% from high<br>%{customdata[1]}<extra></extra>"))
        fig.add_vline(x=engine.BAND_RED, line_dash="dot", line_color="#98a2b3", annotation_text="Investigate →", annotation_position="top")
        fig.add_hline(y=-25, line_dash="dot", line_color="#98a2b3", annotation_text="market stress", annotation_position="bottom right")
        fig.update_xaxes(title="Early-warning score (higher = weaker fundamentals)", range=[-2, max(60, float(d["EWS"].max()) + 5)])
        fig.update_yaxes(title="Drawdown from 52-week high (%)", ticksuffix="%")
        fig.update_layout(height=500, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.16))
        st.plotly_chart(fig, width="stretch", key=f"mkt_scatter_{which}")
        st.caption("Bottom-right (weak statements, big price fall) is where both views agree. Labelled points are the disagreements.")
    with t3:
        pct = lambda s: (s * 100).round(0) + 0.0         # + 0.0 turns -0.0 into 0.0
        show = pd.DataFrame({"Company": d["Company"], "Fundamentals": d["Status"].map(STATUS_TXT), "Score": d["EWS"].round(1),
                             "1y return": pct(d["1y return"]), "From 52w high": pct(d["Drawdown from 52w high"]),
                             "vs Nifty (pp)": pct(d["Return vs Nifty 50"]), "Market": d["Market stress"], "Reading": d["Reading"]}).sort_values("Score", ascending=False)
        st.dataframe(show, hide_index=True, width="stretch", height=ui.table_height(len(show)),
                     column_config={"Company": st.column_config.TextColumn(width="medium"),
                                    "Score": st.column_config.NumberColumn(format="%.1f"),
                                    "1y return": st.column_config.NumberColumn(format="%.0f%%"),
                                    "From 52w high": st.column_config.NumberColumn(format="%.0f%%"),
                                    "vs Nifty (pp)": st.column_config.NumberColumn(format="%+.0f"),
                                    "Reading": st.column_config.TextColumn(width="large")})
    st.caption("Market stress = down 25% or more from the 52-week high, or 20 points behind the Nifty 50 over one year. Prices are not part of the score.")


# --------------------------------------------------------------------------- #
# About page
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# Backtest page (course cases)
# --------------------------------------------------------------------------- #
def _verdict_cell(v):
    return {"Clear": "background-color: rgba(47,180,87,.22)", "Watch": "background-color: rgba(224,161,0,.28)",
            "Flag": "background-color: rgba(229,72,77,.26)"}.get(v, "")


CASE_NOTE = {"Satyam Computer Services": "The accounts were fabricated: the reported cash and profit did not exist. Statements that are fictional cannot be caught by ratios computed from them; "
             "Satyam is shown so the limit is visible. The detection routes are outside the statements: bank confirmations, cash vs. interest income, related-party deals.",
             "Enron Corp": "Beneish M moved to -0.31 in FY2000 (a flag against -1.78) while profits were rising. Enron's leverage models were already negative: a trading firm, so read with care. "
                           "Much of the fraud sat in off-balance-sheet vehicles that no consolidated ratio shows.",
             "Sunbeam Corp": "The fraud was cookie-jar reserves and bill-and-hold sales. The accruals tests (Sloan, Montier) fire; the distress models stay calm because the company was not yet failing.",
             "WorldCom Inc (MCI WorldCom)": "WorldCom capitalised ordinary line costs, which lifts EBIT and cash from operations; the models see healthy-looking profit. They flag leverage, not fraud. "
                                            "Beneish stays below its flag, so this is a case where the forensic tests did NOT catch the manipulation."}


@st.cache_data(show_spinner=False)
def _case_results():
    out = {}
    for n, c in casebook.load_all().items():
        res = casebook.score_years(c)
        out[n] = {"meta": c["meta"], "fin": c["fin"], "res": res, "sum": casebook.summarise(c, res)}
    return out


def _band_shapes(fig, xr):
    fig.add_hrect(y0=0, y1=engine.BAND_AMBER, fillcolor="rgba(47,180,87,.10)", line_width=0)
    fig.add_hrect(y0=engine.BAND_AMBER, y1=engine.BAND_RED, fillcolor="rgba(224,161,0,.12)", line_width=0)
    fig.add_hrect(y0=engine.BAND_RED, y1=100, fillcolor="rgba(229,72,77,.12)", line_width=0)


def scoreboard(CR):
    rows = []
    for n, c in CR.items():
        s = c["sum"]
        rows.append({"Company": n, "Event": f"{c['meta']['event_year']}", "Last FY before event": f"FY{s['last_year']}", "Score": s["ews"], "Status": s["status"],
                     "First Watchlist+ reading": "none" if s["first_flag_year"] is None else f"FY{s['first_flag_year']} ({s['lead_years']} yr before)",
                     "Distress models flagging": len(s["distress_fired"]), "Quality tests flagging": len(s["forensic_fired"]),
                     "Signals computed": f"{s['n_signals']} of {s['n_total']}"})
    df = pd.DataFrame(rows)
    n = len(df)
    inv = int((df["Status"] == "Investigate").sum())
    wl = int(df["Status"].isin(["Investigate", "Watchlist"]).sum())
    sc = M["sc"]
    base_inv, base_wl = (sc["Status"] == "Investigate").mean(), sc["Status"].isin(["Investigate", "Watchlist"]).mean()
    ui.kpis([("Cases with full statements", str(n), "India and US, 1997 to 2023", None), ("Watchlist or worse", f"{wl} of {n}", "one reading before the event", "Watchlist"),
             ("Investigate", f"{inv} of {n}", "one reading before the event", "Investigate"),
             ("Nifty 50 for comparison", f"{base_inv:.0%} / {base_wl:.0%}", "Investigate / Watchlist or worse today", None)])
    st.dataframe(df.style.format({"Score": "{:.1f}"}).apply(lambda col: [_verdict_cell({"Investigate": "Flag", "Watchlist": "Watch", "Monitor": "Clear"}.get(v)) for v in col], subset=["Status"]),
                 hide_index=True, width="stretch", height=ui.table_height(len(df)),
                 column_config={"First Watchlist+ reading": st.column_config.TextColumn(width="medium")})
    fig = go.Figure()
    _band_shapes(fig, None)
    for nme, c in CR.items():
        ev = c["meta"]["event_year"]
        pts = [(r["year"] - ev, r["ews"]) for r in c["res"] if r["ews"] is not None]
        fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers", name=nme.split(" (")[0].replace(" Ltd", "").replace(" Inc", "").replace(" Corp", "")))
    fig.add_vline(x=0, line_dash="dot", annotation_text="event year", annotation_position="top left")
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=20, b=0), xaxis_title="fiscal years relative to the event", yaxis=dict(title="early-warning score", range=[0, 100]), legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch", key="bt_all")
    st.caption("Each point is the score an analyst would have computed at that date, using only statements up to that year. Shaded bands: green Monitor, amber Watchlist, red Investigate.")
    ui.callout("<b>How to read this.</b> It is a screen, not a predictor. Nine cases picked <i>after</i> the outcome cannot give a false-positive rate, so the Nifty 50 share is shown beside it as a rough base rate. "
               "Where the tool missed or only half-caught a case (Satyam, WorldCom, Enron's fraud), the case page says why. No threshold was changed to improve these results.", "warn")


def case_detail(CR):
    names = list(CR)
    name = st.selectbox("Case", names, key="case_full")
    c = CR[name]
    m, s, res = c["meta"], c["sum"], c["res"]
    ui.callout(f"<b>{ui.esc(name)}</b> · {ui.esc(m['sector'])}. {ui.esc(m['event'])}")
    pill_txt = ui.pill(s["status"])
    st.markdown(f"Last reading before the event: **FY{s['last_year']}**, score **{s['ews']:.1f}** {pill_txt} · "
                + ("first Watchlist-or-worse reading **FY%d**, %d year%s before the event" % (s["first_flag_year"], s["lead_years"], "" if s["lead_years"] == 1 else "s") if s["first_flag_year"] else "never reached Watchlist"),
                unsafe_allow_html=True)
    t1, t2, t3, t4 = st.tabs(["Score over time", "Every signal by year", "Working capital", "Reading and sources"])
    ev = m["event_year"]
    with t1:
        ys = [r["year"] for r in res if r["ews"] is not None]
        fig = go.Figure()
        _band_shapes(fig, None)
        fig.add_trace(go.Scatter(x=[f"FY{y}" for y in ys], y=[r["ews"] for r in res if r["ews"] is not None], mode="lines+markers+text", line=dict(width=3, color=BLUE),
                                 text=[f"{r['ews']:.0f}" for r in res if r["ews"] is not None], textposition="top center", name="score"))
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(range=[0, 100], title="early-warning score"), showlegend=False)
        st.plotly_chart(fig, width="stretch", key=f"bt_ts_{name}")
        pr = pd.DataFrame([{"FY": f"FY{r['year']}", **{k.replace(" pillar", ""): v for k, v in r["pillars"].items()}, "Score": r["ews"], "Status": r["status"] or "n/a"} for r in res])
        st.dataframe(pr.style.format({c: "{:.1f}" for c in pr.columns if c not in ("FY", "Status")}, na_rep="—"), hide_index=True, width="stretch", height=ui.table_height(len(pr)))
    with t2:
        val, ver = casebook.matrix(res)
        num = val.apply(pd.to_numeric, errors="coerce").astype(float)
        num.columns = [f"FY{y}" for y in num.columns]
        ver.columns = num.columns
        cell = {"Safe": "Clear", "Grey": "Watch", "Distress": "Flag"}

        def paint(df):
            return pd.DataFrame([[_verdict_cell(cell.get(ver.loc[i, c], ver.loc[i, c])) for c in df.columns] for i in df.index], index=df.index, columns=df.columns)
        st.dataframe(num.style.format(lambda v: "—" if pd.isna(v) else f"{v:,.2f}").apply(paint, axis=None), width="stretch", height=ui.table_height(len(num)))
        st.caption("Green = clear or safe, amber = watch or grey, red = flag or distress, blank = not computed (a required input was not in the filings). Ohlson and Fulmer appear for US-dollar reporters only.")
    with t3:
        fin = c["fin"]
        wc = engine.working_capital(fin)
        wc_view(wc, f"bt_{name}")
    with t4:
        st.markdown("**What the tool said.** " + _reading(c))
        if name in CASE_NOTE:
            ui.callout(CASE_NOTE[name], "warn")
        st.markdown("**Data notes.** " + m.get("notes", ""))
        st.markdown("**Sources**\n" + "\n".join(f"- {u}" for u in m.get("sources", [])))


def _reading(c):
    s, m = c["sum"], c["meta"]
    bits = [f"In FY{s['last_year']} the score was {s['ews']:.1f} ({s['status']}) with {s['n_signals']} of {s['n_total']} signals computable."]
    if s["distress_fired"]:
        bits.append(f"{len(s['distress_fired'])} distress model(s) flagged distress: {', '.join(s['distress_fired'])}.")
    else:
        bits.append("No distress model flagged distress.")
    if s["forensic_fired"]:
        bits.append(f"Earnings-quality flags: {', '.join(s['forensic_fired'])}.")
    else:
        bits.append("No earnings-quality test flagged.")
    return " ".join(bits)


def partial_cases():
    st.markdown("These three course cases only have summary data (Screener level: no current assets, liabilities or payables), so the full set of distress and forensic models "
                "cannot run. Only the checks that need less data are shown.")
    name = st.segmented_control("Case", list(cases.CASES), default=list(cases.CASES)[0], key="case_pick", label_visibility="collapsed") or list(cases.CASES)[0]
    c = cases.CASES[name]
    d = cases.evaluate(name)
    ui.callout(ui.esc(c["story"]))
    med = float(M["sc"]["Cash & leverage pillar"].median()) if "Cash & leverage pillar" in M["sc"] else np.nan
    t1, t2 = st.tabs(["What the tests showed", "Reading the result"])
    with t1:
        if "Cash & leverage pillar" in d.columns:
            show = d.copy()
            vd = show.pop("_verdicts")
            for col in ["Revenue growth"]:
                show[col] = show[col] * 100
            show = show.set_index("FY").apply(pd.to_numeric, errors="coerce")
            fmt = {"Revenue": "{:,.0f}", "Revenue growth": "{:+.0f}%", "Debtor days": "{:.0f}", "CFO / net income": "{:.2f}", "Debt / equity": "{:.2f}",
                   "Interest cover": "{:.2f}", "Debt / EBITDA": "{:.2f}", "Accruals / assets": "{:.1%}", "Cash & leverage pillar": "{:.1f}"}
            keep = [k for k in fmt if show[k].notna().any()]
            col_of = {"CFO / net income": "CFO / Net income", "Debt / equity": "Debt / Equity", "Interest cover": "Interest cover (EBIT / interest)", "Debt / EBITDA": "Debt / EBITDA"}

            def paint(df):
                out = pd.DataFrame("", index=df.index, columns=df.columns)
                for fy in df.index:
                    for k, ek in col_of.items():
                        if k in out.columns:
                            out.loc[fy, k] = _verdict_cell(vd.loc[list(show.index).index(fy)].get(ek) if len(vd) else None)
                return out
            st.dataframe(show[keep].style.format({k: fmt[k] for k in keep}, na_rep="—").apply(paint, axis=None), width="stretch", height=ui.table_height(len(show)))
            st.caption(f"Cell colour = the tool's verdict (green clear, amber watch, red flag). Cash & leverage pillar: 0 = no adverse signal, 100 = all adverse; "
                       f"Nifty 50 median {med:.1f}. Event year: FY{c['event_year']}.")
            fig = go.Figure()
            fig.add_trace(go.Bar(x=[f"FY{y}" for y in show.index], y=show["Cash & leverage pillar"], marker_color=BLUE, name="Cash & leverage pillar"))
            if not np.isnan(med):
                fig.add_hline(y=med, line_dash="dot", annotation_text=f"Nifty 50 median {med:.0f}", annotation_position="top left")
            fig.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(range=[0, 100], title="pillar score"), showlegend=False)
            st.plotly_chart(fig, width="stretch", key=f"bt_{name}")
        else:
            show = d.set_index("FY")
            fmt = {"Total assets": "{:,.1f}", "Asset growth": "{:+.0%}", "Debt": "{:,.1f}", "Equity": "{:,.1f}", "Debt / equity": "{:,.2f}", "Debt / assets": "{:.0%}",
                   "Receivables": "{:,.1f}", "Receivables / assets": "{:.0%}", "Current ratio": "{:,.1f}"}
            st.dataframe(show.style.format(fmt, na_rep="—"), width="stretch", height=ui.table_height(len(show)))
            st.caption("₹ crore. Only the balance sheet could be read for this company.")
        st.caption("Source: " + c["source"])
    with t2:
        _case_reading(name, d, med)
        st.markdown("#### Limits of this backtest")
        st.markdown(f"- {c['limits']}\n- Three cases chosen **after** the outcome are an illustration, not a validation: there is no false-positive rate here. Read it together with the Nifty 50 median above.\n"
                    "- The data are rounded public summaries. Upload a full template (Company page) for any of these firms to run all 14 signals.")
def _case_reading(name, d, med):
    if name.startswith("Coffee Day"):
        pre = d[d["FY"].isin([2017, 2018, 2019])]
        first = int(pre.loc[pre["Cash & leverage pillar"] >= 50, "FY"].min()) if (pre["Cash & leverage pillar"] >= 50).any() else None
        r19 = d[d["FY"] == 2019].iloc[0]
        ui.callout(f"<b>What the tool would have said.</b> The Cash & leverage pillar was {r19['Cash & leverage pillar']:.1f} in FY2019 against a Nifty 50 median of {med:.1f}"
                   + (f" and was already at or above 50 from FY{first}, two years before the event" if first and first <= 2017 else "")
                   + f". Debt / equity was {r19['Debt / equity']:.2f}, debt / EBITDA {r19['Debt / EBITDA']:.1f} and interest cover {r19['Interest cover']:.2f}.", "ok")
        st.markdown("**What it would not have said:** why the debt was there, and how much sat outside the consolidated accounts. Profit and operating cash flow looked healthy "
                    "(CFO / net income above 2), so the earnings-quality tests alone would have been reassuring. The warning was leverage, not manipulation.")
    elif name.startswith("Kore"):
        r24, r25 = d[d["FY"] == 2024].iloc[0], d[d["FY"] == 2025].iloc[0]
        ui.callout(f"<b>What the tool would have said.</b> Revenue went from ₹{d.iloc[0]['Revenue']:.0f} crore (FY2022) to ₹{r25['Revenue']:.0f} crore (FY2025). "
                   f"Operating cash flow lagged: CFO / net income was {r24['CFO / net income']:.2f} in FY2024 (flag) and {r25['CFO / net income']:.2f} in FY2025 (flag). "
                   f"Debtor days stayed at {int(d['Debtor days'].iloc[1:].min())} to {int(d['Debtor days'].max())}, far above the {int(d.iloc[0]['Debtor days'])} of FY2022. "
                   "This is the 'cash flow vs revenue' and 'debtor days' pattern from your slides.", "ok")
        st.markdown("**What it would not have said:** whether the customers and subsidiaries exist. Balance-sheet leverage was low throughout, so the Cash & leverage pillar stays "
                    "low; only the cash-conversion and receivables tests speak. Customer concentration, GST filings and bank trail need documents the statements do not contain.")
    else:
        r = d[d["FY"] == 2025].iloc[0]
        ui.callout(f"<b>What the tool would have said.</b> In FY2025 total assets jumped {r['Asset growth']:.0%} to ₹{r['Total assets']:,.0f} crore from ₹{d.iloc[3]['Total assets']:.1f} crore, "
                   f"debt appeared from nil (₹{r['Debt']:,.0f} crore against equity of ₹{r['Equity']:.1f} crore, debt / equity {r['Debt / equity']:,.0f}), and "
                   f"receivables were {r['Receivables / assets']:.0%} of assets. Any leverage or asset-growth test fires.", "ok")
        st.markdown("**What it would not have said:** that the money was recycled. Round-tripping produces a balance sheet that looks like genuine borrowing and genuine equity. "
                    "The slide's lesson stands: the red flag is the **quality of funding**, found through source of funds, bank trail and related parties, not through ratios.")



def loan_to_equity():
    st.markdown("**Why it matters.** Converting debt to equity can make a highly leveraged company look strong overnight, without one extra rupee of operating profit. "
                "Defaults below are the figures from your slides (₹ crore).")
    a = st.columns(4)
    debt = a[0].number_input("Debt", value=1000.0, step=50.0)
    eq = a[1].number_input("Equity", value=100.0, step=50.0)
    ebit = a[2].number_input("EBIT", value=120.0, step=10.0)
    intr = a[3].number_input("Interest", value=80.0, step=5.0)
    b = st.columns(3)
    assets = b[0].number_input("Total assets", value=1100.0, step=50.0)
    conv = b[1].number_input("Debt converted to equity", value=840.0, step=50.0, max_value=float(debt))
    intr2 = b[2].number_input("Interest after conversion", value=13.0, step=1.0)
    if eq > 0 and intr > 0 and assets > 0:
        t = cases.conversion_test(debt, eq, ebit, intr, assets, conv, intr2)
        st.dataframe(t.style.format({"Before conversion": "{:,.2f}", "After conversion": "{:,.2f}"}), hide_index=True, width="stretch", height=ui.table_height(len(t)))
        ui.callout("Every ratio improves while EBIT is unchanged. Before trusting the better ratios, ask <b>where the original debt came from</b>: "
                   "who lent it, whether the money was real, and whether the lenders are related parties.", "warn")




def page_backtest():
    ui.header("Backtest on real failures", "Did the tests raise a hand before the collapse or fraud came out? Scores are computed year by year, using only the statements available at the time.")
    CR = _case_results()
    if not CR:
        st.error("The backtest case files were not found. Upload casebook_data.py with the other files.")
        return
    t1, t2, t3, t4 = st.tabs(["Scoreboard", "Case detail", "Course cases (partial data)", "Loan-to-equity test"])
    with t1:
        scoreboard(CR)
    with t2:
        case_detail(CR)
    with t3:
        partial_cases()
    with t4:
        loan_to_equity()


def refresh_controls():
    st.markdown(f"Current source: **{M['source']}**. A refresh downloads the latest annual statements (up to four years) for all 50 companies from Yahoo Finance "
                "and re-scores everything. It takes a few minutes. If too many companies fail, nothing is overwritten.")
    c = st.columns(2)
    if c[0].button("Refresh Nifty 50 from Yahoo Finance", type="primary"):
        bar = st.progress(0.0, text="Starting ...")
        try:
            _, info = yahoo_data.fetch_universe(M["uni"], M["sector_of"], progress=lambda i, n, t: bar.progress(i / n, text=f"{i}/{n}: {t}"))
            st.cache_resource.clear()
            st.success(f"Downloaded {info['n_ok']} of {info['n_total']} companies" + (f"; failed: {', '.join(f['ticker'] for f in info['failed'])}" if info["failed"] else "") + ". Reloading ...")
            st.rerun()
        except RuntimeError as e:
            bar.empty(); st.error(str(e))
        except Exception as e:
            bar.empty(); st.error(f"Could not reach Yahoo Finance: {e}")
    if yahoo_data.load_cache() and c[1].button("Go back to the bundled data"):
        yahoo_data.clear_cache(); st.cache_resource.clear(); st.rerun()


def page_about():
    ui.header("About this tool", "How the score is built, how AI is used and checked, and what the data can and cannot tell you.")
    t1, t2, t3 = st.tabs(["Method", "Data and sources", "Limits"])
    SC = M["sc"]
    with t1:
        w = engine.PILLARS
        st.markdown(f"""
1. **Fourteen signals** (sixteen for US-dollar companies, which add Ohlson and Fulmer) from the latest complete fiscal year: five distress models, four earnings-quality tests, five cash and leverage tests.
2. Each gets a **verdict** from its published cut-off: clear (0), watch or grey (0.5), flag or distress (1).
3. Verdicts average into **three pillars** (0–100). A pillar counts only if enough of its signals could be computed.
4. Pillars combine with weights **{', '.join(f'{k} {int(v * 100)}%' for k, v in w.items())}**, re-normalised over the pillars available.
5. **Monitor** below {engine.BAND_AMBER:.0f}, **Watchlist** from {engine.BAND_AMBER:.0f}, **Investigate** from {engine.BAND_RED:.0f}.
""")
        ex = SC.iloc[0]
        parts = " + ".join(f"{ex[c]:.1f} × {w[n]}" for c, n in [("Distress pillar", "Distress"), ("Earnings quality pillar", "Earnings quality"),
                                                                  ("Cash & leverage pillar", "Cash & leverage")] if pd.notna(ex[c]))
        ui.callout(f"<b>Worked example, {ui.esc(ex['Company'])}:</b> {parts} = <b>{ex['EWS']:.1f}</b> → {STATUS_TXT[ex['Status']]}")
        rows = [{"Signal": n, "Pillar": p, "Rule": r} for lst, p in [(engine.DISTRESS_MODELS, "Distress"), (engine.QUALITY_TESTS, "Earnings quality"),
                                                                      (engine.CASH_RULES, "Cash & leverage")] for n, r in lst]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=ui.table_height(len(rows)),
                     column_config={"Rule": st.column_config.TextColumn(width="large")})
        st.markdown("#### Judgement calls to disclose")
        st.markdown("""
- **Published formulas only.** Altman Z′ and Z″ (Z″ without the optional 3.25 emerging-market constant), Zmijewski, Springate, Grover, Beneish (8 variables), Piotroski and Sloan use their published coefficients and cut-offs. Open any company's *Signals → Model workings* to see every input.
- **Ohlson and Fulmer run for US-dollar companies only.** Their size terms need the US GNP price index (1968 = 100) and dollar-thousand totals, so a rupee version would be an adaptation, not the real formula. Indian companies are scored on 14 signals, US companies on 16.
- **Montier C-Score uses his six published tests**, flagged at 4 or more. The one operational choice: he gives no number for "high total-asset growth", so it is flagged when assets grew faster than sales. About half of the Nifty 50 scores 4 or more, so this test separates poorly on large, acquisitive companies.
- **Zmijewski's liquidity term is tiny** (0.004 × current ratio); sources differ on its sign, which does not change any verdict.
- **Cash and leverage rules** (CFO ÷ net income, debt ÷ equity, interest cover, debt ÷ EBITDA, current ratio) are common credit thresholds set by the analyst, not model outputs.
- **Piotroski measures change, not level.** A strong, stable company can score low if margins or turnover did not improve.
- **Structural leverage looks like distress** (utilities, telecoms, airlines), which is why model conflict is shown and sector context is given.
- **Original Altman Z and Kaplan-Zingales** need market prices at each year end and are not computed.
- **A screen, not a predictor.** See the Backtest page for how the score behaved on real cases.
""")
    with t2:
        st.markdown("""
**Where the numbers come from**
- **Nifty 50:** the bundled workbook of audited annual statements (up to FY2026).
- **Any other company:** Yahoo Finance annual statements, up to four years. Indian (₹) and US ($) reporters are scored; other currencies are refused.
- **Excel template:** your own figures, checked before scoring (balance sheet balances, units consistent, EBIT reconciles).
- **Backtest cases:** statements as originally reported, taken from filings and annual reports; the sources are listed on each case.

**Notes** are generated by rules from the scores. No AI model is called and no key is needed.

**US companies** also get two extra distress models, Ohlson O-score and Fulmer H-score, because both were fitted on US firms and need US inputs
(Ohlson: assets deflated by the US GNP price index, 1968 = 100; Fulmer: US-dollar thousands). Indian companies do not get them.
""")
    with t3:
        st.markdown("""
- **Yahoo Finance is unofficial.** Some lines are missing and it can rate-limit. A missing line is never filled in; for US companies a missing goodwill line is read as zero (flagged on the Data & checks tab).
- **Banks, insurers and NBFCs are not scored.** Manufacturing-style distress models do not describe a lender.
- **Ohlson and Fulmer were fitted on 1960s–80s US industrial firms.** Their cut-offs are weak on modern technology and service companies. Fulmer needs positive EBIT, interest and equity (it takes logs), so it is blank for loss-making firms.
- **Only the latest complete year is scored**, with the prior year for the year-on-year tests. History uses only data available at each date.
- **Original Altman Z and Kaplan-Zingales** need market prices at each year end and are not computed.
- **Backtest limits.** Cases were chosen after the outcome, so there is no false-positive rate. Statements that were themselves fabricated (Satyam) cannot be caught by ratios computed from them.
- **A screen, not a predictor, and not a credit rating.** It says where to look first.
""")


# --------------------------------------------------------------------------- #
PG_COMPANY = st.Page(page_company, title="Company", icon="🔎", url_path="company", default=True)
PG_PORTFOLIO = st.Page(page_portfolio, title="Portfolio", icon="📋", url_path="portfolio")
PG_MARKET = st.Page(page_market, title="Market", icon="📈", url_path="market")
PG_BACKTEST = st.Page(page_backtest, title="Backtest", icon="🧪", url_path="backtest")
PG_ABOUT = st.Page(page_about, title="About", icon="ℹ️", url_path="about")
st.navigation([PG_COMPANY, PG_PORTFOLIO, PG_MARKET, PG_BACKTEST, PG_ABOUT], position="top").run()
