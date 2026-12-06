"""ui.py - look and feel: stylesheet and small HTML components (no data logic here)."""
from __future__ import annotations

import html

import streamlit as st

RED, AMBER, GREEN, BLUE = "#e5484d", "#e0a100", "#2fb457", "#3b8eea"
# Colours are chosen to read on both light and dark themes: text inherits the theme colour,
# tones are mid-brightness, and every surface is a translucent grey so it adapts to the background.
TONE = {  # status -> (accent colour, glyph)
    "Investigate": (RED, "◆"), "Watchlist": (AMBER, "▲"), "Monitor": (GREEN, "✓"), "neutral": ("inherit", ""),
}
RGB = {RED: "229,72,77", AMBER: "224,161,0", GREEN: "47,180,87", BLUE: "59,142,234"}
LINE = "rgba(128,128,128,.30)"
SURF = "rgba(128,128,128,.07)"

CSS = f"""
<style>
.block-container{{padding-top:2.2rem;padding-bottom:3rem;max-width:1180px}}
h1{{font-size:2rem!important;font-weight:700!important;letter-spacing:-.01em}}
h3{{font-size:1.15rem!important;font-weight:650!important;margin-top:.4rem}}
.muted{{opacity:.68}}
.sub{{opacity:.72;font-size:1.02rem;margin:-.2rem 0 1.4rem 0;max-width:46rem;line-height:1.5}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:.2rem 0 1.6rem 0}}
.kpi{{border:1px solid {LINE};border-radius:14px;padding:16px 18px;background:{SURF}}}
.kpi .l{{font-size:.78rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;opacity:.7}}
.kpi .v{{font-size:2.3rem;font-weight:700;line-height:1.15;margin-top:4px}}
.kpi .s{{font-size:.84rem;opacity:.68;margin-top:2px}}
.pill{{display:inline-block;border-radius:999px;padding:3px 12px;font-size:.88rem;font-weight:650;white-space:nowrap;border:1px solid}}
.hero{{display:flex;flex-wrap:wrap;gap:14px;align-items:stretch;margin:.4rem 0 1rem 0}}
.hero .id{{flex:3 1 280px;border:1px solid {LINE};border-radius:14px;padding:16px 20px;background:{SURF}}}
.hero .id .n{{font-size:1.5rem;font-weight:700;line-height:1.2}}
.hero .id .m{{opacity:.7;font-size:.92rem;margin-top:4px}}
.hero .box{{flex:1 1 130px;border:1px solid {LINE};border-radius:14px;padding:14px 18px;background:{SURF}}}
.hero .box .l{{font-size:.74rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;opacity:.7}}
.hero .box .v{{font-size:1.9rem;font-weight:700;line-height:1.25}}
.hero .box .v.t{{font-size:1.5rem;padding-top:6px}}
.hero .box .v small{{font-size:.9rem;font-weight:500;opacity:.7}}
.hero .box .s{{opacity:.68;font-size:.82rem}}
.callout{{border-left:4px solid {BLUE};background:rgba({RGB[BLUE]},.12);border-radius:8px;padding:12px 16px;margin:.2rem 0 1rem 0;line-height:1.5}}
.callout.warn{{border-color:{AMBER};background:rgba({RGB[AMBER]},.14)}}
.callout.bad{{border-color:{RED};background:rgba({RGB[RED]},.13)}}
.callout.ok{{border-color:{GREEN};background:rgba({RGB[GREEN]},.13)}}
.chips{{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px;margin:.2rem 0 1rem 0}}
.chip{{border:1px solid {LINE};border-radius:10px;padding:8px 12px;background:{SURF};font-size:.9rem;line-height:1.35}}
.chip b{{display:block}}
.chip span{{opacity:.68;font-size:.82rem}}
.empty{{border:1px dashed {LINE};border-radius:14px;padding:34px 24px;text-align:center;opacity:.75;background:{SURF};margin-bottom:1rem}}
.eq{{border:1px solid {LINE};border-radius:10px;padding:10px 14px;background:{SURF};font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.92rem;margin:.3rem 0 .8rem 0;overflow-x:auto}}
div[data-testid="stTabs"] button{{font-size:.98rem;font-weight:600}}
div[data-testid="stVerticalBlockBorderWrapper"]{{border-radius:14px}}
.st-key-finder{{border:1px solid {LINE};border-radius:16px;padding:18px 20px 10px 20px;background:{SURF};margin-bottom:1.4rem}}
@media (max-width:760px){{.kpis{{grid-template-columns:repeat(2,1fr)}} h1{{font-size:1.6rem!important}}}}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def header(title: str, sub: str = ""):
    st.title(title)
    if sub:
        st.markdown(f'<div class="sub">{esc(sub)}</div>', unsafe_allow_html=True)


def pill(status: str | None, text: str | None = None) -> str:
    col, glyph = TONE.get(status or "neutral", TONE["neutral"])
    label = text or status or "Not scored"
    rgb = RGB.get(col, "128,128,128")
    return f'<span class="pill" style="border-color:{col if col != "inherit" else LINE};background:rgba({rgb},.16)"><span style="color:{col}">{glyph}</span> {esc(label)}</span>'.replace("  ", " ")


def kpis(items):
    """items: [(label, value, sub, status-for-colour or None)]"""
    out = []
    for lab, val, sub, tone in items:
        col = TONE[tone][0] if tone in TONE else "inherit"
        out.append(f'<div class="kpi"><div class="l">{esc(lab)}</div><div class="v" style="color:{col}">{esc(val)}</div>'
                   f'<div class="s">{esc(sub)}</div></div>')
    st.markdown('<div class="kpis">' + "".join(out) + "</div>", unsafe_allow_html=True)


def hero(name, meta, score, status, confidence, delta_txt):
    sc = "—" if score is None else f"{score:.1f}"
    st.markdown(
        '<div class="hero">'
        f'<div class="id"><div class="n">{esc(name)}</div><div class="m">{esc(meta)}</div></div>'
        f'<div class="box"><div class="l">Early-warning score</div><div class="v">{sc}<small> /100</small></div>'
        f'<div class="s">{esc(delta_txt)}</div></div>'
        f'<div class="box"><div class="l">Status</div><div class="v" style="padding-top:6px">{pill(status)}</div></div>'
        f'<div class="box"><div class="l">Data confidence</div><div class="v t">{esc(confidence)}</div></div>'
        "</div>", unsafe_allow_html=True)


def callout(text: str, kind: str = "info"):
    st.markdown(f'<div class="callout {"" if kind == "info" else kind}">{text}</div>', unsafe_allow_html=True)


def chips(items):
    """items: [(title, subtitle)]"""
    st.markdown('<div class="chips">' + "".join(f'<div class="chip"><b>{esc(a)}</b><span>{esc(b)}</span></div>' for a, b in items) + "</div>",
                unsafe_allow_html=True)


def empty(text: str):
    st.markdown(f'<div class="empty">{esc(text)}</div>', unsafe_allow_html=True)


def table_height(n_rows: int, row: int = 35, extra: int = 3) -> int:
    """Exact height so a dataframe shows every row with no inner scrollbar."""
    return row * (n_rows + 1) + extra
