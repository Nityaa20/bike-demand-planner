"""Bike-Share Demand Planner — Streamlit app.   Run:  streamlit run app.py"""
from __future__ import annotations

import calendar as _cal
import datetime as _dt
import html as _html
import inspect
import json
import re
import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bikeplan import config as C
from bikeplan.explain import GROUP_LABEL, hour_label, n_fmt
from bikeplan.service import MODEL_INFO, PlannerService

st.set_page_config(page_title="Bike-Share Demand Planner", page_icon="🚲", layout="wide",
                   initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ design tokens
TEAL, INK, MUTED, LINE, GRID = "#4338ca", "#0f172a", "#64748b", "#cbd5e1", "#eef2f6"
AMBER = "#f59e0b"
FONT = "Plus Jakarta Sans, Segoe UI, system-ui, sans-serif"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
:root { color-scheme: light only; }
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background:#ffffff !important; color:__INK__; font-family:'Plus Jakarta Sans','Segoe UI',system-ui,sans-serif; }
[data-testid="stHeader"] { background:#ffffff !important; height:2.6rem; }
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"] { display:none; }
/* the fixed Streamlit header is ~3.75rem tall: keep the page title clear of it */
.block-container { padding:4.4rem 2.4rem 3.5rem !important; max-width:1320px; }
h1,h2,h3,h4,h5 { font-family:'Plus Jakarta Sans',sans-serif; letter-spacing:-.01em; color:__INK__; }
#MainMenu, footer { visibility:hidden; }
p, li { line-height:1.6; }
[data-testid="stCaptionContainer"] p { font-size:.92rem !important; color:__MUTED__; }

/* ---------- never let text be cut: wrap everything long ---------- */
.card, .blk, .rank, .step, .reason, .note, .story, .vbox, .why, .tbl td, .tbl th { overflow-wrap:anywhere; word-break:normal; min-width:0; }
[data-testid="stWidgetLabel"] p, [data-testid="stMetricLabel"] p, [data-testid="stExpander"] summary p {
  white-space:normal !important; overflow:visible !important; text-overflow:clip !important; }
[data-testid="stMetricValue"], [data-testid="stMetricDelta"] { overflow:visible !important; text-overflow:clip !important; white-space:normal !important; }
[data-testid="stMetricValue"] { font-size:1.9rem !important; }
div[role="radiogroup"] { flex-wrap:wrap; gap:6px 20px; }
div[role="radiogroup"] label { white-space:nowrap; }

/* ---------- brand ---------- */
.brand { display:flex; align-items:center; gap:14px; flex-wrap:wrap; margin-bottom:.4rem; }
.brand .logo { background:__TEAL__; color:#fff; border-radius:14px; width:50px; height:50px; display:flex; align-items:center; justify-content:center; font-size:26px; flex-shrink:0; }
.brand .txt { flex:1 1 320px; min-width:0; }
.brand .t { font-size:1.7rem; font-weight:800; line-height:1.2; }
.brand .s { color:__MUTED__; font-size:1rem; margin-top:2px; }
.brand .chip { border:1px solid __LINE__; background:#f8fafc; color:#334155; border-radius:99px; padding:7px 16px; font-size:.88rem; font-weight:600; white-space:nowrap; }

/* ---------- main tabs: large, easy to read ---------- */
div[data-baseweb="tab-list"] { gap:6px; border-bottom:1px solid __LINE__; overflow-x:auto; }
button[role="tab"] { height:auto !important; padding:15px 26px !important; white-space:nowrap !important; border-radius:12px 12px 0 0 !important; }
button[role="tab"] p { font-size:1.15rem !important; font-weight:700 !important; line-height:1.3 !important; margin:0; }
button[role="tab"][aria-selected="true"] { background:#eef2ff !important; }
button[role="tab"][aria-selected="true"] p { color:__TEAL__ !important; }
/* nested tabs (inside "Compare models") */
[data-testid="stTabs"] [data-testid="stTabs"] button[role="tab"] { padding:12px 22px !important; }
[data-testid="stTabs"] [data-testid="stTabs"] button[role="tab"] p { font-size:1.05rem !important; }

/* ---------- section headings ---------- */
.sec { margin:26px 0 10px; }
.sec .sec-t { font-size:1.2rem; font-weight:800; line-height:1.3; }
.sec .sec-s { color:__MUTED__; font-size:.95rem; margin-top:2px; }
.pg { margin:6px 0 4px; }
.pg .pg-t { font-size:1.55rem; font-weight:800; line-height:1.25; }
.pg .pg-s { color:__MUTED__; font-size:1rem; margin-top:3px; max-width:900px; }

/* ---------- cards ---------- */
.card { border:1px solid __LINE__; border-radius:16px; padding:18px 20px; background:#fff; }
.card .k { font-size:.8rem; font-weight:700; letter-spacing:.07em; text-transform:uppercase; color:__MUTED__; }
.card .v { font-size:2.2rem; font-weight:800; line-height:1.15; margin-top:6px; }
.card .n { font-size:.93rem; color:__MUTED__; margin-top:4px; line-height:1.5; }
.grid4 { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:16px; margin:14px 0 8px; }
.grid3 { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:18px; margin:10px 0 8px; }
.grid2 { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; margin:10px 0 8px; }

.pill { display:inline-block; padding:4px 14px; border-radius:99px; font-size:.85rem; font-weight:700; white-space:nowrap; }
.pill.High { background:#dcfce7; color:#166534; } .pill.Medium { background:#fef3c7; color:#92400e; } .pill.Low { background:#fee2e2; color:#991b1b; }

.blk { border:1px solid __LINE__; border-radius:16px; padding:16px 18px; background:#fff; }
.blk .h { font-weight:800; font-size:1.08rem; display:flex; flex-wrap:wrap; gap:2px 8px; align-items:baseline; }
.blk .r { color:__MUTED__; font-size:.88rem; font-weight:600; }
.blk .bar2 { height:9px; border-radius:6px; background:#eef2f6; margin:12px 0 10px; overflow:hidden; }
.blk .bar2 i { display:block; height:100%; border-radius:6px; }
.blk .x { font-size:.96rem; line-height:1.65; }

.ranks { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin-bottom:10px; }
.rank { border:1px solid __LINE__; border-radius:14px; padding:12px 10px; text-align:center; background:linear-gradient(180deg,#fff7ed,#fff); }
.rank .m { font-size:1.5rem; } .rank .hh { font-weight:800; font-size:1.2rem; }
.rank .vv { font-weight:800; font-size:1.7rem; color:__TEAL__; line-height:1.15; }
.rank .n { font-size:.85rem; color:__MUTED__; }

.note { border-left:5px solid __TEAL__; background:#eef2ff; border-radius:10px; padding:14px 18px; margin:6px 0; font-size:1rem; }
.rel-High { border-left-color:#16a34a; background:#f0fdf4; } .rel-Medium { border-left-color:#d97706; background:#fffbeb; } .rel-Low { border-left-color:#dc2626; background:#fef2f2; }
.story { border:1px solid #c7d2fe; background:linear-gradient(135deg,#eef2ff,#fff); border-radius:18px; padding:20px 24px; margin:8px 0 16px; }
.story .k { font-size:.8rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:__TEAL__; }
.story .s1 { font-size:1.4rem; font-weight:700; margin:6px 0 4px; line-height:1.4; }
.step { display:flex; gap:14px; align-items:flex-start; border:1px solid __LINE__; border-radius:12px; padding:12px 16px; margin-bottom:10px; background:#fff; font-size:1rem; line-height:1.55; }
.step .num { background:__TEAL__; color:#fff; border-radius:50%; min-width:26px; width:26px; height:26px; display:flex; align-items:center; justify-content:center; font-size:.82rem; font-weight:700; flex-shrink:0; margin-top:1px; }
.reason { border:1px solid __LINE__; border-left-width:5px; border-radius:12px; padding:12px 16px; margin-bottom:10px; background:#fff; font-size:1rem; line-height:1.55; }
.reason.up { border-left-color:#16a34a; } .reason.dn { border-left-color:#dc2626; }

/* ---------- peak-hour cards (Why this forecast) ---------- */
.pk { border:1px solid __LINE__; border-top:5px solid __TEAL__; border-radius:16px; padding:18px 20px; background:#fff; overflow-wrap:anywhere; min-width:0; }
.pk-top { display:flex; align-items:center; gap:12px; }
.pk-rank { background:__TEAL__; color:#fff; border-radius:99px; padding:3px 12px; font-size:.85rem; font-weight:800; }
.pk-hour { font-size:1.9rem; font-weight:800; line-height:1.1; }
.pk-val { font-size:1.6rem; font-weight:800; color:__TEAL__; margin-top:10px; line-height:1.2; }
.pk-val span { font-size:.92rem; font-weight:600; color:__MUTED__; }
.pk-sub { color:__MUTED__; font-size:.92rem; margin:2px 0 12px; }
.pk-txt { font-size:.97rem; line-height:1.55; padding-top:12px; border-top:1px solid #edf0f5; margin-bottom:8px; color:#334155; }
.pk-r { font-size:.97rem; line-height:1.55; margin-top:6px; }

/* ---------- model validation boxes ---------- */
.vbox { border:1px solid __LINE__; border-radius:18px; padding:20px 22px 12px; background:#fff; }
.vbox.sel { border-color:__TEAL__; background:linear-gradient(180deg,#f5f7ff,#ffffff 60%); box-shadow:0 6px 22px rgba(67,56,202,.10); }
.vb-head { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px 12px; margin-bottom:6px; }
.vb-name { font-size:1.2rem; font-weight:800; line-height:1.3; }
.tag { display:inline-block; border-radius:99px; padding:4px 12px; font-size:.78rem; font-weight:700; letter-spacing:.03em; white-space:nowrap; }
.tag.sel { background:__TEAL__; color:#fff; } .tag.cmp { background:#fef3c7; color:#92400e; } .tag.ref { background:#e2e8f0; color:#334155; }
.vb-row { display:grid; grid-template-columns:minmax(0,1fr) auto; gap:14px; align-items:center; padding:13px 0; border-top:1px solid #edf0f5; }
.vb-l { color:#475569; font-size:.95rem; line-height:1.4; }
.vb-v { font-size:1.15rem; font-weight:800; text-align:right; white-space:nowrap; display:flex; align-items:center; justify-content:flex-end; gap:8px; }
.vb-v.dim { color:__MUTED__; font-weight:600; }
.best { background:#dcfce7; color:#166534; border-radius:99px; padding:2px 9px; font-size:.7rem; font-weight:800; letter-spacing:.04em; text-transform:uppercase; }
.legend-line { color:#475569; font-size:.95rem; margin:10px 2px 0; }

/* ---------- why-selected cards ---------- */
.why { border:1px solid __LINE__; border-radius:16px; padding:18px 22px; background:#fff; display:flex; gap:16px; align-items:flex-start; }
.why .ic { font-size:1.5rem; width:46px; height:46px; border-radius:12px; background:#eef2ff; display:flex; align-items:center; justify-content:center; flex-shrink:0; }
.why.warn .ic { background:#fef3c7; }
.why .wt { font-size:1.05rem; font-weight:800; margin-bottom:3px; }
.why .wb { color:#334155; font-size:.98rem; line-height:1.6; }
.verdict { border-radius:16px; background:__TEAL__; color:#fff; padding:18px 24px; display:flex; flex-wrap:wrap; gap:6px 24px; align-items:center; justify-content:space-between; margin:6px 0 14px; }
.verdict .vt { font-size:1.25rem; font-weight:800; line-height:1.35; }
.verdict .vs { color:#c7d2fe; font-size:.98rem; }

/* ---------- calendar (own buttons, laid out by CSS grid, so every colour and size is ours) ---------- */
.cal-block { text-align:center; margin:2px 0 4px; }
.cal-title { font-weight:800; font-size:.9rem; margin:2px 0 6px; color:__INK__; }
.cal-head { display:grid; grid-template-columns:repeat(7,minmax(0,1fr)); gap:3px; }
.cal-head span { font-size:.68rem; font-weight:700; color:__MUTED__; }
.cal-blank { height:26px; }
[class*="st-key-calgrid"] { display:grid !important; grid-template-columns:repeat(7,minmax(0,1fr)); gap:3px !important; width:100%; max-width:240px; }
[class*="st-key-calgrid"] > * { min-width:0 !important; width:auto !important; margin:0 !important; }
[class*="st-key-calgrid"] > *:has(.cal-block) { grid-column:1 / -1; }
[class*="st-key-calgrid"] .stButton button { min-height:26px !important; padding:0 !important; }
[class*="st-key-calgrid"] .stButton button p { font-size:.78rem !important; }
/* compact expander header for the date picker */
[class*="st-key-calbox"] div[data-testid="stExpander"] summary { padding:6px 12px !important; }
[class*="st-key-calbox"] div[data-testid="stExpander"] summary p { font-size:.88rem !important; }
.stButton button { background:#ffffff !important; border:1px solid #cbd5e1 !important; border-radius:9px !important; min-height:32px !important; padding:2px 6px !important; width:100%; line-height:1.2 !important; }
.stButton button p, .stButton button div, .stButton button span { color:__INK__ !important; font-weight:700 !important; font-size:.88rem !important; margin:0 !important; white-space:normal !important; }
.stButton button:hover:not(:disabled) { border-color:__TEAL__ !important; background:#eef2ff !important; }
.stButton button:disabled { opacity:.35 !important; background:#f1f5f9 !important; }
.stButton button[kind="primary"], .stButton button[data-testid="stBaseButton-primary"] { background:__TEAL__ !important; border-color:__TEAL__ !important; }
.stButton button[kind="primary"] p, .stButton button[kind="primary"] div, .stButton button[kind="primary"] span,
.stButton button[data-testid="stBaseButton-primary"] p, .stButton button[data-testid="stBaseButton-primary"] div { color:#ffffff !important; }
/* keep the compact size for calendar buttons (must come after the general .stButton rules) */
[class*="st-key-calgrid"] .stButton button { min-height:26px !important; padding:0 !important; }
[class*="st-key-calgrid"] .stButton button p { font-size:.78rem !important; }

/* ---------- tables (wrapping headers, nothing truncated, clear outlines) ---------- */
.tbl-wrap { overflow-x:auto; margin:10px 0 8px; background:#ffffff; }
table.tbl { border-collapse:separate; border-spacing:0; width:100%; font-size:.95rem; background:#ffffff; }
table.tbl th { background:#eef2f7; color:#0f172a; font-weight:700; text-align:left; padding:12px 16px; vertical-align:bottom; line-height:1.35;
               border-bottom:1.5px solid #94a3b8; border-right:1px solid #cbd5e1; }
table.tbl td { padding:12px 16px; vertical-align:top; line-height:1.45; color:#0f172a; border-bottom:1px solid #cbd5e1; border-right:1px solid #cbd5e1; }
table.tbl th:last-child, table.tbl td:last-child { border-right:none; }
table.tbl tr:last-child td { border-bottom:none; }
table.tbl td.num, table.tbl th.num { text-align:right; font-variant-numeric:tabular-nums; }
table.tbl td:first-child { font-weight:600; }
table.tbl tr.hl td { background:#eef2ff; }

div[data-testid="stExpander"] { border:1px solid __LINE__ !important; border-radius:14px !important; background:#fff; margin-bottom:10px; }
div[data-testid="stExpander"] summary p { font-size:1.02rem; font-weight:700; }

@media (max-width:1100px) { .grid4 { grid-template-columns:repeat(2,minmax(0,1fr)); } .grid3 { grid-template-columns:repeat(2,minmax(0,1fr)); } }
@media (max-width:760px)  { .grid4,.grid3,.grid2,.ranks { grid-template-columns:minmax(0,1fr); } .block-container { padding:4.2rem 1rem 3rem !important; }
                            button[role="tab"] { padding:12px 16px !important; } }

/* ================= theme-proof: readable even if the host app runs in dark mode / ignores config.toml ================= */
[data-testid="stMain"], [data-testid="stMainBlockContainer"], .main { background:#ffffff !important; }
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display:none !important; }
[data-testid="stMarkdownContainer"] :is(p, li, h1, h2, h3, h4, h5) { color:__INK__ !important; }
[data-testid="stCaptionContainer"] p { color:__MUTED__ !important; }
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label, [data-testid="stCheckbox"] label p,
[data-testid="stMetricLabel"] p, [data-testid="stMetricValue"] { color:__INK__ !important; opacity:1 !important; }

/* tabs */
button[role="tab"] p { color:#475569 !important; opacity:1 !important; }
button[role="tab"][aria-selected="true"] p { color:__TEAL__ !important; }
button[role="tab"]:focus, button[role="tab"]:focus-visible { outline:none !important; box-shadow:none !important; }
[data-baseweb="tab-highlight"] { background-color:__TEAL__ !important; height:3px !important; }
[data-baseweb="tab-border"] { background-color:__LINE__ !important; }

/* radio (forecasting model) */
div[role="radiogroup"] label, div[role="radiogroup"] label p, div[role="radiogroup"] label span { color:__INK__ !important; opacity:1 !important; }

/* dropdowns and text boxes: every inner layer white + dark text, so no dark layer can show through */
[data-baseweb="select"], [data-baseweb="select"] *, [data-baseweb="input"], [data-baseweb="input"] *, [data-baseweb="base-input"], [data-baseweb="base-input"] * {
  background-color:#ffffff !important; color:__INK__ !important; -webkit-text-fill-color:__INK__ !important; }
[data-baseweb="select"] > div, [data-baseweb="input"] { border:1px solid #cbd5e1 !important; border-radius:10px !important; }
[data-baseweb="select"] svg, [data-baseweb="input"] svg { fill:#475569 !important; color:#475569 !important; }

/* open dropdown lists (rendered in a popover outside the select box) */
html body div[data-baseweb="popover"], html body div[data-baseweb="popover"] *,
html body div[data-baseweb="menu"], html body div[data-baseweb="menu"] *,
html body ul[role="listbox"], html body ul[role="listbox"] *, html body li[role="option"], html body li[role="option"] *,
html body [data-testid="stSelectboxVirtualDropdown"], html body [data-testid="stSelectboxVirtualDropdown"] *,
html body [data-testid="stSelectbox"] [data-baseweb="select"], html body [data-testid="stSelectbox"] [data-baseweb="select"] * {
  background:#ffffff !important; background-color:#ffffff !important; background-image:none !important;
  color:__INK__ !important; -webkit-text-fill-color:__INK__ !important; opacity:1 !important; }
html body div[data-baseweb="popover"] { border:1px solid #cbd5e1 !important; border-radius:10px !important; box-shadow:0 8px 24px rgba(15,23,42,.12) !important; }
html body [data-testid="stSelectbox"] [data-baseweb="select"] > div { border:1px solid #cbd5e1 !important; border-radius:10px !important; }
html body [data-testid="stSelectbox"] svg { fill:#475569 !important; color:#475569 !important; }
html body li[role="option"]:hover, html body li[role="option"]:hover *,
html body li[role="option"][aria-selected="true"], html body li[role="option"][aria-selected="true"] * {
  background:#eef2ff !important; background-color:#eef2ff !important; }

/* sliders, expanders, alerts */
[data-testid="stSliderThumbValue"], [data-testid="stTickBarMin"], [data-testid="stTickBarMax"] { color:__INK__ !important; }
div[data-testid="stExpander"] details, div[data-testid="stExpander"] summary { background:#ffffff !important; color:__INK__ !important; }
div[data-testid="stExpander"] summary svg { fill:__INK__ !important; }
.alert { border-radius:12px; padding:14px 18px; margin:8px 0; font-size:1rem; line-height:1.6; overflow-wrap:anywhere; }
.alert .al-p { margin:0 0 8px; } .alert .al-p:last-child { margin-bottom:0; }
</style>
"""
for _k, _v in {"__INK__": INK, "__MUTED__": MUTED, "__LINE__": LINE, "__TEAL__": TEAL}.items():
    CSS = CSS.replace(_k, _v)
st.markdown(CSS, unsafe_allow_html=True)

ART = C.ART
if not (ART / "forecasts_test.csv").exists():
    st.markdown("<div style='border-left:5px solid #dc2626;background:#fef2f2;color:#7f1d1d;border-radius:12px;padding:14px 18px;font-size:1rem'>"
                "<b>Artifacts not found.</b> Make sure the <b>artifacts</b> and <b>data</b> folders are in the repository "
                "(or run <b>python run_all.py</b> once), then restart the app.</div>", unsafe_allow_html=True)
    st.stop()


@st.cache_resource(show_spinner="Loading data and models…")
def get_service():
    return PlannerService()


@st.cache_data(show_spinner=False)
def load_tables():
    f = pd.read_csv(ART / "forecasts_test.csv", parse_dates=["ts"], index_col="ts")
    comp = pd.read_csv(ART / "model_comparison.csv")
    comp["name"] = comp["name"].str.replace("LightGBM", "Gradient boosting model", regex=False)
    val = json.loads((ART / "explanation_validation.json").read_text()) if (ART / "explanation_validation.json").exists() else None
    tun = {}
    for p in sorted(ART.glob("tuning_*.csv")):
        t = pd.read_csv(p, keep_default_na=False)          # keep the literal value "None" (= use all history)
        t["value"] = t["value"].astype(str).replace({"None": "All history"})
        t["chosen"] = t["chosen"].astype(str).eq("True")
        for col in ("MAE", "RMSE", "seconds"):
            t[col] = pd.to_numeric(t[col])
        tun[p.stem.replace("tuning_", "")] = t
    return f, comp, val, tun


@st.cache_data(show_spinner="Explaining the forecast…")
def get_explanation(key: str, day: str):
    return get_service().explain(key, day)


S = get_service()
FC, COMP, VAL, TUN = load_tables()
g = COMP.set_index("key")
KEYS = ["lgbm", "baseline"]                       # only two selectable models
LABEL = {k: MODEL_INFO[k]["label"] for k in KEYS}
ALL3 = ["lgbm", "prophet", "baseline"]
NM = {"lgbm": "Gradient boosting", "prophet": "Prophet", "baseline": "Same hour last week"}
MC = {"lgbm": "#4338ca", "prophet": "#f59e0b", "baseline": "#94a3b8"}
hours = list(range(24))


# ------------------------------------------------------------------ small UI helpers
def esc(x) -> str:
    return _html.escape(str(x))


def wrap_lbl(label, width: int = 14) -> str:
    """Wrap a chart label onto several lines so neighbouring labels never collide."""
    return "<br>".join(textwrap.wrap(str(label), width)) or str(label)


def sec(title: str, sub: str | None = None):
    s = f"<div class='sec-s'>{sub}</div>" if sub else ""
    st.markdown(f"<div class='sec'><div class='sec-t'>{title}</div>{s}</div>", unsafe_allow_html=True)


def alert(kind: str, body_html: str):
    """Own alert box with fixed light colours (Streamlit's st.error/st.success follow the host theme and can be unreadable)."""
    bg, bd, fg = {"ok": ("#f0fdf4", "#16a34a", "#14532d"), "warn": ("#fffbeb", "#d97706", "#78350f"),
                  "bad": ("#fef2f2", "#dc2626", "#7f1d1d"), "info": ("#eef2ff", TEAL, "#1e1b4b")}[kind]
    st.markdown(f"<div class='alert' style='background:{bg};border-left:5px solid {bd};color:{fg}'>{body_html}</div>", unsafe_allow_html=True)


_BTN_KW = {"width": "stretch"} if "width" in inspect.signature(st.button).parameters else {"use_container_width": True}

EX_PLACEHOLDER = "Choose an example…"


def _set_day(key: str, d):
    st.session_state[key] = d
    if key == "day":                                   # calendar click -> reset the examples dropdown
        st.session_state["ex_pick"] = EX_PLACEHOLDER


def _grid(key: str):
    """A container carrying a CSS class (st-key-<key>) that the stylesheet turns into a grid."""
    try:
        return st.container(key=key)
    except TypeError:            # very old Streamlit: no key support, the buttons simply stack
        return st.container()


def calendar_pick(label: str, key: str, default):
    """Compact calendar-style date selection. Days outside the test period are greyed out."""
    st.session_state.setdefault(key, default)
    cur = st.session_state[key]
    t0, t1 = S.test_start.date(), S.last_day.date()
    with _grid(f"calbox_{key}"):
        with st.expander(f"📅 {label + ': ' if label else ''}{cur:%a %d %b %Y}"):
            with _grid(f"calgrid_{key}"):
                m = _dt.date(t0.year, t0.month, 1)
                while m <= t1:
                    st.markdown(f"<div class='cal-block'><div class='cal-title'>{m:%B %Y}</div><div class='cal-head'>"
                                + "".join(f"<span>{w}</span>" for w in ["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"]) + "</div></div>", unsafe_allow_html=True)
                    for _ in range((m.weekday() + 1) % 7):                      # blanks before the 1st (weeks start on Sunday)
                        st.markdown("<div class='cal-blank'></div>", unsafe_allow_html=True)
                    for n in range(1, _cal.monthrange(m.year, m.month)[1] + 1):
                        d_ = _dt.date(m.year, m.month, n)
                        st.button(str(n), key=f"{key}_{d_.isoformat()}", disabled=not (t0 <= d_ <= t1),
                                  type="primary" if d_ == cur else "secondary", on_click=_set_day, args=(key, d_), **_BTN_KW)
                    m = _dt.date(m.year + (m.month == 12), m.month % 12 + 1, 1)
    return st.session_state[key]


def page_title(title: str, sub: str | None = None):
    s = f"<div class='pg-s'>{sub}</div>" if sub else ""
    st.markdown(f"<div class='pg'><div class='pg-t'>{title}</div>{s}</div>", unsafe_allow_html=True)


_NUM = re.compile(r"^[+\-−]?\d[\d,]*(\.\d+)?(e[+\-]?\d+)?\s*%?$", re.I)


def html_table(df: pd.DataFrame, highlight_row: int | None = None, outer: bool = True):
    """Plain HTML table with a complete grid: every cell has its own outline. Headers and cells wrap (nothing is truncated).
    Borders are inline styles so no host theme can override them. (outer is kept for compatibility and ignored.)"""
    cells = [[str(v) for v in row] for row in df.itertuples(index=False, name=None)]
    num_col = [j > 0 and bool(cells) and all(_NUM.match(r[j].strip()) for r in cells) for j in range(len(df.columns))]
    BOX = "border:1px solid #64748b;"
    head = "".join(f"<th class='{'num' if num_col[j] else ''}' style='{BOX}background:#e8edf4;color:#0f172a;font-weight:700;padding:12px 16px;"
                   f"vertical-align:bottom;line-height:1.35;text-align:{'right' if num_col[j] else 'left'}'>{esc(c)}</th>" for j, c in enumerate(df.columns))
    body = ""
    for i, r in enumerate(cells):
        tds = "".join(f"<td class='{'num' if num_col[j] else ''}' style='{BOX}padding:12px 16px;vertical-align:top;line-height:1.45;color:#0f172a;"
                      f"background:{'#eef2ff' if i == highlight_row else '#ffffff'};text-align:{'right' if num_col[j] else 'left'};"
                      f"{'font-weight:600;' if j == 0 else ''}'>{esc(v)}</td>" for j, v in enumerate(r))
        body += f"<tr>{tds}</tr>"
    st.markdown(f"<div class='tbl-wrap' style='overflow-x:auto;margin:10px 0 8px'><table class='tbl' style='border-collapse:collapse;width:100%;font-size:.95rem;"
                f"background:#ffffff;border:1px solid #64748b'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>", unsafe_allow_html=True)


_PLOT_KW = {"width": "stretch"} if "width" in inspect.signature(st.plotly_chart).parameters else {"use_container_width": True}


def show(fig, key=None):
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False}, **_PLOT_KW)


def style_fig(fig, height, title=None, ytitle=None, hover=False, legend=True, legend_rows=1):
    """Consistent chart frame. Title (top), legend (just above the plot) and plot each get their own
    reserved band, so they can never overlap; axes auto-grow their margins for long tick labels."""
    top = 16 + (36 if title else 0) + ((28 * legend_rows + 8) if legend else 0)
    fig.update_layout(
        template="plotly_white", paper_bgcolor="#fff", plot_bgcolor="#fff", height=height,
        margin=dict(l=16, r=26, t=top, b=16), showlegend=legend,
        font=dict(family=FONT, size=14, color=INK),
        legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom", font=dict(size=13), bgcolor="rgba(255,255,255,0)"),
        title=dict(text=title, x=0, xanchor="left", y=1, yanchor="top", yref="container", font=dict(size=16)) if title else dict(text=""),
        hoverlabel=dict(font_size=13))
    if hover:
        fig.update_layout(hovermode="x unified")
    fig.update_xaxes(automargin=True, tickfont=dict(size=13))
    fig.update_yaxes(automargin=True, gridcolor=GRID, zeroline=False, tickfont=dict(size=13), title_standoff=12)
    if ytitle:
        fig.update_yaxes(title_text=ytitle)
    # value labels that sit outside a bar must never be clipped by the plot edge
    fig.update_traces(cliponaxis=False, selector=dict(type="bar"))
    return fig


def hour_axis(fig, step: int = 2):
    fig.update_xaxes(tickmode="array", tickvals=hours[::step], ticktext=[hour_label(h) for h in hours[::step]],
                     showgrid=False, tickangle=0, range=[-0.7, 23.7])
    return fig


def headroom(fig, top_value: float, factor: float = 1.22):
    fig.update_yaxes(range=[0, max(float(top_value), 1.0) * factor])
    return fig


EXAMPLES = [
    ("Normal weekday", "2012-12-12", "Wed 12 Dec"),
    ("Weekend day", "2012-12-16", "Sun 16 Dec"),
    ("Public holiday", "2012-12-25", "Tue 25 Dec"),
    ("Day before Christmas", "2012-12-24", "Mon 24 Dec"),
    ("Rain / wind day", "2012-12-10", "Mon 10 Dec"),
    ("A surprise day", "2012-12-22", "Sat 22 Dec: something the model could not see"),
]
EX_MAP = {f"{lbl} ({tip})": iso for lbl, iso, tip in EXAMPLES}


def _pick_example():
    v = st.session_state.get("ex_pick")
    if v in EX_MAP:
        st.session_state["day"] = pd.Timestamp(EX_MAP[v]).date()


if "day" not in st.session_state:
    st.session_state["day"] = pd.Timestamp("2012-12-12").date()


# ------------------------------------------------------------------ header + control bar
st.markdown("<div class='brand'><div class='logo'>🚲</div><div class='txt'><div class='t'>Bike-Share Demand Planner</div>"
            "<div class='s'>Tomorrow's bike demand, hour by hour — with reasons and a reliability check</div></div>"
            f"<div class='chip'>{len(FC) // 24}-day test period · {len(FC):,} hourly forecasts</div></div>", unsafe_allow_html=True)

with st.container(border=True):
    c_a, c_b, c_c = st.columns([1, 1.3, 1.5], gap="large")
    with c_a:
        st.markdown("<div class='card-k' style='font-size:.8rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:#64748b'>Day to forecast</div>",
                    unsafe_allow_html=True)
        calendar_pick("", "day", pd.Timestamp("2012-12-12").date())
    with c_b:
        st.markdown("<div class='card-k' style='font-size:.8rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:#64748b'>Quick examples</div>",
                    unsafe_allow_html=True)
        st.selectbox("Quick examples", [EX_PLACEHOLDER] + list(EX_MAP), key="ex_pick",
                     label_visibility="collapsed", on_change=_pick_example)
    with c_c:
        st.markdown("<div class='card-k' style='font-size:.8rem;font-weight:700;letter-spacing:.07em;text-transform:uppercase;color:#64748b'>Forecasting model</div>",
                    unsafe_allow_html=True)
        key = st.radio("Model", KEYS, format_func=lambda k: LABEL[k], horizontal=True, label_visibility="collapsed")

day = pd.Timestamp(st.session_state["day"])
out = get_explanation(key, str(day.date()))
yhat = np.array(out["forecast_hourly"])
actual = S.actuals(day)
lo, hi = np.array(out["band_lo"]), np.array(out["band_hi"])
rel = out["reliability"]
peaks = out["peaks"]
pk_hours = [p["hour"] for p in peaks]

# ---- shared numbers used by several tabs
model_sel = S.model_for(key, day)
X_day = S.E.day_rows(day).drop(columns="y")
R_typ = S.E.reference_rows(day).drop(columns="y", errors="ignore")
typ_curve = np.asarray(model_sel.predict(R_typ), float)
typ_total = float(typ_curve.sum())
vs_typ = (yhat.sum() / max(typ_total, 1) - 1) * 100
busiest = peaks[0]
word = {"High": "Normal conditions", "Medium": "Use some caution", "Low": "Lower reliability"}[rel["level"]]

tab_dash, tab_why, tab_cmp, tab_days, tab_val = st.tabs(
    ["📋 Today's briefing", "🔍 Why this forecast", "⚖️ Compare models", "🔁 Compare days", "🧪 Test the model"])

# =============================================================== BRIEFING
C_PRED, C_ACT, C_TYP, C_PEAK = "#4338ca", "#14b8a6", "#f59e0b", "#e11d48"
SHIFT_COL = {"Night": "#64748b", "Morning": "#f59e0b", "Midday": "#10b981", "Evening": "#e11d48"}

with tab_dash:
    # ---------- 1. reliability explanation
    flags = sorted(rel["flags"], key=lambda f: -f["severity"])
    flag_html = "".join(f"<li>{'🔴' if f['severity'] >= 2 else '🟠'} {f['text']}</li>" for f in flags) \
        or "<li>🟢 No unusual conditions found in the calendar, the weather forecast or recent demand.</li>"
    cal = S.calib.get(key, {}).get(rel["level"])
    cal_txt = (f"The shaded band on the chart is an 80% range calibrated on {cal['n']} past forecast hours of {rel['level'].lower()}-confidence days"
               f"{' (widened because few such days existed)' if cal['widened'] else ''}.") if cal else ""
    st.markdown(f"""<div class='note rel-{rel['level']}' style='padding:18px 22px;margin-top:14px'>
<div style='display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px;margin-bottom:8px'><span class='pill {rel["level"]}'>{rel["level"]} reliability</span>
<b style='font-size:1.1rem'>{word}</b></div>
<div style='margin-bottom:6px'>{rel['text']}</div>
<ul style='margin:6px 0 8px 18px;padding:0;line-height:1.7'>{flag_html}</ul>
<div style='color:{MUTED};font-size:.88rem'>{cal_txt}</div></div>""", unsafe_allow_html=True)

    # ---------- 2. four KPI cards
    sub = FC[f"yhat_{key}"]
    t_mae = float(np.mean(np.abs(FC["y"] - sub)))
    t_rmse = float(np.sqrt(np.mean((FC["y"] - sub) ** 2)))
    b_mae = float(np.mean(np.abs(FC["y"] - FC["yhat_baseline"])))
    b_rmse = float(np.sqrt(np.mean((FC["y"] - FC["yhat_baseline"]) ** 2)))
    diff = yhat.sum() - actual.sum()
    base_note = lambda v: "this is the baseline" if key == "baseline" else f"baseline {v:.1f}"
    st.markdown(f"""<div class='grid4'>
<div class='card' style='border-top:5px solid {C_PRED}'><div class='k'>Predicted</div><div class='v'>{yhat.sum():,.0f}</div>
<div class='n'>rentals for the day<br>{LABEL[key]}</div></div>
<div class='card' style='border-top:5px solid {C_ACT}'><div class='k'>Actual</div><div class='v'>{actual.sum():,.0f}</div>
<div class='n'>{diff:+,.0f} forecast error ({diff / max(actual.sum(), 1) * 100:+.0f}%)</div></div>
<div class='card' style='border-top:5px solid {C_TYP}'><div class='k'>MAE</div><div class='v'>{t_mae:.1f}</div>
<div class='n'>average hourly miss, 28-day test<br>{base_note(b_mae)}</div></div>
<div class='card' style='border-top:5px solid {C_PEAK}'><div class='k'>RMSE</div><div class='v'>{t_rmse:.1f}</div>
<div class='n'>big misses count extra, 28-day test<br>{base_note(b_rmse)}</div></div>
</div>""", unsafe_allow_html=True)

    # ---------- 3. hour-by-hour chart
    sec("Hour-by-hour forecast")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hours, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hours, y=lo, fill="tonexty", line=dict(width=0), fillcolor="rgba(67,56,202,0.12)", name="Likely range (80%)", hoverinfo="skip"))
    fig.add_trace(go.Bar(x=hours, y=actual, name="Actual", marker_color="rgba(20,184,166,0.55)"))
    fig.add_trace(go.Scatter(x=hours, y=typ_curve, name=f"Typical {out['weekday']}", mode="lines", line=dict(color=C_TYP, width=2.5, dash="dash")))
    fig.add_trace(go.Scatter(x=hours, y=yhat, mode="lines+markers", name="Predicted", line=dict(color=C_PRED, width=3.5, shape="spline"), marker=dict(size=6)))
    fig.add_trace(go.Scatter(x=pk_hours, y=[yhat[h] for h in pk_hours], mode="markers+text", text=[f"#{i + 1}" for i in range(len(pk_hours))],
                             textposition="top center", textfont=dict(size=13), cliponaxis=False,
                             marker=dict(size=15, color=C_PEAK, symbol="diamond", line=dict(color="#fff", width=2)), name="Top-3 peak hours"))
    style_fig(hour_axis(fig), 430, None, "Rentals per hour", hover=True, legend_rows=1)
    headroom(fig, max(hi.max(), actual.max(), yhat.max()), 1.18)
    show(fig)

    # ---------- 4. shift cards
    sec("Shift-by-shift outlook")
    shifts = [("Night", "🌙", "00–06", 0, 6), ("Morning", "🌅", "06–11", 6, 11), ("Midday", "☀️", "11–16", 11, 16), ("Evening", "🌆", "16–24", 16, 24)]
    tot = max(yhat.sum(), 1)
    sh = ""
    for nm, ic, rng, a, b in shifts:
        v = yhat[a:b].sum()
        pkh = a + int(np.argmax(yhat[a:b]))
        dv = (v / max(typ_curve[a:b].sum(), 1) - 1) * 100
        sh += (f"<div class='blk' style='border-top:5px solid {SHIFT_COL[nm]}'><div class='h'><span>{ic} {nm}</span><span class='r'>{rng} h</span></div>"
               f"<div class='bar2'><i style='width:{100 * v / tot:.0f}%;background:{SHIFT_COL[nm]}'></i></div>"
               f"<div class='x'><b>{v:,.0f}</b> rentals · {100 * v / tot:.0f}% of day<br>Busiest hour: {hour_label(pkh)} (~{yhat[pkh]:.0f})<br>"
               f"<span style='color:{MUTED}'>{dv:+.0f}% vs typical {out['weekday']}</span></div></div>")
    st.markdown(f"<div class='grid4'>{sh}</div>", unsafe_allow_html=True)

    # ---------- 5. top-3 peaks | operator plan
    left, right = st.columns([1.25, 1], gap="large")
    with left:
        sec("Top 3 peak hours")
        medals = ["🥇", "🥈", "🥉"]
        rc = "".join(f"<div class='rank'><div class='m'>{medals[i]}</div><div class='hh'>{p['hour_label']}</div>"
                     f"<div class='vv'>{p['forecast']:,.0f}</div><div class='n'>rentals expected</div></div>" for i, p in enumerate(peaks))
        st.markdown(f"<div class='ranks'>{rc}</div>", unsafe_allow_html=True)
        lab = [p["hour_label"] for p in peaks]
        pf = go.Figure()
        pf.add_trace(go.Bar(x=lab, y=[p["forecast"] for p in peaks], name="Expected", marker_color=C_PRED,
                            text=[f"{p['forecast']:.0f}" for p in peaks], textposition="outside"))
        pf.add_trace(go.Bar(x=lab, y=[p["typical"] for p in peaks], name=f"Typical {out['weekday']}", marker_color=C_TYP,
                            text=[f"{p['typical']:.0f}" for p in peaks], textposition="outside"))
        pf.add_trace(go.Bar(x=lab, y=[actual[p["hour"]] for p in peaks], name="Actual", marker_color=C_ACT,
                            text=[f"{actual[p['hour']]:.0f}" for p in peaks], textposition="outside"))
        pf.update_layout(barmode="group", bargap=0.3)
        style_fig(pf, 340, None, "Rentals in that hour", legend_rows=2)
        headroom(pf, max(max(p["forecast"], p["typical"], actual[p["hour"]]) for p in peaks), 1.25)
        show(pf)
    with right:
        sec("Operator action plan")
        steps = "".join(f"<div class='step'><span class='num'>{i + 1}</span><span>{l}</span></div>" for i, l in enumerate(out["recommendation"]["lines"]))
        st.markdown(steps, unsafe_allow_html=True)
        st.caption("Totals are city-wide; station-level needs cannot be derived from this dataset.")

    # ---------- 6. capacity check
    sec("Capacity check: will you run short of bikes?")
    with st.container(border=True):
        cap_default = int(round(float(np.percentile(yhat, 85)), -1))
        cap = st.slider("Bikes you can have ready per hour (your own assumption)", 0, int(max(hi.max() * 1.3, 100)), cap_default, step=10,
                        key=f"cap_{day.date()}_{key}")
        short_exp, short_hi = np.maximum(yhat - cap, 0), np.maximum(hi - cap, 0)
        risk_h = [h for h in hours if hi[h] > cap]
        exp_h = [h for h in hours if yhat[h] > cap]
        k1, k2 = st.columns([2, 1], gap="large")
        with k1:
            cf = go.Figure()
            cf.add_trace(go.Scatter(x=hours, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
            cf.add_trace(go.Scatter(x=hours, y=lo, fill="tonexty", line=dict(width=0), fillcolor="rgba(67,56,202,0.12)", name="Likely range (80%)", hoverinfo="skip"))
            cf.add_trace(go.Scatter(x=hours, y=yhat, name="Predicted", line=dict(color=C_PRED, width=3)))
            # capacity is a legend entry (not a floating annotation) so it can never sit on top of the curve
            cf.add_trace(go.Scatter(x=[-0.7, 23.7], y=[cap, cap], mode="lines", name=f"Your capacity ({cap} per hour)", line=dict(color="#dc2626", width=2.5, dash="dash")))
            for h in risk_h:
                cf.add_vrect(x0=h - .5, x1=h + .5, fillcolor="#fecaca", opacity=.45, line_width=0, layer="below")
            style_fig(hour_axis(cf, 3), 320, None, "Rentals per hour", legend_rows=2)
            headroom(cf, max(hi.max(), cap), 1.12)
            show(cf)
        with k2:
            if not risk_h:
                alert("ok", "<div class='al-p'><b>Comfortable.</b> Even the high end of the likely range stays within your capacity all day.</div>")
            else:
                parts = [f"<b>{len(exp_h)} hour(s) above capacity</b>"
                         + (f", worst at {hour_label(int(np.argmax(short_exp)))} (~{short_exp.max():.0f} short)" if exp_h else "") + ".",
                         f"<b>{len(risk_h)} hour(s) at risk</b> if demand lands at the high end (up to {short_hi.max():.0f} short).",
                         f"Unmet demand: ~{short_exp.sum():,.0f} expected, up to {short_hi.sum():,.0f} in the high case."]
                alert("bad" if exp_h else "warn", "".join(f"<div class='al-p'>{x}</div>" for x in parts))

# =============================================================== WHY
with tab_why:
    d = out["day"]
    page_title("Why does the model expect this?",
               f"Each factor is switched between today's value and a typical {out['weekday']}, and the selected model is re-run. "
               "Only information known at midnight is used.")
    st.markdown(f"<div class='story'><div class='k'>Headline</div><div class='s1'>{d['headline']}</div></div>", unsafe_allow_html=True)

    labels = ["Typical " + out["weekday"]] + [r["label"] for r in d["reasons"]]
    vals = [typ_total] + [r["effect"] for r in d["reasons"]]
    rest = float(yhat.sum()) - sum(vals)
    if abs(rest) >= 1:
        labels.append("Other small effects"); vals.append(rest)
    labels.append("Forecast")
    wf = go.Figure(go.Waterfall(x=[wrap_lbl(l, 15) for l in labels], y=vals + [0], measure=["absolute"] + ["relative"] * (len(vals) - 1) + ["total"],
                                text=[f"{v:+,.0f}" if i else f"{v:,.0f}" for i, v in enumerate(vals)] + [f"{yhat.sum():,.0f}"], textposition="outside",
                                textfont=dict(size=13), cliponaxis=False,
                                increasing=dict(marker=dict(color="#16a34a")), decreasing=dict(marker=dict(color="#dc2626")),
                                totals=dict(marker=dict(color=TEAL)), connector=dict(line=dict(color="#cbd5e1"))))
    lo_y = min(typ_total, yhat.sum()) * 0.6
    sec("From a typical day to this forecast")
    style_fig(wf, 430, None, "Rentals per day", legend=False)
    wf.update_xaxes(tickangle=0)
    wf.update_yaxes(range=[lo_y, max(typ_total, yhat.sum()) * 1.25])
    show(wf)
    st.caption("Green raises the forecast, red lowers it. The bars add up exactly to the final forecast.")

    c1, c2 = st.columns([1.25, 1], gap="large")
    with c1:
        sec("Reasons in plain words")
        if d["reasons"]:
            for r in d["reasons"]:
                st.markdown(f"<div class='reason {'up' if r['effect'] > 0 else 'dn'}'><b>{'▲' if r['effect'] > 0 else '▼'} {r['label']} "
                            f"({r['effect']:+,.0f})</b><br>{r['text']}</div>", unsafe_allow_html=True)
        else:
            st.markdown("Nothing stands out: the model sees an ordinary day.")
        if d["ignored_text"]:
            alert("info", f"<div class='al-p'>{esc(d['ignored_text'])}</div>")
    with c2:
        sec("Context")
        st.markdown(f"<div class='card'><div class='k'>Weather the model was given</div><div class='n' style='color:{INK};margin-top:8px;font-size:1rem'>{out['weather_summary']}</div></div>",
                    unsafe_allow_html=True)
        rw = d["recent_same_weekday_totals"]
        sec(f"Last {len(rw)} {out['weekday']}s vs this forecast", "Daily rental totals")
        xl = [f"{len(rw) - i} wk{'s' if len(rw) - i > 1 else ''}<br>ago" for i in range(len(rw))] + ["This<br>forecast"]
        yv = list(rw) + [yhat.sum()]
        rb = go.Figure(go.Bar(x=xl, y=yv, marker_color=["#cbd5e1"] * len(rw) + [TEAL], text=[f"{x:,.0f}" for x in yv], textposition="outside",
                              textfont=dict(size=13), width=0.6))
        style_fig(rb, 300, None, None, legend=False)
        rb.update_layout(margin=dict(l=10, r=10, t=14, b=16))
        rb.update_yaxes(visible=False, range=[0, max(yv) * 1.3])
        rb.update_xaxes(tickangle=0)
        show(rb)

    sec("Top-3 peak hours explained", "Each card names one exact hour and its exact forecast.")
    cols = st.columns(3, gap="large")
    for i, (col, p) in enumerate(zip(cols, peaks)):
        rs = "".join(f"<div class='pk-r'>{'🔺' if r['effect'] > 0 else '🔻'} {esc(r['text'])}</div>" for r in p["reasons"]) \
            or "<div class='pk-r'>Nothing beyond the normal weekday pattern.</div>"
        col.markdown(f"<div class='pk'><div class='pk-top'><span class='pk-rank'>#{i + 1}</span><span class='pk-hour'>{p['hour_label']}</span></div>"
                     f"<div class='pk-val'>{p['forecast']:,.0f}<span> rentals forecast</span></div>"
                     f"<div class='pk-sub'>Typical {out['weekday']} at this hour: {p['typical']:,.0f}</div>"
                     f"<div class='pk-txt'>{esc(p['rhythm_text'])}</div>{rs}</div>", unsafe_allow_html=True)

# =============================================================== COMPARISON
VB_ROLE = {"lgbm": ("Selected", "sel"), "prophet": ("Comparison only", "cmp"), "baseline": ("Baseline", "ref")}


def validation_boxes() -> str:
    """One box per model, identical rows, the best value in each row flagged."""
    rows = [
        ("Validation error (MAE)", "val_MAE", lambda v: f"{v:.1f}", False),
        ("Test error (MAE)", "test_MAE", lambda v: f"{v:.1f}", False),
        ("Test error (RMSE)", "test_RMSE", lambda v: f"{v:.1f}", False),
        ("MAE change vs baseline", "MAE_vs_baseline_pct", lambda v: f"{v:+.0f}%", True),
        ("RMSE change vs baseline", "RMSE_vs_baseline_pct", lambda v: f"{v:+.0f}%", True),
        ("Run time for 28 days", "runtime_s", lambda v: "<0.1 s" if v < 0.1 else f"{v:.1f} s", False),
    ]
    best = {}
    for label, col, _f, skip_base in rows:
        pool = {k: float(g.loc[k, col]) for k in ALL3 if not (skip_base and k == "baseline")}
        best[col] = min(pool, key=pool.get)
    boxes = ""
    for k in ALL3:
        role, cls = VB_ROLE[k]
        body = ""
        for label, col, f, skip_base in rows:
            if skip_base and k == "baseline":
                body += f"<div class='vb-row'><span class='vb-l'>{label}</span><span class='vb-v dim'>Reference</span></div>"
                continue
            tag = "<span class='best'>Best</span>" if best[col] == k else ""
            body += f"<div class='vb-row'><span class='vb-l'>{label}</span><span class='vb-v'>{tag}{f(float(g.loc[k, col]))}</span></div>"
        boxes += (f"<div class='vbox {'sel' if k == 'lgbm' else ''}' style='border-top:5px solid {MC[k]}'>"
                  f"<div class='vb-head'><span class='vb-name'>{NM[k]}</span><span class='tag {cls}'>{role}</span></div>{body}</div>")
    return f"<div class='grid3'>{boxes}</div>"


def why_selected() -> str:
    L, P, B = g.loc["lgbm"], g.loc["prophet"], g.loc["baseline"]
    cards = [
        ("🎯", "", "Most accurate",
         f"Test MAE <b>{L['test_MAE']:.1f}</b> and RMSE <b>{L['test_RMSE']:.1f}</b>, against {B['test_MAE']:.1f} / {B['test_RMSE']:.1f} for the baseline "
         f"and {P['test_MAE']:.1f} / {P['test_RMSE']:.1f} for Prophet."),
        ("⚡", "", "Fast enough to retrain weekly",
         f"All 28 days (4 retrainings) run in <b>{L['runtime_s']:.1f} s</b> on one CPU core, versus {P['runtime_s']:.0f} s for Prophet."),
        ("🔍", "", "Explainable",
         "A compact tree model built on calendar, recent-demand and weather-forecast inputs, so the explanation engine can probe it in milliseconds."),
        ("⚠️", "warn", "Honest caveat",
         f"MAE is <b>{L['MAE_confident_days']:.1f}</b> on confident days but <b>{L['MAE_low_confidence_days']:.1f}</b> on low-confidence days, "
         "so treat those days with extra care."),
    ]
    html_cards = "".join(f"<div class='why {w}'><div class='ic'>{ic}</div><div><div class='wt'>{t}</div><div class='wb'>{b}</div></div></div>"
                         for ic, w, t, b in cards)
    verdict = (f"<div class='verdict'><div><div class='vt'>Selected: Gradient boosting model</div>"
               f"<div class='vs'>Lowest error on days it never saw while tuning</div></div>"
               f"<div class='vt'>{L['MAE_vs_baseline_pct']:+.0f}% MAE · {L['RMSE_vs_baseline_pct']:+.0f}% RMSE <span class='vs'>vs baseline</span></div></div>")
    return verdict + f"<div class='grid2'>{html_cards}</div>"


with tab_cmp:
    page_title("Model comparison",
               "Last 28 days, rolling 24-hour forecasts made at midnight. Prophet is shown for comparison only; the planner offers the "
               "gradient boosting model and the same-hour-last-week baseline.")
    c_val, c_show, c_tune = st.tabs(["✅ Model validation", "🥊 Showdown (pick a date)", "🎛️ Tuning"])

    with c_val:
        sec("Side-by-side validation",
            "Validation = earlier days used to choose the settings. Test = the final 28 days, never used for tuning. Lower error is better.")
        st.markdown(validation_boxes(), unsafe_allow_html=True)
        sec("Why the gradient boosting model was selected")
        st.markdown(why_selected(), unsafe_allow_html=True)

    with c_show:
        st.caption("Choose any day of the test period and see how each model did on it.")
        cal_col, _sp = st.columns([1, 2.2])
        with cal_col:
            sd_day = pd.Timestamp(calendar_pick("Day to compare", "sd_day", day.date()))
        sd_act = S.actuals(sd_day)
        sdf = go.Figure()
        sdf.add_trace(go.Bar(x=hours, y=sd_act, name="Actual", marker_color="rgba(20,184,166,0.45)"))
        rows_sd = []
        sd_max = float(sd_act.max())
        for k in ALL3:
            yk = FC.loc[sd_day:sd_day + pd.Timedelta(hours=23), f"yhat_{k}"].to_numpy()
            sd_max = max(sd_max, float(yk.max()))
            sdf.add_trace(go.Scatter(x=hours, y=yk, name=NM[k], line=dict(color=MC[k], width=3.2, dash="solid" if k != "prophet" else "dot")))
            rows_sd.append({"Model": NM[k], "Day total": f"{int(yk.sum()):,}", "Total error": f"{(yk.sum() / max(sd_act.sum(), 1) - 1) * 100:+.0f}%",
                            "MAE": round(float(np.mean(np.abs(sd_act - yk))), 1), "RMSE": round(float(np.sqrt(np.mean((sd_act - yk) ** 2))), 1)})
        tsd = pd.DataFrame(rows_sd)
        sec(f"{sd_day:%A %d %B %Y}", f"Actual total {sd_act.sum():,.0f} rentals")
        s1, s2 = st.columns([1.7, 1], gap="large")
        with s1:
            style_fig(hour_axis(sdf, 3), 380, None, "Rentals per hour", hover=True, legend_rows=2)
            headroom(sdf, sd_max, 1.12)
            show(sdf)
        with s2:
            mb = go.Figure(go.Bar(x=[wrap_lbl(NM[k], 11) for k in ALL3], y=tsd["MAE"], marker_color=[MC[k] for k in ALL3],
                                  text=tsd["MAE"], textposition="outside"))
            style_fig(mb, 380, "Average miss that day (MAE)", "Rentals per hour", legend=False)
            headroom(mb, tsd["MAE"].max(), 1.25)
            show(mb)
        best_idx = int(tsd["MAE"].idxmin())
        html_table(tsd.assign(MAE=tsd["MAE"].map("{:.1f}".format), RMSE=tsd["RMSE"].map("{:.1f}".format)), highlight_row=best_idx)
        st.markdown(f"<div class='note'>Closest to reality on this day: <b>{tsd.loc[best_idx, 'Model']}</b>.</div>", unsafe_allow_html=True)

    with c_tune:
        sec("How the settings were chosen", "Validation window only.")
        names = {"features": "Lag / feature set", "weather": "Weather input", "window": "Training history length (days)",
                 "leaves": "Model depth (leaves per tree)", "trees": "Number of trees", "transform": "Target transform",
                 "retrain": "Retraining frequency (days)", "prophet": "Prophet settings"}
        for k, df in TUN.items():
            with st.expander(f"{names.get(k, k)} — chosen: {df.loc[df['chosen'], 'value'].iloc[0]}"):
                tc1, tc2 = st.columns([1.15, 1], gap="large")
                with tc1:
                    vals_t = df["value"].astype(str).tolist()
                    tb = go.Figure(go.Bar(y=vals_t, x=df["MAE"], orientation="h", marker_color=[TEAL if c_ else "#cbd5e1" for c_ in df["chosen"]],
                                          text=df["MAE"].round(1), textposition="outside"))
                    style_fig(tb, 110 + 46 * len(df), "Validation MAE (chosen = indigo)", None, legend=False)
                    tb.update_yaxes(autorange="reversed", tickmode="array", tickvals=vals_t, ticktext=[wrap_lbl(v, 24) for v in vals_t],
                                    gridcolor="rgba(0,0,0,0)")
                    tb.update_xaxes(range=[0, float(df["MAE"].max()) * 1.2], gridcolor=GRID)
                    show(tb, key=f"tune_{k}")
                with tc2:
                    d2 = df[["value", "MAE", "RMSE", "seconds", "chosen"]].copy()
                    d2["chosen"] = d2["chosen"].map({True: "✓ chosen", False: ""})
                    d2 = d2.rename(columns={"value": "Value tried", "seconds": "Seconds", "chosen": "Chosen"})
                    for c_n in ("MAE", "RMSE", "Seconds"):
                        d2[c_n] = d2[c_n].map(lambda v: f"{v:.2f}")
                    html_table(d2, highlight_row=int(np.argmax(df["chosen"].to_numpy())))
        st.caption("Rule: among settings within 1.5% of the best validation MAE, the fastest/simplest wins.")

# =============================================================== COMPARE DAYS
with tab_days:
    page_title("Compare two days side by side",
               "Pick a second day to see how the plan, the peaks and the reasons differ. Uses the model selected at the top.")
    default_b = pd.Timestamp("2012-12-25") if day != pd.Timestamp("2012-12-25") else pd.Timestamp("2012-12-12")
    cal_col, _sp = st.columns([1, 2.2])
    with cal_col:
        dayB = pd.Timestamp(calendar_pick("Second day", "dayB", default_b.date()))
    oB = get_explanation(key, str(dayB.date()))
    yB, actB = np.array(oB["forecast_hourly"]), S.actuals(dayB)
    cmpf = go.Figure()
    cmpf.add_trace(go.Scatter(x=hours, y=yhat, name=f"{day:%a %d %b}", line=dict(color=TEAL, width=3.5)))
    cmpf.add_trace(go.Scatter(x=hours, y=yB, name=f"{dayB:%a %d %b}", line=dict(color=AMBER, width=3.5)))
    cmpf.add_trace(go.Scatter(x=hours, y=actual, name=f"Actual {day:%d %b}", line=dict(color=TEAL, width=1.8, dash="dot")))
    cmpf.add_trace(go.Scatter(x=hours, y=actB, name=f"Actual {dayB:%d %b}", line=dict(color=AMBER, width=1.8, dash="dot")))
    style_fig(hour_axis(cmpf), 410, "Predicted demand, hour by hour (dotted = actual)", "Rentals per hour", hover=True, legend_rows=1)
    headroom(cmpf, max(yhat.max(), yB.max(), actual.max(), actB.max()), 1.1)
    show(cmpf)
    cA, cB = st.columns(2, gap="large")
    for col, dd_, oo, yy, aa in [(cA, day, out, yhat, actual), (cB, dayB, oB, yB, actB)]:
        with col:
            rl = oo["reliability"]["level"]
            st.markdown(f"<div class='card'><div class='k'>{dd_:%A %d %B}</div><div class='v'>{yy.sum():,.0f}</div>"
                        f"<div class='n'>Actual {aa.sum():,.0f} · busiest {oo['peaks'][0]['hour_label']}</div>"
                        f"<div style='margin-top:10px'><span class='pill {rl}'>{rl} reliability</span></div></div>", unsafe_allow_html=True)
            st.markdown(f"<div style='margin:14px 0 10px;font-weight:700;font-size:1.02rem;line-height:1.5'>{oo['day']['headline']}</div>", unsafe_allow_html=True)
            for r in oo["day"]["reasons"]:
                st.markdown(f"<div class='reason {'up' if r['effect'] > 0 else 'dn'}'><b>{'▲' if r['effect'] > 0 else '▼'} {r['label']} ({r['effect']:+,.0f})</b><br>{r['text']}</div>", unsafe_allow_html=True)
    rows_ = []
    for nm, a_, b_ in [("🌙 Night 00–06", 0, 6), ("🌅 Morning 06–11", 6, 11), ("☀️ Midday 11–16", 11, 16), ("🌆 Evening 16–24", 16, 24)]:
        rows_.append({"Shift": nm, f"{day:%d %b}": f"{int(yhat[a_:b_].sum()):,}", f"{dayB:%d %b}": f"{int(yB[a_:b_].sum()):,}",
                      "Difference": f"{int(yB[a_:b_].sum() - yhat[a_:b_].sum()):+,}"})
    sec("Shift-by-shift difference")
    html_table(pd.DataFrame(rows_))

# =============================================================== VALIDATION
with tab_val:
    d = out["day"]
    page_title("Do the explanations really match the model?")
    sec("A. Live what-if on the selected day")
    st.write("Change any forecast input below, the **selected model** is re-run instantly, and you see how the forecast reacts. "
             "The baseline ignores weather, holiday and yesterday's level, so it will tell you so.")
    X0 = S.E.day_rows(day).drop(columns="y")
    h0 = bool(X0["holiday"].max())
    with st.container(border=True):
        st.markdown("**🌦️ Weather forecast**")
        w1, w2, w3, w4 = st.columns(4, gap="medium")
        dt = w1.slider("Temperature change (°C)", -10, 10, 0, key="wi_t")
        sky = w2.selectbox("Sky", ["As forecast", "Clear", "Misty / cloudy", "Rain or snow"], key="wi_sky")
        dh = w3.slider("Humidity change (%)", -30, 30, 0, key="wi_h")
        dw = w4.slider("Wind change (km/h)", -20, 20, 0, key="wi_w")
        st.markdown("**📅 Calendar**")
        k1, k2, k3 = st.columns(3, gap="medium")
        hol = k1.checkbox("Treat the day as a public holiday", value=h0, key=f"wi_hol_{day.date()}")
        near = k2.checkbox("Day before / after a holiday", value=bool(X0["near_holiday"].max()), key=f"wi_near_{day.date()}")
        wk = k3.selectbox("Day type", ["As is", "Working day", "Non-working day"], key="wi_wk")
        st.markdown("**🚲 Recent demand (what the model has seen before midnight)**")
        r1, r2 = st.columns(2, gap="medium")
        yl = r1.slider("Yesterday & last 7 days' demand (%)", -50, 50, 0, key="wi_lvl")
        pl = r2.slider("Same weekday in earlier weeks (%)", -50, 50, 0, key="wi_pat")
    X1 = X0.copy()
    X1["temp"] = (X1["temp"] + dt / C.TEMP_MAX_C).clip(0, 1)
    X1["atemp"] = (X1["atemp"] + dt / C.ATEMP_MAX_C).clip(0, 1)
    X1["hum"] = (X1["hum"] + dh / 100).clip(0, 1)
    X1["windspeed"] = (X1["windspeed"] + dw / C.WIND_MAX).clip(0, 1)
    if sky != "As forecast":
        X1["weathersit"] = {"Clear": 1, "Misty / cloudy": 2, "Rain or snow": 3}[sky]
    if hol != h0:
        X1["holiday"] = int(hol)
        X1["workingday"] = int((not hol) and day.dayofweek < 5)
    X1["near_holiday"] = int(near)
    if wk != "As is":
        X1["workingday"] = int(wk == "Working day")
    for c_ in ["lag_24", "lag_48", "prev_day_total", "prev_7d_mean", "prev_day_rel"]:
        X1[c_] = X1[c_] * (1 + yl / 100)
    for c_ in ["lag_168", "lag_336", "same_hr_mean4"]:
        X1[c_] = X1[c_] * (1 + pl / 100)
    model = S.model_for(key, day)
    base_f, new_f = model.predict(X0), model.predict(X1)
    delta = new_f.sum() - base_f.sum()
    dpct = delta / max(base_f.sum(), 1) * 100
    dcol = "#16a34a" if delta > 0.5 else "#dc2626" if delta < -0.5 else MUTED
    arrow = "▲" if delta > 0.5 else "▼" if delta < -0.5 else "•"
    st.markdown(f"""<div class='grid3'>
<div class='card'><div class='k'>Original forecast</div><div class='v'>{base_f.sum():,.0f}</div><div class='n'>rentals for the day</div></div>
<div class='card'><div class='k'>After your changes</div><div class='v'>{new_f.sum():,.0f}</div><div class='n' style='color:{dcol};font-weight:700'>{arrow} {delta:+,.0f} ({dpct:+.1f}%)</div></div>
<div class='card'><div class='k'>Model reacts?</div><div class='v'>{'Yes' if abs(delta) >= 1 else 'No change'}</div><div class='n'>to the inputs you changed</div></div>
</div>""", unsafe_allow_html=True)
    wf2 = go.Figure()
    wf2.add_trace(go.Scatter(x=hours, y=base_f, name="Original", line=dict(color="#94a3b8", width=2.5)))
    wf2.add_trace(go.Scatter(x=hours, y=new_f, name="After changes", line=dict(color=TEAL, width=3.5), fill="tonexty", fillcolor="rgba(67,56,202,0.10)"))
    style_fig(hour_axis(wf2), 340, None, "Rentals per hour", hover=True)
    headroom(wf2, max(np.max(base_f), np.max(new_f)), 1.12)
    show(wf2)
    if key == "baseline" and abs(delta) < 1 and (dt or dh or dw or yl or sky != "As forecast" or hol != h0 or near != bool(X0["near_holiday"].max()) or wk != "As is"):
        alert("ok", "<div class='al-p'>Exactly as the baseline's explanation says: it only repeats last week, so weather, holiday and yesterday's level do nothing. "
                    "Only the 'same weekday in earlier weeks' slider moves it.</div>")
    if abs(delta) >= 1:
        out2 = S.explain(key, day, model=model, X_day=X1)
        st.markdown("**Re-generated explanation for the changed inputs:** " + out2["day"]["headline"])
        for r in out2["day"]["reasons"]:
            st.markdown(f"- {r['text']}")
    sec("B. Claimed size vs. size measured by re-running the model")
    groups = S.E.group_columns(X0)
    R = S.E.reference_rows(day).drop(columns="y", errors="ignore")
    rows = []
    for r in d["reasons"]:
        cols_ = groups[r["key"]]
        Xr = X0.copy(); Xr[cols_] = R[cols_].to_numpy()
        Xa = R.copy(); Xa[cols_] = X0[cols_].to_numpy()
        rows.append({"Reason cited": r["label"], "Claimed effect (rentals)": f"{round(r['effect']):+,}",
                     "Measured: switch it back to typical": f"{round(float(model.predict(X0).sum() - model.predict(Xr).sum())):+,}",
                     "Measured: add it alone to a typical day": f"{round(float(model.predict(Xa).sum() - model.predict(R).sum())):+,}"})
    if rows:
        html_table(pd.DataFrame(rows))
        st.caption("The claimed number should have the same sign as both measurements and lie between them (reasons interact, so they differ a little).")
    else:
        st.write("This model cites no day-level reasons for this day.")
    sec("C. Offline validation over all 28 days")
    if VAL:
        pm = VAL["per_model"]
        tab = pd.DataFrame({LABEL[k]: {
            "Claims tested (≥20 rentals)": pm[k].get("n_claims_ge20"),
            "Claimed sign = measured sign (switch back to typical)": f"{pm[k].get('sign_agree_remove_all', 0) * 100:.0f}%",
            "Claimed sign = measured sign (add alone)": f"{pm[k].get('sign_agree_add_alone', 0) * 100:.0f}%",
            "Claim lies between the two experiments": f"{pm[k].get('share_between_two_experiments', 0) * 100:.0f}%",
            "Median gap to 'switch back' measurement": f"{pm[k].get('median_abs_rel_gap_remove_all', 0) * 100:.0f}%",
            "Largest additivity error (rentals)": f"{pm[k]['max_additivity_error']:.1e}",
            "Internal feature names in text": pm[k]["banned_term_hits"],
            "Correlation: explained gap vs actual gap": f"{pm[k]['reality_corr_explained_vs_actual_gap']:.2f}",
        } for k in KEYS if k in pm})
        tab = tab.astype(str).rename_axis("Check").reset_index()
        html_table(tab)
        ig = VAL["ignored_factor_check"]
        lines = []
        for k in KEYS:
            if k in ig:
                ch = ", ".join(f"{GROUP_LABEL[x]} → {v:.1f}" for x, v in ig[k]["max_forecast_change_when_perturbed"].items()) or "nothing ignored"
                lines.append(f"- **{LABEL[k]}:** {ch}")
        st.markdown("**Factors a model is said to ignore really do nothing** (inputs randomised, largest forecast change):\n\n" + "\n".join(lines))
    else:
        alert("warn", "<div class='al-p'>Run <b>python run_all.py</b> to generate the validation report.</div>")
