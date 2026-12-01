"""
Freightly - Freight cost intelligence
Premium dark-mode Streamlit UI for the freight prediction pipeline.

Run:   streamlit run app.py
Needs: streamlit, pandas, numpy, scikit-learn, joblib
Place this file next to data_preprocesing.py, model_evaluation.py and train.py.
The trained model is read from models/predict_freight_model.pkl
(or predict_freight_model.pkl in the same folder).
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# --------------------------------------------------------------------------- #
# Page config (must be the first Streamlit call)
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Freightly",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_FILENAME = "predict_freight_model.pkl"
DEFAULT_DB_PATH = r"D:\ML_project\data\freight_cost.db"  # same default as train.py

# Candidate locations, first match wins
MODEL_CANDIDATES = [
    APP_DIR / "models" / MODEL_FILENAME,
    Path("models") / MODEL_FILENAME,
    APP_DIR / MODEL_FILENAME,
    Path(MODEL_FILENAME),
]

# --------------------------------------------------------------------------- #
# Design system (CSS)
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #09090B;
  --sidebar: #111114;
  --card: #151519;
  --card-hover: #1a1a1f;
  --border: #27272A;
  --text: #FAFAFA;
  --muted: #A1A1AA;
  --violet: #8B5CF6;
  --indigo: #6366F1;
  --cyan: #22D3EE;
  --green: #34D399;
  --red: #F87171;
  --amber: #FBBF24;
  --radius: 14px;
}

html, body, [class*="css"], .stApp, button, input, textarea, select {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

/* ---------- App shell ---------- */
.stApp {
  background:
    radial-gradient(1000px 420px at 85% -10%, rgba(139,92,246,0.10), transparent 60%),
    radial-gradient(800px 380px at 0% 0%, rgba(34,211,238,0.05), transparent 60%),
    var(--bg);
  color: var(--text);
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }

h1, h2, h3, h4 { color: var(--text); letter-spacing: -0.02em; font-weight: 600; }
p, li, label, span { color: inherit; }
hr { border-color: var(--border) !important; margin: 1.6rem 0 !important; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"] {
  background: var(--sidebar);
  border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.4rem; }

.brand { display: flex; align-items: center; gap: 12px; padding: 4px 4px 18px 4px; }
.brand-mark {
  width: 38px; height: 38px; border-radius: 11px; display: grid; place-items: center;
  background: linear-gradient(135deg, var(--violet), var(--indigo) 55%, var(--cyan));
  box-shadow: 0 6px 22px rgba(99,102,241,0.38), inset 0 0 0 1px rgba(255,255,255,0.18);
}
.brand-name { font-weight: 650; font-size: 1.08rem; letter-spacing: -0.02em; line-height: 1.1; }
.brand-tag { color: var(--muted); font-size: 0.74rem; margin-top: 2px; }

.side-label { color: var(--muted); font-size: 0.74rem; font-weight: 500; margin: 14px 6px 6px; }

/* radio group styled as navigation */
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] label[data-baseweb="radio"] {
  width: 100%; padding: 9px 12px; border-radius: 10px; border: 1px solid transparent;
  transition: background .15s ease, border-color .15s ease; cursor: pointer; margin: 0;
}
[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child { display: none; }
[data-testid="stSidebar"] label[data-baseweb="radio"] p { color: var(--muted); font-size: 0.92rem; font-weight: 500; }
[data-testid="stSidebar"] label[data-baseweb="radio"]:hover { background: rgba(255,255,255,0.04); }
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {
  background: linear-gradient(135deg, rgba(139,92,246,0.18), rgba(99,102,241,0.10));
  border-color: rgba(139,92,246,0.45);
}
[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p { color: var(--text); }

/* ---------- Hero / headings ---------- */
.hero-title {
  font-size: 2.15rem; font-weight: 700; letter-spacing: -0.035em; line-height: 1.15; margin: 0 0 6px;
  background: linear-gradient(120deg, #FAFAFA 25%, #C4B5FD 62%, #67E8F9 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero-sub { color: var(--muted); font-size: 1rem; margin-bottom: 1.6rem; max-width: 62ch; }
.section-title { font-size: 1.02rem; font-weight: 600; margin: 0 0 2px; }
.section-sub { color: var(--muted); font-size: 0.86rem; margin-bottom: 12px; }

/* ---------- Cards ---------- */
[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--card);
  border: 1px solid var(--border) !important;
  border-radius: 16px !important;
  box-shadow: 0 1px 0 rgba(255,255,255,0.03) inset, 0 12px 32px rgba(0,0,0,0.28);
}

.kpi {
  background: linear-gradient(180deg, rgba(255,255,255,0.025), rgba(255,255,255,0)), var(--card);
  border: 1px solid var(--border); border-radius: 16px; padding: 18px 20px; height: 100%;
  box-shadow: 0 12px 32px rgba(0,0,0,0.28);
}
.kpi-label { color: var(--muted); font-size: 0.82rem; font-weight: 500; }
.kpi-value { font-size: 1.85rem; font-weight: 650; letter-spacing: -0.03em; margin: 6px 0 2px; font-variant-numeric: tabular-nums; }
.kpi-value.accent {
  background: linear-gradient(120deg, #C4B5FD, #67E8F9); -webkit-background-clip: text; background-clip: text; color: transparent;
}
.kpi-note { color: var(--muted); font-size: 0.78rem; }

/* ---------- Badges / status ---------- */
.badge {
  display: inline-flex; align-items: center; gap: 7px; padding: 4px 10px; border-radius: 999px;
  font-size: 0.76rem; font-weight: 500; border: 1px solid var(--border); background: rgba(255,255,255,0.03); color: var(--muted);
}
.badge .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--muted); }
.badge.ok { color: var(--green); border-color: rgba(52,211,153,0.35); background: rgba(52,211,153,0.07); }
.badge.ok .dot { background: var(--green); box-shadow: 0 0 8px var(--green); }
.badge.err { color: var(--red); border-color: rgba(248,113,113,0.35); background: rgba(248,113,113,0.07); }
.badge.err .dot { background: var(--red); }
.badge.info { color: #C4B5FD; border-color: rgba(139,92,246,0.4); background: rgba(139,92,246,0.09); }
.badge.info .dot { background: var(--violet); }

.empty {
  text-align: center; padding: 44px 20px; border: 1px dashed var(--border); border-radius: 16px;
  background: rgba(255,255,255,0.015);
}
.empty-icon {
  width: 46px; height: 46px; margin: 0 auto 14px; border-radius: 13px; display: grid; place-items: center;
  background: rgba(139,92,246,0.12); border: 1px solid rgba(139,92,246,0.35); color: #C4B5FD; font-size: 1.2rem;
}
.empty-title { font-weight: 600; margin-bottom: 4px; }
.empty-text { color: var(--muted); font-size: 0.88rem; max-width: 46ch; margin: 0 auto; }

.banner { display: flex; gap: 12px; align-items: flex-start; padding: 13px 16px; border-radius: 12px; border: 1px solid var(--border); margin: 6px 0 14px; font-size: 0.9rem; }
.banner.success { background: rgba(52,211,153,0.07); border-color: rgba(52,211,153,0.35); }
.banner.error { background: rgba(248,113,113,0.07); border-color: rgba(248,113,113,0.35); }
.banner.warn { background: rgba(251,191,36,0.07); border-color: rgba(251,191,36,0.35); }
.banner b { font-weight: 600; }
.banner span.sub { color: var(--muted); display: block; margin-top: 2px; font-size: 0.84rem; }

.kv { display: flex; justify-content: space-between; padding: 10px 0; border-bottom: 1px solid var(--border); font-size: 0.9rem; }
.kv:last-child { border-bottom: none; }
.kv .k { color: var(--muted); }
.kv .v { font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; }

/* ---------- Inputs ---------- */
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div, div[data-baseweb="textarea"] {
  background: #0E0E11 !important; border-color: var(--border) !important; border-radius: 12px !important;
}
div[data-baseweb="input"]:focus-within, div[data-baseweb="select"] > div:focus-within {
  border-color: var(--violet) !important; box-shadow: 0 0 0 3px rgba(139,92,246,0.22) !important;
}
input, textarea { color: var(--text) !important; }
[data-testid="stWidgetLabel"] p { color: var(--muted); font-size: 0.84rem; font-weight: 500; }
[data-testid="stNumberInput"] button { background: transparent; border-color: var(--border); color: var(--muted); }
[data-testid="stFileUploaderDropzone"] {
  background: #0E0E11; border: 1px dashed var(--border); border-radius: 14px;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--violet); }

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
  border-radius: 12px; border: 1px solid var(--border); background: #1B1B20; color: var(--text);
  font-weight: 550; padding: 0.55rem 1.1rem; transition: all .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #3F3F46; background: #222228; color: var(--text); transform: translateY(-1px);
}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, var(--violet), var(--indigo)); border: 1px solid rgba(255,255,255,0.14);
  box-shadow: 0 8px 24px rgba(99,102,241,0.35);
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover {
  filter: brightness(1.1); box-shadow: 0 10px 30px rgba(99,102,241,0.5);
}
.stButton > button:focus-visible { outline: 2px solid var(--cyan); outline-offset: 2px; }

/* ---------- Tabs / metrics / tables / code ---------- */
button[data-baseweb="tab"] { color: var(--muted); font-weight: 500; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--text); }
div[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, var(--violet), var(--cyan)) !important; }
div[data-baseweb="tab-border"] { background: var(--border) !important; }

[data-testid="stMetric"] {
  background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 14px 16px;
}
[data-testid="stMetricLabel"] p { color: var(--muted); }

[data-testid="stDataFrame"] { border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
[data-testid="stCode"], .stCodeBlock { border: 1px solid var(--border); border-radius: 12px; }
code { font-family: 'JetBrains Mono', monospace !important; }

[data-testid="stStatusWidget"], [data-testid="stStatus"] { border-radius: 14px; border-color: var(--border); background: var(--card); }

/* loading shimmer used for spinner text */
@keyframes shimmer { 0% { background-position: -200% 0; } 100% { background-position: 200% 0; } }
[data-testid="stSpinner"] p {
  background: linear-gradient(90deg, var(--muted) 30%, #E4E4E7 50%, var(--muted) 70%); background-size: 200% 100%;
  -webkit-background-clip: text; background-clip: text; color: transparent; animation: shimmer 1.6s linear infinite;
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }

/* ---------- Scrollbars ---------- */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #2A2A30; border-radius: 10px; border: 2px solid var(--bg); }
::-webkit-scrollbar-thumb:hover { background: #3A3A42; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Reusable UI helpers
# --------------------------------------------------------------------------- #
def money(value: float) -> str:
    return f"${value:,.2f}"


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero-title">{title}</div><div class="hero-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str = "") -> None:
    sub = f'<div class="section-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="section-title">{title}</div>{sub}', unsafe_allow_html=True)


def kpi_card(label: str, value: str, note: str = "", accent: bool = False) -> None:
    cls = "kpi-value accent" if accent else "kpi-value"
    note_html = f'<div class="kpi-note">{note}</div>' if note else ""
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{label}</div>'
        f'<div class="{cls}">{value}</div>{note_html}</div>',
        unsafe_allow_html=True,
    )


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="badge {kind}"><span class="dot"></span>{text}</span>'


def banner(kind: str, title: str, detail: str = "") -> None:
    icons = {"success": "✓", "error": "✕", "warn": "!"}
    sub = f'<span class="sub">{detail}</span>' if detail else ""
    st.markdown(
        f'<div class="banner {kind}"><div>{icons.get(kind, "i")}</div>'
        f"<div><b>{title}</b>{sub}</div></div>",
        unsafe_allow_html=True,
    )


def empty_state(icon: str, title: str, text: str) -> None:
    st.markdown(
        f'<div class="empty"><div class="empty-icon">{icon}</div>'
        f'<div class="empty-title">{title}</div><div class="empty-text">{text}</div></div>',
        unsafe_allow_html=True,
    )


def key_value_rows(rows: list[tuple[str, str]]) -> None:
    html = "".join(f'<div class="kv"><span class="k">{k}</span><span class="v">{v}</span></div>' for k, v in rows)
    st.markdown(html, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Model helpers
# --------------------------------------------------------------------------- #
def find_model_path() -> Path | None:
    for candidate in MODEL_CANDIDATES:
        if candidate.is_file():
            return candidate
    return None


@st.cache_resource(show_spinner=False)
def _load_model_cached(path_str: str, mtime: float):
    # mtime is part of the cache key so a retrained model reloads automatically
    return joblib.load(path_str)


def get_model():
    """Return (model, path, error_message)."""
    path = find_model_path()
    if path is None:
        return None, None, f"{MODEL_FILENAME} was not found in models/ or next to app.py."
    try:
        return _load_model_cached(str(path), path.stat().st_mtime), path, None
    except Exception as exc:  # corrupt file, sklearn version mismatch, etc.
        return None, path, f"Could not load the model: {exc}"


def predict_freight(model, dollars) -> np.ndarray:
    """Predict freight for one or more invoice amounts (feature name matches training: 'Dollars')."""
    frame = pd.DataFrame({"Dollars": list(dollars)})
    return np.asarray(model.predict(frame), dtype=float)


def require_model():
    model, path, error = get_model()
    if model is None:
        banner("error", "Model unavailable", error or "")
        empty_state(
            "◆",
            "Train a model to get started",
            "Open Train and compare, point it at your freight database and save the best model.",
        )
        st.stop()
    return model, path


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
PAGES = ["Estimate", "Batch", "Model", "Train and compare"]


def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            '<div class="brand"><div class="brand-mark">'
            '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" '
            'stroke-linecap="round" stroke-linejoin="round"><path d="M3 7l9-4 9 4-9 4-9-4z"/>'
            '<path d="M3 12l9 4 9-4"/><path d="M3 17l9 4 9-4"/></svg></div>'
            '<div><div class="brand-name">Freightly</div>'
            '<div class="brand-tag">Freight cost intelligence</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="side-label">Workspace</div>', unsafe_allow_html=True)
        page = st.radio("Navigation", PAGES, label_visibility="collapsed", key="nav")

        st.markdown('<div class="side-label">Status</div>', unsafe_allow_html=True)
        model, path, _ = get_model()
        if model is not None:
            st.markdown(badge("Model ready", "ok"), unsafe_allow_html=True)
            st.caption(f"{type(model).__name__}")
        else:
            st.markdown(badge("No model loaded", "err"), unsafe_allow_html=True)
    return page


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_estimate() -> None:
    page_header(
        "Estimate freight cost",
        "Enter an invoice amount and get the predicted freight charge, with a view of how the estimate moves around it.",
    )
    model, _ = require_model()

    left, right = st.columns([1, 1.5], gap="large")

    with left:
        with st.container(border=True):
            section_header("Invoice", "The model predicts freight from the invoice total.")
            dollars = st.number_input(
                "Invoice amount (USD)",
                min_value=0.0,
                value=float(st.session_state.get("last_dollars", 5000.0)),
                step=100.0,
                format="%.2f",
                help="Total invoice value in US dollars.",
            )
            run = st.button("Estimate freight", type="primary", use_container_width=True)

    if run:
        try:
            with st.spinner("Running the model"):
                freight = float(predict_freight(model, [dollars])[0])
            st.session_state["last_dollars"] = dollars
            st.session_state["last_result"] = {"dollars": dollars, "freight": freight}
        except Exception as exc:
            banner("error", "Prediction failed", str(exc))

    result = st.session_state.get("last_result")

    with right:
        if not result:
            empty_state(
                "◆",
                "No estimate yet",
                "Enter an invoice amount and select Estimate freight to see the predicted cost.",
            )
            return

        d, f = result["dollars"], result["freight"]
        pct = (f / d * 100) if d > 0 else 0.0
        c1, c2, c3 = st.columns(3)
        with c1:
            kpi_card("Estimated freight", money(f), "Predicted charge", accent=True)
        with c2:
            kpi_card("Share of invoice", f"{pct:.2f}%", "Freight ÷ invoice")
        with c3:
            kpi_card("Landed total", money(d + f), "Invoice + freight")

    st.write("")
    with st.container(border=True):
        section_header("Sensitivity", "Predicted freight for invoice amounts from 50% to 150% of your input.")
        try:
            grid = np.linspace(max(result["dollars"] * 0.5, 0.0), max(result["dollars"] * 1.5, 1.0), 40)
            curve = pd.DataFrame({"Invoice (USD)": grid, "Predicted freight (USD)": predict_freight(model, grid)})
            st.line_chart(curve, x="Invoice (USD)", y="Predicted freight (USD)", height=280)
        except Exception as exc:
            banner("warn", "Chart unavailable", str(exc))


def page_batch() -> None:
    page_header(
        "Batch estimates",
        "Upload a CSV with a Dollars column and get a freight estimate for every row.",
    )
    model, _ = require_model()

    with st.container(border=True):
        section_header("Upload invoices", "CSV file, one invoice per row. Extra columns are kept.")
        uploaded = st.file_uploader("CSV file", type=["csv"], label_visibility="collapsed")
        sample = pd.DataFrame({"Dollars": [1200.0, 5400.5, 18250.0]}).to_csv(index=False).encode("utf-8")
        st.download_button("Download sample CSV", sample, "sample_invoices.csv", "text/csv")

    if uploaded is None:
        st.write("")
        empty_state(
            "↑",
            "Nothing uploaded yet",
            "Drop a CSV above. It needs a column named Dollars with the invoice amounts.",
        )
        return

    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        banner("error", "Could not read the file", str(exc))
        return

    col = next((c for c in df.columns if str(c).strip().lower() == "dollars"), None)
    if col is None:
        banner("error", "Dollars column not found", f"Columns in your file: {', '.join(map(str, df.columns))}")
        return

    amounts = pd.to_numeric(df[col], errors="coerce")
    invalid = int(amounts.isna().sum())
    if invalid:
        banner("warn", f"{invalid} row(s) skipped", "These rows have a missing or non-numeric Dollars value.")
    valid = df.loc[amounts.notna()].copy()
    valid[col] = amounts[amounts.notna()]
    if valid.empty:
        banner("error", "No valid rows", "Every Dollars value was missing or non-numeric.")
        return

    if st.button("Run predictions", type="primary"):
        try:
            with st.spinner(f"Predicting {len(valid):,} rows"):
                valid["Predicted_Freight"] = predict_freight(model, valid[col].to_numpy())
            st.session_state["batch_result"] = valid
        except Exception as exc:
            banner("error", "Prediction failed", str(exc))
            return

    out = st.session_state.get("batch_result")
    if out is None:
        return

    banner("success", "Predictions ready", f"{len(out):,} invoices scored.")
    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("Invoices", f"{len(out):,}", "Rows scored")
    with c2:
        kpi_card("Total freight", money(out["Predicted_Freight"].sum()), "Sum of estimates", accent=True)
    with c3:
        kpi_card("Average freight", money(out["Predicted_Freight"].mean()), "Per invoice")

    st.write("")
    st.dataframe(out, use_container_width=True, hide_index=True)
    st.download_button(
        "Download results",
        out.to_csv(index=False).encode("utf-8"),
        "freight_predictions.csv",
        "text/csv",
        type="primary",
    )


def page_model() -> None:
    page_header("Model details", "What is currently serving predictions.")
    model, path = require_model()

    c1, c2 = st.columns([1, 1.2], gap="large")
    with c1:
        with st.container(border=True):
            section_header("Summary")
            rows = [
                ("Algorithm", type(model).__name__),
                ("File", path.name if path else "-"),
                ("Input feature", "Dollars"),
                ("Target", "Freight"),
            ]
            if path:
                rows.append(("Last saved", pd.Timestamp(path.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M")))
            for attr in ("max_depth", "n_estimators"):
                if hasattr(model, attr):
                    rows.append((attr, str(getattr(model, attr))))
            key_value_rows(rows)

    with c2:
        with st.container(border=True):
            section_header("How it predicts")
            if hasattr(model, "coef_") and hasattr(model, "intercept_"):
                slope = float(np.ravel(model.coef_)[0])
                intercept = float(np.ravel([model.intercept_])[0])
                st.markdown(badge("Linear relationship", "info"), unsafe_allow_html=True)
                st.code(f"freight = {slope:.6f} × dollars + {intercept:.4f}", language="text")
            else:
                st.markdown(badge("Tree-based model", "info"), unsafe_allow_html=True)
                st.caption("Predictions come from learned splits on invoice amount, so the curve is stepped rather than a straight line.")

    st.write("")
    tab_curve, tab_repr = st.tabs(["Response curve", "Configuration"])
    with tab_curve:
        top = st.slider("Invoice range (USD)", 100, 100000, 20000, step=100)
        try:
            grid = np.linspace(0, top, 80)
            st.line_chart(
                pd.DataFrame({"Invoice (USD)": grid, "Predicted freight (USD)": predict_freight(model, grid)}),
                x="Invoice (USD)",
                y="Predicted freight (USD)",
                height=300,
            )
        except Exception as exc:
            banner("warn", "Chart unavailable", str(exc))
    with tab_repr:
        st.code(repr(model), language="python")


def run_training(db_path: str) -> tuple[list[dict], str, Path]:
    """Same flow as train.py, built on the existing pipeline functions."""
    from data_preprocesing import load_vendor_invoice_data, prepare_features, split_data
    from model_evaluation import (
        evaluate_model,
        train_decision_tree,
        train_linear_regression,
        train_random_forest,
    )

    df = load_vendor_invoice_data(db_path)
    x, y = prepare_features(df)
    x_train, x_test, y_train, y_test = split_data(x, y)

    models = {
        "Linear Regression": train_linear_regression(x_train, y_train),
        "Decision Tree": train_decision_tree(x_train, y_train, 4),
        "Random Forest": train_random_forest(x_train, y_train, 5),
    }
    results = [evaluate_model(m, x_test, y_test, name) for name, m in models.items()]

    best = min(results, key=lambda r: r["mae"])
    model_dir = APP_DIR / "models"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / MODEL_FILENAME
    joblib.dump(models[best["model_name"]], model_path)
    return results, best["model_name"], model_path


def page_train() -> None:
    page_header(
        "Train and compare",
        "Fit three models on your invoice data, compare them and save the one with the lowest error.",
    )

    with st.container(border=True):
        section_header("Data source", "SQLite database containing a vendor_invoice table.")
        db_path = st.text_input("Database path", value=DEFAULT_DB_PATH, placeholder=r"D:\path\to\freight_cost.db")
        go = st.button("Train and compare models", type="primary")

    if go:
        if not db_path.strip() or not Path(db_path.strip()).is_file():
            banner("error", "Database not found", "Check the path above and make sure the file exists on this machine.")
            return
        try:
            with st.status("Training models", expanded=True) as status:
                st.write("Loading invoices and splitting data")
                results, best_name, model_path = run_training(db_path.strip())
                st.write("Evaluating Linear Regression, Decision Tree and Random Forest")
                status.update(label="Training complete", state="complete", expanded=False)
            st.cache_resource.clear()
            st.session_state["train_results"] = (results, best_name, str(model_path))
        except ModuleNotFoundError as exc:
            banner("error", "Pipeline module missing", f"{exc}. Keep data_preprocesing.py and model_evaluation.py next to app.py.")
            return
        except Exception as exc:
            banner("error", "Training failed", str(exc))
            return

    stored = st.session_state.get("train_results")
    if not stored:
        st.write("")
        empty_state(
            "◇",
            "No training run yet",
            "Select Train and compare models to benchmark all three algorithms on your data.",
        )
        return

    results, best_name, model_path = stored
    best = next(r for r in results if r["model_name"] == best_name)
    banner("success", f"{best_name} saved", f"Lowest MAE of the three. Written to {model_path}")

    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("Best model", best_name, "Selected by MAE", accent=True)
    with c2:
        kpi_card("MAE", money(best["mae"]), "Average absolute error")
    with c3:
        kpi_card("R²", f"{best['r2']:.2f}%", f"RMSE {money(best['rmse'])}")

    st.write("")
    table = pd.DataFrame(results).rename(
        columns={"model_name": "Model", "mae": "MAE", "rmse": "RMSE", "r2": "R² (%)"}
    )
    left, right = st.columns([1.2, 1], gap="large")
    with left:
        with st.container(border=True):
            section_header("Comparison")
            st.dataframe(table.round(3), use_container_width=True, hide_index=True)
    with right:
        with st.container(border=True):
            section_header("Error by model", "Lower is better.")
            st.bar_chart(table.set_index("Model")[["MAE", "RMSE"]], height=220)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    inject_css()
    page = render_sidebar()
    {
        "Estimate": page_estimate,
        "Batch": page_batch,
        "Model": page_model,
        "Train and compare": page_train,
    }[page]()


if __name__ == "__main__":
    main()