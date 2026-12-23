"""Look & feel: theme, hero banner, KPI cards, Plotly helper, filter panel."""
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

GOOD, BAD, ACCENT, VIOLET = "#3E8E5A", "#B4533C", "#0B7A6B", "#54708C"

pio.templates["report"] = go.layout.Template(layout=dict(
    paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#17211E", family="Source Sans Pro, sans-serif"),
    title=dict(x=0.02, font=dict(size=15)), colorway=[ACCENT, "#D08C2E", VIOLET, BAD, GOOD, "#7D5A86"],
    xaxis=dict(gridcolor="#ECEFEC", linecolor="#B9C1BC"), yaxis=dict(gridcolor="#ECEFEC", linecolor="#B9C1BC")))
pio.templates.default = "report"

CSS = """
<style>
.block-container { padding: 2.5rem 2.5rem 3rem; max-width: 1240px; }
.head { margin-bottom: 20px; }
.head h1 { font-size: 2rem; font-weight: 700; letter-spacing: -.02em; padding: 0; margin: 0; }
.head p { color: #5B6863; margin: 2px 0 0; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); background: #fff;
         border: 1px solid #D8DDD8; border-top: 3px solid #12302B; margin-bottom: 20px; }
.stats div { display: flex; flex-direction: column; padding: 14px 18px; box-shadow: 1px 0 0 #E4E8E4; }
.stats small, .stats span { color: #5B6863; font-size: .82rem; }
.stats b { font-size: 1.9rem; font-weight: 600; line-height: 1.25; font-variant-numeric: tabular-nums; }
.start { background: #fff; border: 1px solid #D8DDD8; border-top: 3px solid #12302B; padding: 28px 32px; max-width: 620px; }
.start h2 { padding: 0 0 4px; }
.start li { margin: 8px 0; }
[data-testid="stPlotlyChart"] { background: #fff; border: 1px solid #D8DDD8; }
</style>
"""
SAMPLE = 20000


def setup():
    st.markdown(CSS, unsafe_allow_html=True)


def sample(df):
    return df if len(df) <= SAMPLE else df.sample(SAMPLE, random_state=1)


def section(labels, key):
    """A tab bar that runs only the chosen section. Returns its index."""
    pick = st.segmented_control("Section", labels, default=labels[0], key=key, label_visibility="collapsed")
    return labels.index(pick) if pick in labels else 0


def hero(title, subtitle=""):
    st.markdown(f'<div class="head"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)
    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)


def kpis(items):
    """items: (label, value, note, color); color is unused to keep figures neutral."""
    cells = "".join(f"<div><small>{l}</small><b>{v}</b><span>{n}</span></div>" for l, v, n, _ in items)
    st.markdown(f'<div class="stats">{cells}</div>', unsafe_allow_html=True)


def show(fig, height=430, key=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=28))
    if any(getattr(t, "orientation", None) == "h" for t in fig.data):
        fig.update_yaxes(title_text=None)  # the category labels already say what they are
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


def table(df, **kw):
    st.dataframe(df, width="stretch", **kw)


def filter_panel(df, types, key):
    """Advanced interactive filtering → returns the filtered frame."""
    with st.expander("Filter the rows (optional)"):
        cand = [c for c in df.columns if types.get(c) in ("numeric", "categorical", "boolean")]
        cols = st.multiselect("Filter by columns", cand, key=f"{key}_fc")
        mask = pd.Series(True, index=df.index)
        for c in cols:
            if types[c] == "numeric":
                lo, hi = float(df[c].min()), float(df[c].max())
                if lo < hi:
                    a, b = st.slider(c, lo, hi, (lo, hi), key=f"{key}_s_{c}")
                    mask &= df[c].between(a, b) | df[c].isna()
            else:
                opts = sorted(df[c].dropna().astype(str).unique())[:300]
                pick = st.multiselect(c, opts, key=f"{key}_m_{c}", placeholder="all values")
                if pick:
                    mask &= df[c].astype(str).isin(pick)
        out = df[mask]
        st.caption(f"Showing **{len(out):,}** of {len(df):,} rows")
    return out
