import pandas as pd
import plotly.express as px
import streamlit as st

from modules import eda, profiling, state, ui


def render():
    ui.hero("Dashboard", "A one-screen picture of the current dataset and how healthy it is.")
    if not state.require_data():
        return
    df, raw, types = state.work(), state.raw(), state.types()
    q = state.memo("q", lambda: profiling.quality_score(df, types))
    dup = state.memo("dup", lambda: profiling.duplicate_summary(df, types))
    miss = int(df.isna().sum().sum())
    ui.kpis([
        ("Rows", f"{len(df):,}", f"{len(raw):,} in the original file", ui.ACCENT),
        ("Columns", df.shape[1], f"{len(profiling.cols_of(types, 'numeric'))} numeric, {len(profiling.cols_of(types, 'categorical', 'boolean'))} categorical", ui.VIOLET),
        ("Missing cells", f"{miss:,}", f"{miss / max(df.size, 1):.1%} of all cells", "#C792EA"),
        ("Duplicate rows", f"{dup['exact'] + dup['near']:,}", f"{dup['exact']:,} exact, {dup['near']:,} near", ui.BAD),
        ("Quality score", f"{q['Overall']:.0f}/100", "average of four checks", ui.GOOD),
    ])

    a, b = st.columns(2)
    with a:
        t = pd.Series(types).value_counts().rename_axis("type").reset_index(name="columns")
        ui.show(px.bar(t, x="columns", y="type", orientation="h", title="Column types"), 380)
    with b:
        qs = pd.DataFrame({"dimension": [k for k in q if k != "Overall"], "score": [v for k, v in q.items() if k != "Overall"]})
        fig = px.bar(qs, x="score", y="dimension", orientation="h", range_x=[0, 100], text=qs["score"].round(1), color="score",
                     color_continuous_scale=[[0, ui.BAD], [.6, ui.ACCENT], [1, ui.GOOD]], range_color=[40, 100], title="Data-quality dimensions")
        fig.update_coloraxes(showscale=False)
        ui.show(fig, 380)

    ms = state.memo("ms", lambda: profiling.missing_summary(df)).query("missing > 0").head(15)
    if len(ms):
        fig = px.bar(ms.sort_values("missing"), x="missing_pct", y="column", orientation="h", title="Columns with the most missing values (%)",
                     text="missing_pct", color_discrete_sequence=[ui.VIOLET])
        ui.show(fig, 120 + 28 * len(ms))
    else:
        st.success("No missing values ")

    st.subheader("Findings")
    ins = state.memo("ins", lambda: eda.auto_insights(df, types))
    for i in ins or ["Nothing striking found automatically; explore the EDA page."]:
        st.markdown(f"- {i}")

    st.subheader("Cleaning steps so far")
    if st.session_state["log"]:
        ui.table(pd.DataFrame(st.session_state["log"]), hide_index=True)
    else:
        st.caption("No cleaning steps applied yet. Head to **Data Cleaning**.")
