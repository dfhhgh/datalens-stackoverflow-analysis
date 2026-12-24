import pandas as pd
import plotly.express as px
import streamlit as st

from modules import eda, profiling, state, ui

KIND_LABEL = {"numeric": "numeric", "numeric_text": "numbers stored as text", "categorical": "categorical", "multi": "multi-value text",
              "text": "free text", "id": "identifier", "datetime": "date/time", "boolean": "boolean", "empty": "empty"}


def render():
    ui.hero("Data Explorer", "Look at the file the way pandas sees it: shape, types, first/last rows, statistics.")
    if not state.require_data():
        return
    df, types = state.work(), state.types()
    ui.kpis([("Rows", f"{len(df):,}", "", ui.ACCENT), ("Columns", df.shape[1], "", ui.VIOLET),
             ("Numeric", len(profiling.cols_of(types, "numeric")), "ready for maths", ui.GOOD),
             ("Categorical", len(profiling.cols_of(types, "categorical", "boolean", "multi", "text")), "text-like columns", "#C792EA"),
             ("Memory", f"{df.memory_usage(deep=True).sum() / 1e6:.1f} MB", "", ui.BAD)])
    view = ui.filter_panel(df, types, "exp")

    sec = ui.section(["Rows", "Columns & types", "Descriptive statistics", "Column profile"], "exp_sec")
    if sec == 0:
        c1, c2 = st.columns([1, 2])
        n = c1.slider("Rows to show", 5, 200, 10)
        mode = c2.radio("Show", ["First rows", "Last rows", "Random sample"], horizontal=True)
        ui.table(view.head(n) if mode == "First rows" else view.tail(n) if mode == "Last rows" else view.sample(min(n, len(view)), random_state=1))
        st.caption(f"Shape: **{view.shape[0]:,} rows × {view.shape[1]} columns**")
    if sec == 1:
        info = pd.DataFrame({"column": df.columns, "pandas dtype": df.dtypes.astype(str).values,
                             "detected kind": [KIND_LABEL[types[c]] for c in df.columns],
                             "non-null": df.notna().sum().values, "missing": df.isna().sum().values, "unique": df.nunique().values})
        ui.table(info, hide_index=True)
        a, b = st.columns(2)
        with a:
            st.markdown("**Numeric columns**")
            st.write(", ".join(f"`{c}`" for c in profiling.cols_of(types, "numeric")) or "—")
        with b:
            st.markdown("**Categorical / text columns**")
            st.write(", ".join(f"`{c}`" for c in profiling.cols_of(types, "categorical", "boolean", "multi", "text")) or "—")
        hints = [c for c in profiling.cols_of(types, "numeric_text")]
        if hints:
            st.warning("These look numeric but are stored as text, so convert them in **Data Cleaning**: " + ", ".join(f"`{c}`" for c in hints))
    if sec == 2:
        nums = profiling.cols_of(types, "numeric")
        if nums:
            st.markdown("**Numeric columns**")
            ui.table(eda.numeric_stats(view, nums).round(3), hide_index=True)
        cats = profiling.cols_of(types, "categorical", "boolean", "multi", "text")
        if cats:
            st.markdown("**Categorical columns**")
            ui.table(eda.categorical_stats(view, cats), hide_index=True)
    if sec == 3:
        col = st.selectbox("Column", list(df.columns))
        k = types[col]
        st.caption(f"Detected as **{KIND_LABEL[k]}** (pandas dtype `{df[col].dtype}`)")
        if k == "numeric":
            ui.show(px.histogram(ui.sample(view), x=col, nbins=50, marginal="box", title=f"{col}"), 480)
        elif k in ("categorical", "boolean", "text", "id", "numeric_text"):
            f = eda.frequency(view, col, 25)
            ui.show(px.bar(f, x="count", y=f["value"].astype(str), orientation="h", title=f"Most frequent values of {col}").update_yaxes(autorange="reversed", type="category", title=col), 120 + 24 * len(f))
        elif k == "multi":
            f = eda.multi_frequency(view, col, profiling.multi_sep(view[col]), 25)
            ui.show(px.bar(f, x="count", y="value", orientation="h", title=f"Items inside {col}").update_yaxes(autorange="reversed"), 120 + 24 * len(f))
        else:
            ui.table(view[col].describe().to_frame())
