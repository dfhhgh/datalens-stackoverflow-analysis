import pandas as pd
import plotly.express as px
import streamlit as st

from modules import eda, profiling, state, ui


def render():
    ui.hero("Exploratory Data Analysis", "Statistics, frequencies, group-by, correlation and the relationship between any two columns.")
    if not state.require_data():
        return
    df, types = state.work(), state.types()
    view = ui.filter_panel(df, types, "eda")
    nums = profiling.cols_of(types, "numeric")
    cats = profiling.cols_of(types, "categorical", "boolean")
    multis = profiling.cols_of(types, "multi")
    anycols = [c for c in df.columns if types[c] not in ("empty",)]

    sec = ui.section(["Descriptive statistics", "Frequency distributions", "Group-by & aggregation", "Correlation", "Relationship between two columns"], "eda_sec")

    if sec == 0:
        if nums:
            sel = st.multiselect("Numeric columns", nums, default=nums[:12])
            s = eda.numeric_stats(view, sel).round(3)
            ui.table(s, hide_index=True)
            if len(s):
                m = st.selectbox("Compare one statistic across columns", ["mean", "median", "std", "min", "max", "skew"])
                ui.show(px.bar(s, x="column", y=m, title=f"{m} per column", color_discrete_sequence=[ui.ACCENT]), 360)
        if cats:
            st.markdown("**Categorical columns** (mode = most frequent value)")
            ui.table(eda.categorical_stats(view, cats), hide_index=True)

    if sec == 1:
        pool = cats + [c for c in profiling.cols_of(types, "text", "numeric_text", "id")] + nums + multis
        if not pool:
            st.info("No columns to show.")
        else:
            a, b, c = st.columns(3)
            col = a.selectbox("Column", pool, key="fq_col")
            top = b.slider("Top values", 5, 50, 15)
            miss = c.checkbox("Count missing as a value", False)
            if col in multis:
                sep = st.text_input("Separator inside the cell", profiling.multi_sep(view[col]))
                f = eda.multi_frequency(view, col, sep, top)
                st.caption("Each cell holds several answers, so we split it and count every item. Percentages = share of respondents who gave that answer.")
                ui.show(px.bar(f, x="count", y="value", orientation="h", text="% of respondents", title=f"Most common items in {col}").update_yaxes(autorange="reversed", type="category"), 140 + 24 * len(f))
            else:
                f = eda.frequency(view, col, top, miss)
                ui.show(px.bar(f, x="count", y=f["value"].astype(str), orientation="h", text="percent", title=f"Frequency of {col}").update_yaxes(autorange="reversed", title=col, type="category"), 140 + 24 * len(f))
            ui.table(f, hide_index=True)

    if sec == 2:
        if not (cats or multis) or not nums:
            st.info("Group-by needs at least one categorical and one numeric column.")
        else:
            a, b = st.columns(2)
            by = a.multiselect("Group by", cats + profiling.cols_of(types, "text"), default=cats[:1], max_selections=3)
            vals = b.multiselect("Aggregate columns", nums, default=nums[:1])
            aggs = st.multiselect("Aggregations", ["count", "mean", "median", "sum", "min", "max", "std"], default=["count", "mean", "median"])
            if by and vals and aggs:
                g = eda.group_agg(view, by, vals, aggs)
                n = st.slider("Rows to show", 5, 100, 25)
                key = st.selectbox("Sort by", [c for c in g.columns if c not in by])
                g = g.sort_values(key, ascending=False)
                ui.table(g.head(n).round(3), hide_index=True)
                if len(by) == 1:
                    ui.show(px.bar(g.head(15), x=by[0], y=key, color=key, color_continuous_scale="Teal", title=f"{key} by {by[0]}").update_coloraxes(showscale=False), 400)

    if sec == 3:
        if len(nums) < 2:
            st.info("Need at least two numeric columns.")
        else:
            a, b = st.columns([3, 1])
            sel = a.multiselect("Columns", nums, default=nums[:12], key="cc")
            meth = b.selectbox("Method", ["pearson", "spearman", "kendall"])
            if len(sel) >= 2:
                cm = eda.correlation(view, sel, meth)
                ui.show(px.imshow(cm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto", title="Correlation matrix"), 120 + 48 * len(sel))
                st.markdown("**Strongest pairs**")
                ui.table(eda.top_pairs(cm, 10).round(3), hide_index=True)

    if sec == 4:
        if len(anycols) < 2:
            st.info("Need two columns.")
        else:
            a, b = st.columns(2)
            x = a.selectbox("Column A", anycols, key="rx")
            y = b.selectbox("Column B", [c for c in anycols if c != x], key="ry")
            try:
                r = eda.relation(view, x, y)
                st.markdown(f"**Analysis type:** {r['kind']}")
                st.dataframe(pd.DataFrame({"metric": list(r["metrics"]), "value": [str(v) for v in r["metrics"].values()]}), hide_index=True, width="stretch")
                if r["kind"] == "numeric × numeric":
                    ui.show(px.density_heatmap(ui.sample(view), x=x, y=y, nbinsx=40, nbinsy=40, color_continuous_scale="Teal", title=f"{y} vs {x}"), 420)
                elif r["kind"] == "categorical × numeric":
                    num, cat = (x, y) if pd.api.types.is_numeric_dtype(view[x]) else (y, x)
                    ui.show(px.bar(r["table"], x=cat, y="mean", error_y="std", title=f"Mean {num} by {cat} (bars = ± std)", color_discrete_sequence=[ui.ACCENT]), 420)
                    ui.table(r["table"].round(3), hide_index=True)
                elif len(r["table"]):
                    ct = r["table"].set_index(r["table"].columns[0])
                    ui.show(px.imshow(ct, text_auto=True, color_continuous_scale="Teal", aspect="auto", title=f"{x} × {y} (counts)"), 480)
            except Exception as e:
                st.error(f"Could not analyse these two columns: {e}")
