import pandas as pd
import plotly.express as px
import streamlit as st

from modules import cleaning as C
from modules import profiling, state, ui


def _apply(fn, step, *a, **kw):
    try:
        df, detail = fn(*a, **kw)
        state.commit(df, step, detail)
        st.rerun()
    except st.errors.StreamlitAPIException:
        raise
    except Exception as e:  # friendly error instead of a stack trace
        st.error(f"Could not apply **{step}**: {e}")


def render():
    ui.hero("Data Cleaning", "Detect problems, then choose which operations to apply. Every step is logged and can be undone.")
    if not state.require_data():
        return
    df, types = state.work(), state.types()
    c1, c2, _ = st.columns([1, 1, 4])
    if c1.button("Undo last step", disabled=not st.session_state["history"]):
        state.undo()
        st.rerun()
    if c2.button("Reset to original"):
        state.reset()
        st.rerun()

    sec = ui.section(["Diagnose", "Text & types", "Missing values", "Duplicates", "Outliers (IQR)", "Log"], "clean_sec")

    # ── 1 diagnose ─────────────────────────────────────────────────────────
    if sec == 0:
        ms = state.memo("ms", lambda: profiling.missing_summary(df))
        hid = state.memo("hid", lambda: profiling.hidden_missing(df))
        dup = state.memo("dup", lambda: profiling.duplicate_summary(df, types))
        ti = state.memo("ti", lambda: profiling.text_inconsistency(df, types))
        out = state.memo("out", lambda: profiling.outlier_summary(df, types))
        ui.kpis([("Missing cells (NaN)", f"{int(ms['missing'].sum()):,}", f"in {int((ms['missing'] > 0).sum())} columns", ui.VIOLET),
                 ("Hidden missing", f"{int(hid.sum()):,}", "‘unknown’, ‘N/A’, ‘missing’ …", ui.ACCENT),
                 ("Duplicates", f"{dup['exact'] + dup['near']:,}", f"{dup['exact']:,} exact, {dup['near']:,} near", ui.BAD),
                 ("Text issues", f"{len(ti)}", "columns with spaces / case variants", "#C792EA"),
                 ("IQR outliers", f"{int(out['outliers'].sum()) if len(out) else 0:,}", f"in {int((out['outliers'] > 0).sum()) if len(out) else 0} columns", ui.GOOD)])
        a, b = st.columns(2)
        with a:
            m = ms[ms["missing"] > 0].sort_values("missing")
            if len(m):
                ui.show(px.bar(m, x="missing", y="column", orientation="h", title="Missing values per column", text=m["missing_pct"].map("{:.1f}%".format)), 120 + 26 * len(m))
            else:
                st.success("No NaN values.")
        with b:
            if len(hid):
                h = hid.rename_axis("column").reset_index(name="cells").sort_values("cells")
                ui.show(px.bar(h, x="cells", y="column", orientation="h", title="Hidden missing values (look like data but mean ‘unknown’)", color_discrete_sequence=[ui.ACCENT]), 120 + 26 * len(h))
            else:
                st.success("No hidden missing tokens.")
        if dup["id_cols"]:
            st.caption("Identifier columns detected: " + ", ".join(f"`{c}` ({dup['dup_ids'][c]:,} repeated)" for c in dup["id_cols"]) +
                       ", near-duplicates = rows identical in every column except the identifier.")
        if len(ti):
            st.markdown("**Inconsistent text formatting**")
            ui.table(ti, hide_index=True)
        if len(out):
            st.markdown("**Outliers (IQR method, k = 1.5)**")
            ui.table(out.round(3), hide_index=True)

    # ── 2 text & types ─────────────────────────────────────────────────────
    if sec == 1:
        st.markdown("##### Standardize text")
        textcols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        ti = state.memo("ti", lambda: profiling.text_inconsistency(df, types))
        sel = st.multiselect("Columns", textcols, default=[c for c in ti["column"] if c in textcols], key="std_cols")
        a, b = st.columns(2)
        strip = a.checkbox("Trim leading/trailing spaces", True)
        case = b.selectbox("Letter case", ["lower", "upper", "title", "keep as is"])
        if st.button("Apply text standardization", disabled=not sel):
            _apply(C.standardize_text, "Standardize text", df, sel, strip, case)

        st.divider()
        st.markdown("##### Hidden missing values → NaN")
        hid = state.memo("hid", lambda: profiling.hidden_missing(df))
        st.caption("Words that mean ‘no data’. Add your own below (comma separated).")
        a, b = st.columns([2, 1])
        cols = a.multiselect("Columns", list(df.columns), default=list(hid.index), key="tok_cols")
        extra = b.text_input("Extra tokens", placeholder="e.g. prefer not to say, ?")
        toks = profiling.MISSING_TOKENS + [t.strip() for t in extra.split(",") if t.strip()]
        if st.button("Turn them into NaN", disabled=not cols):
            _apply(C.tokens_to_nan, "Hidden values → NaN", df, cols, toks)

        st.divider()
        st.markdown("##### Numbers stored as text → numeric")
        nt = profiling.cols_of(types, "numeric_text")
        a, b = st.columns([2, 1])
        cols = a.multiselect("Columns", list(df.columns), default=nt, key="num_cols")
        ext = b.checkbox("Extract number from text (‘8 hours’ → 8)", False)
        if st.button("Convert to numeric", disabled=not cols):
            _apply(C.to_numeric, "Convert to numeric", df, cols, ext)

        st.divider()
        st.markdown("##### Convert one column's data type")
        a, b, c = st.columns([2, 1, 1])
        col = a.selectbox("Column", list(df.columns), key="dt_col")
        tgt = b.selectbox("Convert to", ["integer", "float", "text", "category", "datetime", "boolean"])
        c.markdown("<br>", unsafe_allow_html=True)
        c.caption(f"now: `{df[col].dtype}`")
        if st.button("Convert type"):
            _apply(C.convert_dtype, "Convert data type", df, col, tgt)

    # ── 3 missing ──────────────────────────────────────────────────────────
    if sec == 2:
        ms = state.memo("ms", lambda: profiling.missing_summary(df))
        st.markdown(f"**{int((ms['missing'] > 0).sum())}** columns have missing values, **{int(df.isna().any(axis=1).sum()):,}** rows contain at least one.")
        thr = st.slider("Drop columns with more than … % missing", 0, 100, 60)
        n_drop = int((df.isna().mean() * 100 > thr).sum())
        if st.button(f"Drop {n_drop} column(s) above {thr}%", disabled=n_drop == 0):
            _apply(C.drop_high_missing, "Drop mostly-empty columns", df, thr)
        st.divider()
        with_na = ms[ms["missing"] > 0]["column"].tolist()
        num_c = [c for c in with_na if pd.api.types.is_numeric_dtype(df[c]) and types[c] != "boolean"]
        cat_c = [c for c in with_na if c not in num_c]
        a, b = st.columns(2)
        with a:
            st.markdown("**Numeric columns**")
            ns = st.selectbox("Strategy", C.NUM_STRATEGIES, index=1, key="ns")
            ncols = st.multiselect("Apply to", num_c, default=num_c, key="ncols")
            nconst = st.number_input("Constant value", value=0.0) if ns == "constant" else 0.0
        with b:
            st.markdown("**Categorical / text columns**")
            cs = st.selectbox("Strategy", C.CAT_STRATEGIES, key="cs")
            ccols = st.multiselect("Apply to", cat_c, default=cat_c, key="ccols")
            cconst = st.text_input("Constant text", "Unknown") if cs == "constant" else "Unknown"
        if ns == "drop rows" or cs == "drop rows":
            st.warning("‘drop rows’ can remove a large part of the data. Check the row count in the log afterwards.")
        if st.button("Apply missing-value handling", disabled=not (ncols or ccols)):
            _apply(C.impute, "Handle missing values", df, ncols, ns, ccols, cs, nconst, cconst)

    # ── 4 duplicates ───────────────────────────────────────────────────────
    if sec == 3:
        dup = state.memo("dup", lambda: profiling.duplicate_summary(df, types))
        a, b = st.columns(2)
        a.metric("Exact duplicate rows", f"{dup['exact']:,}")
        b.metric("Near-duplicates (differ only by identifier)", f"{dup['near']:,}")
        mode = st.radio("Remove", ["Exact duplicates (all columns)", "Duplicates ignoring identifier columns", "Custom columns"], horizontal=True)
        subset = None
        if mode.startswith("Duplicates ignoring"):
            subset = dup["subset"]
            st.caption("Compared on: " + (", ".join(f"`{c}`" for c in subset) or "—") + " (identifiers: " + (", ".join(dup["id_cols"]) or "none") + ")")
        elif mode == "Custom columns":
            subset = st.multiselect("Columns that define a duplicate", list(df.columns))
        keep = st.selectbox("Keep", ["first", "last"])
        if st.button("Remove duplicates", disabled=(mode == "Custom columns" and not subset) or (mode.startswith("Duplicates ignoring") and not dup["id_cols"])):
            _apply(C.drop_duplicates, "Remove duplicates", df, subset, keep, mode.startswith("Duplicates ignoring"))
        if dup["exact"]:
            with st.expander("Show some exact duplicates"):
                ui.table(df[df.duplicated(keep=False)].head(20))

    # ── 5 outliers ─────────────────────────────────────────────────────────
    if sec == 4:
        nums = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and types[c] not in ("id", "boolean")]
        if not nums:
            st.info("No numeric columns. Convert text numbers first (Text & types tab).")
        else:
            k = st.slider("IQR multiplier (k)", 0.5, 5.0, 1.5, 0.5, help="Outlier if value < Q1 − k·IQR or > Q3 + k·IQR")
            out = profiling.outlier_summary(df, types, k)
            ui.table(out.round(3), hide_index=True)
            col = st.selectbox("Look at a column", nums)
            ui.show(px.box(df, y=col, points="outliers", title=f"{col}: box plot"), 380)
            cols = st.multiselect("Columns to treat", nums, default=[c for c in nums if len(out) and c in out[out["outliers"] > 0]["column"].values])
            act = st.radio("Action", ["cap", "set NaN", "remove rows"], horizontal=True,
                           help="cap = clip to the IQR bounds, set NaN = then impute, remove rows = drop the rows")
            if st.button("Apply IQR treatment", disabled=not cols):
                _apply(C.handle_outliers, "Treat outliers (IQR)", df, cols, k, act)
            st.divider()
            st.markdown("##### Or define a valid range yourself (e.g. age between 0 and 100)")
            a, b, c, d = st.columns(4)
            rc = a.selectbox("Column", nums, key="rc")
            lo = b.number_input("Min allowed", value=float(df[rc].min()), key="lo")
            hi = c.number_input("Max allowed", value=float(df[rc].max()), key="hi")
            ra = d.selectbox("Outside the range", ["set NaN", "remove rows"], key="ra")
            bad = int(((df[rc] < lo) | (df[rc] > hi)).sum())
            st.caption(f"{bad:,} values are outside this range.")
            if st.button("Apply valid range", disabled=bad == 0):
                _apply(C.apply_range, "Apply valid range", df, rc, lo, hi, ra)

    # ── 6 log ──────────────────────────────────────────────────────────────
    if sec == 5:
        if st.session_state["log"]:
            ui.table(pd.DataFrame(st.session_state["log"]), hide_index=True)
            lg = pd.DataFrame(st.session_state["log"])
            ui.show(px.line(lg, x="Step", y="Rows", markers=True, title="Rows after each step"), 320)
        else:
            st.info("No steps yet.")
