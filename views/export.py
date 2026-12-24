import io
import zipfile

import streamlit as st

from modules import charts, report, state, ui


def render():
    ui.hero("Export & Download", "Take the cleaned data, the preprocessed data, the analysis report and your charts with you.")
    if not state.require_data():
        return
    raw, df, types, log = state.raw(), state.work(), state.types(), st.session_state["log"]
    proc, figs = st.session_state.get("processed"), st.session_state.get("figs", {})
    base = (st.session_state.get("fname") or "dataset").rsplit(".", 1)[0]

    def offer(box, label, key, build, name, mime):
        """Build the file on request, then show its download button."""
        stamp = (st.session_state["ver"], proc is not None, len(figs))
        with box:
            if st.button(f"Prepare {label}", key=f"make_{key}", width="stretch"):
                with st.spinner(f"Preparing {label}"):
                    st.session_state[f"file_{key}"] = (stamp, build())
            ready = st.session_state.get(f"file_{key}")
            if ready and ready[0] == stamp:
                st.download_button(f"Download {label}", ready[1], name, mime, key=f"dl_{key}", type="primary", width="stretch")

    st.subheader("Cleaned data")
    st.caption(f"{df.shape[0]:,} rows, {df.shape[1]} columns. Large Excel files can take a minute.")
    a, b = st.columns(2)
    offer(a, "CSV", "csv", lambda: df.to_csv(index=False).encode("utf-8-sig"), f"{base}_cleaned.csv", "text/csv")
    offer(b, "Excel", "xlsx", lambda: report.build_excel(df, log, proc), f"{base}_cleaned.xlsx",
          "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    if proc is not None:
        st.subheader("Preprocessed data")
        st.caption(f"{proc.shape[0]:,} rows, {proc.shape[1]} columns")
        offer(st.columns(2)[0], "preprocessed CSV", "pre", lambda: proc.to_csv(index=False).encode("utf-8-sig"), f"{base}_preprocessed.csv", "text/csv")
    st.subheader("Analysis report")
    a, b = st.columns(2)
    offer(a, "HTML report", "html", lambda: report.build_html(raw, df, types, log, figs, base), f"{base}_report.html", "text/html")
    offer(b, "PDF report", "pdf", lambda: report.build_pdf(raw, df, types, log, figs, base), f"{base}_report.pdf", "application/pdf")

    st.subheader("Saved visualizations")
    if not figs:
        st.caption("No charts saved yet. Use **Save for the report** on the Visualization page.")
    else:
        st.write(f"{len(figs)} chart(s): " + ", ".join(figs))
        if not st.button("Prepare charts ZIP"):
            return
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for i, (n, f) in enumerate(figs.items(), 1):
                safe = "".join(ch if ch.isalnum() or ch in " _-" else "_" for ch in n)[:50]
                z.writestr(f"{i:02d}_{safe}.html", charts.to_html(f))
                png = charts.to_png(f)
                if png:
                    z.writestr(f"{i:02d}_{safe}.png", png)
        st.download_button("All charts (ZIP)", buf.getvalue(), f"{base}_charts.zip", "application/zip", width="stretch")
