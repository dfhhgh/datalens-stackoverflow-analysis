"""Analysis report (HTML + PDF) and Excel export."""
import html
import io
from datetime import datetime

import numpy as np
import pandas as pd

from . import eda, profiling
from .charts import to_png


def _summary(raw, df, types):
    q = profiling.quality_score(df, types)
    d = profiling.duplicate_summary(df, types)
    return {
        "Rows (original → current)": f"{len(raw):,} → {len(df):,}",
        "Columns (original → current)": f"{raw.shape[1]} → {df.shape[1]}",
        "Missing cells (original → current)": f"{int(raw.isna().sum().sum()):,} → {int(df.isna().sum().sum()):,}",
        "Exact duplicate rows now": f"{d['exact']:,}",
        "Near-duplicate rows now": f"{d['near']:,}",
        "Data-quality score now": f"{q['Overall']:.1f} / 100",
    }, q


def _tables(raw, df, types, log):
    nums = profiling.cols_of(types, "numeric")
    cats = profiling.cols_of(types, "categorical")
    t = {}
    t["Missing values (current data)"] = profiling.missing_summary(df).query("missing > 0").head(25)
    t["Outliers by IQR (current data)"] = profiling.outlier_summary(df, types).head(25)
    if nums:
        t["Descriptive statistics: numeric"] = eda.numeric_stats(df, nums[:25]).round(3)
    if cats:
        t["Descriptive statistics: categorical"] = eda.categorical_stats(df, cats[:25])
    if len(nums) >= 2:
        t["Strongest correlations"] = eda.top_pairs(eda.correlation(df, nums), 10).round(3)
    t["Cleaning log"] = pd.DataFrame(log) if log else pd.DataFrame({"Step": ["(no cleaning steps applied)"]})
    return t


def build_html(raw, df, types, log, figs, name="dataset"):
    summ, q = _summary(raw, df, types)
    css = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:30px auto;padding:0 20px;color:#1c2333}"
           "h1{border-bottom:4px solid #1F5C73;padding-bottom:8px}h2{margin-top:36px;color:#26324f}"
           "table{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}th,td{border:1px solid #d5dae6;padding:5px 8px;text-align:left}"
           "th{background:#eef1f8}.kpi{display:inline-block;background:#f4f6fb;border-left:4px solid #1F5C73;padding:8px 14px;margin:4px;border-radius:6px}")
    parts = [f"<html><head><meta charset='utf-8'><title>Analysis report</title><style>{css}</style></head><body>",
             f"<h1>Analysis report: {html.escape(name)}</h1><p>Generated {datetime.now():%Y-%m-%d %H:%M}</p><h2>Summary</h2>"]
    parts += [f"<div class='kpi'><b>{html.escape(k)}</b><br>{html.escape(v)}</div>" for k, v in summ.items()]
    parts.append("<h2>Data-quality score</h2>" + pd.DataFrame({"Dimension": q.keys(), "Score (0-100)": [round(v, 1) for v in q.values()]}).to_html(index=False))
    for title, t in _tables(raw, df, types, log).items():
        parts.append(f"<h2>{html.escape(title)}</h2>" + t.to_html(index=False, na_rep="", border=0))
    if figs:
        parts.append("<h2>Saved visualizations</h2>")
        for i, (n, f) in enumerate(figs.items()):
            parts.append(f"<h3>{html.escape(n)}</h3>" + f.to_html(include_plotlyjs="cdn" if i == 0 else False, full_html=False))
    parts.append("</body></html>")
    return "\n".join(parts).encode("utf-8")


def build_pdf(raw, df, types, log, figs, name="dataset"):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    summ, q = _summary(raw, df, types)
    ss = getSampleStyleSheet()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=1.2 * cm, rightMargin=1.2 * cm, topMargin=1.2 * cm, bottomMargin=1.2 * cm)
    W = landscape(A4)[0] - 2.4 * cm

    def tbl(t, max_rows=30):
        t = t.head(max_rows).copy()
        t = t.map(lambda v: f"{v:.3g}" if isinstance(v, (float, np.floating)) else str(v)[:40]) if hasattr(t, "map") else t.applymap(str)
        data = [list(map(str, t.columns))] + t.values.tolist()
        k = Table(data, repeatRows=1, colWidths=[W / max(len(t.columns), 1)] * len(t.columns))
        k.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#26324f")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                               ("FONTSIZE", (0, 0), (-1, -1), 7), ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#b8c0d4")),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6fb")])]))
        return k

    story = [Paragraph(f"Analysis report: {html.escape(name)}", ss["Title"]), Paragraph(f"Generated {datetime.now():%Y-%m-%d %H:%M}", ss["Normal"]),
             Spacer(1, 10), Paragraph("Summary", ss["Heading2"]),
             tbl(pd.DataFrame({"Item": summ.keys(), "Value": summ.values()})), Spacer(1, 8),
             Paragraph("Data-quality score (heuristic)", ss["Heading2"]),
             tbl(pd.DataFrame({"Dimension": q.keys(), "Score (0-100)": [round(v, 1) for v in q.values()]}))]
    for title, t in _tables(raw, df, types, log).items():
        story += [Spacer(1, 8), Paragraph(html.escape(title), ss["Heading2"]), tbl(t)]
    imgs = [(n, to_png(f)) for n, f in (figs or {}).items()]
    imgs = [(n, b) for n, b in imgs if b]
    if imgs:
        story.append(PageBreak())
        story.append(Paragraph("Saved visualizations", ss["Heading2"]))
        for n, b in imgs:
            story += [Paragraph(html.escape(n), ss["Heading3"]), Image(io.BytesIO(b), width=W * 0.7, height=W * 0.7 * 650 / 1100), Spacer(1, 6)]
    doc.build(story)
    return buf.getvalue()


def build_excel(df, log, processed=None):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="Cleaned data", index=False)
        if processed is not None:
            processed.to_excel(w, sheet_name="Preprocessed", index=False)
        (pd.DataFrame(log) if log else pd.DataFrame({"Step": ["(none)"]})).to_excel(w, sheet_name="Cleaning log", index=False)
    return buf.getvalue()
