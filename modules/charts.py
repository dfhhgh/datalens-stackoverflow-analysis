"""Chart factory: every chart is built from user-chosen columns."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

CHART_TYPES = ["Histogram", "Bar chart", "Pie chart", "Box plot", "Scatter plot", "Line chart", "Correlation heatmap"]
AGGS = ["count", "mean", "median", "sum", "min", "max"]


def _top(df, col, top_n):
    keep = df[col].astype(str).value_counts().head(top_n).index
    return df[df[col].astype(str).isin(keep)]


def make(df, kind, p):
    """p: dict of options (x, y, color, agg, bins, top_n, cols, method, horizontal, marginal, trend)."""
    x, y, color = p.get("x"), p.get("y"), p.get("color")
    color = None if color in (None, "(none)") else color
    y = None if y in (None, "(none)") else y
    top_n = p.get("top_n", 15)
    # the same column picked twice cannot be grouped on
    color = None if color == x else color
    if kind in ("Bar chart", "Pie chart", "Line chart") and y == x:
        y = None
    big = kind in ("Histogram", "Box plot") and len(df) > 20000
    if big:
        df = df.sample(20000, random_state=1)  # keeps the browser responsive
    if kind == "Histogram":
        d = df if color is None else _top(df, color, 10)
        if p.get("clip"):
            v = pd.to_numeric(d[x], errors="coerce")
            lo, hi = v.quantile(0.01), v.quantile(0.99)
            d = d[v.between(lo, hi)]
        fig = px.histogram(d, x=x, color=color, nbins=p.get("bins", 40), barmode="overlay", opacity=0.75,
                           marginal=p.get("marginal") or None, title=f"Distribution of {x}")
    elif kind == "Bar chart":
        d = _top(df, x, top_n)
        if y is None or p.get("agg", "count") == "count":
            g = d.groupby(d[x].astype(str), observed=True).size().reset_index(name="count")
            g.columns = [x, "count"]
            val, title = "count", f"Count of {x}"
        else:
            g = d.assign(**{y: pd.to_numeric(d[y], errors="coerce")}).groupby(d[x].astype(str), observed=True)[y].agg(p["agg"]).reset_index()
            g.columns = [x, y]
            val, title = y, f"{p['agg'].title()} of {y} by {x}"
        g = g.sort_values(val, ascending=bool(p.get("horizontal")))
        fig = (px.bar(g, y=x, x=val, orientation="h", color=val, color_continuous_scale="Teal", title=title, text_auto=".3s")
               if p.get("horizontal") else
               px.bar(g, x=x, y=val, color=val, color_continuous_scale="Teal", title=title, text_auto=".3s"))
        fig.update_coloraxes(showscale=False)
    elif kind == "Pie chart":
        s = df[x].astype(str).where(df[x].notna())
        if y is None or p.get("agg", "count") == "count":
            g = s.value_counts().rename_axis("name").reset_index(name="value")
        else:
            g = pd.to_numeric(df[y], errors="coerce").groupby(s).agg(p["agg"]).rename_axis("name").reset_index(name="value")
            g = g.sort_values("value", ascending=False)
        if len(g) > top_n:
            g = pd.concat([g.head(top_n), pd.DataFrame({"name": ["Other"], "value": [g["value"].iloc[top_n:].sum()]})])
        fig = px.pie(g, names="name", values="value", hole=0.45, title=f"Share of {x}")
    elif kind == "Box plot":
        d = df
        if color is not None:
            d = _top(d, color, 12)
        if x not in (None, "(none)"):
            d = _top(d, x, 15)
            fig = px.box(d, x=d[x].astype(str), y=y, color=color, points=False, title=f"{y} by {x}")
            fig.update_xaxes(title=x)
        else:
            fig = px.box(d, y=y, color=color, points="outliers", title=f"Box plot of {y}")
    elif kind == "Scatter plot":
        d = df.sample(min(len(df), p.get("sample", 5000)), random_state=1)
        d = d if color is None else _top(d, color, 10)
        fig = px.scatter(d, x=x, y=y, color=color, opacity=0.55, title=f"{y} vs {x}")
        ok = df[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
        if p.get("trend", True) and len(ok) > 2 and ok[x].nunique() > 1:
            k, m = np.polyfit(ok[x], ok[y], 1)
            xs = np.array([ok[x].min(), ok[x].max()])
            fig.add_scatter(x=xs, y=k * xs + m, mode="lines", name=f"trend (slope {k:.3g})", line=dict(color="#1C2321", width=3))
    elif kind == "Line chart":
        agg = p.get("agg", "mean")
        agg = "mean" if agg == "count" and y else agg
        d = df.copy()
        if color is not None:
            d = _top(d, color, 8)
        keys = [x] + ([color] if color else [])
        if y is None:
            g = d.groupby(keys, observed=True).size().reset_index(name="count")
            val = "count"
        else:
            d[y] = pd.to_numeric(d[y], errors="coerce")
            g = d.groupby(keys, observed=True)[y].agg(agg).reset_index()
            val = y
        g = g.sort_values(x)
        fig = px.line(g, x=x, y=val, color=color, markers=True, title=f"{val} over {x}")
    elif kind == "Correlation heatmap":
        cols = p.get("cols") or []
        cm = df[cols].apply(pd.to_numeric, errors="coerce").corr(method=p.get("method", "pearson"))
        fig = px.imshow(cm, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                        title=f"Correlation heatmap ({p.get('method', 'pearson')})")
    else:
        raise ValueError(kind)
    if big:
        fig.update_layout(title_text=f"{fig.layout.title.text} (sample of 20,000 rows)")
    return fig


def to_png(fig):
    """PNG bytes, or None if the image engine (kaleido) is unavailable."""
    try:
        return fig.to_image(format="png", width=1100, height=650, scale=2)
    except Exception:
        return None


def to_html(fig):
    return fig.to_html(include_plotlyjs="cdn", full_html=True).encode("utf-8")
