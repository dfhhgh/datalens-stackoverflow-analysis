"""Exploratory data analysis helpers."""
import numpy as np
import pandas as pd
from scipy import stats


def numeric_stats(df, cols):
    rows = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        if x.empty:
            continue
        mode = x.mode()
        rows.append({"column": c, "count": len(x), "missing": int(df[c].isna().sum()), "mean": x.mean(), "median": x.median(),
                     "mode": mode.iloc[0] if len(mode) else np.nan, "std": x.std(), "min": x.min(),
                     "q1": x.quantile(.25), "q3": x.quantile(.75), "max": x.max(), "skew": x.skew()})
    return pd.DataFrame(rows)


def categorical_stats(df, cols):
    rows = []
    for c in cols:
        s = df[c].dropna()
        if s.empty:
            continue
        vc = s.astype(str).value_counts()
        rows.append({"column": c, "count": len(s), "missing": int(df[c].isna().sum()), "unique": int(s.nunique()),
                     "mode": vc.index[0], "mode freq": int(vc.iloc[0]), "mode %": round(vc.iloc[0] / len(s) * 100, 2)})
    return pd.DataFrame(rows)


def frequency(df, col, top_n=20, include_missing=False):
    vc = df[col].value_counts(dropna=not include_missing)
    out = vc.rename_axis("value").reset_index(name="count")
    out["percent"] = (out["count"] / out["count"].sum() * 100).round(2)
    out["cumulative %"] = out["percent"].cumsum().round(2)
    return out.head(top_n)


def multi_frequency(df, col, sep=";", top_n=20):
    s = df[col].dropna().astype(str)
    items = s.str.split(sep).explode().str.strip()
    items = items[items != ""]
    vc = items.value_counts().rename_axis("value").reset_index(name="count")
    vc["% of respondents"] = (vc["count"] / max(len(s), 1) * 100).round(2)
    return vc.head(top_n)


def group_agg(df, by, values, aggs):
    g = df.groupby(by, observed=True)[values].agg(aggs)
    if isinstance(g.columns, pd.MultiIndex):
        g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


def correlation(df, cols, method="pearson"):
    return df[cols].apply(pd.to_numeric, errors="coerce").corr(method=method)


def top_pairs(corr, n=10):
    m = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().rename("r").reset_index()
    m.columns = ["column A", "column B", "r"]
    return m.reindex(m["r"].abs().sort_values(ascending=False).index).head(n).reset_index(drop=True)


def relation(df, x, y, max_groups=15):
    """Pick the right analysis for two columns. Returns dict(kind, metrics, table)."""
    nx, ny = pd.api.types.is_numeric_dtype(df[x]), pd.api.types.is_numeric_dtype(df[y])
    d = df[[x, y]].dropna()
    if len(d) < 3:
        return {"kind": "none", "metrics": {"note": "Not enough rows"}, "table": pd.DataFrame()}
    if nx and ny:
        r, p = stats.pearsonr(d[x], d[y])
        rho, p2 = stats.spearmanr(d[x], d[y])
        return {"kind": "numeric × numeric", "table": pd.DataFrame(),
                "metrics": {"rows used": len(d), "Pearson r": round(r, 4), "Pearson p-value": f"{p:.3g}",
                            "Spearman ρ": round(rho, 4), "Spearman p-value": f"{p2:.3g}"}}
    if nx != ny:
        cat, num = (y, x) if nx else (x, y)
        top = d[cat].astype(str).value_counts().head(max_groups).index
        d = d[d[cat].astype(str).isin(top)]
        tab = d.groupby(d[cat].astype(str))[num].agg(["count", "mean", "median", "std", "min", "max"]).sort_values("mean", ascending=False)
        groups = [g[num].values for _, g in d.groupby(d[cat].astype(str)) if len(g) > 1]
        met = {"rows used": len(d), "groups": len(groups)}
        if len(groups) >= 2:
            f, p = stats.f_oneway(*groups)
            h, p2 = stats.kruskal(*groups)
            met.update({"ANOVA F": round(f, 3), "ANOVA p-value": f"{p:.3g}", "Kruskal-Wallis H": round(h, 3), "Kruskal p-value": f"{p2:.3g}"})
        return {"kind": "categorical × numeric", "table": tab.reset_index().rename(columns={cat: cat}), "metrics": met}
    xs = d[x].astype(str).isin(d[x].astype(str).value_counts().head(max_groups).index)
    ys = d[y].astype(str).isin(d[y].astype(str).value_counts().head(max_groups).index)
    d = d[xs & ys]
    ct = pd.crosstab(d[x].astype(str), d[y].astype(str))
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return {"kind": "categorical × categorical", "table": ct.reset_index(), "metrics": {"note": "Need ≥ 2 categories in each column"}}
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
    return {"kind": "categorical × categorical", "table": ct.reset_index(),
            "metrics": {"rows used": int(ct.values.sum()), "χ²": round(chi2, 2), "p-value": f"{p:.3g}", "Cramér's V": round(v, 4)}}


def auto_insights(df, types):
    """A few plain-language findings found without knowing the dataset."""
    out = []
    miss = df.isna().mean().sort_values(ascending=False)
    if len(miss) and miss.iloc[0] > 0:
        out.append(f"Most incomplete column: **{miss.index[0]}** ({miss.iloc[0]:.1%} missing).")
    nums = [c for c, k in types.items() if k == "numeric"]
    if len(nums) >= 2:
        pairs = top_pairs(correlation(df, nums), 1)
        if len(pairs):
            r = pairs.iloc[0]
            out.append(f"Strongest numeric relationship: **{r['column A']}** and **{r['column B']}** (r = {r['r']:.2f}).")
        sk = df[nums].skew().abs().sort_values(ascending=False)
        if sk.iloc[0] > 1:
            out.append(f"Most skewed column: **{sk.index[0]}** (skew {df[sk.index[0]].skew():.1f}); consider a median or a transform.")
    for c, k in types.items():
        if k == "categorical" and df[c].notna().any():
            vc = df[c].value_counts(normalize=True)
            if vc.iloc[0] > 0.6 and len(vc) > 2:
                out.append(f"**{c}** is dominated by one value: “{vc.index[0]}” ({vc.iloc[0]:.0%}).")
                break
    return out
