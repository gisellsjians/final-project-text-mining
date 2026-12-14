"""Grafik Plotly dengan gaya seragam (font, grid, warna) + pembungkus tampil di Streamlit."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import config as C
from core.data import hex_alpha

FONT = "Plus Jakarta Sans, Inter, Segoe UI, sans-serif"
PLOT_CONFIG = {"displayModeBar": False, "responsive": True}


def style(fig: go.Figure, height: int = 360, legend_bottom: bool = False, margin=None) -> go.Figure:
    fig.update_layout(
        height=height, template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, size=12, color=C.COLORS["text"]),
        margin=margin or dict(l=8, r=8, t=10, b=10),
        hoverlabel=dict(bgcolor="white", bordercolor=C.COLORS["border"], font=dict(family=FONT, size=12)),
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, font=dict(size=11))
        if legend_bottom else dict(font=dict(size=11)),
    )
    fig.update_xaxes(gridcolor="#EDF2F8", zerolinecolor="#DCE6F2", linecolor="#DCE6F2", tickfont=dict(color=C.COLORS["muted"]))
    fig.update_yaxes(gridcolor="#EDF2F8", zerolinecolor="#DCE6F2", linecolor="#DCE6F2", tickfont=dict(color=C.COLORS["muted"]))
    return fig


def show(fig: go.Figure, key: str | None = None):
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOT_CONFIG, key=key)


def _short(s: str, n: int = 28) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


# ------------------------------------------------------------------ scatter
def cluster_scatter(pts: pd.DataFrame, xcol: str, ycol: str, label_col: str, names: dict, colors: dict,
                    unit: str = "Klaster", marker_size: int = 5, new_points=None, axis_names=("Komponen 1", "Komponen 2"),
                    height: int = 400) -> go.Figure:
    fig = go.Figure()
    for c in sorted(names):
        sub = pts[pts[label_col] == c]
        if sub.empty:
            continue
        fig.add_trace(go.Scattergl(
            x=sub[xcol], y=sub[ycol], mode="markers", name=f"{unit} {c} · {_short(names[c], 22)}",
            marker=dict(size=marker_size, color=colors[c], opacity=.72, line=dict(width=0)),
            customdata=np.stack([sub["content"].str.slice(0, 110)], axis=-1) if "content" in sub else None,
            hovertemplate=f"<b>{unit} {c}</b> · {names[c]}<br>%{{customdata[0]}}<extra></extra>"))
    if new_points is not None and len(new_points):
        fig.add_trace(go.Scatter(x=new_points[:, 0], y=new_points[:, 1], mode="markers", name="Ulasan Anda",
                                 marker=dict(symbol="star", size=20, color=C.COLORS["navy"], line=dict(color="white", width=2)),
                                 hovertemplate="<b>Ulasan Anda</b><extra></extra>"))
    style(fig, height, legend_bottom=True, margin=dict(l=8, r=8, t=6, b=8))
    fig.update_xaxes(title=dict(text=axis_names[0], font=dict(size=11, color=C.COLORS["muted"])))
    fig.update_yaxes(title=dict(text=axis_names[1], font=dict(size=11, color=C.COLORS["muted"])))
    fig.update_layout(legend=dict(y=-0.2, itemsizing="constant"))
    return fig


# ------------------------------------------------------------------ distribusi
def donut(summary: pd.DataFrame, colors: dict, center_value: str, center_label: str, height: int = 250) -> go.Figure:
    fig = go.Figure(go.Pie(
        labels=[f"{r.cluster} · {r.nama}" for r in summary.itertuples()], values=summary["n"], hole=.64, sort=False,
        marker=dict(colors=[colors[c] for c in summary["cluster"]], line=dict(color="white", width=3)),
        textinfo="none", hovertemplate="<b>%{label}</b><br>%{value:,} ulasan · %{percent}<extra></extra>"))
    fig.add_annotation(text=f"<b style='font-size:26px'>{center_value}</b><br><span style='color:{C.COLORS['muted']}'>{center_label}</span>",
                       showarrow=False, font=dict(family=FONT, size=13, color=C.COLORS["text"]))
    style(fig, height, margin=dict(l=0, r=0, t=0, b=0))
    fig.update_layout(showlegend=False)
    return fig


def hbar_distribution(summary: pd.DataFrame, colors: dict, height: int | None = None) -> go.Figure:
    s = summary.sort_values("pct")
    fig = go.Figure(go.Bar(
        x=s["pct"], y=[f"{r.cluster} · {_short(r.nama, 34)}" for r in s.itertuples()], orientation="h",
        marker=dict(color=[colors[c] for c in s["cluster"]], cornerradius=6),
        text=[f"{p:.1f}%".replace(".", ",") for p in s["pct"]], textposition="outside", cliponaxis=False,
        customdata=s["n"], hovertemplate="%{y}<br>%{customdata:,} ulasan (%{x:.1f}%)<extra></extra>"))
    style(fig, height or max(220, 34 * len(s) + 40), margin=dict(l=8, r=40, t=6, b=8))
    fig.update_xaxes(showgrid=False, showticklabels=False, range=[0, s["pct"].max() * 1.18])
    fig.update_yaxes(showgrid=False, automargin=True, ticksuffix="  ")
    return fig


def sentiment_stacked(summary: pd.DataFrame, height: int | None = None) -> go.Figure:
    s = summary.sort_values("cluster", ascending=False)
    ylab = [f"{r.cluster} · {_short(r.nama, 30)}" for r in s.itertuples()]
    fig = go.Figure()
    for key, col, name in [("neg", C.SENTIMENT_COLORS["negatif"], "Negatif (1–2)"),
                           ("net", C.SENTIMENT_COLORS["netral"], "Netral (3)"),
                           ("pos", C.SENTIMENT_COLORS["positif"], "Positif (4–5)")]:
        fig.add_trace(go.Bar(x=s[key], y=ylab, orientation="h", name=name, marker=dict(color=col),
                             text=[f"{v:.0f}%" if v >= 9 else "" for v in s[key]], textposition="inside",
                             textangle=0, insidetextfont=dict(color="white", size=11),
                             hovertemplate=f"%{{y}}<br>{name}: %{{x:.1f}}%<extra></extra>"))
    fig.update_layout(barmode="stack")
    style(fig, height or max(240, 36 * len(s) + 70), legend_bottom=True)
    fig.update_yaxes(automargin=True, ticksuffix="  ")
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showgrid=False)
    return fig


def score_bars(scores: np.ndarray, names: dict, colors: dict, model: str, unit: str) -> go.Figure:
    idx = list(range(len(scores)))
    best = int(np.argmin(scores)) if model == "K-Means" else int(np.argmax(scores))
    fig = go.Figure(go.Bar(
        x=scores, y=[f"{unit} {i} · {_short(names.get(i, str(i)), 26)}" for i in idx], orientation="h",
        marker=dict(color=[colors[i] if i == best else hex_alpha(colors[i], .35) for i in idx], cornerradius=5),
        text=[f"{v:.3f}".replace(".", ",") for v in scores], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    style(fig, max(200, 30 * len(idx) + 30), margin=dict(l=8, r=46, t=4, b=4))
    fig.update_yaxes(autorange="reversed", showgrid=False, automargin=True, ticksuffix="  ")
    fig.update_xaxes(showticklabels=False, showgrid=False, range=[0, max(scores.max(), 1e-9) * 1.2])
    return fig


# ------------------------------------------------------------------ skenario & evaluasi
def metric_vs_k(df: pd.DataFrame, metric: str, title: str, model_colors: dict, best: dict | None = None,
                height: int = 260, lower_better: bool = False) -> go.Figure:
    fig = go.Figure()
    for m, col in model_colors.items():
        sub = df[df["model"] == m].sort_values("K")
        if sub.empty or sub[metric].isna().all():
            continue
        fig.add_trace(go.Scatter(x=sub["K"], y=sub[metric], mode="lines+markers", name=m,
                                 line=dict(color=col, width=2.4, shape="spline", smoothing=.5),
                                 marker=dict(size=7, color="white", line=dict(color=col, width=2)),
                                 hovertemplate=f"{m} · K=%{{x}}<br>{title}: %{{y:.3f}}<extra></extra>"))
        if best and m in best:
            b = sub[sub["K"] == best[m]]
            if len(b):
                fig.add_trace(go.Scatter(x=b["K"], y=b[metric], mode="markers", showlegend=False,
                                         marker=dict(size=13, color=col, symbol="circle", line=dict(color="white", width=2)),
                                         hovertemplate=f"{m}: K terbaik = %{{x}}<extra></extra>"))
    style(fig, height, margin=dict(l=8, r=8, t=34, b=8))
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.13, yanchor="bottom", font=dict(size=11)))
    fig.update_layout(title=dict(text=f"<b>{title}</b>" + (" <span style='font-size:11px;color:#75869A'>(lebih kecil lebih baik)</span>" if lower_better else ""),
                                 x=0, y=.98, font=dict(size=13)))
    fig.update_xaxes(tickvals=sorted(df["K"].unique()), ticktext=[f"K={k}" for k in sorted(df["K"].unique())])
    return fig


def heatmap(mat: pd.DataFrame, colorscale=None, fmt: str = ".2f", height: int = 320, zmin=None, zmax=None,
            suffix: str = "") -> go.Figure:
    colorscale = colorscale or [[0, "#F5F8FC"], [.5, "#79BCEB"], [1, "#0B315B"]]
    z = mat.values.astype(float)
    text = [[("" if np.isnan(v) else f"{v:{fmt}}{suffix}") for v in row] for row in z]
    fig = go.Figure(go.Heatmap(z=z, x=list(mat.columns), y=list(mat.index), colorscale=colorscale, zmin=zmin, zmax=zmax,
                               text=text, texttemplate="%{text}", textfont=dict(size=12), xgap=3, ygap=3,
                               hovertemplate="%{y} × %{x}: %{z:.3f}<extra></extra>", colorbar=dict(thickness=10, outlinewidth=0)))
    style(fig, height, margin=dict(l=8, r=8, t=8, b=8))
    fig.update_xaxes(showgrid=False, side="top", tickangle=0)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return fig


def monthly_trend(df: pd.DataFrame, label_col: str, names: dict, colors: dict, unit: str, share: bool = True,
                  height: int = 340) -> go.Figure:
    g = df.dropna(subset=[label_col]).groupby(["bulan", label_col]).size().unstack(fill_value=0)
    if share:
        g = g.div(g.sum(1), axis=0) * 100
    fig = go.Figure()
    for c in g.columns:
        c = int(c)
        fig.add_trace(go.Scatter(x=g.index, y=g[c], mode="lines", stackgroup="one" if share else None,
                                 name=f"{unit} {c} · {_short(names.get(c, str(c)), 22)}",
                                 line=dict(color=colors.get(c, "#999"), width=1.6 if share else 2.4),
                                 fillcolor=hex_alpha(colors.get(c, "#999999"), .55) if share else None,
                                 hovertemplate=f"{names.get(c, c)}<br>%{{x|%b %Y}}: %{{y:.1f}}{'%' if share else ''}<extra></extra>"))
    style(fig, height, legend_bottom=True)
    fig.update_yaxes(ticksuffix="%" if share else "", range=[0, 100] if share else None)
    fig.update_xaxes(dtick="M1", tickformat="%b\n%Y")
    return fig


def ari_range(df: pd.DataFrame, model_colors: dict, height: int = 260) -> go.Figure:
    fig = go.Figure()
    models = [m for m in model_colors if m in df["model"].unique()]
    offs = np.linspace(-.35, .35, len(models)) if len(models) > 1 else [0]
    for off, m in zip(offs, models):
        sub = df[df["model"] == m].sort_values("K")
        col = model_colors[m]
        fig.add_trace(go.Scatter(x=sub["K"] + off, y=sub["ARI_median"], mode="markers", name=m,
                                 marker=dict(size=9, color=col),
                                 error_y=dict(type="data", symmetric=False, array=sub["ARI_maks"] - sub["ARI_median"],
                                              arrayminus=sub["ARI_median"] - sub["ARI_min"], color=hex_alpha(col, .6), thickness=2, width=4),
                                 customdata=np.stack([sub["K"], sub["ARI_min"], sub["ARI_maks"]], -1),
                                 hovertemplate=f"{m} · K=%{{customdata[0]}}<br>median %{{y:.3f}} (min %{{customdata[1]:.3f}}, maks %{{customdata[2]:.3f}})<extra></extra>"))
    style(fig, height, margin=dict(l=8, r=8, t=34, b=8))
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.13, yanchor="bottom", font=dict(size=11)))
    fig.update_layout(title=dict(text="<b>Sebaran ARI antar-subsampel</b> <span style='font-size:11px;color:#75869A'>(titik = median, garis = min–maks)</span>",
                                 x=0, y=.98, font=dict(size=13)))
    fig.update_xaxes(tickvals=sorted(df["K"].unique()), ticktext=[f"K={k}" for k in sorted(df["K"].unique())])
    fig.update_yaxes(range=[0, 1.02])
    return fig


def grouped_bars(df: pd.DataFrame, cat_col: str, metrics: list[tuple[str, str]], colors: list[str], height: int = 300,
                 best_highlight: str | None = None) -> go.Figure:
    fig = go.Figure()
    for (m, label), col in zip(metrics, colors):
        fig.add_trace(go.Bar(x=df[cat_col], y=df[m], name=label, marker=dict(color=col, cornerradius=4),
                             text=[f"{v:.2f}" if pd.notna(v) else "" for v in df[m]], textposition="outside",
                             textfont=dict(size=10), hovertemplate=f"%{{x}}<br>{label}: %{{y:.3f}}<extra></extra>"))
    fig.update_layout(barmode="group", bargap=.28, bargroupgap=.08)
    style(fig, height, legend_bottom=True)
    fig.update_yaxes(range=[0, 1.12])
    return fig


def donut_svg(summary: pd.DataFrame, colors: dict, center_value: str, center_label: str,
              size: int = 158, thickness: int = 20) -> str:
    """Donat SVG murni: ukurannya pasti, tidak terpotong kolom sempit; tooltip lewat <title>."""
    import html as _h
    import math
    r = (size - thickness) / 2 - 3
    circ = 2 * math.pi * r
    total = float(summary["n"].sum()) or 1.0
    cx = cy = size / 2
    segs, offset = [], 0.0
    for row in summary.sort_values("pct", ascending=False).itertuples():
        frac = row.n / total
        length = max(frac * circ - 2.2, 0.6)          # celah tipis antar-segmen
        segs.append(f'<circle class="seg" cx="{cx}" cy="{cy}" r="{r:.2f}" fill="none" stroke="{colors[row.cluster]}" '
                    f'stroke-width="{thickness}" stroke-dasharray="{length:.2f} {circ - length:.2f}" '
                    f'stroke-dashoffset="{-offset:.2f}" transform="rotate(-90 {cx} {cy})">'
                    f'<title>{_h.escape(row.nama)}: {f"{int(row.n):,}".replace(",", ".")} ulasan '
                    f'({f"{frac * 100:.1f}".replace(".", ",")}%)</title></circle>')
        offset += frac * circ
    return (f'<svg class="donut" viewBox="0 0 {size} {size}" role="img" aria-label="Distribusi">'
            f'<circle cx="{cx}" cy="{cy}" r="{r:.2f}" fill="none" stroke="#EEF3F9" stroke-width="{thickness}"/>'
            f'{"".join(segs)}<text x="{cx}" y="{cy + 4}" text-anchor="middle" class="d-val">{center_value}</text>'
            f'<text x="{cx}" y="{cy + 22}" text-anchor="middle" class="d-lab">{center_label}</text></svg>')
