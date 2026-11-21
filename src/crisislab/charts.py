"""Plotly figures shared by the report script and the Streamlit app."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

# Reference categorical palette, slots 1-4 (validated: adjacent CVD dE >= 9.1 on light surface).
# Slots 3-4 are below 3:1 contrast, so every highlighted line carries a direct end label.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
CONTEXT = "#c3c2b7"
SURFACE = "#fcfcfb"
TEXT, TEXT_2, GRID = "#0b0b0b", "#52514e", "#e8e7e3"


def _layout(fig: go.Figure, title: str, ytitle: str) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=16, color=TEXT)),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, font=dict(color=TEXT_2, size=12),
        hovermode="x unified", margin=dict(l=56, r=120, t=64, b=48),
        legend=dict(orientation="h", y=-0.18, x=0),
    )
    fig.update_xaxes(title="Trading days from day 0", gridcolor=GRID, zeroline=False,
                     showline=True, linecolor=GRID)
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zeroline=False)
    fig.add_vline(x=0, line=dict(color=TEXT_2, width=1, dash="dot"))
    fig.add_hline(y=100, line=dict(color=TEXT_2, width=1))
    return fig


def overlay(paths: pd.DataFrame, highlight: list[str], value: str = "index_level",
            title: str = "", ytitle: str = "Index, day −1 = 100") -> go.Figure:
    """Context episodes in gray, up to 4 highlighted episodes in fixed palette order."""
    if len(highlight) > len(SERIES):
        raise ValueError("at most 4 highlighted episodes per chart; facet the rest")
    fig = go.Figure()
    for eid, g in paths[~paths["episode_id"].isin(highlight)].groupby("episode_id"):
        fig.add_trace(go.Scatter(x=g["k"], y=g[value], mode="lines", name="Other episodes",
                                 legendgroup="ctx", showlegend=False, line=dict(color=CONTEXT, width=1),
                                 hovertemplate=f"{eid}<br>day %{{x}}: %{{y:.1f}}<extra></extra>"))
    if fig.data:
        fig.data[0].showlegend = True
    ends = []
    for color, eid in zip(SERIES, highlight):
        g = paths[paths["episode_id"] == eid].sort_values("k")
        if g.empty:
            continue
        fig.add_trace(go.Scatter(x=g["k"], y=g[value], mode="lines", name=eid, line=dict(color=color, width=2),
                                 hovertemplate=f"{eid}<br>day %{{x}}: %{{y:.1f}}<extra></extra>"))
        last = g.dropna(subset=[value]).iloc[-1]
        ends.append([last["k"], last[value], eid])
    _end_labels(fig, ends, paths[value])
    return _layout(fig, title, ytitle)


def _end_labels(fig: go.Figure, ends: list, values: pd.Series, gap_share: float = 0.045) -> None:
    """Direct labels at line ends, nudged apart vertically so they never overlap."""
    if not ends:
        return
    span = float(values.max() - values.min()) or 1.0
    gap = gap_share * span
    ends.sort(key=lambda e: e[1])
    ys = [e[1] for e in ends]
    for i in range(1, len(ys)):  # push upwards until every pair is at least `gap` apart
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (x, _, text), y in zip(ends, ys):
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, xanchor="left", xshift=6,
                           font=dict(color=TEXT, size=11))


def facets(paths: pd.DataFrame, highlight: list[str], value: str = "index_level",
           title: str = "", ytitle: str = "Index, day −1 = 100", cols: int = 2) -> go.Figure:
    """Small multiples: one panel per highlighted episode (slot-1 color) over all others in gray."""
    from plotly.subplots import make_subplots

    rows = -(-len(highlight) // cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=highlight, shared_xaxes=True,
                        shared_yaxes=True, vertical_spacing=0.08, horizontal_spacing=0.04)
    for i, eid in enumerate(highlight):
        r, c = i // cols + 1, i % cols + 1
        for oid, g in paths[paths["episode_id"] != eid].groupby("episode_id"):
            fig.add_trace(go.Scatter(x=g["k"], y=g[value], mode="lines", line=dict(color=CONTEXT, width=1),
                                     showlegend=False, hovertemplate=f"{oid}<br>day %{{x}}: %{{y:.1f}}<extra></extra>"),
                          row=r, col=c)
        g = paths[paths["episode_id"] == eid].sort_values("k")
        fig.add_trace(go.Scatter(x=g["k"], y=g[value], mode="lines", line=dict(color=SERIES[0], width=2),
                                 showlegend=False, hovertemplate=f"{eid}<br>day %{{x}}: %{{y:.1f}}<extra></extra>"),
                      row=r, col=c)
        fig.add_vline(x=0, line=dict(color=TEXT_2, width=1, dash="dot"), row=r, col=c)
        fig.add_hline(y=100, line=dict(color=TEXT_2, width=1), row=r, col=c)
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=16, color=TEXT)), height=320 * rows,
                      paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, font=dict(color=TEXT_2, size=12),
                      margin=dict(l=56, r=24, t=88, b=48), hovermode="closest")
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_xaxes(title="Trading days from day 0", row=rows)
    fig.update_yaxes(title=ytitle, col=1)
    return fig


def episodes_chart(paths, highlight, **kw) -> go.Figure:
    """Overlay when <= 4 highlighted episodes, small multiples otherwise."""
    return overlay(paths, highlight, **kw) if len(highlight) <= len(SERIES) else facets(paths, highlight, **kw)


def country_medians(paths: pd.DataFrame, groups: dict[str, list[str]], value: str = "index_level",
                    title: str = "", ytitle: str = "Index, day −1 = 100") -> go.Figure:
    """Median path per named group of episodes (n shown in the legend)."""
    fig = go.Figure()
    for color, (name, ids) in zip(SERIES, groups.items()):
        g = paths[paths["episode_id"].isin(ids)].groupby("k")[value].agg(["median", "count"])
        # only days observed for every episode in the group, so the median never changes composition
        g = g[g["count"] == len(ids)]["median"].rename(value).reset_index()
        label = f"{name} (median of {len(ids)})" if len(ids) > 1 else f"{name} (single episode)"
        fig.add_trace(go.Scatter(x=g["k"], y=g[value], mode="lines", name=label, line=dict(color=color, width=2),
                                 hovertemplate=f"{label}<br>day %{{x}}: %{{y:.1f}}<extra></extra>"))
        last = g.dropna().iloc[-1]
        fig.add_annotation(x=last["k"], y=last[value], text=name, showarrow=False, xanchor="left",
                           xshift=6, font=dict(color=TEXT, size=11))
    return _layout(fig, title, ytitle)


def after_crash_fig(t: pd.DataFrame) -> go.Figure:
    """Mean forward return after crash days vs after any day, 95 % bootstrap CI, one panel per country."""
    from plotly.subplots import make_subplots

    names = {"KR": "KOSPI", "TR": "BIST 100"}
    countries = [c for c in ("KR", "TR") if c in set(t["country"])]
    fig = make_subplots(rows=1, cols=len(countries), subplot_titles=[names[c] for c in countries], shared_yaxes=True)
    for col, country in enumerate(countries, start=1):
        for color, sample in zip(SERIES, ["all days (baseline)", "all crash days"]):
            g = t[(t.country == country) & (t["sample"] == sample)]
            fig.add_trace(go.Scatter(
                x=[f"+{h}d" for h in g["horizon"]], y=100 * g["mean"], mode="markers", name=sample,
                legendgroup=sample, showlegend=col == 1, offsetgroup=sample,
                marker=dict(color=color, size=10, line=dict(color=SURFACE, width=2)),
                error_y=dict(type="data", symmetric=False, color=color, thickness=2, width=6,
                             array=100 * (g["ci_high"] - g["mean"]), arrayminus=100 * (g["mean"] - g["ci_low"])),
                customdata=(100 * g[["ci_low", "ci_high"]]).assign(n=g["n_days"].values),
                hovertemplate=sample + "<br>%{x}: mean %{y:.2f}%<br>95% CI %{customdata[0]:.2f}% … "
                              "%{customdata[1]:.2f}%<br>n = %{customdata[2]}<extra></extra>"), row=1, col=col)
        fig.add_hline(y=0, line=dict(color=TEXT_2, width=1), row=1, col=col)
    fig.update_layout(title=dict(text="Mean index return after crash days vs after any day (95% bootstrap CI)",
                                 x=0, font=dict(size=16, color=TEXT)),
                      paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, scattermode="group", scattergap=0.6,
                      font=dict(color=TEXT_2, size=12), legend=dict(orientation="h", y=-0.15),
                      margin=dict(l=56, r=24, t=72, b=56))
    fig.update_xaxes(gridcolor=GRID, title="Horizon (trading days after the close)")
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title="Mean forward return, %", col=1)
    return fig


def tefas_flows_fig(path: pd.DataFrame, categories: list[tuple[str, str]], day0: str) -> go.Figure:
    """Cumulative net flows from day 0 as % of day -1 assets, for up to 4 (category, fund_type) pairs."""
    fig = go.Figure()
    for color, (cat, ftype) in zip(SERIES, categories[:len(SERIES)]):
        g = path[(path["category"] == cat) & (path["fund_type"] == ftype) & (path["k"] >= 0)].sort_values("k")
        if g.empty:
            continue
        name = f"{cat} ({ftype})"
        fig.add_trace(go.Scatter(x=g["k"], y=100 * g["cum_flow_pct"], mode="lines", name=name,
                                 line=dict(color=color, width=2),
                                 hovertemplate=name + "<br>day %{x}: %{y:.2f}% of day −1 assets<extra></extra>"))
        last = g.iloc[-1]
        fig.add_annotation(x=last["k"], y=100 * last["cum_flow_pct"], text=cat, showarrow=False,
                           xanchor="left", xshift=6, font=dict(color=TEXT, size=11))
    fig.add_hline(y=0, line=dict(color=TEXT_2, width=1))
    fig.update_layout(title=dict(text=f"Cumulative net flows after the BIST crash of {day0}", x=0,
                                 font=dict(size=16, color=TEXT)),
                      paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, hovermode="x unified",
                      font=dict(color=TEXT_2, size=12), margin=dict(l=56, r=200, t=64, b=48),
                      legend=dict(orientation="h", y=-0.18))
    fig.update_xaxes(title="TEFAS reporting days from day 0", gridcolor=GRID)
    fig.update_yaxes(title="Cumulative net flow, % of day −1 assets", gridcolor=GRID, zeroline=False)
    return fig
