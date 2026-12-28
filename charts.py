"""Plotly views for simulation, comparison and historical validation."""
import plotly.graph_objects as go

TEAL = "#006A61"
INK = "#153B53"
RUST = "#B44927"


def finish(fig, x, y="", height=360):
    fig.update_layout(
        height=height, margin=dict(l=54, r=30, t=40, b=56), hovermode="x unified",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK), xaxis_title=x, yaxis_title=y,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
    )
    fig.update_xaxes(automargin=True, title_standoff=10)
    fig.update_yaxes(automargin=True, gridcolor="#DCE5EA", rangemode="tozero")
    return fig


def interval(fig, x, low, high, label, alpha):
    fig.add_scatter(x=x, y=low, mode="lines", line_width=0, name=label + " low",
                    showlegend=False, hovertemplate="$%{y:,.0f}")
    fig.add_scatter(x=x, y=high, mode="lines", line_width=0, name=label,
                    fill="tonexty", fillcolor=f"rgba(0,106,97,{alpha})",
                    hovertemplate="$%{y:,.0f}")


def projection(q, boundary):
    fig = go.Figure()
    interval(fig, q.index, q.p5, q.p95, "Middle 90%", 0.10)
    interval(fig, q.index, q.p25, q.p75, "Middle 50%", 0.20)
    fig.add_scatter(x=q.index, y=q.p50, mode="lines", line=dict(color=TEAL, width=3),
                    name="Median", hovertemplate="$%{y:,.0f}")
    if boundary < q.index[-1]:
        fig.add_vline(x=boundary, line_color=INK, line_dash="dot", line_width=1,
                      annotation_text="Retirement", annotation_position="top left")
    fig.update_yaxes(tickprefix="$", tickformat="~s")
    return finish(fig, "Years from start")


def survival(series):
    fig = go.Figure(go.Scatter(x=series.index, y=series, mode="lines",
                               line=dict(color=TEAL, shape="hv", width=3),
                               hovertemplate="%{y:.1%}<extra></extra>"))
    fig.update_yaxes(range=[0, 1.03], tickformat=".0%")
    return finish(fig, "Retirement year", height=260)


def sensitivity(frame):
    fig = go.Figure(go.Bar(
        x=frame.success, y=frame.scenario, orientation="h",
        marker_color=[INK if i == 0 else TEAL if d >= 0 else RUST
                      for i, d in enumerate(frame.change_pp)],
        text=[f"{v:.1%}" for v in frame.success], textposition="outside",
        hovertemplate="%{y} · %{x:.2%}<extra></extra>",
    ))
    fig.update_xaxes(tickformat=".0%", range=[0, 1.2], dtick=0.25)
    fig.update_yaxes(autorange="reversed")
    finish(fig, "Share covering every withdrawal", height=300)
    return fig.update_layout(hovermode="closest")


def validation(scores):
    fig = go.Figure()
    interval(fig, scores.end, scores.p5, scores.p95, "Forecast 90%", .16)
    fig.add_scatter(x=scores.end, y=scores.p50, name="Forecast median", mode="lines",
                    line_color=TEAL, hovertemplate="$%{y:.2f}")
    fig.add_scatter(x=scores.end, y=scores.actual, name="Observed", mode="lines+markers",
                    line_color=INK, marker_color=[INK if v else RUST for v in scores.covered],
                    hovertemplate="$%{y:.2f}")
    fig.update_xaxes(tickformat="d", dtick=1 if len(scores) < 10 else None)
    fig.update_yaxes(tickprefix="$")
    return finish(fig, "Last year of each test window", "Value of $100")
