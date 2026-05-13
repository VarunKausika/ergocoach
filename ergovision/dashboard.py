"""Dash dashboard — runs in a background thread, opens at http://127.0.0.1:<port>."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import webbrowser
from datetime import datetime

import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objects as go


def _hhmm(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M")


def _card(value: str, label: str, color: str = "#e0e0e0") -> html.Div:
    return html.Div([
        html.H3(value, style={"margin": "0 0 4px", "fontSize": "1.6rem", "color": color}),
        html.P(label, style={"margin": 0, "fontSize": "0.8rem", "color": "#aaa"}),
    ], style={
        "background": "#1e2130", "padding": "16px 20px", "borderRadius": "8px",
        "minWidth": "140px", "textAlign": "center",
    })


def create_app(db_path: str, session_id: str) -> dash.Dash:
    app = dash.Dash(__name__, title="ErgoVision")
    app.layout = html.Div([
        html.Div([
            html.H2("ErgoVision Dashboard",
                    style={"margin": "0", "fontSize": "1.4rem", "color": "#e0e0e0"}),
            html.Span("Live", style={
                "background": "#00cc88", "color": "#000", "padding": "2px 10px",
                "borderRadius": "12px", "fontSize": "0.75rem", "marginLeft": "12px",
            }),
        ], style={"display": "flex", "alignItems": "center", "padding": "18px 24px 10px"}),

        dcc.Interval(id="tick", interval=5000),
        html.Div(id="body", style={"padding": "0 24px 24px"}),
    ], style={"background": "#12141f", "minHeight": "100vh", "fontFamily": "sans-serif", "color": "#e0e0e0"})

    @app.callback(Output("body", "children"), Input("tick", "n_intervals"))
    def refresh(_):
        try:
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            samples  = conn.execute("SELECT * FROM samples  WHERE session_id=? ORDER BY timestamp", (session_id,)).fetchall()
            breaks   = conn.execute("SELECT * FROM breaks   WHERE session_id=? ORDER BY start_time", (session_id,)).fetchall()
            history  = conn.execute("SELECT * FROM sessions WHERE end_time IS NOT NULL ORDER BY start_time DESC LIMIT 7").fetchall()
            conn.close()
        except Exception:
            return html.P("Connecting to database...", style={"color": "#aaa"})

        valid = [s for s in samples if s["composite_score"] is not None]
        if not valid:
            return html.P("Waiting for first inference tick...", style={"color": "#aaa"})

        times  = [_hhmm(s["timestamp"]) for s in valid]
        scores = [s["composite_score"] for s in valid]

        # ── Session timeline ──────────────────────────────────────────
        fig_timeline = go.Figure()
        fig_timeline.add_trace(go.Scatter(
            x=times, y=scores, mode="lines", name="Score",
            line={"color": "#00cc88", "width": 2},
            fill="tozeroy", fillcolor="rgba(0,204,136,0.08)",
        ))
        for brk in breaks:
            if brk["end_time"]:
                fig_timeline.add_vrect(
                    x0=_hhmm(brk["start_time"]), x1=_hhmm(brk["end_time"]),
                    fillcolor="rgba(80,100,255,0.15)", line_width=0,
                    annotation_text="break", annotation_position="top left",
                    annotation_font_size=10, annotation_font_color="#aaa",
                )
        fig_timeline.update_layout(
            title={"text": "Session Timeline", "font": {"size": 14}},
            yaxis={"range": [0, 100], "gridcolor": "#2a2d3e", "title": "Score"},
            xaxis={"gridcolor": "#2a2d3e"},
            plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
            font={"color": "#e0e0e0"}, height=280,
            margin={"t": 40, "b": 30, "l": 50, "r": 20},
        )

        # ── Stat cards ────────────────────────────────────────────────
        avg   = round(sum(scores) / len(scores), 1)
        good  = round(100 * sum(1 for s in scores if s >= 75) / len(scores))
        fair  = round(100 * sum(1 for s in scores if 50 <= s < 75) / len(scores))
        poor  = 100 - good - fair
        n_brk = sum(1 for b in breaks if b["end_time"])

        cards = html.Div([
            _card(str(avg),        "Avg Score"),
            _card(f"{good}%",      "Good Posture",  "#00cc88"),
            _card(f"{fair}%",      "Fair Posture",  "#ffcc00"),
            _card(f"{poor}%",      "Poor Posture",  "#ff5555"),
            _card(str(n_brk),      "Breaks Taken"),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "margin": "16px 0"})

        # ── Historical trend ──────────────────────────────────────────
        trend_chart = html.Div()
        if history:
            dates  = [datetime.fromtimestamp(s["start_time"]).strftime("%a %-m/%-d") for s in reversed(history)]
            davg   = [s["avg_score"] or 0 for s in reversed(history)]
            fig_t  = go.Figure(go.Bar(x=dates, y=davg, marker_color="#4488ff"))
            fig_t.update_layout(
                title={"text": "Daily Averages — last 7 days", "font": {"size": 14}},
                yaxis={"range": [0, 100], "gridcolor": "#2a2d3e"},
                xaxis={"gridcolor": "#2a2d3e"},
                plot_bgcolor="#1e2130", paper_bgcolor="#1e2130",
                font={"color": "#e0e0e0"}, height=220,
                margin={"t": 40, "b": 30, "l": 50, "r": 20},
            )
            trend_chart = dcc.Graph(figure=fig_t, config={"displayModeBar": False})

        return html.Div([
            dcc.Graph(figure=fig_timeline, config={"displayModeBar": False}),
            cards,
            trend_chart,
        ])

    return app


def start_dashboard(db_path: str, session_id: str, port: int = 8050) -> threading.Thread:
    app = create_app(db_path, session_id)

    def _run() -> None:
        logging.getLogger("werkzeug").setLevel(logging.ERROR)
        app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)

    t = threading.Thread(target=_run, daemon=True, name="ergovision-dash")
    t.start()
    time.sleep(1.5)
    webbrowser.open(f"http://127.0.0.1:{port}")
    return t
