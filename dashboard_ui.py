"""WorkforceIQ UI: theme, sidebar menu and dashboard page."""
import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PURPLE, BLUE, PINK, LAVENDER, INK, MUTED = "#5b4bd5", "#5b8def", "#ec5b83", "#b9b2f3", "#20243a", "#858ba3"

PAGES = {
    "Dashboard": ":material/dashboard:",
    "Employees & Data": ":material/group:",
    "Analytics": ":material/bar_chart:",
    "Attrition": ":material/trending_down:",
    "Risk & Insights": ":material/shield:",
    "Assistant": ":material/chat:",
    "Simulator": ":material/calculate:",
    "Reports": ":material/description:",
}


def apply_theme():
    st.markdown("""<style>
.block-container { padding-top:3.5rem; }
[data-testid="stSidebar"] [data-testid="stAlert"] * { background:transparent !important; color:#c9cdf0 !important; }
[data-testid="stSidebar"] [data-testid="stAlert"] > div { background:rgba(255,255,255,.07) !important; border-radius:12px; }
[data-testid="stSidebar"] [data-testid="stButton"] button { justify-content:flex-start; box-shadow:none; }
[data-testid="stSidebar"] [data-testid="stButton"] button > div { width:100%; justify-content:flex-start; }
[data-testid="stSidebar"] [data-testid="stButton"] button div { width:100%; justify-content:flex-start !important; text-align:left; }
[data-testid="stSidebar"] [data-testid="stButton"] button span { justify-content:flex-start; }
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"] { background:transparent; border:0; }
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:hover { background:rgba(255,255,255,.08); }
[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] { background:#5b4bd5; border:0; }
[class*="st-key-card_"] { background:#fff; border-radius:18px; box-shadow:0 6px 22px rgba(29,37,75,.06); }
.kpi { background:#fff; border:1px solid #edf0f7; border-radius:16px; padding:16px 18px; box-shadow:0 6px 22px rgba(29,37,75,.06); margin-bottom:8px; }
.kpi-label { color:#858ba3; font-size:13px; font-weight:600; margin-bottom:10px; }
.kpi-row { display:flex; align-items:center; gap:12px; }
.kpi-icon { width:40px; height:40px; border-radius:11px; display:flex; align-items:center; justify-content:center; font-size:19px; }
.kpi-value { color:#20243a; font-size:27px; font-weight:800; }
.kpi-note { margin-left:auto; color:#858ba3; font-size:12px; }
</style>""", unsafe_allow_html=True)


def sidebar_nav():
    st.session_state.setdefault("page", "Dashboard")
    with st.sidebar:
        st.markdown("<div class='wiq-section-label'>Main</div>", unsafe_allow_html=True)
        for name, icon in PAGES.items():
            kind = "primary" if st.session_state.page == name else "secondary"
            if st.button(name, icon=icon, key=f"nav_{name}", type=kind, use_container_width=True):
                st.session_state.page = name
                st.rerun()
    return st.session_state.page


def _kpi(column, label, value, icon, color, note=""):
    column.markdown(
        f"<div class='kpi'><div class='kpi-label'>{label}</div><div class='kpi-row'>"
        f"<div class='kpi-icon' style='background:{color}22'>{icon}</div>"
        f"<div class='kpi-value'>{value}</div><div class='kpi-note'>{note}</div></div></div>",
        unsafe_allow_html=True)


def _show(fig, height=270):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK),
                      legend=dict(orientation="h", y=1.15, x=0))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#eef0f7", zeroline=False)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def _donut(percent, label, color):
    fig = go.Figure(go.Pie(values=[percent, 100 - percent], hole=.78, sort=False,
                           marker=dict(colors=[color, "#ecebfa"]), textinfo="none", hoverinfo="skip"))
    fig.update_layout(showlegend=False, annotations=[dict(
        text=f"<b>{percent:.0f}%</b><br><span style='font-size:12px'>{label}</span>",
        showarrow=False, font=dict(size=28))])
    _show(fig, 250)


def render_dashboard(df, username):
    st.markdown(f"## Welcome back, {html.escape(str(username).title())}! 👋")
    st.caption("Explore the health of your company.")

    total = len(df)
    has_attrition = "Attrition" in df.columns
    left = (df["Attrition"].astype(str).str.strip().str.lower().isin(["yes", "1", "true", "left", "exited"])
            if has_attrition else pd.Series(False, index=df.index))
    status = left.map({True: "Left", False: "Stayed"})
    left_n = int(left.sum())
    rate = left_n / total * 100 if total else 0
    tenure = pd.to_numeric(df["YearsAtCompany"], errors="coerce") if "YearsAtCompany" in df.columns else None

    c1, c2, c3, c4 = st.columns(4)
    _kpi(c1, "Total employees", f"{total:,}", "👥", BLUE)
    _kpi(c2, "New employees", f"{int((tenure <= 1).sum()):,}" if tenure is not None else "—", "✨", "#35b39a", "≤ 1 year")
    _kpi(c3, "Left the company", f"{left_n:,}" if has_attrition else "—", "🚪", PINK, f"{rate:.1f}%" if has_attrition else "")
    _kpi(c4, "Average tenure", f"{tenure.mean():.1f}" if tenure is not None and tenure.notna().any() else "—", "⏳", PURPLE, "years")

    a, b = st.columns([2, 1])
    with a, st.container(border=True, key="card_tenure"):
        st.markdown("**Stayed vs left, by years at company**")
        if tenure is not None and has_attrition:
            counts = pd.crosstab(tenure, status)
            counts = counts[counts.index <= 15]
            fig = go.Figure()
            for name, color in (("Stayed", BLUE), ("Left", PINK)):
                if name in counts:
                    fig.add_scatter(x=counts.index, y=counts[name], name=name, mode="lines",
                                    line=dict(color=color, width=3, shape="spline", smoothing=.7))
            _show(fig)
            st.caption("First 15 years shown.")
        else:
            st.info("Needs YearsAtCompany and Attrition columns.")
    with b, st.container(border=True, key="card_satisfaction"):
        st.markdown("**Job satisfaction**")
        scores = pd.to_numeric(df["JobSatisfaction"], errors="coerce").dropna() if "JobSatisfaction" in df.columns else pd.Series(dtype=float)
        if len(scores):
            _donut((scores >= 3).mean() * 100, "Satisfied", PURPLE)
            st.caption("Share scoring 3 or higher (1 to 4 scale).")
        else:
            st.info("Needs a JobSatisfaction column.")

    a, b = st.columns([2, 1])
    with a, st.container(border=True, key="card_department"):
        st.markdown("**Employees by department**")
        if "Department" in df.columns:
            counts = pd.crosstab(df["Department"], status)
            fig = go.Figure()
            for name, color in (("Stayed", PURPLE), ("Left", LAVENDER)):
                if name in counts:
                    fig.add_bar(x=counts.index, y=counts[name], name=name, marker_color=color)
            fig.update_layout(barmode="group", bargap=.45)
            _show(fig)
        else:
            st.info("Needs a Department column.")
    with b, st.container(border=True, key="card_retention"):
        st.markdown("**Retention rate**")
        if has_attrition and total:
            _donut(100 - rate, "Retained", "#57ace8")
            st.caption("Employees not marked as having left.")
        else:
            st.info("Needs an Attrition column.")
