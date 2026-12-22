
import streamlit as st
import pandas as pd
import io
import re
import hashlib
import hmac
import sqlite3
import os
import json
from datetime import datetime
import speech_recognition as sr
from gtts import gTTS

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(
    page_title="WorkforceIQ | HR Intelligence",
    page_icon="ðŸ“Š",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# WORKFORCEIQ PREMIUM HR SAAS THEME
# ==========================================
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
:root { --navy:#10152d; --navy2:#171e3d; --purple:#6558d3; --purple2:#8175ee; --ink:#20243a; --muted:#858ba3; --line:#edf0f7; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:linear-gradient(135deg,#f7f8fc 0%,#f4f5fb 100%); color:var(--ink); }
[data-testid="stHeader"] { background:rgba(247,248,252,.88); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#11162f 0%,#1b2346 100%); border-right:1px solid rgba(255,255,255,.06); }
[data-testid="stSidebar"] * { color:#eef0ff !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#b7bdd8 !important; }
[data-testid="stSidebar"] [data-testid="stButton"] button { background:#292f58; border:1px solid #3a426e; color:white !important; border-radius:12px; }
.block-container { padding-top:2rem; padding-bottom:3rem; max-width:1500px; }
h1,h2,h3 { color:#20243a; letter-spacing:-.035em; }
h1 { font-weight:800 !important; }
h2,h3 { font-weight:700 !important; }
[data-testid="stMetric"] { background:#fff; border:1px solid #edf0f7; border-radius:17px; padding:18px 20px; box-shadow:0 5px 20px rgba(29,37,75,.045); }
[data-testid="stMetricLabel"] { color:#858ba3 !important; font-weight:600; }
[data-testid="stMetricValue"] { color:#20243a !important; font-weight:800; }
[data-testid="stMetricDelta"] { font-weight:600; }
[data-testid="stExpander"] { background:#fff; border:1px solid #edf0f7; border-radius:14px; box-shadow:0 3px 14px rgba(29,37,75,.025); }
[data-testid="stDataFrame"] { background:#fff; border:1px solid #edf0f7; border-radius:14px; overflow:hidden; }
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"] button { border-radius:11px; border:0; background:linear-gradient(135deg,#6558d3,#8175ee); color:white; font-weight:700; padding:.55rem 1rem; box-shadow:0 5px 13px rgba(101,88,211,.18); }
.stButton>button:hover,.stDownloadButton>button:hover { border:0; color:white; background:linear-gradient(135deg,#5548c2,#7165df); }
[data-testid="stTabs"] button { font-weight:700; }
hr { border-color:#e9ecf4; }
.wiq-brand { display:flex; align-items:center; gap:12px; padding:10px 4px 26px; }
.wiq-logo { width:42px;height:42px;border-radius:13px;background:linear-gradient(135deg,#6f63e6,#9187ff);display:flex;align-items:center;justify-content:center;color:white;font-weight:800;font-size:18px;box-shadow:0 8px 22px rgba(101,88,211,.32); }
.wiq-brand-name { color:#fff;font-weight:800;font-size:19px;letter-spacing:-.5px; }
.wiq-brand-sub { color:#aab1d0;font-size:10px;letter-spacing:1.6px;text-transform:uppercase; }
.wiq-hero { background:linear-gradient(115deg,#fff 0%,#f1f0ff 100%); border:1px solid #e9e8fb; border-radius:22px; padding:27px 30px; margin:2px 0 22px; box-shadow:0 9px 30px rgba(41,44,100,.055); }
.wiq-eyebrow { color:#7167d8;font-size:11px;font-weight:800;letter-spacing:1.8px;text-transform:uppercase;margin-bottom:8px; }
.wiq-hero-title { color:#20243a;font-size:29px;font-weight:800;letter-spacing:-1.2px;line-height:1.15; }
.wiq-hero-copy { color:#7d8299;font-size:13px;margin-top:8px; }
.wiq-section-label { color:#777e98;font-size:11px;font-weight:800;letter-spacing:1.4px;text-transform:uppercase;margin:18px 0 10px; }
</style>""", unsafe_allow_html=True)
# ==========================================
# PHASE 3: AUTHENTICATION + SQLITE DATABASE
# ==========================================
DB_PATH = "workforceiq.db"

def get_db_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_database():
    with get_db_connection() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_time TEXT NOT NULL,
            username TEXT NOT NULL,
            role TEXT NOT NULL,
            action TEXT NOT NULL,
            details TEXT
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS uploads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uploaded_at TEXT NOT NULL,
            username TEXT NOT NULL,
            filename TEXT NOT NULL,
            rows_count INTEGER NOT NULL,
            columns_count INTEGER NOT NULL,
            missing_cells INTEGER NOT NULL,
            duplicate_rows INTEGER NOT NULL
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS report_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            username TEXT NOT NULL,
            report_name TEXT NOT NULL,
            row_count INTEGER NOT NULL,
            file_type TEXT NOT NULL
        )""")

def audit_event(action, details=""):
    if not st.session_state.get("authenticated"):
        return
    with get_db_connection() as conn:
        conn.execute(
            "INSERT INTO audit_log(event_time, username, role, action, details) VALUES (?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), st.session_state.get("username", "unknown"),
             st.session_state.get("role", "unknown"), str(action), str(details)[:2000])
        )

def auth_accounts():
    # Configure real credentials in .streamlit/secrets.toml before deployment.
    try:
        auth = st.secrets.get("auth", {})
        admin_user = str(auth.get("admin_username", "admin"))
        admin_pass = str(auth.get("admin_password", "admin123"))
        hr_user = str(auth.get("hr_username", "hr"))
        hr_pass = str(auth.get("hr_password", "hr123"))
    except Exception:
        admin_user, admin_pass, hr_user, hr_pass = "admin", "admin123", "hr", "hr123"
    return {admin_user: (admin_pass, "Admin"), hr_user: (hr_pass, "HR")}

init_database()
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    # Login-only UI: recreated from the user's one-page PDF reference.
    # Authentication, role assignment, session handling and audit logging stay unchanged.
    st.markdown("""<style>
    /* Hide Streamlit chrome only while the login screen is visible. */
    [data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer { visibility:hidden; }
    [data-testid="stSidebar"] { display:none; }
    .stApp {
        background:
          radial-gradient(ellipse at 12% 17%, rgba(24,91,230,.34), transparent 30%),
          radial-gradient(ellipse at 87% 85%, rgba(230,25,153,.20), transparent 26%),
          #05050c !important;
        color:#eef2ff;
    }
    [data-testid="stMain"] .block-container {
        max-width:1320px; padding:5.2vh 3.2vw 3vh; 
    }
    [data-testid="stMain"] .block-container > div { gap:0.8rem; }
    .login-left { padding:8px 5px 8px 2px; }
    .login-brand { display:flex; align-items:center; gap:12px; margin:0 0 30px; }
    .login-brand-icon {
        width:43px;height:43px;border-radius:13px;display:flex;align-items:center;
        justify-content:center;background:linear-gradient(145deg,#176dff,#1551d7);
        box-shadow:0 0 28px rgba(30,105,255,.55);color:white;font-size:22px;font-weight:800;
    }
    .login-brand-name { color:#f2f5ff;font-size:20px;font-weight:800;letter-spacing:-.6px; }
    .login-brand-name span { color:#f12aa4; }
    .login-headline { color:#f2f5ff;font-size:clamp(36px,4.25vw,56px);font-weight:800;
        letter-spacing:-2.4px;line-height:1.08;margin:0 0 25px; }
    .login-headline span { display:block;color:#f02aa5;text-shadow:0 0 24px rgba(240,42,165,.22); }
    .login-description { color:#a9b3ca;font-size:16px;line-height:1.75;max-width:490px;margin-bottom:28px; }
    .login-chart {
        max-width:510px;padding:18px 17px 19px;border:1px solid rgba(35,105,255,.42);
        border-radius:17px;background:rgba(8,14,33,.72);
        box-shadow:0 12px 45px rgba(0,0,0,.22),inset 0 0 28px rgba(30,91,210,.045);
    }
    .login-chart-top { display:flex;justify-content:space-between;align-items:center;
        color:#e9edfa;font-size:12px;font-weight:700;margin-bottom:22px; }
    .login-live { color:#f05aaa;border:1px solid rgba(240,42,165,.48);border-radius:20px;
        padding:4px 10px;font-size:10px;font-weight:700; }
    .login-bars { height:110px;display:flex;align-items:flex-end;gap:8px; }
    .login-bar { flex:1;border-radius:6px 6px 5px 5px;background:#216cf4;
        box-shadow:0 0 12px rgba(33,108,244,.18); }
    .login-bar.pink { background:#f02aa5;box-shadow:0 0 20px rgba(240,42,165,.48); }
    .login-features { display:grid;gap:14px;margin-top:27px;max-width:500px; }
    .login-feature { display:flex;align-items:center;gap:12px;color:#b7c0d5;font-size:13px; }
    .login-feature-icon { width:17px;color:#ef2da5;font-size:17px;text-align:center; }
    /* Login card */
    [data-testid="stForm"] {
        background:linear-gradient(145deg,rgba(11,16,37,.97),rgba(13,13,31,.97)) !important;
        border:1px solid rgba(62,91,221,.72) !important;border-radius:25px !important;
        padding:30px 28px 23px !important;
        box-shadow:0 0 0 1px rgba(48,77,210,.10),0 24px 75px rgba(0,0,0,.52),
                   0 0 35px rgba(41,73,210,.12),inset 0 1px 0 rgba(255,255,255,.035) !important;
        max-width:420px;margin:0 auto;
    }
    .login-form-title { color:#f4f6ff;font-size:29px;font-weight:800;letter-spacing:-1.1px;margin:0 0 4px; }
    .login-form-sub { color:#929db7;font-size:13px;margin:0 0 24px; }
    [data-testid="stForm"] label { color:#b9c2d6 !important;font-size:12px !important; }
    [data-testid="stTextInput"] input {
        background:#070a16 !important;color:#f3f5ff !important;
        border:1px solid #243d82 !important;border-radius:11px !important;
        min-height:47px;padding-left:13px !important;
    }
    [data-testid="stTextInput"] input:focus {
        border-color:#ec2aa5 !important;box-shadow:0 0 0 1px #ec2aa5,0 0 17px rgba(236,42,165,.23) !important;
    }
    [data-testid="stFormSubmitButton"] button {
        min-height:51px;border:0 !important;border-radius:11px !important;
        background:linear-gradient(100deg,#216cf4 0%,#a62fc1 57%,#ed249b 100%) !important;
        color:white !important;font-weight:800 !important;font-size:14px !important;
        box-shadow:0 8px 25px rgba(207,37,158,.28) !important;
        transition:transform .2s ease,box-shadow .2s ease;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        transform:translateY(-2px);box-shadow:0 12px 30px rgba(236,36,158,.40) !important;
    }
    .login-or { display:flex;align-items:center;gap:12px;color:#8c96ae;font-size:12px;
        margin:17px 0 15px; }
    .login-or:before,.login-or:after { content:"";height:1px;flex:1;background:#283047; }
    .login-google {
        display:block;text-align:center;text-decoration:none;color:#e3e8f5 !important;
        border:1px solid #25417f;border-radius:11px;padding:13px 10px;
        font-size:13px;font-weight:600;background:rgba(12,18,39,.72);
    }
    .login-bottom { text-align:center;color:#929db7;font-size:12px;margin-top:21px; }
    .login-bottom span { color:#ed4aa9;text-decoration:underline; }
    [data-testid="stAlert"] { background:rgba(14,20,42,.94);border:1px solid rgba(236,42,165,.3);color:#e5eaff; }
    @media(max-width:850px) {
        [data-testid="stMain"] .block-container { padding:20px 18px 28px; }
        .login-brand { margin-bottom:20px; }
        .login-headline { font-size:39px; }
        .login-chart { max-width:none; }
        [data-testid="stForm"] { margin-top:22px; }
    }
    </style>""", unsafe_allow_html=True)

    left, right = st.columns([1.15, 0.85], gap="large", vertical_alignment="center")
    with left:
        st.markdown("""<div class="login-left">
          <div class="login-brand">
            <div class="login-brand-icon">âŒ</div>
            <div class="login-brand-name">WorkForce <span>IQ</span></div>
          </div>
          <div class="login-headline">Know your team.<span>Move faster.</span></div>
          <div class="login-description">One smart dashboard for attendance, performance<br>
          and workforce insights.</div>
          <div class="login-chart">
            <div class="login-chart-top"><span>Performance overview</span><span class="login-live">Live</span></div>
            <div class="login-bars">
              <div class="login-bar" style="height:38%"></div>
              <div class="login-bar" style="height:58%"></div>
              <div class="login-bar" style="height:45%"></div>
              <div class="login-bar pink" style="height:75%"></div>
              <div class="login-bar" style="height:63%"></div>
              <div class="login-bar pink" style="height:88%"></div>
              <div class="login-bar" style="height:68%"></div>
            </div>
          </div>
          <div class="login-features">
            <div class="login-feature"><span class="login-feature-icon">â—·</span>Smart attendance tracking</div>
            <div class="login-feature"><span class="login-feature-icon">â™™</span>Team performance insights</div>
            <div class="login-feature"><span class="login-feature-icon">â¬¡</span>Secure role-based access</div>
          </div>
        </div>""", unsafe_allow_html=True)

    with right:
        with st.form("workforceiq_login_form"):
            st.markdown("""<div class="login-form-title">Welcome back</div>
            <div class="login-form-sub">Sign in to your dashboard</div>""", unsafe_allow_html=True)
            login_username = st.text_input("Username", placeholder="Enter your username")
            login_password = st.text_input("Password", type="password", placeholder="Enter your password")
            remember_col, forgot_col = st.columns([1, 1])
            with remember_col:
                st.checkbox("Remember me", value=False, key="workforceiq_remember_me")
            with forgot_col:
                st.markdown("<div style='text-align:right;color:#e45aa9;font-size:12px;padding-top:7px;text-decoration:underline'>Forgot password?</div>", unsafe_allow_html=True)
            login_submit = st.form_submit_button("Sign in", use_container_width=True)
            st.markdown("""<div class="login-or">or</div>
            <div class="login-google">Continue with Google</div>
            <div class="login-bottom">New here? <span>Create account</span></div>""", unsafe_allow_html=True)

    if login_submit:
        accounts = auth_accounts()
        account = accounts.get(login_username.strip())
        if account and hmac.compare_digest(login_password, account[0]):
            st.session_state.authenticated = True
            st.session_state.username = login_username.strip()
            st.session_state.role = account[1]
            audit_event("LOGIN", "Successful sign-in")
            st.rerun()
        else:
            st.error("Incorrect username or password.")
    st.stop()

with st.sidebar:
    st.markdown("""<div class="wiq-brand"><div class="wiq-logo">W</div><div><div class="wiq-brand-name">WorkforceIQ</div><div class="wiq-brand-sub">People Intelligence</div></div></div>""", unsafe_allow_html=True)
    st.markdown("<div class='wiq-section-label'>Workspace</div>", unsafe_allow_html=True)
    st.success(f"Signed in: {st.session_state.username} ({st.session_state.role})")
    if st.button("Log out", use_container_width=True):
        audit_event("LOGOUT", "User signed out")
        for key in ["authenticated", "username", "role"]:
            st.session_state.pop(key, None)
        st.rerun()

# Load the default dataset, or the HR file currently selected in this session.
if "active_employee_df" not in st.session_state:
    try:
        st.session_state.active_employee_df = pd.read_csv("data/employees.csv")
        st.session_state.active_dataset_name = "data/employees.csv"
    except FileNotFoundError:
        st.error("Default dataset not found. Upload an HR CSV/XLSX file below to continue.")
        st.stop()

df = st.session_state.active_employee_df.copy()

# Count duplicates BEFORE removing them so the quality report is accurate.
duplicate_count = int(df.duplicated().sum())
if duplicate_count:
    df = df.drop_duplicates().copy()
    st.session_state.active_employee_df = df.copy()

# Normalize common numeric HR fields so uploaded CSV/XLSX files work with
# filters, charts and the machine-learning pipeline even if numbers arrived as text.
for numeric_col in [
    "Age", "MonthlyIncome", "YearsAtCompany", "TotalWorkingYears",
    "EmployeeNumber", "DistanceFromHome", "DailyRate", "HourlyRate",
    "MonthlyRate", "PercentSalaryHike", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager"
]:
    if numeric_col in df.columns:
        df[numeric_col] = pd.to_numeric(df[numeric_col], errors="coerce")
st.session_state.active_employee_df = df.copy()

# ==========================================
from dashboard_ui import apply_theme, sidebar_nav, render_dashboard
apply_theme()
page = sidebar_nav()
model, risk_results = None, pd.DataFrame()
if page == "Dashboard":
    render_dashboard(st.session_state.active_employee_df, st.session_state.username)

if page == "Employees & Data":
    pass
    # PHASE 3: UPLOAD, CLEANING, SEARCH & REPORTS
    # ==========================================
    st.divider()
    st.title("HR Data Management")
    st.caption(f"Active dataset: {st.session_state.get('active_dataset_name', 'employees.csv')} Â· {len(df):,} records Â· {len(df.columns)} columns")

    with st.expander("1. Upload your own HR Excel / CSV file", expanded=False):
        uploaded_hr_file = st.file_uploader("Choose an HR file", type=["csv", "xlsx", "xls"], key="phase3_hr_upload")
        if uploaded_hr_file is not None:
            if st.button("Load and validate uploaded file", key="phase3_load_upload"):
                try:
                    if uploaded_hr_file.name.lower().endswith(".csv"):
                        incoming_df = pd.read_csv(uploaded_hr_file)
                    else:
                        incoming_df = pd.read_excel(uploaded_hr_file)
                    # Conservative cleaning: preserve column names/values while removing obvious noise.
                    incoming_df.columns = [str(c).strip() for c in incoming_df.columns]
                    incoming_df = incoming_df.loc[:, ~pd.Index(incoming_df.columns).duplicated()].copy()
                    for col in incoming_df.select_dtypes(include=["object"]).columns:
                        incoming_df[col] = incoming_df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
                        incoming_df[col] = incoming_df[col].replace(r"^\s*$", pd.NA, regex=True)
                    incoming_df = incoming_df.replace([float("inf"), float("-inf")], pd.NA)
                    dupes = int(incoming_df.duplicated().sum())
                    incoming_df = incoming_df.drop_duplicates().copy()
                    if incoming_df.empty or len(incoming_df.columns) == 0:
                        st.error("The uploaded file has no usable rows or columns.")
                    else:
                        st.session_state.active_employee_df = incoming_df
                        st.session_state.active_dataset_name = uploaded_hr_file.name
                        missing = int(incoming_df.isna().sum().sum())
                        with get_db_connection() as conn:
                            conn.execute("INSERT INTO uploads(uploaded_at, username, filename, rows_count, columns_count, missing_cells, duplicate_rows) VALUES (?, ?, ?, ?, ?, ?, ?)",
                                (datetime.now().isoformat(timespec="seconds"), st.session_state.username, uploaded_hr_file.name,
                                 len(incoming_df), len(incoming_df.columns), missing, dupes))
                        audit_event("DATA_UPLOAD", f"{uploaded_hr_file.name}; rows={len(incoming_df)}; columns={len(incoming_df.columns)}")
                        st.success(f"Loaded {len(incoming_df):,} rows. Removed {dupes:,} duplicate rows.")
                        st.rerun()
                except Exception as upload_error:
                    st.error(f"Could not read this file: {upload_error}")
        st.caption("Supported formats: CSV and Excel (.xlsx/.xls). Original source data is not modified on your computer.")

    with st.expander("2. Data cleaning and validation", expanded=False):
        missing_by_column = df.isna().sum().sort_values(ascending=False)
        quality_cols = st.columns(4)
        quality_cols[0].metric("Rows", f"{len(df):,}")
        quality_cols[1].metric("Columns", f"{len(df.columns):,}")
        quality_cols[2].metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
        quality_cols[3].metric("Duplicate rows", f"{int(df.duplicated().sum()):,}")
        st.write("Missing values by column")
        st.dataframe(missing_by_column[missing_by_column > 0].rename("Missing values").to_frame(), use_container_width=True)
        likely_id_cols = [c for c in df.columns if str(c).strip().lower() in ["employeeid", "employee_id", "employeenumber", "employee number"]]
        if likely_id_cols:
            id_col = likely_id_cols[0]
            dup_ids = int(df[id_col].duplicated().sum())
            if dup_ids:
                st.warning(f"Potential issue: {dup_ids} duplicate values found in {id_col}.")
            else:
                st.success(f"No duplicate identifiers found in {id_col}.")
        st.caption("Cleaning is conservative: whitespace-only cells become missing values and exact duplicate rows are removed during upload. No employee values are invented or silently imputed.")

    with st.expander("3. Employee search and advanced filters", expanded=False):
        search_text = st.text_input("Search across all employee fields", placeholder="Name, department, job role, employee ID...", key="phase3_search_text")
        filter_cols = st.columns(3)
        filtered_employees = df.copy()
        if search_text.strip():
            mask = filtered_employees.astype(str).apply(lambda col: col.str.contains(search_text.strip(), case=False, na=False, regex=False)).any(axis=1)
            filtered_employees = filtered_employees[mask]
        categorical_candidates = [c for c in ["Department", "JobRole", "Gender", "Attrition", "OverTime", "MaritalStatus", "BusinessTravel"] if c in filtered_employees.columns]
        for i, col in enumerate(categorical_candidates):
            options = sorted(filtered_employees[col].dropna().astype(str).unique().tolist())
            if options:
                chosen = filter_cols[i % 3].multiselect(col, options, key=f"phase3_filter_{col}")
                if chosen:
                    filtered_employees = filtered_employees[filtered_employees[col].astype(str).isin(chosen)]
        numeric_candidates = [c for c in ["Age", "MonthlyIncome", "YearsAtCompany", "TotalWorkingYears"] if c in filtered_employees.columns and pd.api.types.is_numeric_dtype(filtered_employees[c])]
        for i, col in enumerate(numeric_candidates):
            series = filtered_employees[col].dropna()
            if not series.empty and float(series.min()) < float(series.max()):
                low, high = filter_cols[i % 3].slider(col, float(series.min()), float(series.max()), (float(series.min()), float(series.max())), key=f"phase3_range_{col}")
                filtered_employees = filtered_employees[filtered_employees[col].between(low, high)]
        st.write(f"**{len(filtered_employees):,} matching employees**")
        st.dataframe(filtered_employees, use_container_width=True, hide_index=True)
        csv_bytes = filtered_employees.to_csv(index=False).encode("utf-8-sig")
        st.download_button("â¬‡ï¸ Download filtered employee records (CSV)", csv_bytes, "WorkforceIQ_Filtered_Employees.csv", "text/csv", key="phase3_filtered_csv")
        if st.button("Record search in audit history", key="phase3_audit_search"):
            audit_event("EMPLOYEE_SEARCH", f"query={search_text}; matches={len(filtered_employees)}")
            st.success("Search recorded in audit history.")

    with st.expander("4. Database, downloadable reports and audit history", expanded=False):
        st.write("WorkforceIQ uses a local SQLite database (`workforceiq.db`) to store upload metadata, report history and audit events.")
        report_format = st.radio("Report format", ["CSV", "Excel workbook"], horizontal=True, key="phase3_report_format")
        if st.button("Prepare current dataset report", key="phase3_prepare_report"):
            try:
                if report_format == "CSV":
                    report_data = df.to_csv(index=False).encode("utf-8-sig")
                    report_mime = "text/csv"
                    report_filename = "WorkforceIQ_Full_HR_Report.csv"
                else:
                    output = io.BytesIO()
                    with pd.ExcelWriter(output, engine="openpyxl") as writer:
                        df.to_excel(writer, sheet_name="Employee Data", index=False)
                        df.describe(include="all").transpose().to_excel(writer, sheet_name="Data Summary")
                        df.isna().sum().rename("Missing Values").to_frame().to_excel(writer, sheet_name="Data Quality")
                    report_data = output.getvalue()
                    report_mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    report_filename = "WorkforceIQ_Full_HR_Report.xlsx"
                st.session_state.phase3_report_bytes = report_data
                st.session_state.phase3_report_mime = report_mime
                st.session_state.phase3_report_filename = report_filename
                with get_db_connection() as conn:
                    conn.execute("INSERT INTO report_history(created_at, username, report_name, row_count, file_type) VALUES (?, ?, ?, ?, ?)",
                        (datetime.now().isoformat(timespec="seconds"), st.session_state.username, report_filename, len(df), report_format))
                audit_event("REPORT_GENERATED", f"{report_filename}; rows={len(df)}")
                st.success("Report prepared. Use the download button below.")
            except Exception as report_error:
                st.error(f"Report generation failed: {report_error}. For Excel, install openpyxl: python -m pip install openpyxl")
        if "phase3_report_bytes" in st.session_state:
            st.download_button("â¬‡ï¸ Download prepared report", st.session_state.phase3_report_bytes,
                st.session_state.phase3_report_filename, st.session_state.phase3_report_mime, key="phase3_download_report")
        if st.session_state.role == "Admin":
            st.subheader("Admin â€” Audit History")
            with get_db_connection() as conn:
                audit_df = pd.read_sql_query("SELECT event_time, username, role, action, details FROM audit_log ORDER BY id DESC LIMIT 500", conn)
                uploads_df = pd.read_sql_query("SELECT uploaded_at, username, filename, rows_count, columns_count, missing_cells, duplicate_rows FROM uploads ORDER BY id DESC LIMIT 200", conn)
                reports_df = pd.read_sql_query("SELECT created_at, username, report_name, row_count, file_type FROM report_history ORDER BY id DESC LIMIT 200", conn)
            st.write("Recent user and system activity")
            st.dataframe(audit_df, use_container_width=True, hide_index=True)
            st.write("Uploaded files")
            st.dataframe(uploads_df, use_container_width=True, hide_index=True)
            st.write("Generated reports")
            st.dataframe(reports_df, use_container_width=True, hide_index=True)
            st.download_button("â¬‡ï¸ Export audit history (CSV)", audit_df.to_csv(index=False).encode("utf-8-sig"), "WorkforceIQ_Audit_History.csv", "text/csv", key="phase3_audit_export")
        else:
            st.info("Audit history is restricted to Admin accounts.")

    # ==========================================

if page == "Assistant":
    pass
    # WORKFORCEIQ VOICE AI AGENT - FIRST SECTION
    # ==========================================

    st.title("Voice AI Agent")
    st.write(
        "Ask questions about employee records, departments, salaries, age and attrition. "
        "The agent will speak its response and display all matching records."
    )
    st.caption(
        "Try: 'Show all employees from Sales', 'Show employees earning above 5000', "
        "'Show employees who left', or 'Give me all employee records'."
    )

    voice_audio = st.audio_input(
        "ðŸŽ¤ Record your employee-data question",
        sample_rate=16000,
        key="workforceiq_voice_agent"
    )


    # A text command box is also provided for testing without a microphone.
    manual_command = st.text_input(
        "Or type your command",
        placeholder="Example: Show employees from Research and Development"
    )
    run_typed_command = st.button("Run Text Command")

    command_text = None
    if voice_audio is not None:
        # st.audio_input returns a WAV UploadedFile. getvalue() reads all bytes safely.
        audio_bytes = voice_audio.getvalue()
        audio_hash = hashlib.sha256(audio_bytes).hexdigest()

        if audio_bytes and st.session_state.get("last_voice_hash") != audio_hash:
            st.session_state["last_voice_hash"] = audio_hash

            try:
                recognizer = sr.Recognizer()
                with sr.AudioFile(io.BytesIO(audio_bytes)) as audio_source:
                    recorded_audio = recognizer.record(audio_source)

                command_text = recognizer.recognize_google(
                    recorded_audio,
                    language="en-US"
                )
                st.write("**You said:**", command_text)

            except sr.UnknownValueError:
                st.warning(
                    "I could not understand that recording. "
                    "Please speak clearly in English and try again."
                )
            except sr.RequestError:
                st.error(
                    "Speech recognition needs an internet connection. "
                    "Check your connection and try again."
                )
            except Exception as exc:
                st.error(
                    "The recording could not be processed. "
                    f"Details: {exc}"
                )

    if run_typed_command and manual_command.strip():
        command_text = manual_command.strip()

    if command_text:
        query = command_text.lower().strip()
        result = df.copy()
        applied_filters = []
        understood = False

        # Apply every condition found in the question. For example:
        # "Show Sales employees earning above 5000 who work overtime."

        # Department: match against values that actually exist in the CSV.
        if "Department" in result.columns:
            department_values = sorted(
                [str(value) for value in df["Department"].dropna().unique()],
                key=len,
                reverse=True
            )
            for department_name in department_values:
                if department_name.lower() in query:
                    result = result[
                        result["Department"].astype(str).str.lower() == department_name.lower()
                    ]
                    applied_filters.append(f"Department: {department_name}")
                    understood = True
                    break

        # Job role: support multi-word job titles from the real dataset.
        if "JobRole" in result.columns:
            job_roles = sorted(
                [str(value) for value in df["JobRole"].dropna().unique()],
                key=len,
                reverse=True
            )
            for role_name in job_roles:
                if role_name.lower() in query:
                    result = result[
                        result["JobRole"].astype(str).str.lower() == role_name.lower()
                    ]
                    applied_filters.append(f"Job role: {role_name}")
                    understood = True
                    break

        # Monthly income / salary comparisons, including "earning above 5000".
        salary_between = re.search(
            r"(?:salary|income|earning|earn|monthly income)\s*(?:between|from)\s*\$?\s*(\d[\d,]*)\s*(?:and|to|-)\s*\$?\s*(\d[\d,]*)",
            query
        )
        salary_above = re.search(
            r"(?:salary|income|monthly income|earning|earn(?:ing)?)?\s*(?:of\s*)?(?:above|over|greater than|more than|at least|minimum of)\s*\$?\s*(\d[\d,]*)",
            query
        )
        salary_below = re.search(
            r"(?:salary|income|monthly income|earning|earn(?:ing)?)?\s*(?:of\s*)?(?:below|under|less than|at most|maximum of)\s*\$?\s*(\d[\d,]*)",
            query
        )
        # Also handle natural phrasing such as "employees earning 5000 or more".
        if not salary_above:
            salary_above = re.search(
                r"(?:earning|earn|salary|income)\s+(\d[\d,]*)\s+or more",
                query
            )
        if not salary_below:
            salary_below = re.search(
                r"(?:earning|earn|salary|income)\s+(\d[\d,]*)\s+or less",
                query
            )

        if "MonthlyIncome" in result.columns:
            if salary_between:
                low = int(salary_between.group(1).replace(",", ""))
                high = int(salary_between.group(2).replace(",", ""))
                low, high = min(low, high), max(low, high)
                result = result[result["MonthlyIncome"].between(low, high)]
                applied_filters.append(f"Monthly income between {low:,} and {high:,}")
                understood = True
            else:
                if salary_above:
                    threshold = int(salary_above.group(1).replace(",", ""))
                    result = result[result["MonthlyIncome"] > threshold]
                    applied_filters.append(f"Monthly income above {threshold:,}")
                    understood = True
                if salary_below:
                    threshold = int(salary_below.group(1).replace(",", ""))
                    result = result[result["MonthlyIncome"] < threshold]
                    applied_filters.append(f"Monthly income below {threshold:,}")
                    understood = True

        # Age comparisons and ranges.
        age_between = re.search(r"(?:age\s*)?(?:between|from)\s*(\d{1,3})\s*(?:and|to|-)\s*(\d{1,3})", query)
        age_above = re.search(r"(?:older than|age above|over the age of|older than age|age over)\s*(\d{1,3})", query)
        age_below = re.search(r"(?:younger than|age below|under the age of|age under)\s*(\d{1,3})", query)
        if "Age" in result.columns:
            if age_between:
                low, high = sorted([int(age_between.group(1)), int(age_between.group(2))])
                result = result[result["Age"].between(low, high)]
                applied_filters.append(f"Age between {low} and {high}")
                understood = True
            else:
                if age_above:
                    age_limit = int(age_above.group(1))
                    result = result[result["Age"] > age_limit]
                    applied_filters.append(f"Age above {age_limit}")
                    understood = True
                if age_below:
                    age_limit = int(age_below.group(1))
                    result = result[result["Age"] < age_limit]
                    applied_filters.append(f"Age below {age_limit}")
                    understood = True

        # Attrition status.
        if "Attrition" in result.columns:
            if any(phrase in query for phrase in [
                "employees who left", "employees left", "people who left",
                "people left", "attrition yes", "who resigned", "resigned employees"
            ]):
                result = result[result["Attrition"].astype(str).str.lower() == "yes"]
                applied_filters.append("Employees who left")
                understood = True
            elif any(phrase in query for phrase in [
                "employees who stayed", "employees stayed", "people who stayed",
                "people stayed", "attrition no", "still working", "who remain"
            ]):
                result = result[result["Attrition"].astype(str).str.lower() == "no"]
                applied_filters.append("Employees who stayed")
                understood = True

        # Overtime status.
        if "OverTime" in result.columns:
            if any(phrase in query for phrase in [
                "work overtime", "works overtime", "working overtime",
                "overtime employees", "do overtime", "with overtime"
            ]):
                result = result[result["OverTime"].astype(str).str.lower() == "yes"]
                applied_filters.append("Work overtime: Yes")
                understood = True
            elif any(phrase in query for phrase in [
                "no overtime", "without overtime", "do not work overtime",
                "don't work overtime", "not working overtime", "no over time"
            ]):
                result = result[result["OverTime"].astype(str).str.lower() == "no"]
                applied_filters.append("Work overtime: No")
                understood = True

        # Gender filters.
        if "Gender" in result.columns:
            if "female" in query or "women" in query:
                result = result[result["Gender"].astype(str).str.lower() == "female"]
                applied_filters.append("Female employees")
                understood = True
            elif re.search(r"\bmale\b|\bmen\b", query):
                result = result[result["Gender"].astype(str).str.lower() == "male"]
                applied_filters.append("Male employees")
                understood = True

        # Full-list request. It can be combined with filters, but does not remove them.
        full_list_request = any(phrase in query for phrase in [
            "all employees", "all employee records", "every employee",
            "complete employee list", "give me employee records",
            "show employee records", "show all records", "all records"
        ])
        if full_list_request:
            understood = True

        # Summary questions use the filtered result when filters were supplied.
        if "average salary" in query or "average income" in query or "average monthly income" in query:
            if "MonthlyIncome" in result.columns and not result.empty:
                average_income = result["MonthlyIncome"].mean()
                response_text = f"The average monthly income for these employees is {average_income:,.0f}."
            else:
                response_text = "There are no matching salary records for this request."
            understood = True
            show_records = bool(applied_filters)
        elif "how many employees left" in query or "how many people left" in query:
            if applied_filters:
                left_count = int((result["Attrition"].astype(str).str.lower() == "yes").sum()) if "Attrition" in result.columns else 0
                response_text = f"There are {left_count} employees who left among the matching records."
            else:
                left_count = int((df["Attrition"].astype(str).str.lower() == "yes").sum()) if "Attrition" in df.columns else 0
                response_text = f"{left_count} employees left the company in the dataset."
            understood = True
            show_records = False
        elif understood:
            filter_summary = " Filters applied: " + "; ".join(applied_filters) + "." if applied_filters else ""
            response_text = f"I found {len(result):,} matching employee records.{filter_summary} I am showing the complete matching list."
            show_records = True
        else:
            response_text = (
                "I could not identify the requested filters. Try a department, job role, "
                "salary, age, gender, overtime, attrition status, or combine several conditions."
            )
            show_records = False

        st.subheader("ðŸ¤– Voice Agent Response")
        st.success(response_text)

        if applied_filters:
            st.caption("Applied filters: " + " | ".join(applied_filters))

        # Convert the response to speech. gTTS requires an internet connection.
        try:
            speech_audio = io.BytesIO()
            gTTS(text=response_text, lang="en").write_to_fp(speech_audio)
            st.audio(speech_audio.getvalue(), format="audio/mp3")
        except Exception as exc:
            st.warning(f"Could not generate spoken response. Check internet connection. Details: {exc}")

        if show_records:
            st.subheader("ðŸ“‹ Employee Records")
            st.write(f"**Total matching records: {len(result):,}**")
            if not result.empty:
                st.dataframe(result, use_container_width=True, hide_index=True)
                csv_bytes = result.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "ðŸ“¥ Download all matching records (CSV)",
                    data=csv_bytes,
                    file_name="workforce_employee_records.csv",
                    mime="text/csv",
                    key="voice_agent_matching_records_download"
                )
            else:
                st.warning("No employee records matched your request.")


    # ==========================================

if page == "Assistant":
    pass
    # WORKFORCEIQ AI HR DATA ASSISTANT
    # ==========================================

    st.divider()
    st.title("AI HR Data Assistant")
    st.write(
        "Ask questions about workforce size, salaries, departments, attrition, "
        "overtime and employee trends. Answers are calculated from your loaded CSV."
    )
    st.caption(
        "Examples: Which department has the highest attrition? | "
        "What is the average salary? | Compare Sales and Human Resources. | "
        "What is the overall attrition rate?"
    )

    def answer_hr_question(question, employee_data):
        """Answer supported HR analytics questions using the loaded dataset."""
        q = question.lower().strip()
        data = employee_data.copy()
        table = None

        def has(column):
            return column in data.columns

        # Department comparisons: identify actual department names in the question.
        matched_departments = []
        if has("Department"):
            department_names = sorted(
                [str(v) for v in data["Department"].dropna().unique()],
                key=len,
                reverse=True
            )
            matched_departments = [
                name for name in department_names if name.lower() in q
            ]

        # Compare two or more named departments.
        if len(matched_departments) >= 2 and (
            "compare" in q or "comparison" in q or " vs " in q or "versus" in q
        ):
            subset = data[data["Department"].astype(str).isin(matched_departments)]
            summary = subset.groupby("Department").size().rename("Employees").to_frame()
            if has("MonthlyIncome"):
                summary["Average Monthly Income"] = subset.groupby("Department")[
                    "MonthlyIncome"
                ].mean().round(2)
            if has("Attrition"):
                summary["Employees Left"] = subset.groupby("Department")[
                    "Attrition"
                ].apply(lambda s: s.astype(str).str.lower().eq("yes").sum())
                summary["Attrition Rate (%)"] = (
                    subset.assign(_left=subset["Attrition"].astype(str).str.lower().eq("yes"))
                    .groupby("Department")["_left"].mean().mul(100).round(2)
                )
            table = summary.reset_index()
            return (
                f"Here is the comparison for {', '.join(matched_departments)} "
                f"based on {len(subset):,} employee records.",
                table
            )

        # Highest attrition department.
        if has("Department") and has("Attrition") and (
            ("highest" in q or "most" in q or "top" in q)
            and "attrition" in q
        ):
            rates = (
                data.assign(_left=data["Attrition"].astype(str).str.lower().eq("yes"))
                .groupby("Department")
                .agg(Employees=("_left", "size"), Employees_Left=("_left", "sum"),
                     Attrition_Rate=("_left", "mean"))
            )
            rates["Attrition Rate (%)"] = (rates["Attrition_Rate"] * 100).round(2)
            rates = rates.drop(columns=["Attrition_Rate"]).sort_values(
                "Attrition Rate (%)", ascending=False
            )
            table = rates.reset_index()
            if not rates.empty:
                top = rates.index[0]
                return (
                    f"{top} has the highest observed department attrition rate "
                    f"at {rates.iloc[0]['Attrition Rate (%)']:.2f}%. "
                    "This is an association in this dataset, not proof of the cause.",
                    table
                )

        # Overall attrition rate / employees who left. Recognize plain-language
        # questions even when the user does not say the word "attrition".
        left_phrases = [
            "left the company", "have left", "employees left", "employee left",
            "people left", "who left", "resigned", "leaving the company",
            "attrition"
        ]
        asks_about_leavers = any(phrase in q for phrase in left_phrases)
        if has("Attrition") and asks_about_leavers:
            attrition_values = data["Attrition"].astype(str).str.strip().str.lower()
            left = int(attrition_values.isin(["yes", "1", "true", "left", "exited"]).sum())
            total = len(data)
            rate = (left / total * 100) if total else 0
            if any(word in q for word in ["rate", "percentage", "percent", "overall", "how many", "total", "left", "resigned"]):
                return (
                    f"Out of {total:,} employee records, {left:,} employees have left "
                    f"the company. The observed attrition rate is {rate:.2f}%.",
                    None
                )

        # Average income, optionally by a named department.
        if has("MonthlyIncome") and any(
            term in q for term in ["average salary", "average income", "mean salary",
                                   "mean income", "avg salary", "avg income"]
        ):
            if matched_departments:
                selected = data[
                    data["Department"].astype(str).str.lower().isin(
                        [d.lower() for d in matched_departments]
                    )
                ]
                avg = selected["MonthlyIncome"].mean()
                return (
                    f"The average monthly income in {', '.join(matched_departments)} "
                    f"is {avg:,.2f} across {len(selected):,} records. "
                    "The dataset does not specify a currency.",
                    None
                )
            avg = data["MonthlyIncome"].mean()
            return (
                f"The average monthly income across {len(data):,} employee records "
                f"is {avg:,.2f}. The dataset does not specify a currency.",
                None
            )

        # Workforce size / headcount.
        if (not asks_about_leavers) and any(term in q for term in [
            "how many employees", "total employees", "workforce size",
            "headcount", "employee count"
        ]):
            if matched_departments and has("Department"):
                count = data["Department"].astype(str).str.lower().isin(
                    [d.lower() for d in matched_departments]
                ).sum()
                return (
                    f"There are {int(count):,} employee records in "
                    f"{', '.join(matched_departments)}.",
                    None
                )
            return (f"The dataset contains {len(data):,} employee records.", None)

        # Overtime and attrition comparison.
        if has("OverTime") and has("Attrition") and "overtime" in q:
            overtime_summary = (
                data.assign(_left=data["Attrition"].astype(str).str.lower().eq("yes"))
                .groupby("OverTime")
                .agg(Employees=("_left", "size"), Employees_Left=("_left", "sum"),
                     Attrition_Rate=("_left", "mean"))
            )
            overtime_summary["Attrition Rate (%)"] = (
                overtime_summary["Attrition_Rate"] * 100
            ).round(2)
            table = overtime_summary.drop(columns=["Attrition_Rate"]).reset_index()
            return (
                "Here is the observed attrition rate for employees with and without "
                "overtime. The comparison does not establish that overtime causes attrition.",
                table
            )

        # Department-wise attrition table.
        if has("Department") and has("Attrition") and (
            "department" in q and "attrition" in q
        ):
            dept = (
                data.assign(_left=data["Attrition"].astype(str).str.lower().eq("yes"))
                .groupby("Department")
                .agg(Employees=("_left", "size"), Employees_Left=("_left", "sum"),
                     Attrition_Rate=("_left", "mean"))
            )
            dept["Attrition Rate (%)"] = (dept["Attrition_Rate"] * 100).round(2)
            table = dept.drop(columns=["Attrition_Rate"]).reset_index()
            return ("Here is the department-wise attrition summary.", table)

        # Average age.
        if has("Age") and any(term in q for term in ["average age", "mean age", "avg age"]):
            return (
                f"The average employee age is {data['Age'].mean():.1f} years "
                f"across {data['Age'].notna().sum():,} records with age data.",
                None
            )

        # Retention recommendations based on observable patterns.
        if any(term in q for term in ["recommendation", "recommend", "reduce attrition",
                                      "improve retention", "how to retain", "retain employees"]):
            recommendations = []
            if has("Department") and has("Attrition"):
                rates = data.assign(
                    _left=data["Attrition"].astype(str).str.lower().eq("yes")
                ).groupby("Department")["_left"].mean().mul(100).sort_values(ascending=False)
                if not rates.empty:
                    recommendations.append(
                        f"Review retention conditions in {rates.index[0]}, which has "
                        f"the highest observed department attrition rate ({rates.iloc[0]:.1f}%)."
                    )
            if has("OverTime") and has("Attrition"):
                overtime_rates = data.assign(
                    _left=data["Attrition"].astype(str).str.lower().eq("yes")
                ).groupby("OverTime")["_left"].mean().mul(100)
                if "Yes" in overtime_rates.index and "No" in overtime_rates.index:
                    recommendations.append(
                        f"Review workload and overtime practices: observed attrition is "
                        f"{overtime_rates['Yes']:.1f}% for overtime employees versus "
                        f"{overtime_rates['No']:.1f}% for non-overtime employees."
                    )
            if has("JobSatisfaction"):
                recommendations.append(
                    "Review job-satisfaction feedback and investigate teams with lower "
                    "satisfaction scores."
                )
            if not recommendations:
                recommendations.append(
                    "Collect consistent exit-interview, workload and engagement data "
                    "before setting retention priorities."
                )
            return (
                "Data-informed areas to investigate:\\n" +
                "\\n".join(f"{i + 1}. {item}" for i, item in enumerate(recommendations)) +
                "\\nThese are investigation suggestions, not causal conclusions.",
                None
            )

        return (
            "I couldn't identify that question yet. Try asking about total employees, "
            "average salary/income, average age, attrition rate, highest-attrition "
            "department, overtime attrition, department comparison, or retention recommendations.",
            None
        )


    if "hr_chat_history" not in st.session_state:
        st.session_state["hr_chat_history"] = []

    for chat_item in st.session_state["hr_chat_history"]:
        with st.chat_message(chat_item["role"]):
            st.markdown(chat_item["content"])
            if chat_item.get("table") is not None:
                st.dataframe(chat_item["table"], use_container_width=True, hide_index=True)

    chat_question = st.chat_input("Ask WorkforceIQ about your employee dataset...")
    if chat_question:
        st.session_state["hr_chat_history"].append({
            "role": "user",
            "content": chat_question,
            "table": None
        })
        with st.spinner("Analyzing your workforce data..."):
            chat_answer, chat_table = answer_hr_question(chat_question, df)
        st.session_state["hr_chat_history"].append({
            "role": "assistant",
            "content": chat_answer,
            "table": chat_table
        })
        st.rerun()

    if st.session_state["hr_chat_history"]:
        if st.button("Clear HR chat", key="clear_hr_chat"):
            st.session_state["hr_chat_history"] = []
            st.rerun()


    st.divider()

if page == "Employees & Data":
    pass
    # Dataset Overview
    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Employees", len(df))
    col2.metric("Total Columns", len(df.columns))
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    # Column Information
    st.subheader("Column Names")
    st.write(df.columns.tolist())

    # Missing Values Analysis
    st.subheader("Missing Values by Column")
    st.dataframe(df.isnull().sum(), use_container_width=True)


    # Data Cleaning
    st.subheader("Data Cleaning")

    # Remove duplicate records
    missing_count = df.isnull().sum().sum()

    col1, col2 = st.columns(2)

    col1.metric("Duplicate Records Removed", int(duplicate_count))
    col2.metric("Missing Values Remaining", int(missing_count))

    st.success("Data cleaning check completed!")

    # Cleaned Dataset
    st.subheader("Cleaned Employee Dataset")
    st.dataframe(df, use_container_width=True)



    # ==================================

if page == "Analytics":
    pass
    # WORKFORCE ANALYTICS
    # ==================================

    st.divider()
    st.title("Workforce Analytics")

    # 1. Department Analysis
    st.subheader("Employees by Department")

    if "Department" in df.columns:
        department_data = df["Department"].value_counts()
        st.bar_chart(department_data)

    # 2. Gender Analysis
    st.subheader("Gender Distribution")

    if "Gender" in df.columns:
        gender_data = df["Gender"].value_counts()
        st.bar_chart(gender_data)

    # 3. Salary Analysis
    st.subheader("Salary Analysis")

    if "MonthlyIncome" in df.columns:
        col1, col2 = st.columns(2)

        col1.metric(
            "Average Monthly Income",
            f"{df['MonthlyIncome'].mean():,.0f}"
        )

        col2.metric(
            "Highest Monthly Income",
            f"{df['MonthlyIncome'].max():,.0f}"
        )

        if "Department" in df.columns:
            salary_by_department = df.groupby("Department", dropna=False)["MonthlyIncome"].mean().dropna()
            if not salary_by_department.empty:
                st.bar_chart(salary_by_department)
        else:
            st.info("Department-wise salary chart is unavailable because the Department column is missing.")

    # 4. Age Analysis
    st.subheader("Employee Age Analysis")

    if "Age" in df.columns:
        col1, col2 = st.columns(2)

        col1.metric("Average Age", f"{df['Age'].mean():.1f} years")
        col2.metric("Youngest Employee", f"{df['Age'].min()} years")

        st.bar_chart(df["Age"].value_counts().sort_index())

    # 5. Experience Analysis
    st.subheader("Employee Experience")

    if "YearsAtCompany" in df.columns:
        st.metric(
            "Average Experience",
            f"{df['YearsAtCompany'].mean():.1f} years"
        )
        st.bar_chart(df["YearsAtCompany"].value_counts().sort_index())




    # ==================================

if page == "Attrition":
    pass
    # ATTRITION INTELLIGENCE
    # ==================================

    st.divider()
    st.title("Attrition Intelligence")

    # 1. Overall Attrition
    st.subheader("Employee Attrition Overview")

    if "Attrition" in df.columns:
        attrition_counts = df["Attrition"].value_counts()

        total = len(df)
        left = int(df["Attrition"].astype(str).str.strip().str.lower().isin(["yes", "1", "true", "left", "exited"]).sum())
        rate = (left / total * 100) if total else 0

        col1, col2, col3 = st.columns(3)

        col1.metric("Employees Left", left)
        col2.metric("Employees Stayed", total - left)
        col3.metric("Attrition Rate", f"{rate:.1f}%")

        st.bar_chart(attrition_counts)

    # 2. Department-wise Attrition
    st.subheader("Attrition by Department")

    if "Department" in df.columns and "Attrition" in df.columns:
        dept_attrition = pd.crosstab(
            df["Department"],
            df["Attrition"]
        )
        st.bar_chart(dept_attrition)

    # 3. Overtime Analysis
    st.subheader("Overtime and Attrition")

    if "OverTime" in df.columns and "Attrition" in df.columns:
        overtime_attrition = pd.crosstab(
            df["OverTime"],
            df["Attrition"]
        )
        st.bar_chart(overtime_attrition)

    # 4. Job Role Analysis
    st.subheader("Attrition by Job Role")

    if "JobRole" in df.columns and "Attrition" in df.columns:
        role_attrition = pd.crosstab(
            df["JobRole"],
            df["Attrition"]
        )
        st.bar_chart(role_attrition)


    # ==================================

if page == "Attrition":
    pass
    # WORKFORCE INSIGHTS
    # ==================================

    st.divider()
    st.title("Workforce Insights")

    st.subheader("Automatic Business Findings")

    if "Attrition" in df.columns:
        if rate > 15:
            st.warning(
                f"Attrition rate is {rate:.1f}%. "
                "Management should investigate employee retention."
            )
        else:
            st.success(
                f"Attrition rate is {rate:.1f}%. "
                "Continue monitoring employee retention."
            )

    if "OverTime" in df.columns and "Attrition" in df.columns:
        _ot = df["OverTime"].astype("string").str.strip().str.lower()
        _left = df["Attrition"].astype("string").str.strip().str.lower().isin(["yes", "1", "true", "left", "exited"])
        _overtime_rows = _ot.isin(["yes", "true", "1"])
        overtime_rate = float(_left[_overtime_rows].mean() * 100) if _overtime_rows.any() else 0.0
        st.info(f"Employees working overtime have an observed attrition rate of {overtime_rate:.1f}%.")

    if "Department" in df.columns and "Attrition" in df.columns:
        _insight_df = df[["Department", "Attrition"]].copy()
        _insight_df["_left"] = _insight_df["Attrition"].astype("string").str.strip().str.lower().isin(["yes", "1", "true", "left", "exited"])
        department_rate = _insight_df.groupby("Department", dropna=False)["_left"].mean().mul(100).dropna()
        if not department_rate.empty:
            highest_department = department_rate.idxmax()
            st.write(f"Department with the highest observed attrition rate: **{highest_department} ({department_rate.max():.1f}%)**")




    # ==========================================

if page == "Simulator":
    pass
    # AI DECISION SIMULATOR
    # ==========================================

    st.divider()
    st.title("AI Decision Simulator")
    st.caption("Simulate workforce decisions and estimate their financial impact.")

    # 1. Current Workforce
    current_employees = len(df)

    if "MonthlyIncome" in df.columns:
        simulator_income = pd.to_numeric(df["MonthlyIncome"], errors="coerce")
        average_salary = float(simulator_income.mean()) if simulator_income.notna().any() else 0.0
        current_payroll = float(simulator_income.sum(min_count=1)) if simulator_income.notna().any() else 0.0
    else:
        average_salary = 0.0
        current_payroll = 0.0

    st.subheader("Current Workforce")

    col1, col2, col3 = st.columns(3)

    col1.metric("Current Employees", current_employees)
    col2.metric("Average Monthly Income", f"{average_salary:,.0f}")
    col3.metric("Monthly Payroll", f"{current_payroll:,.0f}")

    # 2. Business Decisions
    st.subheader("Configure Your Scenario")

    col1, col2 = st.columns(2)

    with col1:
        new_hires = st.number_input(
            "Number of New Hires",
            min_value=0,
            max_value=1000,
            value=10,
            step=1
        )

        salary_increase = st.slider(
            "Salary Increase (%)",
            min_value=0,
            max_value=50,
            value=5
        )

    with col2:
        hiring_salary = st.number_input(
            "Monthly Salary per New Hire",
            min_value=0,
            value=int(average_salary),
            step=1000
        )

        hiring_cost = st.number_input(
            "One-time Hiring Cost per Employee",
            min_value=0,
            value=10000,
            step=1000
        )

    # 3. Calculate Scenario
    existing_payroll_after = current_payroll * (1 + salary_increase / 100)

    new_hiring_payroll = new_hires * hiring_salary

    projected_payroll = existing_payroll_after + new_hiring_payroll

    total_hiring_cost = new_hires * hiring_cost

    additional_monthly_cost = projected_payroll - current_payroll

    additional_annual_cost = additional_monthly_cost * 12

    projected_employees = current_employees + new_hires

    # 4. Results
    st.divider()
    st.subheader("Scenario Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Projected Employees",
        f"{projected_employees:,}",
        f"+{new_hires}"
    )

    col2.metric(
        "Projected Monthly Payroll",
        f"{projected_payroll:,.0f}",
        f"{additional_monthly_cost:+,.0f}"
    )

    col3.metric(
        "One-time Hiring Cost",
        f"{total_hiring_cost:,.0f}"
    )

    # 5. Business Impact
    st.subheader("Estimated Business Impact")

    col1, col2 = st.columns(2)

    col1.metric(
        "Additional Annual Payroll",
        f"{additional_annual_cost:,.0f}"
    )

    col2.metric(
        "Total First-Year Additional Cost",
        f"{additional_annual_cost + total_hiring_cost:,.0f}"
    )

    # 6. Before vs After Comparison
    st.subheader("Before vs After")

    comparison = pd.DataFrame({
        "Scenario": ["Current Workforce", "Proposed Workforce"],
        "Employees": [current_employees, projected_employees],
        "Monthly Payroll": [current_payroll, projected_payroll]
    })

    st.dataframe(comparison, use_container_width=True, hide_index=True)

    st.bar_chart(
        comparison.set_index("Scenario")["Monthly Payroll"]
    )

    # 7. Recommendation
    st.subheader("Business Recommendation")

    if new_hires > 0:
        st.info(
            f"Your proposed plan adds {new_hires} employees. "
            f"Estimated additional monthly payroll is {additional_monthly_cost:,.0f}."
        )
    else:
        st.info("No new hiring is included in this scenario.")

    if salary_increase > 0:
        st.write(
            f"Existing employee salaries are increased by {salary_increase}%."
        )

    st.caption(
        "WorkforceIQ Simulator | Estimates based on your selected assumptions. "
        "These are scenario calculations, not AI predictions."
    )


    # ==========================================


    # ==========================================
    # EMPLOYEE ATTRITION & BUSINESS IMPACT ANALYZER
    # ==========================================
    st.divider()
    st.title("Employee Attrition & Business Impact Analyzer")
    st.caption("Search an employee, review model-estimated attrition patterns, and plan the cost and continuity impact of a possible departure.")

    if df.empty:
        st.warning("The active employee dataset is empty. Load employee records first.")
    else:
        # Identify supported name / ID columns without inventing employee identities.
        name_candidates = [c for c in ["EmployeeName", "Employee Name", "Name", "FullName", "Full Name"] if c in df.columns]
        id_candidates = [c for c in ["EmployeeNumber", "EmployeeID", "Employee_ID", "Employee Id", "ID"] if c in df.columns]
        name_col = name_candidates[0] if name_candidates else None
        id_col = id_candidates[0] if id_candidates else None

        def _employee_label(row, row_index):
            name = str(row.get(name_col, "")).strip() if name_col else ""
            emp_id = str(row.get(id_col, "")).strip() if id_col else ""
            if name and name.lower() != "nan":
                return f"{name} | ID: {emp_id}" if emp_id and emp_id.lower() != "nan" else name
            if emp_id and emp_id.lower() != "nan":
                return f"Employee ID: {emp_id}"
            return f"Employee record #{row_index + 1}"

        employee_rows = df.copy().reset_index(drop=False).rename(columns={"index": "_source_index"})
        employee_rows["_search_label"] = [
            _employee_label(row, int(row["_source_index"]) if pd.notna(row["_source_index"]) else i)
            for i, (_, row) in enumerate(employee_rows.iterrows())
        ]
        search_query = st.text_input(
            "Search employee by name or ID",
            placeholder="Type employee name or ID...",
            key="sim_employee_search"
        )
        if search_query.strip():
            searchable = employee_rows["_search_label"].str.contains(search_query.strip(), case=False, na=False, regex=False)
            if id_col:
                searchable = searchable | employee_rows[id_col].astype(str).str.contains(search_query.strip(), case=False, na=False, regex=False)
            if name_col:
                searchable = searchable | employee_rows[name_col].astype(str).str.contains(search_query.strip(), case=False, na=False, regex=False)
            employee_options_df = employee_rows[searchable].copy()
        else:
            employee_options_df = employee_rows.copy()

        if employee_options_df.empty:
            st.warning("No employee matched that name or ID. Check the spelling or search using the employee ID.")
        else:
            option_labels = employee_options_df["_search_label"].tolist()
            selected_label = st.selectbox(
                "Select employee record",
                option_labels,
                key="sim_selected_employee"
            )
            selected_row = employee_options_df.loc[
                employee_options_df["_search_label"] == selected_label
            ].iloc[0]
            selected_index = int(selected_row["_source_index"])
            employee = df.loc[selected_index].copy()

            st.subheader("Selected Employee Profile")
            profile_cols = [c for c in [
                name_col, id_col, "Department", "JobRole", "MonthlyIncome",
                "TotalWorkingYears", "YearsAtCompany", "YearsInCurrentRole",
                "OverTime", "JobSatisfaction", "EnvironmentSatisfaction",
                "WorkLifeBalance", "TrainingTimesLastYear"
            ] if c and c in df.columns]
            profile = pd.DataFrame({
                "Field": profile_cols,
                "Value": [str(employee.get(c, "Not available")) for c in profile_cols]
            })
            st.dataframe(profile, use_container_width=True, hide_index=True)

            # Train a dedicated inference pipeline on all labelled historical rows.
            # Protected/demographic fields and identifiers are excluded from this individual signal.
            predicted_probability = None
            model_note = ""
            if "Attrition" in df.columns:
                try:
                    ml_data = df.copy()
                    target_text = ml_data["Attrition"].astype("string").str.strip().str.lower()
                    target = target_text.map({
                        "yes": 1, "no": 0, "1": 1, "0": 0,
                        "true": 1, "false": 0, "left": 1, "stayed": 0, "exited": 1
                    })
                    valid = target.notna()
                    excluded = set([
                        "Attrition", "Age", "Gender", "MaritalStatus",
                        "EmployeeNumber", "EmployeeID", "Employee_ID", "Employee Id", "ID",
                        "EmployeeName", "Employee Name", "Name", "FullName", "Full Name",
                        "EmployeeCount", "StandardHours", "Over18"
                    ])
                    feature_frame = ml_data.drop(
                        columns=[c for c in ml_data.columns if c in excluded],
                        errors="ignore"
                    ).loc[valid].copy()
                    y_all = target.loc[valid].astype(int)
                    for c in feature_frame.columns:
                        if c in [
                            "MonthlyIncome", "YearsAtCompany", "TotalWorkingYears",
                            "DistanceFromHome", "DailyRate", "HourlyRate", "MonthlyRate",
                            "PercentSalaryHike", "YearsInCurrentRole",
                            "YearsSinceLastPromotion", "YearsWithCurrManager",
                            "JobLevel", "NumCompaniesWorked", "StockOptionLevel",
                            "TrainingTimesLastYear", "JobInvolvement", "JobSatisfaction",
                            "EnvironmentSatisfaction", "RelationshipSatisfaction",
                            "WorkLifeBalance", "PerformanceRating"
                        ]:
                            feature_frame[c] = pd.to_numeric(feature_frame[c], errors="coerce")
                    feature_frame = feature_frame.dropna(axis=1, how="all")
                    if len(feature_frame) >= 10 and y_all.nunique() == 2 and y_all.value_counts().min() >= 2 and len(feature_frame.columns):
                        numeric_features = feature_frame.select_dtypes(include=["number"]).columns.tolist()
                        categorical_features = feature_frame.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()
                        transformers = []
                        if numeric_features:
                            transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features))
                        if categorical_features:
                            transformers.append(("cat", Pipeline([
                                ("imputer", SimpleImputer(strategy="most_frequent")),
                                ("encoder", OneHotEncoder(handle_unknown="ignore"))
                            ]), categorical_features))
                        if transformers:
                            inference_model = Pipeline([
                                ("preprocessor", ColumnTransformer(transformers=transformers, remainder="drop")),
                                ("classifier", RandomForestClassifier(
                                    n_estimators=200, random_state=42,
                                    class_weight="balanced", n_jobs=-1
                                ))
                            ])
                            inference_model.fit(feature_frame, y_all)
                            selected_features = employee.reindex(feature_frame.columns).to_frame().T
                            for c in numeric_features:
                                selected_features[c] = pd.to_numeric(selected_features[c], errors="coerce")
                            classes = list(inference_model.named_steps["classifier"].classes_)
                            if 1 in classes:
                                predicted_probability = float(
                                    inference_model.predict_proba(selected_features)[0][classes.index(1)] * 100
                                )
                                model_note = "Dedicated Random Forest inference model trained on all labelled historical rows. This is an estimate, not a validated probability of an individual leaving."
                    if predicted_probability is None:
                        model_note = "A reliable individual model estimate is unavailable: the dataset needs at least 10 labelled records, both attrition classes, and usable predictor columns."
                except Exception as prediction_error:
                    model_note = f"Model estimate unavailable for this dataset: {prediction_error}"

            st.subheader("Attrition Analysis")
            historical_status = str(employee.get("Attrition", "Not available")) if "Attrition" in df.columns else "Not available"
            st.write(f"**Historical dataset status:** {historical_status}")
            if predicted_probability is not None:
                risk_level = "Low Risk" if predicted_probability < 40 else ("Medium Risk" if predicted_probability < 70 else "High Risk")
                r1, r2 = st.columns(2)
                r1.metric("Model-estimated attrition risk", f"{predicted_probability:.1f}%")
                r2.metric("Risk category", risk_level)
                st.progress(max(0.0, min(1.0, predicted_probability / 100)))
            else:
                st.info("No individual ML risk score is shown.")
            st.caption(model_note)

            st.subheader("If This Employee Leaves â€” Cost Scenario")
            st.caption("Enter your organisation's assumptions. Amounts use the same unspecified currency/units as the employee dataset.")
            monthly_salary = pd.to_numeric(pd.Series([employee.get("MonthlyIncome", average_salary if "average_salary" in locals() else 0)]), errors="coerce").iloc[0]
            monthly_salary = float(monthly_salary) if pd.notna(monthly_salary) else 0.0
            c1, c2 = st.columns(2)
            with c1:
                recruitment_cost = st.number_input("Recruitment / sourcing cost", min_value=0, value=30000, step=5000, key="sim_recruitment_cost")
                onboarding_cost = st.number_input("Training & onboarding cost", min_value=0, value=20000, step=5000, key="sim_onboarding_cost")
            with c2:
                productivity_months = st.number_input("Productivity gap (months)", min_value=0.0, max_value=12.0, value=2.0, step=0.5, key="sim_productivity_months")
                productivity_loss_pct = st.slider("Estimated productivity shortfall (%)", 0, 100, 50, key="sim_productivity_loss_pct")
            productivity_loss = monthly_salary * productivity_months * productivity_loss_pct / 100
            transition_cost = st.number_input("Other transition / overtime cost", min_value=0, value=10000, step=5000, key="sim_transition_cost")
            total_exit_cost = float(recruitment_cost + onboarding_cost + productivity_loss + transition_cost)
            cost_df = pd.DataFrame([
                {"Cost component": "Recruitment / sourcing", "Estimated cost": recruitment_cost},
                {"Cost component": "Training & onboarding", "Estimated cost": onboarding_cost},
                {"Cost component": "Productivity gap", "Estimated cost": productivity_loss},
                {"Cost component": "Transition / overtime", "Estimated cost": transition_cost},
                {"Cost component": "TOTAL ESTIMATED COST", "Estimated cost": total_exit_cost}
            ])
            cost_cols = st.columns(3)
            cost_cols[0].metric("Employee monthly income", f"{monthly_salary:,.0f}")
            cost_cols[1].metric("Estimated replacement cost", f"{total_exit_cost:,.0f}")
            cost_cols[2].metric("Annualised salary value", f"{monthly_salary * 12:,.0f}")
            st.dataframe(cost_df, use_container_width=True, hide_index=True)
            st.bar_chart(cost_df.iloc[:-1].set_index("Cost component")["Estimated cost"])

            st.subheader("Internal Replacement Finder")
            if "JobRole" in df.columns and pd.notna(employee.get("JobRole")):
                same_role = df[
                    (df["JobRole"].astype(str) == str(employee.get("JobRole"))) &
                    (df.index != selected_index)
                ].copy()
                if "Attrition" in same_role.columns:
                    active_mask = ~same_role["Attrition"].astype(str).str.strip().str.lower().isin(["yes", "1", "true", "left", "exited"])
                    same_role = same_role[active_mask]
                experience_col = "TotalWorkingYears" if "TotalWorkingYears" in df.columns else ("YearsAtCompany" if "YearsAtCompany" in df.columns else None)
                if experience_col and not same_role.empty:
                    target_exp = pd.to_numeric(pd.Series([employee.get(experience_col)]), errors="coerce").iloc[0]
                    same_role["_experience_gap"] = (
                        pd.to_numeric(same_role[experience_col], errors="coerce") - target_exp
                    ).abs() if pd.notna(target_exp) else 0
                    same_role = same_role.sort_values("_experience_gap", na_position="last")
                if not same_role.empty:
                    st.write(f"Potential internal matches for **{employee.get('JobRole')}** (same job role; current/stayed records only where attrition status exists):")
                    replacement_cols = [c for c in [name_col, id_col, "Department", "JobRole", experience_col, "YearsAtCompany", "MonthlyIncome", "JobLevel"] if c and c in same_role.columns]
                    st.dataframe(same_role[replacement_cols].head(5), use_container_width=True, hide_index=True)
                    st.caption("These are role-based planning matches, not confirmed vacancies, skill assessments, or automatic transfer recommendations.")
                else:
                    st.info("No suitable same-role internal record was found in the current dataset.")
                    st.write(f"**External hiring profile to consider:** recruit for the **{employee.get('JobRole')}** role in **{employee.get('Department', 'the relevant department')}**, and validate role-specific skills, experience, and qualifications through the normal hiring process.")
            else:
                st.info("The dataset has no usable JobRole value for this employee, so role-based replacement matching is unavailable.")

            st.subheader("HR Retention & Continuity Recommendations")
            recommendations = []
            if "OverTime" in df.columns and str(employee.get("OverTime", "")).strip().lower() in ["yes", "true", "1"]:
                recommendations.append("Review workload, overtime frequency, and recovery time with the employee and manager.")
            if "JobSatisfaction" in df.columns and pd.notna(employee.get("JobSatisfaction")):
                recommendations.append("Arrange a confidential check-in to understand the employee's job-satisfaction feedback and practical support needs.")
            if "WorkLifeBalance" in df.columns and pd.notna(employee.get("WorkLifeBalance")):
                recommendations.append("Discuss work-life balance and whether scheduling or workload adjustments are appropriate.")
            if "YearsAtCompany" in df.columns:
                recommendations.append("Review career development, role progression, and recognition options with the employee.")
            recommendations.append("Prepare a documented handover and cross-training plan for business continuity; do not assume the employee will leave.")
            for rec in recommendations:
                st.write(f"â€¢ {rec}")
            st.warning("Important: model scores are estimates, not facts about an employee. Do not use this score alone for hiring, firing, promotion, compensation, or other individual employment decisions. HR must review context and make all decisions.")
            audit_event("SIMULATOR_EMPLOYEE_ANALYSIS", f"employee_record_index={selected_index}; risk_estimate={'unavailable' if predicted_probability is None else round(predicted_probability, 1)}; scenario_cost={round(total_exit_cost, 2)}")


if page == "Risk & Insights":
    pass
    # MACHINE LEARNING - ATTRITION PREDICTION
    # ==========================================
    st.divider()
    st.title("Machine Learning - Attrition Prediction")
    st.write("Random Forest model trained on employee data to identify patterns associated with attrition.")

    # These defaults let later modules fail gracefully if training is not possible.
    model = None
    X = pd.DataFrame(index=df.index)
    X_test = pd.DataFrame()
    y_test = pd.Series(dtype="int64")
    risk_results = pd.DataFrame()

    if "Attrition" not in df.columns:
        st.warning("Attrition column is missing. Machine learning and risk monitoring are unavailable.")
    else:
        try:
            ml_data = df.copy()
            drop_cols = [c for c in ["EmployeeNumber", "EmployeeCount", "StandardHours", "Over18"] if c in ml_data.columns]
            ml_data = ml_data.drop(columns=drop_cols, errors="ignore")
            target = ml_data["Attrition"].astype("string").str.strip().str.lower()
            y = target.map({"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0, "left": 1, "stayed": 0, "exited": 1})
            valid = y.notna()
            X = ml_data.drop(columns=["Attrition"]).loc[valid].copy()
            y = y.loc[valid].astype(int)
            # Coerce known numeric fields even when an uploaded spreadsheet stored them as text.
            for c in X.columns:
                if c in ["Age", "MonthlyIncome", "YearsAtCompany", "TotalWorkingYears", "DistanceFromHome", "DailyRate", "HourlyRate", "MonthlyRate", "PercentSalaryHike", "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager"]:
                    X[c] = pd.to_numeric(X[c], errors="coerce")
            # Drop completely empty features; sklearn imputers cannot learn from these reliably.
            X = X.dropna(axis=1, how="all")
            if X.empty or len(X) < 10:
                st.warning("Not enough usable employee records/features to train the model. At least 10 valid records with predictors are required.")
            elif y.nunique() < 2:
                st.warning("The Attrition target contains only one class. Training requires both employees who stayed and employees who left.")
            elif y.value_counts().min() < 2:
                st.warning("Each Attrition class needs at least two records for a stratified train/test split. Add more representative data and retry.")
            else:
                numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
                categorical_features = X.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()
                transformers = []
                if numeric_features:
                    transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric_features))
                if categorical_features:
                    transformers.append(("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical_features))
                if not transformers:
                    st.warning("No usable numeric or categorical predictor columns were found.")
                else:
                    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
                    model = Pipeline([("preprocessor", preprocessor), ("classifier", RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1))])
                    # Ensure each class is represented in both partitions.
                    test_count = max(2, int(round(len(y) * 0.2)))
                    test_count = min(test_count, len(y) - 2)
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_count, random_state=42, stratify=y)
                    model.fit(X_train, y_train)
                    predictions = model.predict(X_test)
                    accuracy = accuracy_score(y_test, predictions)
                    report = classification_report(y_test, predictions, labels=[0, 1], target_names=["Stayed", "Left"], output_dict=True, zero_division=0)
                    st.success("Machine Learning model trained successfully.")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Accuracy", f"{accuracy * 100:.2f}%")
                    c2.metric("Training Records", f"{len(X_train):,}")
                    c3.metric("Testing Records", f"{len(X_test):,}")
                    st.subheader("Classification Report")
                    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)
                    st.subheader("Confusion Matrix")
                    cm = confusion_matrix(y_test, predictions, labels=[0, 1])
                    st.dataframe(pd.DataFrame(cm, index=["Actual Stayed", "Actual Left"], columns=["Predicted Stayed", "Predicted Left"]), use_container_width=True)
                    st.caption("Random Forest Â· 80/20 stratified holdout split Â· random state 42. Performance is dataset-specific and does not establish causal relationships.")

                    # Report only held-out test employees here; never label in-sample scores as independent predictions.
                    if hasattr(model, "predict_proba") and 1 in list(model.named_steps["classifier"].classes_):
                        probabilities = model.predict_proba(X_test)[:, list(model.named_steps["classifier"].classes_).index(1)]
                        risk_results = df.loc[X_test.index].copy()
                        risk_results["Attrition Risk (%)"] = (probabilities * 100).round(1)
                        risk_results["Risk Level"] = pd.cut(risk_results["Attrition Risk (%)"], bins=[-0.01, 39.99, 69.99, 100], labels=["Low Risk", "Medium Risk", "High Risk"]).astype(str)
                        st.subheader("Held-out Employee Attrition Risk Predictions")
                        st.caption("These scores are generated only for the test partition, which was not used to fit the model. They are estimates, not certainty about an employee's future.")
                        counts = risk_results["Risk Level"].value_counts()
                        rc = st.columns(3)
                        for col, label in zip(rc, ["High Risk", "Medium Risk", "Low Risk"]):
                            col.metric(label, int(counts.get(label, 0)))
                        preferred = [c for c in ["EmployeeNumber", "Age", "Department", "JobRole", "MonthlyIncome", "OverTime", "YearsAtCompany", "Attrition", "Attrition Risk (%)", "Risk Level"] if c in risk_results.columns]
                        risk_results = risk_results[preferred].sort_values("Attrition Risk (%)", ascending=False)
                        st.dataframe(risk_results, use_container_width=True, hide_index=True)
                        st.download_button("Download Attrition Risk Report (CSV)", risk_results.to_csv(index=False).encode("utf-8-sig"), "workforceiq_attrition_risk_report.csv", "text/csv", key="download_attrition_risk_report")

                    st.subheader("What Factors Influence the Model's Predictions?")
                    try:
                        names = model.named_steps["preprocessor"].get_feature_names_out()
                        values = model.named_steps["classifier"].feature_importances_
                        importance_df = pd.DataFrame({"Feature": names, "Importance (%)": (values * 100).round(2)}).sort_values("Importance (%)", ascending=False)
                        st.bar_chart(importance_df.head(15).set_index("Feature")["Importance (%)"])
                        st.dataframe(importance_df, use_container_width=True, hide_index=True)
                        st.download_button("Download Feature Importance (CSV)", importance_df.to_csv(index=False).encode("utf-8-sig"), "workforceiq_feature_importance.csv", "text/csv", key="download_feature_importance")
                    except Exception as feature_error:
                        st.info(f"Feature importance is unavailable for this dataset: {feature_error}")
                    st.caption("Feature importance describes model behaviour, not cause and effect. Do not use predictions as the sole basis for employment decisions.")
        except Exception as ml_error:
            model = None
            risk_results = pd.DataFrame()
            st.error(f"Machine Learning could not train on this dataset: {ml_error}")


    # ==========================================

if page == "Reports":
    pass
    # WORKFORCEIQ PDF HR REPORT GENERATOR
    # ==========================================
    st.divider()
    st.title("ðŸ“„ WorkforceIQ PDF HR Report Generator")
    st.write(
        "Generate a professional PDF report containing workforce KPIs, department "
        "statistics, attrition analysis, overtime insights and dataset quality details."
    )
    st.caption(
        "The report is calculated directly from the loaded employee CSV. "
        "Monthly income values are shown without a currency symbol because the dataset does not specify a currency."
    )

    report_col1, report_col2 = st.columns([2, 1])
    with report_col1:
        report_title = st.text_input(
            "Report title",
            value="WorkforceIQ - HR Analytics Report",
            key="pdf_report_title"
        )
    with report_col2:
        include_employee_sample = st.checkbox(
            "Include employee data sample",
            value=False,
            help="Adds up to 10 anonymized sample rows to the PDF."
        )


    def create_workforceiq_pdf(dataframe, title, include_sample=False, duplicate_rows=0):
        """Build a multi-page PDF HR report using ReportLab Platypus."""
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
            PageBreak, KeepTogether
        )
        from datetime import datetime
        from xml.sax.saxutils import escape as xml_escape

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=16 * mm,
            leftMargin=16 * mm,
            topMargin=18 * mm,
            bottomMargin=18 * mm,
            title=title,
            author="WorkforceIQ"
        )
        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(
            name="ReportTitle", parent=styles["Title"], fontSize=21,
            leading=26, alignment=TA_CENTER, textColor=colors.HexColor("#17365D"),
            spaceAfter=8
        ))
        styles.add(ParagraphStyle(
            name="SectionHeading", parent=styles["Heading2"], fontSize=13,
            leading=17, textColor=colors.HexColor("#17365D"),
            spaceBefore=10, spaceAfter=6
        ))
        styles.add(ParagraphStyle(
            name="SmallNote", parent=styles["BodyText"], fontSize=8,
            leading=11, textColor=colors.HexColor("#555555")
        ))
        styles.add(ParagraphStyle(
            name="CellText", parent=styles["BodyText"], fontSize=7.5,
            leading=9
        ))

        story = []
        now_text = datetime.now().strftime("%d %B %Y, %I:%M %p")
        story.append(Paragraph("WorkforceIQ", styles["ReportTitle"]))
        story.append(Paragraph(xml_escape(str(title)), styles["Heading2"]))
        story.append(Paragraph(f"Generated: {now_text}", styles["SmallNote"]))
        story.append(Spacer(1, 8 * mm))

        total = int(len(dataframe))
        total_columns = int(len(dataframe.columns))
        missing_cells = int(dataframe.isna().sum().sum())
        kpi_rows = [["Metric", "Value"], ["Total employees", f"{total:,}"],
                    ["Total data columns", f"{total_columns:,}"],
                    ["Duplicate rows removed", f"{int(duplicate_rows):,}"],
                    ["Missing data cells", f"{missing_cells:,}"]]

        if "MonthlyIncome" in dataframe.columns:
            income = pd.to_numeric(dataframe["MonthlyIncome"], errors="coerce")
            kpi_rows.append(["Average monthly income", f"{income.mean():,.2f}" if income.notna().any() else "N/A"])
            kpi_rows.append(["Median monthly income", f"{income.median():,.2f}" if income.notna().any() else "N/A"])

        if "Attrition" in dataframe.columns:
            attrition = dataframe["Attrition"].astype(str).str.strip().str.lower()
            left_count = int(attrition.eq("yes").sum())
            attrition_rate = (left_count / total * 100) if total else 0
            kpi_rows.extend([
                ["Employees who left", f"{left_count:,}"],
                ["Observed attrition rate", f"{attrition_rate:.2f}%"]
            ])

        story.append(Paragraph("1. Executive Summary", styles["SectionHeading"]))
        kpi_table = Table(kpi_rows, colWidths=[85 * mm, 75 * mm], repeatRows=1)
        kpi_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D3DF")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5F9")]),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ]))
        story.append(kpi_table)

        if "Department" in dataframe.columns:
            story.append(Paragraph("2. Department Overview", styles["SectionHeading"]))
            dept = dataframe["Department"].fillna("Unknown").astype(str).value_counts().rename_axis("Department").reset_index(name="Employees")
            dept_rows = [["Department", "Employees", "Share of workforce"]]
            for _, row in dept.iterrows():
                share = (row["Employees"] / total * 100) if total else 0
                dept_rows.append([str(row["Department"]), f"{int(row['Employees']):,}", f"{share:.1f}%"])
            table = Table(dept_rows, colWidths=[75 * mm, 35 * mm, 50 * mm], repeatRows=1)
            table.setStyle(_report_table_style(colors))
            story.append(table)

        if "Attrition" in dataframe.columns:
            story.append(Paragraph("3. Attrition Analysis", styles["SectionHeading"]))
            attr = dataframe["Attrition"].astype(str).str.strip().str.lower()
            stayed = int(attr.eq("no").sum())
            left = int(attr.eq("yes").sum())
            attr_rows = [["Status", "Employees", "Share of workforce"],
                         ["Stayed", f"{stayed:,}", f"{(stayed / total * 100) if total else 0:.2f}%"],
                         ["Left", f"{left:,}", f"{(left / total * 100) if total else 0:.2f}%"]]
            table = Table(attr_rows, colWidths=[75 * mm, 35 * mm, 50 * mm], repeatRows=1)
            table.setStyle(_report_table_style(colors))
            story.append(table)

            if "Department" in dataframe.columns:
                temp = dataframe[["Department", "Attrition"]].copy()
                temp["Department"] = temp["Department"].fillna("Unknown").astype(str)
                temp["Left"] = temp["Attrition"].astype(str).str.strip().str.lower().eq("yes")
                by_dept = temp.groupby("Department").agg(Employees=("Left", "size"), Left=("Left", "sum"))
                by_dept["Attrition rate"] = (by_dept["Left"] / by_dept["Employees"] * 100).round(2)
                by_dept = by_dept.sort_values("Attrition rate", ascending=False)
                rows = [["Department", "Employees", "Left", "Attrition rate"]]
                for name, row in by_dept.iterrows():
                    rows.append([str(name), f"{int(row['Employees']):,}", f"{int(row['Left']):,}", f"{row['Attrition rate']:.2f}%"])
                story.append(Spacer(1, 4 * mm))
                story.append(Paragraph("Department-wise Attrition", styles["Heading3"]))
                table = Table(rows, colWidths=[65 * mm, 30 * mm, 25 * mm, 40 * mm], repeatRows=1)
                table.setStyle(_report_table_style(colors))
                story.append(table)

        if "OverTime" in dataframe.columns:
            story.append(Paragraph("4. Overtime Analysis", styles["SectionHeading"]))
            overtime = dataframe["OverTime"].fillna("Unknown").astype(str).value_counts()
            rows = [["Overtime status", "Employees", "Share"]]
            for status, count in overtime.items():
                rows.append([str(status), f"{int(count):,}", f"{(count / total * 100) if total else 0:.1f}%"])
            table = Table(rows, colWidths=[75 * mm, 35 * mm, 50 * mm], repeatRows=1)
            table.setStyle(_report_table_style(colors))
            story.append(table)
            if "Attrition" in dataframe.columns:
                ot = dataframe[["OverTime", "Attrition"]].copy()
                ot["Left"] = ot["Attrition"].astype(str).str.strip().str.lower().eq("yes")
                ot_summary = ot.groupby("OverTime").agg(Employees=("Left", "size"), Left=("Left", "sum"))
                ot_summary["Attrition rate"] = ot_summary["Left"] / ot_summary["Employees"] * 100
                rows = [["Overtime status", "Employees", "Left", "Attrition rate"]]
                for status, row in ot_summary.iterrows():
                    rows.append([str(status), f"{int(row['Employees']):,}", f"{int(row['Left']):,}", f"{row['Attrition rate']:.2f}%"])
                story.append(Spacer(1, 4 * mm))
                table = Table(rows, colWidths=[55 * mm, 30 * mm, 25 * mm, 50 * mm], repeatRows=1)
                table.setStyle(_report_table_style(colors))
                story.append(table)

        story.append(Paragraph("5. Workforce Profile", styles["SectionHeading"]))
        profile_rows = [["Measure", "Average", "Minimum", "Maximum"]]
        for col in ["Age", "YearsAtCompany", "YearsInCurrentRole", "YearsWithCurrManager", "MonthlyIncome"]:
            if col in dataframe.columns:
                values = pd.to_numeric(dataframe[col], errors="coerce").dropna()
                if not values.empty:
                    profile_rows.append([col, f"{values.mean():.2f}", f"{values.min():.0f}", f"{values.max():.0f}"])
        if len(profile_rows) > 1:
            table = Table(profile_rows, colWidths=[55 * mm, 45 * mm, 35 * mm, 35 * mm], repeatRows=1)
            table.setStyle(_report_table_style(colors))
            story.append(table)
        else:
            story.append(Paragraph("No numeric workforce profile columns were available.", styles["BodyText"]))

        story.append(Paragraph("6. Key Observations", styles["SectionHeading"]))
        observations = []
        if total:
            observations.append(f"The dataset contains {total:,} employee records across {total_columns:,} columns.")
        if "Department" in dataframe.columns and not dataframe.empty:
            top_dept = dataframe["Department"].fillna("Unknown").astype(str).value_counts()
            observations.append(f"The largest department by headcount is {top_dept.index[0]} ({int(top_dept.iloc[0]):,} employees).")
        if "Attrition" in dataframe.columns and total:
            observations.append(f"Observed attrition is {attrition_rate:.2f}% ({left:,} employees marked as having left).")
        if "OverTime" in dataframe.columns:
            ot_count = int(dataframe["OverTime"].astype(str).str.strip().str.lower().eq("yes").sum())
            observations.append(f"{ot_count:,} employees are recorded as working overtime.")
        for item in observations:
            story.append(Paragraph("â€¢ " + item.replace("&", "&amp;"), styles["BodyText"]))
            story.append(Spacer(1, 2 * mm))

        if include_sample and not dataframe.empty:
            story.append(PageBreak())
            story.append(Paragraph("7. Anonymized Employee Data Sample", styles["SectionHeading"]))
            sample_cols = [c for c in ["Age", "Department", "JobRole", "OverTime", "YearsAtCompany", "Attrition"] if c in dataframe.columns]
            sample = dataframe[sample_cols].head(10).copy()
            rows = [sample_cols] + sample.astype(str).values.tolist()
            widths = [max(20, 160 / max(1, len(sample_cols))) * mm] * len(sample_cols)
            table = Table(rows, colWidths=widths, repeatRows=1)
            table.setStyle(_report_table_style(colors))
            story.append(table)
            story.append(Paragraph("Sample excludes direct employee identifiers. This is a small preview, not the full employee register.", styles["SmallNote"]))

        story.append(Spacer(1, 8 * mm))
        story.append(Paragraph(
            "Methodology and limitations: This report summarizes the records in the loaded CSV. "
            "Observed attrition describes recorded historical labels and does not establish why an employee left. "
            "MonthlyIncome currency is unspecified in the source dataset. Use analytics as decision support, "
            "not as the sole basis for employment decisions.",
            styles["SmallNote"]
        ))

        def footer(canvas, document):
            canvas.saveState()
            canvas.setFont("Helvetica", 8)
            canvas.setFillColor(colors.HexColor("#666666"))
            canvas.drawString(16 * mm, 10 * mm, "WorkforceIQ | Confidential HR Analytics Summary")
            canvas.drawRightString(A4[0] - 16 * mm, 10 * mm, f"Page {document.page}")
            canvas.restoreState()

        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        buffer.seek(0)
        return buffer.getvalue()


    def _report_table_style(colors):
        from reportlab.platypus import TableStyle
        return TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#C9D3DF")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F5F9")]),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 6),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
        ])


    if st.button("Generate Professional HR PDF Report", type="primary", key="generate_workforceiq_pdf"):
        try:
            pdf_bytes = create_workforceiq_pdf(
                df,
                report_title.strip() or "WorkforceIQ - HR Analytics Report",
                include_sample=include_employee_sample,
                duplicate_rows=duplicate_count
            )
            st.session_state["workforceiq_pdf_report"] = pdf_bytes
            st.success("Your HR report has been generated successfully!")
        except ImportError:
            st.error("PDF library is missing. Install it using: python -m pip install reportlab")
        except Exception as exc:
            st.error(f"Could not generate the PDF report: {exc}")

    if st.session_state.get("workforceiq_pdf_report"):
        st.download_button(
            label="â¬‡ï¸ Download WorkforceIQ HR Report (PDF)",
            data=st.session_state["workforceiq_pdf_report"],
            file_name="WorkforceIQ_HR_Analytics_Report.pdf",
            mime="application/pdf",
            key="download_workforceiq_pdf_report"
        )


    # ==========================================

if page == "Risk & Insights":
    pass
    # WORKFORCEIQ - EMPLOYEE RISK MONITORING
    # ==========================================

    st.divider()
    st.title("ðŸš¦ Employee Risk Monitoring")
    st.write(
        "Monitor model-estimated attrition risk across employees and departments. "
        "Risk scores are estimates from historical patterns, not certainty or a "
        "judgment about an employee. Use them to review workforce trends fairly."
    )

    if "Attrition" not in df.columns:
        st.warning("Employee risk monitoring requires an 'Attrition' column.")
    elif model is None or risk_results.empty:
        st.warning("The attrition model could not be prepared, or no held-out risk predictions are available.")
    else:
        try:
            # Use held-out test records only to avoid presenting in-sample scores as independent estimates.
            monitoring = risk_results.copy().rename(columns={"Attrition Risk (%)": "Predicted Attrition Risk (%)"})
            monitoring["Risk Level"] = pd.cut(
                monitoring["Predicted Attrition Risk (%)"],
                bins=[-0.01, 39.99, 69.99, 100],
                labels=["Low Risk", "Medium Risk", "High Risk"]
            ).astype(str)

            high_n = int((monitoring["Risk Level"] == "High Risk").sum())
            medium_n = int((monitoring["Risk Level"] == "Medium Risk").sum())
            low_n = int((monitoring["Risk Level"] == "Low Risk").sum())
            total_n = len(monitoring)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Employees Monitored", f"{total_n:,}")
            k2.metric("High Risk", f"{high_n:,}", f"{(high_n / total_n * 100):.1f}% of workforce" if total_n else None)
            k3.metric("Medium Risk", f"{medium_n:,}")
            k4.metric("Low Risk", f"{low_n:,}")

            st.subheader("Risk Distribution")
            risk_distribution = (
                monitoring["Risk Level"].value_counts()
                .reindex(["High Risk", "Medium Risk", "Low Risk"], fill_value=0)
            )
            st.bar_chart(risk_distribution)

            if "Department" in monitoring.columns:
                st.subheader("Department Risk Monitor")
                department_risk = monitoring.groupby("Department", dropna=False).agg(
                    Employees=("Risk Level", "size"),
                    High_Risk_Employees=("Risk Level", lambda s: int((s == "High Risk").sum())),
                    Average_Predicted_Risk=("Predicted Attrition Risk (%)", "mean")
                ).reset_index()
                department_risk["High Risk Share (%)"] = (
                    department_risk["High_Risk_Employees"] /
                    department_risk["Employees"].replace(0, pd.NA) * 100
                ).round(1)
                department_risk["Average_Predicted_Risk"] = department_risk["Average_Predicted_Risk"].round(1)
                department_risk = department_risk.sort_values(
                    "Average_Predicted_Risk", ascending=False
                )
                st.dataframe(department_risk, use_container_width=True, hide_index=True)
                st.bar_chart(department_risk.set_index("Department")["Average_Predicted_Risk"])

            st.subheader("Find Employees by Risk Level")
            selected_risk = st.selectbox(
                "Select risk category",
                ["All Risk Levels", "High Risk", "Medium Risk", "Low Risk"],
                key="risk_monitoring_level"
            )
            filtered_monitoring = monitoring.copy()
            if selected_risk != "All Risk Levels":
                filtered_monitoring = filtered_monitoring[
                    filtered_monitoring["Risk Level"] == selected_risk
                ]
            if "Department" in filtered_monitoring.columns:
                departments = ["All Departments"] + sorted(
                    filtered_monitoring["Department"].dropna().astype(str).unique().tolist()
                )
                selected_department = st.selectbox(
                    "Filter by department", departments, key="risk_monitoring_department"
                )
                if selected_department != "All Departments":
                    filtered_monitoring = filtered_monitoring[
                        filtered_monitoring["Department"].astype(str) == selected_department
                    ]

            display_columns = [c for c in [
                "EmployeeNumber", "Age", "Department", "JobRole", "MonthlyIncome",
                "OverTime", "YearsAtCompany", "Predicted Attrition Risk (%)", "Risk Level"
            ] if c in filtered_monitoring.columns]
            st.caption(f"Showing {len(filtered_monitoring):,} matching employee records.")
            st.dataframe(
                filtered_monitoring[display_columns].sort_values(
                    "Predicted Attrition Risk (%)", ascending=False
                ), use_container_width=True, hide_index=True
            )
            risk_monitor_csv = filtered_monitoring[display_columns].to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "Download Filtered Risk Monitoring CSV",
                data=risk_monitor_csv,
                file_name="WorkforceIQ_Employee_Risk_Monitoring.csv",
                mime="text/csv",
                key="download_employee_risk_monitoring"
            )
            st.info(
                "Important: Risk scores are model outputs based on historical data. "
                "They should support aggregate workforce analysis, not be used alone "
                "for hiring, firing, promotion, or other individual employment decisions."
            )
        except Exception as risk_error:
            st.error(f"Could not build the Employee Risk Monitoring view: {risk_error}")

    # ==========================================

if page == "Risk & Insights":
    pass
    # WORKFORCEIQ - AUTOMATED AI-STYLE HR INSIGHTS
    # ==========================================
    st.title("ðŸ’¡ WorkforceIQ AI Insights Generator")
    st.write(
        "Automatically discover important workforce patterns, attrition trends, "
        "salary differences and data-quality issues from the loaded HR dataset."
    )
    st.caption(
        "Insights are generated locally from dataset statistics and model outputs; "
        "no external LLM or employee-data API is used."
    )

    try:
        insights_df = df.copy()
        insight_messages = []
        insight_metrics = []

        # Identify common IBM HR Analytics columns while safely supporting missing fields.
        attrition_col = "Attrition" if "Attrition" in insights_df.columns else None
        department_col = "Department" if "Department" in insights_df.columns else None
        income_col = "MonthlyIncome" if "MonthlyIncome" in insights_df.columns else None
        overtime_col = "OverTime" if "OverTime" in insights_df.columns else None
        age_col = "Age" if "Age" in insights_df.columns else None
        tenure_col = "YearsAtCompany" if "YearsAtCompany" in insights_df.columns else None

        total_employees = len(insights_df)
        if total_employees == 0:
            st.warning("The dataset is empty. Upload or load employee records to generate insights.")
        else:
            st.subheader("Workforce Snapshot")
            snap_cols = st.columns(4)
            snap_cols[0].metric("Total Records", f"{total_employees:,}")
            snap_cols[1].metric("Departments", f"{insights_df[department_col].nunique():,}" if department_col else "N/A")
            snap_cols[2].metric("Average Age", f"{insights_df[age_col].mean():.1f}" if age_col and pd.api.types.is_numeric_dtype(insights_df[age_col]) else "N/A")
            snap_cols[3].metric("Average Monthly Income", f"{insights_df[income_col].mean():,.0f}" if income_col and pd.api.types.is_numeric_dtype(insights_df[income_col]) else "N/A")

            # Overall attrition
            attrition_rates = None
            if attrition_col:
                attrition_text = insights_df[attrition_col].astype(str).str.strip().str.lower()
                left_mask = attrition_text.isin(["yes", "1", "true", "left", "exited"])
                left_count = int(left_mask.sum())
                attrition_rate = left_count / total_employees * 100
                attrition_rates = attrition_rate
                insight_metrics.append({"Metric": "Overall attrition rate", "Finding": f"{attrition_rate:.1f}%", "Details": f"{left_count:,} of {total_employees:,} records marked as left"})
                if attrition_rate >= 20:
                    insight_messages.append(("High overall attrition", f"{attrition_rate:.1f}% of records are marked as attrition. Review retention patterns across teams and job roles."))
                elif attrition_rate >= 12:
                    insight_messages.append(("Attrition needs attention", f"Overall attrition is {attrition_rate:.1f}%. Compare departments and work conditions to identify where the rate is concentrated."))
                else:
                    insight_messages.append(("Overall attrition snapshot", f"The dataset attrition rate is {attrition_rate:.1f}%. Continue monitoring smaller groups for emerging patterns."))

                if department_col:
                    dept_stats = insights_df.assign(_left=left_mask).groupby(department_col, dropna=False).agg(
                        Employees=(department_col, "size"),
                        Left=("_left", "sum")
                    )
                    dept_stats["Attrition Rate (%)"] = (dept_stats["Left"] / dept_stats["Employees"] * 100).round(1)
                    dept_stats = dept_stats.sort_values("Attrition Rate (%)", ascending=False)
                    if not dept_stats.empty:
                        top_dept = str(dept_stats.index[0])
                        top_rate = float(dept_stats.iloc[0]["Attrition Rate (%)"])
                        top_left = int(dept_stats.iloc[0]["Left"])
                        insight_messages.append(("Department with highest attrition", f"{top_dept} has the highest observed attrition rate at {top_rate:.1f}% ({top_left} of {int(dept_stats.iloc[0]['Employees'])} records). Treat this as a signal for further review, not proof of a cause."))
                        insight_metrics.append({"Metric": "Highest-attrition department", "Finding": top_dept, "Details": f"{top_rate:.1f}% attrition"})
                    st.subheader("Department Attrition Analysis")
                    st.dataframe(dept_stats.reset_index().rename(columns={department_col: "Department"}), use_container_width=True, hide_index=True)
                    st.bar_chart(dept_stats["Attrition Rate (%)"])

                if overtime_col:
                    overtime_stats = insights_df.assign(_left=left_mask).groupby(overtime_col, dropna=False).agg(
                        Employees=(overtime_col, "size"), Left=("_left", "sum")
                    )
                    overtime_stats["Attrition Rate (%)"] = (overtime_stats["Left"] / overtime_stats["Employees"] * 100).round(1)
                    st.subheader("Overtime Attrition Pattern")
                    st.dataframe(overtime_stats.reset_index().rename(columns={overtime_col: "OverTime"}), use_container_width=True, hide_index=True)
                    if len(overtime_stats) >= 2:
                        highest_ot = overtime_stats.sort_values("Attrition Rate (%)", ascending=False).iloc[0]
                        insight_messages.append(("Overtime comparison", f"The {str(overtime_stats.sort_values('Attrition Rate (%)', ascending=False).index[0])} group has the higher observed attrition rate ({float(highest_ot['Attrition Rate (%)']):.1f}%). This is an association in this dataset, not evidence that overtime caused employees to leave."))

            # Salary distribution
            if income_col and pd.api.types.is_numeric_dtype(insights_df[income_col]):
                median_income = float(insights_df[income_col].median())
                mean_income = float(insights_df[income_col].mean())
                insight_metrics.append({"Metric": "Average monthly income", "Finding": f"{mean_income:,.0f}", "Details": f"Median: {median_income:,.0f}; currency not specified in source data"})
                if mean_income > median_income * 1.15:
                    insight_messages.append(("Income distribution", f"Average monthly income ({mean_income:,.0f}) is notably above the median ({median_income:,.0f}), suggesting a higher-income tail in the dataset."))
                elif median_income > mean_income * 1.15:
                    insight_messages.append(("Income distribution", f"Median monthly income ({median_income:,.0f}) is notably above the average ({mean_income:,.0f}); inspect the lower end of the income distribution."))
                else:
                    insight_messages.append(("Income distribution", f"Average and median monthly income are relatively close ({mean_income:,.0f} and {median_income:,.0f})."))

            # Age and tenure summaries
            if age_col and pd.api.types.is_numeric_dtype(insights_df[age_col]):
                youngest_avg = insights_df.loc[insights_df[age_col] <= insights_df[age_col].quantile(0.25), age_col].mean()
                oldest_avg = insights_df.loc[insights_df[age_col] >= insights_df[age_col].quantile(0.75), age_col].mean()
                insight_metrics.append({"Metric": "Age range", "Finding": f"{insights_df[age_col].min():.0f}â€“{insights_df[age_col].max():.0f}", "Details": f"Average age: {insights_df[age_col].mean():.1f}"})
                if tenure_col and pd.api.types.is_numeric_dtype(insights_df[tenure_col]):
                    insight_messages.append(("Workforce experience", f"Average company tenure is {insights_df[tenure_col].mean():.1f} years. The middle 50% age groups average {youngest_avg:.1f} and {oldest_avg:.1f} years respectively."))

            # Data quality checks
            missing_cells = int(insights_df.isna().sum().sum())
            duplicate_rows_now = int(insights_df.duplicated().sum())
            missing_pct = missing_cells / max(total_employees * max(len(insights_df.columns), 1), 1) * 100
            insight_metrics.append({"Metric": "Missing data", "Finding": f"{missing_cells:,} cells", "Details": f"{missing_pct:.2f}% of all cells"})
            if missing_cells:
                insight_messages.append(("Data quality alert", f"Found {missing_cells:,} missing cells ({missing_pct:.2f}% of all cells). Review missing values before relying on detailed comparisons."))
            else:
                insight_messages.append(("Data quality", "No missing cells were detected in the loaded dataset."))
            if duplicate_rows_now:
                insight_messages.append(("Duplicate records", f"Found {duplicate_rows_now:,} duplicate rows in the current dataset."))

            st.subheader("Automatically Generated Findings")
            for heading, message in insight_messages:
                st.info(f"**{heading}:** {message}")

            st.subheader("Key Metrics")
            st.dataframe(pd.DataFrame(insight_metrics), use_container_width=True, hide_index=True)

            # Optional risk-model summary uses held-out test records only.
            if model is not None and not risk_results.empty:
                risk_values = pd.to_numeric(risk_results["Attrition Risk (%)"], errors="coerce").dropna()
                if not risk_values.empty:
                    high_risk_count = int((risk_values >= 70).sum())
                    st.subheader("Model-Based Risk Signal â€” Held-out Records")
                    st.metric("High predicted-risk records", f"{high_risk_count:,}", f"{high_risk_count / len(risk_values) * 100:.1f}% of held-out records")
                    st.caption("This summary uses held-out test records only. Predicted risk is an estimate, not a confirmed outcome or causal explanation.")

            # Export the generated findings as a portable CSV.
            insights_export = pd.DataFrame(insight_metrics)
            st.download_button(
                "â¬‡ï¸ Download AI Insights Summary (CSV)",
                data=insights_export.to_csv(index=False).encode("utf-8-sig"),
                file_name="WorkforceIQ_AI_Insights_Summary.csv",
                mime="text/csv",
                key="download_workforceiq_ai_insights"
            )

            st.warning(
                "These are automated statistical findings from the available dataset, not causal conclusions. "
                "Use aggregate patterns for investigation; do not use individual risk scores alone for employment decisions."
            )
    except Exception as insights_error:
        st.error(f"AI Insights Generator could not complete: {insights_error}")





