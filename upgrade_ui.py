"""Run once beside app.py:  python upgrade_ui.py"""
import ast
import shutil
import sys
import textwrap

# (text that identifies where a section starts, page name; None = drop old section)
SECTIONS = [
    ("# PHASE 3: UPLOAD, CLEANING, SEARCH & REPORTS", "Employees & Data"),
    ("# WORKFORCEIQ VOICE AI AGENT - FIRST SECTION", "Assistant"),
    ("# WORKFORCEIQ AI HR DATA ASSISTANT", "Assistant"),
    ("attrition_yes = 0", None),
    ("# Dataset Overview", "Employees & Data"),
    ("# WORKFORCE ANALYTICS", "Analytics"),
    ("# ATTRITION INTELLIGENCE", "Attrition"),
    ("# WORKFORCE INSIGHTS", "Attrition"),
    ("# AI DECISION SIMULATOR", "Simulator"),
    ("# MACHINE LEARNING - ATTRITION PREDICTION", "Risk & Insights"),
    ("# WORKFORCEIQ PDF HR REPORT GENERATOR", "Reports"),
    ("# WORKFORCEIQ - EMPLOYEE RISK MONITORING", "Risk & Insights"),
    ("# WORKFORCEIQ - AUTOMATED AI-STYLE HR INSIGHTS", "Risk & Insights"),
]


def upgrade(source):
    if "from dashboard_ui import" in source:
        sys.exit("app.py is already upgraded.")
    lines = source.split("\n")
    starts = []
    for marker, page in SECTIONS:
        found = [i for i, line in enumerate(lines) if line.rstrip() == marker]
        if len(found) != 1:
            sys.exit(f"Could not find this line exactly once: {marker}. Nothing was changed.")
        starts.append((found[0], page))
    if starts != sorted(starts, key=lambda s: s[0]):
        sys.exit("Section order is different from expected. Nothing was changed.")

    head = "\n".join(lines[:starts[0][0]])
    out = [head,
           "from dashboard_ui import apply_theme, sidebar_nav, render_dashboard",
           "apply_theme()",
           "page = sidebar_nav()",
           "model, risk_results = None, pd.DataFrame()",
           'if page == "Dashboard":',
           '    render_dashboard(st.session_state.active_employee_df, st.session_state.username)']
    ends = [s[0] for s in starts[1:]] + [len(lines)]
    for (start, page), end in zip(starts, ends):
        if page is None:
            continue
        out.append(f'\nif page == "{page}":\n    pass')
        out.append(textwrap.indent("\n".join(lines[start:end]), "    "))
    result = "\n".join(out) + "\n"
    ast.parse(result)
    return result


if __name__ == "__main__":
    with open("app.py", encoding="utf-8-sig") as f:
        new_source = upgrade(f.read())
    shutil.copy("app.py", "app_backup.py")
    with open("app.py", "w", encoding="utf-8") as f:
        f.write(new_source)
    print("Done. Old file saved as app_backup.py. Now run: streamlit run app.py")
