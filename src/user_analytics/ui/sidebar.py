"""DataPilot sidebar built with native Streamlit navigation buttons."""

import streamlit as st


_PAGE_KEY = "dashboard_page"
_RELEASE_VERSION = "v1.0.0"
_SECTIONS = (
    ("WORKSPACE", (
        ("Home", "Overview", "overview", ":material/space_dashboard:"),
        ("Data Quality", "Data Quality", "data_quality", ":material/fact_check:"),
        ("EDA", "Data Explorer", "data_explorer", ":material/query_stats:"),
        ("Customer Segmentation", "Segmentation", "segmentation", ":material/donut_large:"),
    )),
    ("INTELLIGENCE", (
        ("AI Data Analyst", "AI Analyst", "ai_analyst", ":material/auto_awesome:"),
    )),
)

_BRAND = """
<div class="datapilot-brand">
  <span class="datapilot-logo" aria-hidden="true"></span>
  <div><div class="datapilot-name">DataPilot</div>
  <div class="datapilot-subtitle">AI-Powered Analytics</div></div>
</div>
"""

_STYLES = """
<style>
section[data-testid="stSidebar"] {
  background: #F8FAFC;
}
section[data-testid="stSidebar"]:not([aria-expanded="false"]) {
  width: 272px !important;
  min-width: 272px;
}
[data-testid="stSidebarContent"] {
  display: flex;
  flex-direction: column;
}
[data-testid="stSidebarUserContent"] {
  padding: 0 16px 16px;
}
[data-testid="stSidebarUserContent"],
[data-testid="stSidebarUserContent"] > div,
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"],
[data-testid="stLayoutWrapper"]:has(> .st-key-datapilot_sidebar) {
  display: flex;
  flex: 1 0 auto;
  flex-direction: column;
}
.st-key-datapilot_sidebar {
  flex: 1 0 auto;
  gap: 8px;
}
.st-key-datapilot_workspace > [data-testid="stVerticalBlock"],
.st-key-datapilot_intelligence > [data-testid="stVerticalBlock"],
.st-key-datapilot_workspace[data-testid="stVerticalBlock"],
.st-key-datapilot_intelligence[data-testid="stVerticalBlock"] {
  gap: 3px;
}
.datapilot-brand {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 4px 6px 17px;
  margin-bottom: 4px;
  border-bottom: 1px solid #E2E8F0;
  color: #1E293B;
}
.datapilot-logo {
  width: 38px;
  height: 38px;
  flex: none;
  background: center / contain no-repeat url("data:image/svg+xml,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%2038%2038%22%20fill%3D%22none%22%3E%3Crect%20width%3D%2238%22%20height%3D%2238%22%20rx%3D%2210%22%20fill%3D%22%232563EB%22%2F%3E%3Cpath%20d%3D%22M10%2026V12m0%2014h18m-14-4%204-5%204%202%205-8m-5%200h5v5%22%20stroke%3D%22%23fff%22%20stroke-width%3D%221.65%22%20stroke-linecap%3D%22round%22%20stroke-linejoin%3D%22round%22%2F%3E%3C%2Fsvg%3E");
}
.datapilot-name {
  font-size: 21px;
  font-weight: 750;
  letter-spacing: -.035em;
  line-height: 1.16;
}
.datapilot-subtitle {
  color: #64748B;
  font-size: 12px;
  line-height: 1.5;
}
.datapilot-section {
  margin: 9px 11px 3px;
  color: #64748B;
  font-size: 10px;
  font-weight: 700;
  letter-spacing: .09em;
}
.st-key-datapilot_sidebar [data-testid="stButton"] button {
  min-height: 44px;
  justify-content: flex-start;
  gap: 10px;
  padding: 7px 11px;
  border: 1px solid transparent;
  border-radius: 9px;
  background: transparent;
  color: #1E293B;
  box-shadow: none;
  transition: background-color 140ms ease, color 140ms ease;
}
.st-key-datapilot_sidebar [data-testid="stButton"] button > div,
.st-key-datapilot_sidebar [data-testid="stButton"] button [data-has-shortcut] {
  width: 100%;
  justify-content: flex-start;
}
.st-key-datapilot_sidebar [data-testid="stButton"] button p {
  margin: 0;
  font-size: 14px;
  font-weight: 500;
}
.st-key-datapilot_sidebar [data-testid="stButton"] button [data-testid="stIconMaterial"] {
  font-size: 20px;
  color: #64748B;
}
.st-key-datapilot_sidebar [data-testid="stButton"] button:hover {
  background: #EEF2F7;
}
.st-key-datapilot_sidebar [data-testid="stButton"] button[data-testid="stBaseButton-primary"] {
  background: #E8F0FE;
  color: #2563EB;
}
.st-key-datapilot_sidebar button[data-testid="stBaseButton-primary"] p { font-weight: 700; }
.st-key-datapilot_sidebar button[data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"] {
  color: #2563EB;
}
.st-key-datapilot_sidebar [data-testid="stButton"] button:focus-visible {
  outline: 2px solid #2563EB;
  outline-offset: 1px;
}
.datapilot-sr-only {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}
[data-testid="stLayoutWrapper"]:has(> .st-key-datapilot_footer) { margin-top: auto; }
.datapilot-footer {
  border-top: 1px solid #E2E8F0;
  padding: 14px 6px 0;
  color: #64748B;
  font-size: 12px;
}
.datapilot-dataset { display: flex; align-items: center; gap: 8px; }
.datapilot-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: #94A3B8;
}
.datapilot-dot-loaded { background: #16A34A; }
.datapilot-records { padding-left: 16px; }
.datapilot-version { margin-top: 10px; font-size: 11px; }
@media (prefers-reduced-motion: reduce) {
  .st-key-datapilot_sidebar [data-testid="stButton"] button { transition: none; }
}
</style>
"""


def _navigate(page):
    st.session_state[_PAGE_KEY] = page


def render_navigation(sidebar):
    """Keep the legacy page IDs and use a separate widget key per button."""
    page = st.session_state.setdefault(_PAGE_KEY, "Home")
    sidebar.html(_STYLES)
    sidebar.html(_BRAND)
    for heading, items in _SECTIONS:
        section = sidebar.container(key=f"datapilot_{heading.lower()}")
        section.html(f'<div class="datapilot-section">{heading}</div>')
        for internal, label, key, icon in items:
            selected = page == internal
            section.button(
                label,
                key=f"nav_{key}",
                icon=icon,
                width="stretch",
                type="primary" if selected else "secondary",
                on_click=_navigate,
                args=(internal,),
            )
            if selected:
                section.html(f'<span class="datapilot-sr-only" role="status">Current page: {label}</span>')
    return page


def render_sidebar_footer(sidebar, dataframe):
    """Read dataset state after the current page has processed uploads or clears."""
    loaded = dataframe is not None
    dot_class = "datapilot-dot datapilot-dot-loaded" if loaded else "datapilot-dot"
    status = "Dataset loaded" if loaded else "No dataset"
    records = f'<div class="datapilot-records">{len(dataframe):,} records</div>' if loaded else ""
    sidebar.container(key="datapilot_footer").html(f"""
        <div class="datapilot-footer">
          <div role="status">
            <div class="datapilot-dataset"><span class="{dot_class}" aria-hidden="true"></span>{status}</div>
            {records}
          </div>
          <div class="datapilot-version">{_RELEASE_VERSION}</div>
        </div>
    """)
