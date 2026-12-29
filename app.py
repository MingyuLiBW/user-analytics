"""Application entry point and page navigation."""

from pathlib import Path

import streamlit as st

from user_analytics.config import APP_ICON, APP_TITLE, PAGE_LAYOUT
from user_analytics.data.loader import CSVLoadError
from user_analytics.ui.pages import ai_data_analyst, customer_segmentation, data_quality, eda
from user_analytics.ui.sample_data import render_sample_button
from user_analytics.ui.sidebar import render_navigation, render_sidebar_footer
from user_analytics.ui.upload_state import clear_uploaded_data, sync_uploaded_data

st.set_page_config(page_title=APP_TITLE, page_icon=APP_ICON, layout=PAGE_LAYOUT)

if "uploaded_dataframe" not in st.session_state:
    st.session_state.uploaded_dataframe = None
if "uploaded_filename" not in st.session_state:
    st.session_state.uploaded_filename = None


def _on_csv_upload_change():
    """Invalidate old analysis data only on an explicit uploader interaction."""
    clear_uploaded_data(st.session_state)

def _clear_csv():
    clear_uploaded_data(st.session_state)
    st.session_state["csv_uploader_generation"] = st.session_state.get("csv_uploader_generation", 0) + 1


project_directory = Path(__file__).resolve().parent
sidebar = st.sidebar.container(key="datapilot_sidebar")
page = render_navigation(sidebar)

if page == "Home":
    st.title("📊 User Analytics Dashboard")
    st.subheader("Make your data easier to understand.")
    st.write(
        "An interactive workspace for exploring CSV data, checking data quality, "
        "reviewing descriptive statistics, and discovering groups with K-means."
    )
    st.success("Welcome! Upload a CSV file to begin exploring your data.")

    render_sample_button(project_directory, key="overview_load_sample")
    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
        key=f"csv_upload_{st.session_state.get('csv_uploader_generation', 0)}",
        on_change=_on_csv_upload_change,
    )
    has_header = st.checkbox(
        "First row contains column names", value=st.session_state.get("uploaded_has_header", True), key="csv_has_header",
    )
    try:
        dataframe = sync_uploaded_data(st.session_state, uploaded_file, has_header=has_header)
        if uploaded_file is None and dataframe is not None:
            filename = st.session_state.get("uploaded_filename")
            description = f" ({filename})" if filename else ""
            st.info(f"Active dataset retained for this session{description}.")
    except CSVLoadError as error:
        st.error(str(error))

    dataframe = st.session_state.uploaded_dataframe
    if dataframe is not None:
        st.button("Clear uploaded data", on_click=_clear_csv)
        st.subheader("Data preview")
        st.dataframe(dataframe.head(10), use_container_width=True)

        st.subheader("Dataset information")
        row_col1, row_col2 = st.columns(2)
        row_col1.metric("Total rows", f"{len(dataframe):,}")
        row_col2.metric("Total columns", f"{len(dataframe.columns):,}")
        st.markdown("**Fields and data types**")
        st.dataframe(
            dataframe.dtypes.astype(str).rename("Data type").rename_axis("Field").reset_index(),
            hide_index=True,
            use_container_width=True,
        )
elif page == "Data Quality":
    data_quality.render(st.session_state.uploaded_dataframe)
elif page == "EDA":
    eda.render(st.session_state.uploaded_dataframe)
elif page == "Customer Segmentation":
    customer_segmentation.render(st.session_state.uploaded_dataframe)
else:
    ai_data_analyst.render(
        st.session_state.uploaded_dataframe,
        filename=st.session_state.get("uploaded_filename"),
        dataset_id=st.session_state.get("uploaded_dataset_id"),
        project_directory=project_directory,
    )

render_sidebar_footer(sidebar, st.session_state.uploaded_dataframe)
