"""Load the bundled synthetic sample through the same pipeline as a CSV upload."""

from hashlib import sha256
from io import BytesIO

import streamlit as st

from user_analytics.data.loader import CSVLoadError, MAX_UPLOAD_SIZE_BYTES
from user_analytics.ui.upload_state import sync_uploaded_data


_SAMPLE_NAME = "sample_customers.csv"
_ERROR_KEY = "_sample_dataset_error"


def _sample_bytes(project_directory):
    path = project_directory / "assets" / "sample_data" / _SAMPLE_NAME
    try:
        with path.open("rb") as sample:
            return sample.read(MAX_UPLOAD_SIZE_BYTES + 1)
    except FileNotFoundError:
        raise CSVLoadError("The synthetic sample is unavailable. You can still upload a CSV in Overview.") from None
    except OSError:
        raise CSVLoadError("The synthetic sample could not be read on the server.") from None


def load_sample_dataset(session_state, project_directory):
    """Switch atomically with respect to existing upload widgets and derived state."""
    raw = _sample_bytes(project_directory)
    source = BytesIO(raw)
    source.name = _SAMPLE_NAME
    source.file_id = "sample:" + sha256(raw).hexdigest()
    previous_id = session_state.get("uploaded_dataset_id")
    try:
        dataframe = sync_uploaded_data(session_state, source, has_header=True)
    finally:
        if session_state.get("uploaded_dataset_id") != previous_id:
            # Unmount a selected manual upload before it can replace the sample on rerun.
            session_state["csv_uploader_generation"] = session_state.get("csv_uploader_generation", 0) + 1
    if session_state.get("csv_has_header") is False:
        session_state["csv_has_header"] = True
    return dataframe


def _on_load_sample(project_directory):
    try:
        load_sample_dataset(st.session_state, project_directory)
    except CSVLoadError as error:
        st.session_state[_ERROR_KEY] = str(error)


def render_sample_button(project_directory, *, key):
    st.button("Load Synthetic Sample Dataset", key=key, on_click=_on_load_sample, args=(project_directory,))
    if error := st.session_state.pop(_ERROR_KEY, None):
        st.error(error)
