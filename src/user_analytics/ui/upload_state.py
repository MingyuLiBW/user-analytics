"""Manage uploaded data and dataset-derived state across Streamlit reruns."""

from uuid import uuid4

from user_analytics.data.loader import load_csv


CHAT_STATE_KEY = "ai_data_analyst_session"
_DERIVED_KEYS = (
    CHAT_STATE_KEY,
    "uploaded_dataset_id",
    "uploaded_has_header",
    "_uploaded_source",
    "customer_segmentation_result",
    "customer_segmentation_evaluation",
    "customer_segmentation_pca",
    "customer_segmentation_statistics",
    "customer_segmentation_dataset",
)


def clear_uploaded_data(session_state):
    """Invalidate data and derived work after an explicit clear or replacement."""
    session_state["uploaded_dataframe"] = None
    session_state["uploaded_filename"] = None
    for key in _DERIVED_KEYS:
        session_state.pop(key, None)


def _same_upload(previous, current):
    if previous is current:
        return True
    previous_id = getattr(previous, "file_id", None)
    return previous_id is not None and previous_id == getattr(current, "file_id", None)


def sync_uploaded_data(session_state, uploaded_file, has_header=None):
    """Keep ordinary reruns harmless and reparse only new uploads or header changes."""
    previous = session_state.get("_uploaded_source")
    prior_header = session_state.get("uploaded_has_header", True)
    if has_header is None:
        has_header = prior_header
    if uploaded_file is None:
        if previous is None or has_header == prior_header:
            return session_state.get("uploaded_dataframe")
        uploaded_file = previous  # Header changed after the uploader widget was unmounted.
    if _same_upload(previous, uploaded_file) and prior_header == has_header:
        return session_state.get("uploaded_dataframe")

    clear_uploaded_data(session_state)
    dataframe = load_csv(uploaded_file, has_header=has_header)
    session_state["uploaded_dataframe"] = dataframe
    session_state["uploaded_filename"] = getattr(uploaded_file, "name", None)
    session_state["uploaded_has_header"] = has_header
    session_state["uploaded_dataset_id"] = uuid4().hex
    session_state["_uploaded_source"] = uploaded_file
    return dataframe
