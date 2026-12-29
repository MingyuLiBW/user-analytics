from io import BytesIO
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from user_analytics.data.loader import CSVLoadError, load_csv
from user_analytics.ui.pages import ai_data_analyst
from user_analytics.ui.sample_data import load_sample_dataset
from user_analytics.ui.upload_state import CHAT_STATE_KEY


_ROOT = Path(__file__).resolve().parents[1]
_NAME = "sample_customers.csv"
_SAMPLE_PATH = Path("assets") / "sample_data" / _NAME


@pytest.mark.parametrize("from_ai", [False, True])
def test_sample_button_replaces_upload_and_can_be_replaced(from_ai, monkeypatch):
    expected = (_ROOT / _SAMPLE_PATH).read_bytes()
    # Constructing the configured client is harmless, but loading must never invoke it.
    class NoModelCalls:
        def complete(self, **request):
            pytest.fail("Loading a dataset must not request a model completion.")

    monkeypatch.setattr(ai_data_analyst, "create_server_client", lambda _: NoModelCalls())
    app = AppTest.from_file(str(_ROOT / "app.py"), default_timeout=15).run()
    app.checkbox[0].uncheck().run()
    app.file_uploader[0].upload("old.csv", b"1,2\n3,4\n").run()
    first_id = app.session_state["uploaded_dataset_id"]
    assert list(app.session_state["uploaded_dataframe"].columns) == ["Column_1", "Column_2"]
    generation = app.session_state.get("csv_uploader_generation", 0)
    if from_ai:
        app.sidebar.button(key="nav_ai_analyst").click().run()
    app.session_state[CHAT_STATE_KEY] = "previous chat placeholder"
    app.session_state["customer_segmentation_result"] = "previous fit"
    button_key = "ai_load_sample" if from_ai else "overview_load_sample"
    assert app.button(key=button_key).label == "Load Synthetic Sample Dataset"
    app.button(key=button_key).click().run()

    assert not app.exception
    sample_id = app.session_state["uploaded_dataset_id"]
    assert sample_id != first_id
    assert app.session_state["uploaded_filename"] == _NAME
    assert app.session_state["uploaded_has_header"] is True
    assert app.session_state["csv_uploader_generation"] == generation + 1
    pd.testing.assert_frame_equal(app.session_state["uploaded_dataframe"], load_csv(BytesIO(expected)))
    assert "customer_segmentation_result" not in app.session_state
    if from_ai:
        assert app.session_state[CHAT_STATE_KEY].dataset_id == sample_id
        assert not app.session_state[CHAT_STATE_KEY].turns
        app.sidebar.button(key="nav_overview").click().run()
    else:
        assert CHAT_STATE_KEY not in app.session_state

    assert app.checkbox[0].value
    assert app.session_state["uploaded_dataset_id"] == sample_id
    app.button(key="overview_load_sample").click().run()
    assert app.session_state["uploaded_dataset_id"] == sample_id
    app.file_uploader[0].upload("replacement.csv", b"amount\n42\n").run()
    assert not app.exception
    assert app.session_state["uploaded_filename"] == "replacement.csv"
    assert app.session_state["uploaded_dataframe"]["amount"].tolist() == [42]
    assert app.session_state["uploaded_dataset_id"] != sample_id
    assert CHAT_STATE_KEY not in app.session_state


def test_bundled_sample_is_reproducible_and_keeps_the_expected_schema(tmp_path):
    regenerated = tmp_path / _NAME
    subprocess.run(
        [sys.executable, "-B", str(_ROOT / "scripts" / "generate_sample_customers.py"), "--output", str(regenerated)],
        check=True,
        cwd=tmp_path,
    )
    bundled = (_ROOT / _SAMPLE_PATH).read_bytes()
    assert regenerated.read_bytes() == bundled
    dataframe = load_csv(BytesIO(bundled))
    assert dataframe.shape == (200, 5)
    assert list(dataframe.columns) == ["CustomerID", "Genre", "Age", "Annual Income (k$)", "Spending Score (1-100)"]
    assert dataframe["CustomerID"].tolist() == list(range(1, 201))
    assert dataframe["Age"].between(18, 74).all()
    assert dataframe["Annual Income (k$)"].between(16, 145).all()
    assert dataframe["Spending Score (1-100)"].between(1, 100).all()
    assert set(dataframe["Genre"]) == {"Female", "Male"}


def test_repository_relative_sample_ignores_old_server_setting(tmp_path, monkeypatch):
    sample = tmp_path / _SAMPLE_PATH
    sample.parent.mkdir(parents=True)
    raw = (_ROOT / _SAMPLE_PATH).read_bytes()
    sample.write_bytes(raw)
    monkeypatch.setenv("DATAPILOT_MALL_CUSTOMERS_BASE64", "obsolete")
    state = {}
    result = load_sample_dataset(state, tmp_path)
    pd.testing.assert_frame_equal(result, load_csv(BytesIO(raw)))
    assert state["_uploaded_source"].getvalue() == raw
    assert state["uploaded_filename"] == _NAME


def test_bad_bundled_sample_is_validated_and_clears_old_results(tmp_path):
    sample = tmp_path / _SAMPLE_PATH
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"one,two\n1\n")
    state = {
        "uploaded_dataset_id": "prior",
        "uploaded_dataframe": pd.DataFrame({"income": [1]}),
        CHAT_STATE_KEY: "prior",
        "customer_segmentation_evaluation": "prior",
    }
    with pytest.raises(CSVLoadError, match="structure is inconsistent"):
        load_sample_dataset(state, tmp_path)
    assert state["uploaded_dataframe"] is None
    assert CHAT_STATE_KEY not in state
    assert "customer_segmentation_evaluation" not in state


def test_missing_synthetic_sample_does_not_load_the_original_file(tmp_path):
    original = (tmp_path / _SAMPLE_PATH).with_name("Mall_Customers.csv")
    original.parent.mkdir(parents=True)
    original.write_bytes(b"do,not,load\n1,2,3\n")
    dataframe = pd.DataFrame({"income": [1]})
    state = {"uploaded_dataframe": dataframe, "uploaded_dataset_id": "prior"}
    with pytest.raises(CSVLoadError, match="synthetic sample is unavailable"):
        load_sample_dataset(state, tmp_path)
    assert state["uploaded_dataframe"] is dataframe
    assert state["uploaded_dataset_id"] == "prior"
