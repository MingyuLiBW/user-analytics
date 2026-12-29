import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from user_analytics.agent import execute_tool, get_tool_definitions
from user_analytics.agent import tools
from user_analytics.analysis.clustering import (
    evaluate_kmeans,
    make_result_payload,
    prepare_clustering_data,
    summarize_cluster_profiles,
)
from user_analytics.analysis.eda import calculate_correlation, describe_categorical, describe_numeric
from user_analytics.analysis.outliers import analyze_outliers
from user_analytics.analysis.profiling import analyze_data_types, analyze_duplicates, analyze_missing_values


@pytest.fixture
def customers():
    return pd.DataFrame({
        "spend": [11., 12., 13., 14., 15., 90., 91., 92., 93., 94.],
        "visits": [1., 2., 3., 4., 5., 10., 12., 14., 16., 18.],
        "segment": ["Private-category-A"] * 5 + ["Private-category-B"] * 5,
        "internal_id": [f"Confidential-ID-{index}" for index in range(10)],
    }, index=[100 + index * 2 for index in range(10)])


APPROVED = ["spend", "visits", "segment"]
TOOL_ARGUMENTS = [
    ("get_dataset_schema", {}),
    ("get_data_quality", {}),
    ("describe_columns", {"columns": ["spend", "segment"]}),
    ("get_correlation", {"columns": ["spend", "visits"]}),
    ("evaluate_clusters", {"features": ["spend", "visits"], "k_values": [2, 3]}),
    ("run_customer_segmentation", {"features": ["spend", "visits", "segment"], "n_clusters": 2}),
]


def call(dataframe, name, arguments, allowed=APPROVED):
    return execute_tool(name, arguments, dataframe, allowed_columns=allowed)


def assert_error(result, code):
    assert result.model_payload["ok"] is False
    assert result.model_payload["error"]["code"] == code
    assert result.local_result is None
    json.dumps(result.model_payload, allow_nan=False)


def test_registry_exposes_six_independent_openai_function_schemas():
    definitions = get_tool_definitions()
    assert [item["function"]["name"] for item in definitions] == [name for name, _ in TOOL_ARGUMENTS]
    for definition, (_, example) in zip(definitions, TOOL_ARGUMENTS):
        assert definition["type"] == "function"
        function = definition["function"]
        assert function["description"]
        parameters = function["parameters"]
        assert parameters["type"] == "object"
        assert parameters["additionalProperties"] is False
        assert set(parameters["required"]) <= example.keys() <= parameters["properties"].keys()
        assert all("type" in spec and "description" in spec for spec in parameters["properties"].values())
    definitions[2]["function"]["parameters"]["properties"]["columns"]["items"]["type"] = "number"
    assert get_tool_definitions()[2]["function"]["parameters"]["properties"]["columns"]["items"]["type"] == "string"
    json.dumps(get_tool_definitions(), allow_nan=False)


@pytest.mark.parametrize(("name", "arguments"), TOOL_ARGUMENTS)
def test_all_tools_accept_json_and_preserve_source_without_exposing_private_values(customers, name, arguments):
    before = customers.copy(deep=True)
    result = call(customers, name, json.dumps(arguments))
    assert result.model_payload["ok"], result.model_payload
    assert result.local_result is not None
    payload = json.dumps(result.model_payload, allow_nan=False)
    for private in ("Confidential-ID", "internal_id", "Private-category", "sample_indices", '"labels"'):
        assert private not in payload
    pd.testing.assert_frame_equal(customers, before)


def test_schema_matches_profile_and_uses_only_approved_fields(customers):
    result = call(customers, "get_dataset_schema", {})
    fields = analyze_data_types(customers[APPROVED])
    pd.testing.assert_frame_equal(result.local_result["fields"], fields)
    assert result.model_payload["data"] == {
        "row_count": 10, "visible_field_count": 3,
        "fields": fields.to_dict("records"),
        "numeric_fields": ["spend", "visits"], "categorical_fields": ["segment"],
    }


def test_data_quality_matches_missing_full_row_duplicates_and_finite_iqr(customers):
    customers["spend"] = np.arange(10, dtype=float) + 10
    customers.loc[100, "spend"] = np.nan
    customers.loc[102, "spend"] = np.inf
    customers.loc[104, "spend"] = 5000
    customers = pd.concat([customers, customers.iloc[[0]]], ignore_index=True)
    result = call(customers, "get_data_quality", {})
    data = result.model_payload["data"]
    expected = analyze_missing_values(customers[APPROVED])
    assert data["missing"]["per_column"] == expected["per_column"].to_dict("records")
    assert data["missing"]["total_missing"] == 2
    assert data["duplicates"] == analyze_duplicates(customers)
    assert data["duplicates"]["duplicate_count"] == 1
    outliers = analyze_outliers(customers[APPROVED])
    pd.testing.assert_frame_equal(result.local_result["outliers"], outliers)
    assert data["outliers"] == outliers.to_dict("records")
    assert data["outliers"][0]["non_finite_count"] == 1
    assert data["outliers"][0]["outlier_count"] == 1


def test_descriptions_preserve_local_results_and_hide_modes(customers):
    result = call(customers, "describe_columns", {"columns": ["spend", "segment"]})
    expected_numbers = describe_numeric(customers, ["spend"])
    expected_categories = describe_categorical(customers, ["segment"])
    pd.testing.assert_frame_equal(result.local_result["numeric"], expected_numbers)
    pd.testing.assert_frame_equal(result.local_result["categorical"], expected_categories)
    data = result.model_payload["data"]
    assert data["numeric"][0]["mean"] == expected_numbers.loc["spend", "Mean"]
    assert data["categorical"] == [{"field": "segment", "count": 10, "unique_count": 2, "most_frequent_count": 5}]
    assert "Most Frequent Value" in result.local_result["categorical"]


@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_correlation_matches_pairwise_analysis_with_undefined_results(customers, method):
    customers.loc[100, "spend"] = np.inf
    customers.loc[102, "visits"] = np.nan
    customers["constant"] = 4
    fields = ["spend", "visits", "constant"]
    result = call(customers, "get_correlation", {"columns": fields, "method": method}, fields)
    expected = calculate_correlation(customers, fields, method)
    pd.testing.assert_frame_equal(result.local_result, expected)
    data = result.model_payload["data"]
    assert data["matrix"][0][1] == expected.loc["spend", "visits"]
    assert data["pair_counts"][0][1] == 8
    assert data["matrix"][0][2] is None
    json.dumps(result.model_payload, allow_nan=False)


def test_candidate_scores_match_existing_kmeans(customers):
    features = ["spend", "visits"]
    result = call(customers, "evaluate_clusters", {"features": features, "k_values": [2, 3], "random_state": 8})
    expected = evaluate_kmeans(prepare_clustering_data(customers, features), [2, 3], random_state=8)
    pd.testing.assert_frame_equal(result.local_result, expected)
    assert result.model_payload["data"]["evaluations"] == expected.to_dict("records")


def test_segmentation_matches_manual_pipeline_and_keeps_detail_local(customers):
    result = call(customers, "run_customer_segmentation", {"features": APPROVED, "n_clusters": 2})
    expected = make_result_payload(customers, APPROVED, 2, 42)
    pd.testing.assert_series_equal(result.local_result["labels"], expected["labels"])
    pd.testing.assert_frame_equal(result.local_result["centers"], expected["centers"])
    pd.testing.assert_frame_equal(result.local_result["features"], expected["features"])
    expected_profiles = summarize_cluster_profiles(customers, expected["labels"], ["spend", "visits"], ["segment"])
    pd.testing.assert_frame_equal(result.local_result["profiles"].numeric, expected_profiles.numeric)
    pd.testing.assert_frame_equal(result.local_result["profiles"].categorical, expected_profiles.categorical)
    data = result.model_payload["data"]
    assert data["inertia"] == expected["inertia"]
    assert data["silhouette"] == expected["silhouette"]
    assert sorted(row["Sample Count"] for row in data["clusters"]) == [5, 5]
    assert all(row["most_frequent_proportion"] == 1 for row in data["categorical_profile"])


def test_small_and_nonfinite_samples_suppress_public_values(customers):
    small = customers.iloc[:4].copy()
    small["visits"] = [np.nan, np.inf, -np.inf, 5]
    result = call(small, "describe_columns", {"columns": ["visits", "segment"]})
    row = result.model_payload["data"]["numeric"][0]
    assert row == {
        "field": "visits", "count": 1, "missing_count": 1, "non_finite_count": 2,
        "mean": None, "standard_deviation": None, "median": None,
    }
    assert result.model_payload["data"]["categorical"][0]["most_frequent_count"] is None
    assert result.local_result["numeric"].loc["visits", "Mean"] == 5
    correlation = call(small, "get_correlation", {"columns": ["spend", "visits"]})
    assert correlation.model_payload["data"]["matrix"] == [[None, None], [None, None]]
    assert correlation.local_result.loc["spend", "spend"] == 1
    quality = call(small, "get_data_quality", {})
    assert quality.model_payload["data"]["outliers"][0]["lower_bound"] is None
    assert pd.notna(quality.local_result["outliers"].iloc[0]["lower_bound"])


def test_small_cluster_profiles_keep_exact_local_statistics(customers):
    small = customers.iloc[[0, 1, 2, 5, 6, 7]]
    result = call(small, "run_customer_segmentation", {"features": APPROVED, "n_clusters": 2})
    assert result.model_payload["ok"]
    data = result.model_payload["data"]
    assert all(row["mean"] is None for row in data["numeric_profile"])
    assert all(row["most_frequent_proportion"] is None for row in data["categorical_profile"])
    assert result.local_result["profiles"].numeric["Mean"].notna().all()


@pytest.mark.parametrize(("name", "args", "code"), [
    ("exec", "{}", "unknown_tool"),
    ("get_dataset_schema", {"dataframe": "private"}, "invalid_arguments"),
    ("get_data_quality", "[1]", "invalid_arguments"),
    ("get_data_quality", '{"a": 1, "a": 2}', "invalid_arguments"),
    ("get_data_quality", '{"a": NaN}', "invalid_arguments"),
    ("get_data_quality", "{", "invalid_arguments"),
    ("get_data_quality", " " * 8193, "limit_exceeded"),
    ("describe_columns", {}, "invalid_arguments"),
    ("describe_columns", {"columns": ["spend", "spend"]}, "invalid_arguments"),
    ("describe_columns", {"columns": [["spend"]]}, "invalid_arguments"),
    ("describe_columns", {"columns": ["Nonexistent-Private"]}, "invalid_field"),
    ("describe_columns", {"columns": ["internal_id"]}, "invalid_field"),
    ("get_correlation", {"columns": ["spend", "visits"], "method": "kendall"}, "invalid_arguments"),
    ("get_correlation", {"columns": ["spend", "segment"]}, "invalid_field_type"),
    ("get_correlation", {"columns": ["spend"]}, "invalid_arguments"),
    ("evaluate_clusters", {"features": ["spend", "visits"], "k_values": [2, 2]}, "invalid_arguments"),
    ("evaluate_clusters", {"features": ["spend", "visits"], "k_values": [10]}, "invalid_arguments"),
    ("evaluate_clusters", {"features": ["spend", "internal_id"], "k_values": [2]}, "invalid_field"),
    ("run_customer_segmentation", {"features": ["spend", "visits"], "n_clusters": True}, "invalid_arguments"),
    ("run_customer_segmentation", {"features": ["spend", "visits"], "n_clusters": 2.0}, "invalid_arguments"),
    ("run_customer_segmentation", {"features": ["spend", "visits"], "n_clusters": 2,
                                    "random_state": -1}, "invalid_arguments"),
])
def test_rejects_invalid_calls_without_echoing_inputs(customers, name, args, code):
    result = call(customers, name, args)
    assert_error(result, code)
    serialized = json.dumps(result.model_payload)
    assert all(value not in serialized for value in ("Nonexistent-Private", "internal_id", "Confidential-ID"))


@pytest.mark.parametrize(("name", "arguments"), TOOL_ARGUMENTS)
@pytest.mark.parametrize("empty_dataset", [None, pd.DataFrame()])
def test_all_tools_require_a_nonempty_dataset(name, arguments, empty_dataset):
    assert_error(call(empty_dataset, name, arguments), "no_dataset")


@pytest.mark.parametrize("allowed", [[], ["spend", "spend"], ["unknown"], "spend"])
def test_server_must_configure_valid_approved_fields(customers, allowed):
    assert_error(call(customers, "get_dataset_schema", {}, allowed), "invalid_access_scope")


def test_duplicate_column_names_and_unsupported_clustering_types(customers):
    duplicate = customers.rename(columns={"segment": "spend"})
    assert_error(call(duplicate, "get_dataset_schema", {}), "invalid_dataset")
    customers["flag"] = True
    customers["date"] = pd.Timestamp("2026-01-01")
    for field in ("flag", "date"):
        result = call(customers, "evaluate_clusters", {"features": ["spend", field], "k_values": [2]},
                      ["spend", field])
        assert_error(result, "invalid_field_type")


def test_non_finite_and_too_few_unique_points_get_safe_errors(customers):
    customers.loc[100, "spend"] = np.inf
    arguments = {"features": ["spend", "visits"], "k_values": [2]}
    result = call(customers, "evaluate_clusters", arguments)
    assert_error(result, "nonfinite_clustering_features")
    assert result.model_payload["error"]["details"]["invalid_features"] == ["spend"]
    customers["spend"] = 1
    customers["visits"] = 1
    assert_error(call(customers, "evaluate_clusters", arguments), "analysis_unavailable")


def test_dataset_row_column_and_cell_limits(customers, monkeypatch):
    for limit in ("MAX_ROWS", "MAX_COLUMNS", "MAX_CELLS"):
        with monkeypatch.context() as patch:
            patch.setattr(tools, limit, 3)
            assert_error(call(customers, "get_dataset_schema", {}), "limit_exceeded")


def test_clustering_limits_run_before_model_fitting(customers, monkeypatch):
    fitter = Mock(side_effect=AssertionError("must reject before fitting"))
    monkeypatch.setattr(tools, "make_result_payload", fitter)
    args = {"features": ["spend", "segment"], "n_clusters": 2}
    with monkeypatch.context() as patch:
        patch.setattr(tools, "MAX_CLUSTER_ROWS", 9)
        assert_error(call(customers, "run_customer_segmentation", args), "limit_exceeded")
    monkeypatch.setattr(tools, "MAX_ENCODED_FEATURES", 2)
    assert_error(call(customers, "run_customer_segmentation", args), "limit_exceeded")
    fitter.assert_not_called()


def test_unexpected_errors_do_not_report_private_exception_details(customers, monkeypatch):
    monkeypatch.setattr(tools, "analyze_data_types", Mock(side_effect=RuntimeError("Confidential-ID-0")))
    result = call(customers, "get_dataset_schema", {})
    assert_error(result, "analysis_failed")
    assert "Confidential-ID" not in json.dumps(result.model_payload)
