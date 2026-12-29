"""Read-only Function Calling tools backed by the existing analysis package."""

from collections.abc import Callable, Collection
from copy import deepcopy
from dataclasses import dataclass, field
from math import isfinite

import numpy as np
import pandas as pd

from user_analytics.agent.validation import MAX_FIELD_NAME_LENGTH, ToolInputError, parse_arguments
from user_analytics.analysis.clustering import (
    evaluate_kmeans,
    make_result_payload,
    prepare_clustering_data,
    summarize_cluster_profiles,
)
from user_analytics.analysis.eda import (
    calculate_correlation,
    describe_categorical,
    describe_numeric,
    get_categorical_columns,
    get_numeric_columns,
)
from user_analytics.analysis.outliers import analyze_outliers
from user_analytics.analysis.profiling import (
    analyze_data_types,
    analyze_duplicates,
    analyze_missing_values,
)


MAX_ROWS = 50_000
MAX_COLUMNS = 100
MAX_CELLS = 2_000_000
MAX_CLUSTER_ROWS = 2_000
MAX_ENCODED_FEATURES = 128
MIN_SUMMARY_COUNT = 5


@dataclass(frozen=True)
class ToolResult:
    """Send only model_payload to the model. local_result stays in the application."""

    model_payload: dict
    local_result: object = field(default=None, repr=False)


@dataclass(frozen=True)
class _Tool:
    description: str
    properties: dict
    required: tuple[str, ...]
    run: Callable

    def parameters(self):
        return {
            "type": "object",
            "properties": self.properties,
            "required": list(self.required),
            "additionalProperties": False,
        }


def _json_value(value):
    """Normalize the explicitly selected aggregate fields to strict JSON values."""
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if value is pd.NA or isinstance(value, float) and not isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("Unsupported value in model summary.")


def _dataset_schema(source, visible):
    fields = analyze_data_types(visible)
    return {
        "row_count": len(source),
        "visible_field_count": visible.shape[1],
        "fields": fields.to_dict("records"),
        "numeric_fields": get_numeric_columns(visible),
        "categorical_fields": get_categorical_columns(visible),
    }, {"shape": source.shape, "fields": fields}


def _data_quality(source, visible):
    missing = analyze_missing_values(visible)
    duplicates = analyze_duplicates(source)
    outliers = analyze_outliers(visible)
    outlier_summary = outliers.to_dict("records")
    for field in outlier_summary:
        if field["valid_values"] < MIN_SUMMARY_COUNT:
            field.update(lower_bound=None, upper_bound=None, outlier_count=None, outlier_percentage=None)
            field["status"] = "Insufficient observations for model summary"
    return {
        "missing": {**missing, "per_column": missing["per_column"].to_dict("records")},
        "missing_scope": "approved fields",
        "duplicates": duplicates,
        "duplicate_scope": "full rows",
        "outliers": outlier_summary,
    }, {"missing": missing, "duplicates": duplicates, "outliers": outliers}


def _describe_columns(source, visible, columns):
    numeric = set(get_numeric_columns(visible))
    categorical = set(get_categorical_columns(visible))
    numeric_fields = [field for field in columns if field in numeric or visible[field].isna().all()]
    categorical_fields = [field for field in columns if field not in numeric_fields and field in categorical]
    if len(numeric_fields) + len(categorical_fields) != len(columns):
        raise ToolInputError("invalid_field_type", "Selected fields must support numeric or categorical summaries.")

    numbers = describe_numeric(visible, numeric_fields)
    categories = describe_categorical(visible, categorical_fields)
    numeric_summary = []
    for field, row in numbers.iterrows():
        enough = row["Count"] >= MIN_SUMMARY_COUNT
        numeric_summary.append({
            "field": field,
            "count": int(row["Count"]),
            "missing_count": int(row["Missing Count"]),
            "non_finite_count": int(row["Non-finite Count"]),
            "mean": row["Mean"] if enough else None,
            "standard_deviation": row["Standard Deviation"] if enough else None,
            "median": row["Median"] if enough else None,
        })
    categorical_summary = []
    for field, row in categories.iterrows():
        valid_count = int(visible[field].count())
        mode_count = int(row["Frequency of Most Frequent Value"])
        categorical_summary.append({
            "field": field,
            "count": valid_count,
            "unique_count": int(row["Unique Count"]),
            "most_frequent_count": mode_count if mode_count >= MIN_SUMMARY_COUNT else None,
        })
    return {"numeric": numeric_summary, "categorical": categorical_summary}, {
        "numeric": numbers, "categorical": categories,
    }


def _correlation(source, visible, columns, method):
    if not set(columns).issubset(get_numeric_columns(visible)):
        raise ToolInputError("invalid_field_type", "Correlation requires numeric fields.")
    matrix = calculate_correlation(visible, columns, method=method)
    finite = np.isfinite(visible[columns].to_numpy(dtype=float, na_value=np.nan)).astype(np.int64)
    pair_counts = finite.T @ finite
    public_matrix = matrix.where(pair_counts >= MIN_SUMMARY_COUNT)
    return {
        "method": method,
        "fields": columns,
        "matrix": public_matrix.to_numpy().tolist(),
        "pair_counts": pair_counts.tolist(),
    }, matrix


def clustering_feature_error(visible, features, *, known_nonfinite=None):
    """Reject selected infinities while retaining the existing NaN imputation path."""
    known_nonfinite = known_nonfinite or {}

    def unsuitable(field):
        series = visible[field]
        if pd.api.types.is_bool_dtype(series.dtype) or pd.api.types.is_datetime64_any_dtype(series.dtype):
            return True
        if not pd.api.types.is_numeric_dtype(series.dtype):
            return False
        if field in known_nonfinite:
            return known_nonfinite[field] > 0
        return bool(np.isinf(series.to_numpy(dtype=float, na_value=np.nan)).any())

    rejected = [field for field in features if field in visible and pd.api.types.is_numeric_dtype(visible[field].dtype)
                and not pd.api.types.is_bool_dtype(visible[field].dtype) and unsuitable(field)]
    if rejected:
        alternatives = [field for field in visible.columns if field not in features and not unsuitable(field)]
        return ToolInputError(
            "nonfinite_clustering_features",
            "Selected numeric features contain +inf or -inf. Missing values are handled separately. "
            "Use alternative approved fields only if the user authorized feature selection; otherwise ask for confirmation.",
            details={"invalid_features": rejected, "alternative_fields": alternatives[:16],
                     "reason": "infinite_numeric_values", "missing_values_are_imputed": True},
        )
    return None


def tool_input_error(error):
    payload = {"code": error.code, "message": str(error)}
    if error.details is not None:
        payload["details"] = error.details
    return ToolResult({"ok": False, "error": payload})


def _check_cluster_size(visible, features, candidates):
    row_count = len(visible)
    if row_count > MAX_CLUSTER_ROWS:
        raise ToolInputError("limit_exceeded", f"Clustering supports up to {MAX_CLUSTER_ROWS} rows per tool call.")
    if max(candidates) >= row_count:
        raise ToolInputError("invalid_arguments", "Each K must be smaller than the number of rows.")
    failure = clustering_feature_error(visible, features)
    if failure is not None:
        raise failure
    estimated_width = 0
    for field in features:
        series = visible[field]
        if pd.api.types.is_bool_dtype(series.dtype) or pd.api.types.is_datetime64_any_dtype(series.dtype):
            raise ToolInputError("invalid_field_type", "Clustering excludes boolean and datetime fields.")
        if pd.api.types.is_numeric_dtype(series.dtype):
            estimated_width += 1
        else:
            estimated_width += max(1, int(series.nunique(dropna=True)))
        if estimated_width > MAX_ENCODED_FEATURES:
            raise ToolInputError("limit_exceeded", "Selected features would exceed the encoded feature limit.")


def _evaluate_clusters(source, visible, features, k_values, random_state):
    _check_cluster_size(visible, features, k_values)
    prepared = prepare_clustering_data(visible, features)
    evaluation = evaluate_kmeans(prepared, k_values, random_state=random_state)
    return {
        "features": features,
        "random_state": random_state,
        "evaluations": evaluation.to_dict("records"),
    }, evaluation


def _segment_customers(source, visible, features, n_clusters, random_state):
    _check_cluster_size(visible, features, [n_clusters])
    fitted = make_result_payload(visible, features, n_clusters, random_state)
    numeric_fields = [field for field in features if field in get_numeric_columns(visible)]
    categorical_fields = [field for field in features if field not in numeric_fields]
    profiles = summarize_cluster_profiles(visible, fitted["labels"], numeric_fields, categorical_fields)

    clusters = fitted["summary"][["Sample Count", "Sample Proportion"]].reset_index()
    numbers = []
    for row in profiles.numeric.to_dict("records"):
        enough = row["Count"] >= MIN_SUMMARY_COUNT
        numbers.append({
            "cluster": row["Cluster"], "field": row["Field"], "count": row["Count"],
            "missing_count": row["missing_count"], "non_finite_count": row["non_finite_count"],
            "mean": row["Mean"] if enough else None,
            "median": row["Median"] if enough else None,
        })
    categories = []
    for (cluster, field), group in profiles.categorical.groupby(["Cluster", "Field"], sort=False):
        top = group.loc[group["Count"].idxmax()]
        categories.append({
            "cluster": cluster, "field": field, "count": int(group["Count"].sum()),
            "unique_count": len(group),
            "most_frequent_proportion": top["Proportion"] if top["Count"] >= MIN_SUMMARY_COUNT else None,
        })
    return {
        "features": features,
        "random_state": random_state,
        "sample_count": fitted["sample_count"],
        "requested_clusters": n_clusters,
        "actual_clusters": len(clusters),
        "inertia": fitted["inertia"],
        "silhouette": fitted["silhouette"],
        "silhouette_status": "available" if fitted["silhouette"] is not None else "unavailable",
        "clusters": clusters.to_dict("records"),
        "numeric_profile": numbers,
        "categorical_profile": categories,
    }, {**fitted, "profiles": profiles}


def _array(items, minimum, maximum, description):
    return {
        "type": "array", "items": items, "minItems": minimum, "maxItems": maximum,
        "uniqueItems": True, "description": description,
    }


def _integer(minimum, maximum, description):
    return {"type": "integer", "minimum": minimum, "maximum": maximum, "description": description}


_FIELD = {"type": "string", "minLength": 1, "maxLength": MAX_FIELD_NAME_LENGTH}
_FEATURES = _array(_FIELD, 2, 16, "Exact names of approved numeric or categorical features.")
_K = _integer(2, 10, "K-means cluster count.")
_SEED = {**_integer(0, 2**32 - 1, "Random seed for reproducible K-means."), "default": 42}

_TOOLS = {
    "get_dataset_schema": _Tool(
        "List approved fields, their types and supported analysis groups for the active dataset.",
        {}, (), _dataset_schema,
    ),
    "get_data_quality": _Tool(
        "Summarize missing cells and IQR outliers in approved fields and count duplicate full rows.",
        {}, (), _data_quality,
    ),
    "describe_columns": _Tool(
        "Summarize selected numeric and categorical fields using aggregate statistics.",
        {"columns": _array(_FIELD, 1, 32, "Exact names of approved fields.")},
        ("columns",), _describe_columns,
    ),
    "get_correlation": _Tool(
        "Calculate a Pearson or Spearman correlation matrix over pairwise finite numeric values.",
        {
            "columns": _array(_FIELD, 2, 16, "Exact names of approved numeric fields."),
            "method": {"type": "string", "enum": ["pearson", "spearman"], "default": "pearson",
                       "description": "Correlation method."},
        },
        ("columns",), _correlation,
    ),
    "evaluate_clusters": _Tool(
        "Compare K-means candidate counts using inertia and silhouette scores.",
        {"features": _FEATURES, "k_values": _array(_K, 1, 9, "Candidate K values."), "random_state": _SEED},
        ("features", "k_values"), _evaluate_clusters,
    ),
    "run_customer_segmentation": _Tool(
        "Run K-means and return aggregate cluster sizes, scores and customer profiles.",
        {"features": _FEATURES, "n_clusters": _K, "random_state": _SEED},
        ("features", "n_clusters"), _segment_customers,
    ),
}


def get_tool_definitions():
    """Return independent OpenAI-compatible Function Calling definitions."""
    return [
        {"type": "function", "function": {
            "name": name, "description": tool.description, "parameters": deepcopy(tool.parameters()),
        }}
        for name, tool in _TOOLS.items()
    ]


def _visible_data(dataframe, allowed_columns):
    if dataframe is None or (isinstance(dataframe, pd.DataFrame) and dataframe.empty):
        raise ToolInputError("no_dataset", "Load a non-empty dataset first.")
    if not isinstance(dataframe, pd.DataFrame) or not dataframe.columns.is_unique:
        raise ToolInputError("invalid_dataset", "Provide a DataFrame with unique field names.")
    rows, columns = dataframe.shape
    if rows > MAX_ROWS or columns > MAX_COLUMNS or rows * columns > MAX_CELLS:
        raise ToolInputError("limit_exceeded", "The dataset exceeds tool size limits.")
    if (
        not isinstance(allowed_columns, Collection)
        or isinstance(allowed_columns, (str, bytes))
        or not 1 <= len(allowed_columns) <= MAX_COLUMNS
        or any(
            type(field) is not str or not field.strip() or len(field) > MAX_FIELD_NAME_LENGTH
            or field not in dataframe.columns
            for field in allowed_columns
        )
        or len(set(allowed_columns)) != len(allowed_columns)
    ):
        raise ToolInputError("invalid_access_scope", "Configure valid approved fields before executing tools.")

    visible = dataframe.loc[:, list(allowed_columns)]
    if any(pd.api.types.is_complex_dtype(dtype) for dtype in visible.dtypes):
        raise ToolInputError("invalid_dataset", "Complex-valued fields are not supported.")
    return visible


def execute_tool(name, arguments, dataframe, *, allowed_columns: Collection[str]):
    """Execute one registered tool with a server-owned dataset and field allowlist."""
    try:
        tool = _TOOLS.get(name) if isinstance(name, str) else None
        if tool is None:
            raise ToolInputError("unknown_tool", "This tool is not registered.")
        params = parse_arguments(arguments, tool.parameters())
        visible = _visible_data(dataframe, allowed_columns)
        selected = params.get("columns", params.get("features", []))
        if not set(selected).issubset(visible.columns):
            raise ToolInputError("invalid_field", "At least one requested field is unknown or unavailable.")
        data, local = tool.run(dataframe, visible, **params)
        return ToolResult({"ok": True, "data": _json_value(data)}, local)
    except ToolInputError as error:
        return tool_input_error(error)
    except (ValueError, TypeError, ArithmeticError):
        return ToolResult({"ok": False, "error": {
            "code": "analysis_unavailable",
            "message": "The selected data or settings could not be analyzed. Check the fields and try again.",
        }})
    except Exception:
        return ToolResult({"ok": False, "error": {
            "code": "analysis_failed",
            "message": "The analysis could not be completed.",
        }})
