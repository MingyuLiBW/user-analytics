"""Build chat result displays from local tool outputs and existing analysis helpers."""

from dataclasses import dataclass

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from user_analytics.analysis.clustering import prepare_pca_data


@dataclass(frozen=True)
class ResultView:
    title: str
    tables: tuple[tuple[str, pd.DataFrame], ...] = ()
    figures: tuple[tuple[str, go.Figure], ...] = ()
    note: str | None = None


def result_view(artifact):
    local = artifact.result.local_result
    name = artifact.name
    if name == "get_dataset_schema":
        return ResultView("Dataset structure", (("Fields and data types", local["fields"]),))
    if name == "get_data_quality":
        missing = local["missing"]["per_column"]
        duplicates = pd.DataFrame([local["duplicates"]])
        tables = (("Missing values", missing), ("Duplicate rows", duplicates),
                  ("Potential outliers (IQR)", local["outliers"]))
        figures = () if missing.empty else (("Missing values by field", px.bar(
            missing, x="column", y="missing_percentage", labels={"missing_percentage": "Missing (%)", "column": "Field"},
        )),)
        return ResultView("Data quality", tables, figures,
                          "Missing and non-finite values are counted separately. IQR flags potential outliers.")
    if name == "describe_columns":
        numeric = local["numeric"].reset_index()
        # Category names may be sensitive. Use the vetted aggregate for the chat companion table.
        category = pd.DataFrame(artifact.result.model_payload["data"]["categorical"])
        return ResultView("Descriptive statistics", (("Numeric fields", numeric), ("Categorical fields", category)))
    if name == "get_correlation":
        figure = px.imshow(
            local, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
            text_auto=".2f", aspect="auto",
        )
        pair_counts = pd.DataFrame(
            artifact.result.model_payload["data"]["pair_counts"], index=local.index, columns=local.columns,
        )
        method = artifact.arguments["method"].title()
        return ResultView(f"{method} correlation",
                          (("Correlation coefficients", local), ("Finite observation pairs", pair_counts)),
                          (("Correlation heatmap", figure),))
    if name == "evaluate_clusters":
        inertia = px.line(local, x="K", y="Inertia", markers=True)
        silhouette = px.line(local, x="K", y="Silhouette Score", markers=True)
        return ResultView("Candidate cluster counts", (("K and scores", local),),
                          (("Elbow curve", inertia), ("Silhouette curve", silhouette)))
    if name == "run_customer_segmentation":
        profiles = local["profiles"]
        tables = (("Cluster size and source-field means", local["summary"]),
                  ("Numeric profile", profiles.numeric), ("Categorical profile", profiles.categorical))
        note = f"Fitted fields: {', '.join(artifact.arguments['features'])}. Records: {local['sample_count']:,}."
        try:
            pca = prepare_pca_data(local["features"], local["labels"])
        except (ValueError, TypeError):
            return ResultView("Customer segmentation", tables, note=note + " PCA is unavailable for this fit.")
        coordinates = pca.coordinates[["PC1", "PC2", "Cluster"]].copy()
        coordinates["Cluster"] = coordinates["Cluster"].astype(str)
        chart = px.scatter(coordinates, x="PC1", y="PC2", color="Cluster",
                           labels={"PC1": "Principal component 1", "PC2": "Principal component 2"})
        return ResultView("Customer segmentation", tables, (("PCA cluster projection", chart),),
                          note + f" PCA explains {pca.cumulative_explained_variance_ratio:.1%} of variance.")
    return None
