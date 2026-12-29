# User Analytics V1.0

[English](README.md) | [简体中文](README.zh-CN.md)

User Analytics is an interactive customer analytics dashboard with a bilingual AI Data Analyst. Upload a CSV, ask questions in English or Chinese, and inspect the underlying tables and charts. The dashboard also supports manual data quality checks, exploratory analysis, and customer segmentation.

## Product Screenshots

### AI Data Analyst

Review the active dataset, approve fields for model use, and start a conversation from an example or your own question.

![AI Data Analyst showing the active dataset, privacy controls, and chat input](assets/screenshots/ai-ui.png)

### Conversational segmentation

In this historical screenshot, the Agent ranks candidate cluster counts by silhouette score and fits five clusters using annual income and spending score. You can follow up with “Why did you choose five clusters?” to reuse the saved evaluation, or “Keep the same features but change K to three” to run a new fit with the existing fields.

![English conversation showing automatic K selection and the candidate K score table](assets/screenshots/ai-conversation.png)

### Data quality and exploratory analysis

![Data quality dashboard](assets/screenshots/DataQuality.png)

![Exploratory data analysis dashboard](assets/screenshots/EDA.png)

### Customer segmentation and profiling

![K-means segmentation dashboard and PCA visualization](assets/screenshots/CustomerSegmentation.png)

![Cluster profiles and statistical comparisons](assets/screenshots/ClusterInsights.png)

See the [screenshot index](assets/screenshots/README.md) for the CSV upload screen. The project also has an [online demo](https://user-analytics-mingyu.streamlit.app/).

## Features

| Page | What you can do |
| --- | --- |
| AI Analyst | Ask questions across multiple turns, approve fields, clarify ambiguous requests, reuse saved results, revise clustering parameters, and inspect tool diagnostics and local charts. |
| Overview | Upload and preview a CSV, choose whether the first row contains headers, and inspect the detected fields. |
| Data Quality | Check missing values, duplicate rows and IQR potential outliers. |
| Data Explorer | Explore descriptive statistics, distributions and pairwise relationships, including Pearson and Spearman correlation. |
| Segmentation | Fit K-means, compare candidate K values with silhouette score and inertia, visualize the fit with PCA, and inspect cluster profiles and exploratory statistical tests. |

The AI Analyst recognizes field names and common aliases in both languages. A reference must resolve uniquely within the approved fields. For segmentation, provide a fixed K or explicitly delegate its selection. When revising a successful fit, the Analyst retains unchanged settings unless you request a new evaluation.

## Quick Start

Use Python 3.10, 3.11, or 3.12. From the repository root on Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On macOS or Linux, create the environment with `python3.10 -m venv .venv` and use `.venv/bin/python` for the install and launch commands.

Open [the local dashboard](http://localhost:8501). The upload page accepts UTF-8 CSV files, including files with a BOM or no header row, up to 50 MB.

## Synthetic Sample Dataset

On **Overview** or **AI Analyst**, select **Load Synthetic Sample Dataset** to use the bundled [sample_customers.csv](assets/sample_data/sample_customers.csv). It contains 200 fictional customer records with the fields `CustomerID`, `Genre`, `Age`, `Annual Income (k$)`, and `Spending Score (1-100)`. Local and cloud installations read the same repository file. Loading it uses the normal CSV validation and session reset logic and makes no model request. You can replace it by uploading your own CSV.

The sample comes from [the DataPilot generator](scripts/generate_sample_customers.py), using fixed seed `81027` and five overlapping population profiles. The generator has no external inputs and does not read `Mall_Customers.csv`. The original CSV remains Git-ignored and is never used as the built-in sample.

Regenerate the bundled CSV from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/generate_sample_customers.py
```

The generator is intended for demonstration. Age, income and spending have mild relationships and overlapping groups, so the number of generating profiles need not match the best-scoring fitted K.

## Configure the AI Analyst

Set `DEEPSEEK_API_KEY` in the server environment or create a local `.env` file at the repository root. Environment variables take precedence. The manual analysis pages work without a key.

```dotenv
DEEPSEEK_API_KEY=replace_with_your_key
# Optional defaults
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

The model may receive your question, recent conversation context, approved field metadata, and aggregate tool results. Raw rows, full local results and raw customer identifiers stay on the application server. An optional identifier can be used locally to count distinct customers. Changing the dataset or field permissions invalidates the related chat context. Avoid entering sensitive information in the chat.

## Architecture

```mermaid
flowchart TD
    CSV["CSV upload or bundled synthetic sample"] --> Session["Streamlit session and approved fields"]
    Session --> Context["Intent and bounded conversation context"]
    Chat["English or Chinese question"] --> Context
    Context --> Runtime["Python Agent Runtime"]
    Runtime <-->|"OpenAI-compatible Function Calling"| Model["DeepSeek"]
    Runtime --> Policy["Guardrails: permissions, arguments and budgets"]
    Policy --> Tools["Six registered tools and local analysis"]
    Tools -->|"Approved aggregate results"| Runtime
    Tools -->|"Local results"| Charts["Streamlit tables and Plotly charts"]
    Runtime --> Verify["Statistical fact verification and fallback"]
    Verify --> Answer["Answer and execution diagnostics"]
```

| Component | Responsibility |
| --- | --- |
| `app.py` and `ui/` | Streamlit navigation, upload lifecycle, chat state, diagnostics, and local results. |
| `data/` and `analysis/` | CSV validation and shared computations using pandas, NumPy, SciPy, statsmodels and scikit-learn. |
| `agent/intent.py`, `memory.py` and `policy.py` | Structured interpretation, scoped conversation memory, and local validation of requested actions. |
| `agent/runner.py`, `client.py` and `deepseek_client.py` | Bounded tool-calling loop and an OpenAI-compatible DeepSeek adapter. |
| `agent/tools.py`, `facts.py` and `output_validation.py` | Six allowlisted tools, aggregate-only model payloads, factual checks and deterministic fallback summaries. |

The six tools cover dataset schema, data quality, descriptive statistics, correlation, clustering evaluation, and customer segmentation. The AI analysis tools are limited to 50,000 rows, 100 columns, and two million cells. AI clustering is limited to 2,000 rows, 16 selected fields, and K values from 2 to 10. Correlation and cluster profiles support exploratory interpretation.

## Evaluation and Runtime Efficiency

The runtime compresses recent context, stores tool summaries, and reuses results for explanatory follow-ups. Revising a task preserves unchanged settings, while a new fit uses the updated parameters. Default limits are eight model requests, twelve tool calls, a 15-second request timeout, and a 60-second overall budget. When a numeric claim conflicts with local facts, the runtime allows at most one correction request within budget, then falls back to a deterministic local summary.

| Historical benchmark | Strict passes | Correct tool decisions | Mean latency | Tokens | Estimated cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stage 3, original 10 cases | 6/10 | 9/10 | 2.724 s | 50,455 | ¥0.058112 |
| Stage 4, same 10 cases | 8/10 | 10/10 | 2.122 s | 39,448 | ¥0.045744 |
| Stage 4, 10 independent cases | 8/10 | 9/10 | 2.780 s | 56,785 | ¥0.059403 |

On the original synthetic benchmark, average latency fell by about 22.1% and token usage by 21.8%. These are historical results from the specified cases. Open-ended capability-boundary answers still required human review. See the [evaluation report](docs/evaluation.md) for case definitions, numerical checks, follow-up tests, and limitations.

## Tests and Documentation

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The current suite passes **355 offline tests** on Python 3.10. Tests use fake model responses and Streamlit AppTest and do not require an API key.

- [Agent architecture](docs/agent-architecture.md)
- [Developer guide](docs/developer-guide.md)
- [Evaluation results and limitations](docs/evaluation.md)
- [Changelog](CHANGELOG.md)
