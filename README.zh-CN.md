# User Analytics V1.0

[English](README.md) | [简体中文](README.zh-CN.md)

User Analytics 是一个交互式客户数据分析平台，提供中英文 AI 数据分析助手。上传 CSV 或一键载入合成示例后，可以用自然语言分析数据，并查看应用服务器计算出的统计表和图表。平台也提供独立的数据质量检查、探索性分析和客户分群页面。

## 产品截图

### AI 数据分析助手

查看当前数据集，选择可以发送给模型的字段，再从示例问题开始或直接输入问题。

![AI 数据分析助手显示数据集、字段授权和聊天输入框](assets/screenshots/ai-ui.png)

### 多轮对话与客户分群

截图中的示例使用年收入和消费评分，按轮廓系数比较候选 K 值后拟合了五个群体。可以接着问「为什么选这五类？」来复用之前的评估，或说「保持原特征，把 K 改为 3」来重新拟合。这里展示的是历史截图，随仓库发布的合成数据有自己的评估结果。

![英文对话自动选择 K 值并展示候选结果](assets/screenshots/ai-conversation.png)

### 数据质量与探索性分析

![数据质量面板](assets/screenshots/DataQuality.png)

![探索性数据分析面板](assets/screenshots/EDA.png)

### 客户分群与群体画像

![K-means 分群结果和 PCA 可视化](assets/screenshots/CustomerSegmentation.png)

![群体画像和统计比较](assets/screenshots/ClusterInsights.png)

CSV 上传界面见 [截图索引](assets/screenshots/README.md)。也可以打开 [Streamlit 云端演示](https://user-analytics-mingyu.streamlit.app/)。

## 功能

| 页面 | 支持的操作 |
| --- | --- |
| AI Analyst | 多轮问答、字段授权、澄清歧义、复用已有结果、修改分群参数、查看工具诊断和本地图表。 |
| Overview | 上传和预览 CSV、选择首行是否为表头、查看字段类型，也可加载合成示例。 |
| Data Quality | 检查缺失值、重复记录和按 IQR 标记的潜在异常值。 |
| Data Explorer | 查看描述性统计、分布和两变量关系，计算 Pearson 和 Spearman 相关系数。 |
| Segmentation | 拟合 K-means，用轮廓系数和惯性比较候选 K 值，并查看 PCA、群体画像与探索性统计检验。 |

助手可在授权字段中识别中英文名称和常见别名。字段存在歧义时会请求确认。分群支持指定 K，也支持明确委托助手选择 K。修改已成功执行的分析时，未指定变更的设置会沿用，必要时可以要求重新评估。

## 本地安装与运行

支持 Python 3.10、3.11 和 3.12。以下命令在 Windows PowerShell 中从仓库根目录执行。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

在 macOS 或 Linux 上可用 `python3.10 -m venv .venv` 创建环境，再用 `.venv/bin/python` 执行安装和启动命令。

启动后访问 [本地应用](http://localhost:8501)。上传支持 UTF-8 CSV（含 BOM 和无表头文件），单文件上限为 50 MB。

## 一键加载合成示例

在 **Overview** 或 **AI Analyst** 点击 **Load Synthetic Sample Dataset**，即可载入仓库中的 [sample_customers.csv](assets/sample_data/sample_customers.csv)。本地和云端部署从相同的项目路径读取数据，无需额外配置。加载沿用手动上传的校验与会话重置流程，不触发模型请求，也可以随时用自己的 CSV 替换。

示例包含 200 条虚构客户记录，字段为 `CustomerID`、`Genre`、`Age`、`Annual Income (k$)` 和 `Spending Score (1-100)`。[生成脚本](scripts/generate_sample_customers.py) 使用固定种子 `81027`，从五个有重叠的群体分布独立生成数据。年龄、收入和消费评分之间有轻度关联，所以生成时的群体数不一定等于拟合后轮廓系数最高的 K。原始 `Mall_Customers.csv` 仍由 Git 忽略。

从仓库根目录重新生成示例：

```powershell
.\.venv\Scripts\python.exe scripts/generate_sample_customers.py
```

## 配置 AI 分析助手

在服务端设置 `DEEPSEEK_API_KEY`，或在仓库根目录创建本地 `.env`。进程环境变量优先。无需配置密钥即可使用传统分析页面。

```dotenv
DEEPSEEK_API_KEY=replace_with_your_key
# 可选配置，以下为默认值
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
```

模型可接收当前问题、近期对话上下文、获授权字段的元数据和聚合工具结果。原始行、完整本地结果和客户标识值留在应用服务器。指定标识字段后，可以在本地统计独立客户数。更换数据集或修改字段授权会使相关聊天上下文失效。请避免在聊天中输入敏感信息。

## 技术架构

```mermaid
flowchart TD
    CSV["CSV 上传或内置合成样本"] --> Session["Streamlit 会话与字段授权"]
    Session --> Context["意图识别与限量上下文"]
    Chat["中英文问题"] --> Context
    Context --> Runtime["Python Agent Runtime"]
    Runtime <-->|"OpenAI 兼容 Function Calling"| Model["DeepSeek"]
    Runtime --> Policy["Guardrails：权限、参数和预算"]
    Policy --> Tools["六个注册工具与本地分析"]
    Tools -->|"获准的聚合结果"| Runtime
    Tools -->|"本地结果"| Charts["Streamlit 表格与 Plotly 图表"]
    Runtime --> Verify["统计事实验证与降级"]
    Verify --> Answer["回答与执行诊断"]
```

| 组件 | 职责 |
| --- | --- |
| `app.py` 与 `ui/` | Streamlit 导航、上传生命周期、聊天状态、执行诊断和结果展示。 |
| `data/` 与 `analysis/` | 校验 CSV，并通过 pandas、NumPy、SciPy、statsmodels 和 scikit-learn 执行本地分析。 |
| `agent/intent.py`、`memory.py`、`policy.py` | 提取字段及参数、管理会话上下文、执行本地授权检查。 |
| `agent/runner.py`、`client.py`、`deepseek_client.py` | 在预算内运行工具调用循环，通过 OpenAI 兼容协议接入 DeepSeek。 |
| `agent/tools.py`、`facts.py`、`output_validation.py` | 管理工具白名单、生成聚合载荷、检验统计事实并提供确定性降级摘要。 |

### Agent Runtime 与 Function Calling

运行时向模型提供工具定义，使用 `tool_call_id` 将调用与结果对应。工具仅能从白名单中选择，包括数据集结构、数据质量、描述性统计、相关性、K 值评估和客户分群。数据工具上限为 50,000 行、100 列、200 万单元格。AI 聚类上限为 2,000 行、16 个选定特征，K 值范围为 2–10。

### 上下文管理、Guardrails 与统计事实验证

- **上下文管理**。按数据集和字段授权范围保存会话。默认最多保留 8 条近期历史消息，记忆块约 3,800 Token。只读追问可以复用已保存的候选 K 值和拟合结果。修改参数时只覆盖本轮指定的设置。
- **执行护栏**。工具执行前检查字段、参数、用户授权及请求预算。默认最多 8 次模型请求和 12 次工具调用，单次请求超时为 15 秒，任务总预算为 60 秒。重复调用检测可阻止无进展的循环。
- **统计事实验证**。本地结果保留统计口径、单位、分母和来源，并区分记录数、唯一客户数、缺失值及 IQR 潜在异常。运行时核对可明确识别的数值与比较。出现冲突时，预算内最多请求模型纠错一次，必要时回退到确定性本地摘要。关联和分群画像用于探索性解读。

## 性能与评测

会话通过压缩历史、保存工具摘要，以及复用只读追问所需的结果，减少重复发送和重复计算。以下是已有合成场景的历史实测。

| 评测 | 严格通过 | 工具决策符合 | 平均耗时 | Token | 预计费用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第三阶段，原 10 项 | 6/10 | 9/10 | 2.724 秒 | 50,455 | ¥0.058112 |
| 第四阶段，复测原 10 项 | 8/10 | 10/10 | 2.122 秒 | 39,448 | ¥0.045744 |
| 第四阶段，独立 10 项 | 8/10 | 9/10 | 2.780 秒 | 56,785 | ¥0.059403 |

同一组原始场景的平均耗时约下降 22.1%，Token 用量下降 21.8%。开放式能力边界题仍需人工审核。案例口径、数值检查、多轮验证和已知局限见 [完整评测报告](docs/evaluation.md)。

## 测试与开发文档

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

当前项目记录为 **355 项离线测试通过**（Python 3.10）。测试使用模拟模型响应和 Streamlit AppTest，无需 API 密钥。

- [Agent 技术架构](docs/agent-architecture.md)
- [开发者代码导读](docs/developer-guide.md)
- [评测结果与已知局限](docs/evaluation.md)
- [变更日志](CHANGELOG.md)
