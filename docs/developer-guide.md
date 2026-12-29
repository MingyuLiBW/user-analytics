# 开发者代码导读

## 阅读路径

1. **数据入口**。从 [app.py](../app.py) 看页面路由。读取 [CSV 加载器](../src/user_analytics/data/loader.py) 和 [上传状态](../src/user_analytics/ui/upload_state.py)，找到上传控件如何生成数据集身份，以及上传失败如何失效旧结果。
2. **分析底层**。阅读 [profiling](../src/user_analytics/analysis/profiling.py)、[outliers](../src/user_analytics/analysis/outliers.py)、[EDA](../src/user_analytics/analysis/eda.py)、[clustering](../src/user_analytics/analysis/clustering.py) 和 [群体统计](../src/user_analytics/analysis/cluster_statistics.py)。先理解输入表、清洗、预处理和结果，再看界面适配。
3. **工具边界**。在 [tools.py](../src/user_analytics/agent/tools.py) 找 `get_tool_definitions` 和 `execute_tool`。六个工具的参数契约由同一注册表提供。[validation.py](../src/user_analytics/agent/validation.py) 将外部 JSON 和错误整理为可控输入与输出。
4. **运行时**。沿 [runner.py](../src/user_analytics/agent/runner.py) 的 `AgentRunner.run` 阅读系统消息、客户端请求、调用策略、工具回执与最终结果。[client.py](../src/user_analytics/agent/client.py) 为假客户端和真实客户端定义共同契约。[settings.py](../src/user_analytics/agent/settings.py) 读取服务端配置，[deepseek_client.py](../src/user_analytics/agent/deepseek_client.py) 负责 HTTP 传输和协议适配。
5. **策略与历史**。先看 [intent.py](../src/user_analytics/agent/intent.py) 的参数识别，再读 [memory.py](../src/user_analytics/agent/memory.py) 中的 `AnalysisTask`、`TurnPlan`、`prepare` 与 `accept`。最后在 [policy.py](../src/user_analytics/agent/policy.py) 追踪 `ToolExecutionPolicy.inspect` 收到的合并配置及拦截原因。
6. **输出与界面**。结合 [facts.py](../src/user_analytics/agent/facts.py)、[output_validation.py](../src/user_analytics/agent/output_validation.py) 和 [state.py](../src/user_analytics/agent/state.py)，再回到 [聊天页](../src/user_analytics/ui/pages/ai_data_analyst.py)、[会话](../src/user_analytics/ui/ai_session.py) 和 [结果展示](../src/user_analytics/ui/ai_results.py)，追踪最终文本、统计表、诊断和 PCA。

## 用一次分群串起调用关系

```text
聊天提交 → ChatSession.enqueue / consume
  → ConversationMemory.prepare → TurnPlan
  → AgentRunner.run → ModelClient
  → ToolExecutionPolicy.inspect → execute_tool
  → analysis/clustering.py → ToolResult
       ├─ model_payload → 模型消息及事实校验
       └─ local_result → 本地结果回调、图表与会话引用
  → ConversationMemory.accept → 更新成功任务和实际拟合配置
```

自动选 K 时先产出候选分数，拟合依据与当前字段及随机种子匹配的评估结果。用户追问“为什么选这个 K？”时，从历史评估读取候选分数就可以回答。用户替换单个字段并要求保留其他条件时，从最近成功拟合配置中移除被替换字段，加入新字段，并继承实际 K 与种子。新结果随成功拟合更新，单纯解释或对比保留当前有效配置。

## 关键设计决策

| 决策 | 影响 |
| --- | --- |
| 计算统一位于 `analysis/` | 传统页面与 Agent 工具复用同一分析实现 |
| 工具输入由注册表和 Python 策略共同约束 | 执行前即可校验模型参数、用户授权和计算规模 |
| 区分当前有效任务、历史结果与待确认任务 | 一轮澄清或只读解释不会覆盖已拟合配置 |
| 分开保管本地结果与模型载荷 | 本地可展示 PCA 散点、行级标签等结果，外部模型只读聚合摘要 |
| 事实带来源及统计口径 | 同一个数字可按相应工具、字段和分母核对 |
| 模型接口可替换 | 普通 pytest 用假的响应测试协议、恢复和页面流程 |

调试时先看 [工具测试](../tests/test_agent_tools.py) 和 [执行测试](../tests/test_agent_runner.py)，再看 [可靠性测试](../tests/test_agent_reliability.py)、[聊天页测试](../tests/test_ai_chat.py) 和 [分群回归](../tests/test_mall_clustering_regression.py)。验证一项跨轮改动时，同时检查可见回答、实际工具参数、调用次数和本地结果。
