"""Streamlit chat page with an explicit server-to-model data boundary."""

from functools import partial
from pathlib import Path
import re

import streamlit as st

from user_analytics.agent.client import ModelClientError
from user_analytics.agent.settings import create_server_client
from user_analytics.ui.sample_data import render_sample_button
from user_analytics.ui.ai_results import result_view
from user_analytics.ui.ai_session import default_shareable_fields, session_for
from user_analytics.ui.upload_state import CHAT_STATE_KEY


_EXAMPLES = (
    ("Data quality", "帮我检查当前数据的数据质量。"),
    ("Descriptive statistics", "帮我总结主要数值字段的统计特征。"),
    ("Correlations", "哪些数值字段之间存在较强的相关性？"),
    ("Find a cluster count", "请帮我评估合适的客户分群数量。"),
    ("Explore cluster profiles", "帮我分析不同客户群体的主要特征。"),
)
_INPUT_KEY = "ai_analyst_question"


def _queue_input(session):
    value = st.session_state.get(_INPUT_KEY)
    if isinstance(value, str):
        session.enqueue(value)


def _safe_markdown(text):
    # Do not let model-authored Markdown embed external images in the user's browser.
    return re.sub(r"!\[([^\]]*)\]\([^)\n]*\)", r"\1", text)


def _render_turn(turn, index):
    with st.chat_message("user"):
        st.markdown(_safe_markdown(turn.question))
    with st.chat_message("assistant"):
        st.markdown(_safe_markdown(turn.answer))
        for number, artifact in enumerate(turn.artifacts):
            view = result_view(artifact)
            if view is None:
                continue
            with st.expander(view.title, expanded=number == 0):
                if view.note:
                    st.caption(view.note)
                for title, frame in view.tables:
                    if not frame.empty:
                        st.caption(title)
                        st.dataframe(frame, use_container_width=True)
                for chart_index, (title, figure) in enumerate(view.figures):
                    st.caption(title)
                    st.plotly_chart(figure, use_container_width=True, key=f"ai_chart_{index}_{number}_{chart_index}")
        result = turn.result
        if result is not None:
            usage = result.token_usage
            token_text = f"{usage.total_tokens:,} tokens" if usage and usage.total_tokens is not None else "Token usage unavailable"
            st.caption(f"{result.elapsed_seconds:.2f} s · {token_text} · {len(result.model_requests)} model requests")
            reliability = result.reliability
            if reliability.fallback_used:
                st.caption("Displaying a verified local summary after answer validation.")
            if result.tool_calls or reliability.blocked_tool_calls or reliability.correction_requests:
                with st.expander("Tool execution"):
                    for tool in result.tool_calls:
                        status = "OK" if tool.ok else tool.error_code or "Unavailable"
                        st.text(f"{tool.name} · {status} · {tool.elapsed_seconds:.3f} s")
                    if reliability.blocked_tool_calls:
                        st.caption(f"Blocked by execution policy: {reliability.blocked_tool_calls}")
                    if reliability.correction_requests:
                        st.caption(f"Answer correction requests: {reliability.correction_requests}")
            if result.intent_diagnostic is not None or result.execution_diagnostics:
                with st.expander("Execution diagnostics"):
                    intent = result.intent_diagnostic
                    if intent is not None:
                        st.caption("Recognized intent")
                        st.json({
                            "confirmed_fields": list(intent.confirmed_fields),
                            "recognized_k": list(intent.recognized_k),
                            "evaluated_best_k": intent.evaluated_best_k,
                            "fitted_k": intent.fitted_k,
                            "automatic_k_authorized": intent.auto_k_authorized,
                            "awaiting_confirmation": list(intent.missing_parameters),
                            "history_context_used": intent.history_used,
                            "task_intent": intent.task_intent,
                            "history_result_loaded": intent.history_result_loaded,
                            "reused_analysis": list(intent.reused_analysis),
                            "merged_parameters": intent.merged_parameters,
                            "reviewing_existing_fit": intent.reviewing_existing_fit,
                        }, expanded=True)
                    for item in result.execution_diagnostics:
                        heading = f"Round {item.model_round} · {item.name} · {item.status}"
                        st.text(heading)
                        if item.reason_code:
                            st.text(f"{item.reason_code}: {item.reason or 'This tool returned a validation or execution error.'}")
                        if item.parameters:
                            st.json(item.parameters, expanded=True)
            if result.fact_summary:
                with st.expander("Verified local facts"):
                    st.markdown(_safe_markdown(result.fact_summary))


def render(
    dataframe, *, filename=None, dataset_id=None, project_directory=None, client_factory=None,
    memory_limits=None,
):
    st.title("AI Data Analyst")
    if project_directory is not None:
        render_sample_button(project_directory, key="ai_load_sample")
    if dataframe is None or dataframe.empty or dataset_id is None:
        st.info("Upload a CSV on the Home page to start an analysis conversation.")
        return

    st.subheader("Active dataset")
    st.write(filename or "Uploaded CSV")
    rows, fields = st.columns(2)
    rows.metric("Records", f"{len(dataframe):,}")
    fields.metric("Fields", f"{len(dataframe.columns):,}")

    existing = st.session_state.get(CHAT_STATE_KEY)
    same_dataset = existing is not None and existing.dataset_id == dataset_id
    shareable = existing.fields if same_dataset else default_shareable_fields(dataframe)
    local_id = existing.customer_id if same_dataset else None
    with st.expander("Fields and privacy"):
        st.write(
            "DeepSeek receives your question, recent conversation summaries, the names and types of approved "
            "fields, and selected aggregate results. Source rows, local result tables and customer IDs stay local."
        )
        st.caption("Review the default selection. Names, contact details and identifiers may be sensitive.")
        with st.form(f"ai_access_{dataset_id}"):
            approved = st.multiselect(
                "Fields approved for DeepSeek", list(dataframe.columns), default=list(shareable),
            )
            selected_id = st.selectbox(
                "Customer ID for local distinct counts (optional)",
                [None, *dataframe.columns], index=(list(dataframe.columns).index(local_id) + 1) if local_id else 0,
                format_func=lambda value: "No local customer identifier" if value is None else value,
            )
            submitted = st.form_submit_button("Apply field access")
    chosen = tuple(approved) if submitted else shareable
    chosen_id = selected_id if submitted else local_id
    session = session_for(st.session_state, dataset_id, chosen, chosen_id, limits=memory_limits)
    if submitted:
        st.caption("Field access applied. The conversation resets when the authorization changes.")
    st.caption(f"{len(session.fields)} fields approved for the configured DeepSeek endpoint.")

    factory = client_factory or partial(create_server_client, Path(project_directory) if project_directory else Path.cwd())
    configured = True
    try:
        client = factory()
    except ModelClientError as error:
        configured = False
        if error.code == "missing_api_key":
            st.info("DeepSeek is not configured. Set DEEPSEEK_API_KEY on the server or in the project's .env file.")
        else:
            st.warning("DeepSeek configuration is unavailable. Check the server settings.")
    if not session.fields:
        st.info("Approve at least one analysis field to enable chat.")
    enabled = configured and bool(session.fields)

    if session.turns or session.pending:
        st.button("Clear conversation", on_click=session.clear)
    with st.expander("Example questions", expanded=not session.turns):
        for label, question in _EXAMPLES:
            st.button(label, help=question, disabled=not enabled, on_click=session.enqueue, args=(question,))

    for index, turn in enumerate(session.turns):
        _render_turn(turn, index)
    st.chat_input("Ask in English or Chinese / 中英文均可", key=_INPUT_KEY, disabled=not enabled,
                  max_chars=3000, on_submit=_queue_input, args=(session,))

    if session.pending is not None and enabled:
        with st.chat_message("user"):
            st.markdown(_safe_markdown(session.pending[1]))
        with st.chat_message("assistant"):
            with st.status("Analyzing the approved fields…", expanded=False):
                session.consume(dataframe, lambda: client)
        st.rerun()
