"""LangChain callback collector with 0.3 and 1.x compatible payload handling."""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from threading import RLock
from typing import Any, ClassVar

from agent_trace_viz.collectors.base import JsonlWriter, to_jsonable

try:
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.messages import ToolMessage
    from langchain_core.outputs import LLMResult
except ModuleNotFoundError as exc:
    if exc.name != "langchain_core":
        raise
    raise ModuleNotFoundError(
        "Install 'agent-trace-viz[langchain]' or 'agent-trace-viz[langgraph]' "
        "to use the callback collectors.",
        name=exc.name,
    ) from exc


class TraceCollector(BaseCallbackHandler):
    """Record LangChain callbacks as one JSONL span per completed operation.

    ``capture_content=False`` keeps topology, latency, status, model and token
    metadata while omitting arbitrary callback metadata, tags and payloads.
    Keep run IDs, model, provider, agent and tool names free of user data.
    A custom ``content_processor`` receives each captured payload as a whole.
    """

    _ROLE_MAP: ClassVar[dict[str, str]] = {
        "system": "system",
        "human": "user",
        "ai": "assistant",
        "AIMessageChunk": "assistant",
        "tool": "tool",
        "function": "tool",
    }
    _PROVIDER_ALIASES: ClassVar[dict[str, str]] = {
        "azure_openai": "azure.ai.openai",
        "azure-openai": "azure.ai.openai",
        "google_genai": "gcp.gen_ai",
        "google_vertexai": "gcp.vertex_ai",
    }

    def __init__(
        self,
        output: str | Path,
        run_id: str | None = None,
        *,
        capture_content: bool = True,
        max_content_length: int = 100_000,
        content_processor: Callable[[Any], Any] | None = None,
    ):
        self.output = Path(output)
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:12]}"
        self.trace_id = uuid.uuid4().hex
        self.capture_content = capture_content
        self.max_content_length = max(256, max_content_length)
        self.content_processor = content_processor
        self._writer = JsonlWriter(self.output, max_string_length=self.max_content_length)
        self._spans: dict[str, dict[str, Any]] = {}
        self._span_seq = 0
        self._lock = RLock()

    # ---------------------------------------------------------------- utils
    @staticmethod
    def _now_ns() -> int:
        return time.time_ns()

    @staticmethod
    def _run_key(run_id: Any) -> str:
        return str(run_id)

    def _new_span_id(self) -> str:
        self._span_seq += 1
        return f"s_{self.run_id[-6:]}_{self._span_seq:04d}"

    def _safe(self, value: Any) -> Any:
        return to_jsonable(value, max_string_length=self.max_content_length)

    def _content(self, value: Any) -> Any:
        if not self.capture_content:
            # Payload keys can contain user input too. Do not traverse the
            # payload, even for cyclic or very large application state.
            return None if value is None else "[content capture disabled]"
        if self.content_processor is not None:
            try:
                value = self.content_processor(value)
            except Exception as exc:  # noqa: BLE001 - instrumentation cannot break the app
                return f"[content processor failed: {type(exc).__name__}]"
        return self._safe(value)

    def _new_span(
        self,
        *,
        run_id: Any,
        parent_run_id: Any | None,
        name: str,
        operation: str,
        attributes: dict[str, Any],
        framework_span_type: str | None = None,
        tags: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        key = self._run_key(run_id)
        parent_key = self._run_key(parent_run_id) if parent_run_id is not None else None
        with self._lock:
            parent = self._spans.get(parent_key) if parent_key is not None else None
            framework = "langgraph" if metadata and metadata.get("langgraph_node") else "langchain"
            atv: dict[str, Any] = {
                "framework": framework,
                "content_capture": "full" if self.capture_content else "disabled",
            }
            if framework_span_type:
                atv["framework_span_type"] = framework_span_type
            if self.capture_content and tags:
                atv["tags"] = self._content(tags)
            if self.capture_content and metadata:
                atv["metadata"] = self._content(metadata)
            span: dict[str, Any] = {
                "schema_version": "0.1",
                "run_id": self.run_id,
                "span_id": self._new_span_id(),
                "parent_span_id": parent["span_id"] if parent else None,
                "trace_id": self.trace_id,
                "name": name,
                "operation": operation,
                "start_time_ns": self._now_ns(),
                "end_time_ns": None,
                "duration_ms": None,
                "status": "unset",
                "error": None,
                "attributes": self._safe(attributes),
                "events": [],
                "atv": atv,
            }
            self._spans[key] = span
            return span

    def _span(self, run_id: Any) -> dict[str, Any] | None:
        return self._spans.get(self._run_key(run_id))

    def _finish_span(
        self,
        run_id: Any,
        status: str = "ok",
        error: dict[str, Any] | None = None,
    ) -> None:
        with self._lock:
            # Keep only active runs. Otherwise a long-lived collector retains
            # every completed prompt and response in memory.
            span = self._spans.pop(self._run_key(run_id), None)
            if span is None:
                return
            span["end_time_ns"] = self._now_ns()
            span["duration_ms"] = round(
                (span["end_time_ns"] - span["start_time_ns"]) / 1e6, 3
            )
            span["status"] = status
            span["error"] = self._safe(error) if error else None
            self.emit(span)

    def emit(self, span: dict[str, Any]) -> None:
        self._writer.write(span)

    def close_incomplete(self, reason: str = "collector closed before callback end") -> int:
        """Finalize callbacks that never produced an end/error event."""
        with self._lock:
            pending = list(self._spans)
            for key in pending:
                self._finish_span(
                    key,
                    status="error",
                    error={"type": "IncompleteSpan", "message": self._content(reason)},
                )
            return len(pending)

    @staticmethod
    def _serialized_dict(serialized: Any) -> dict[str, Any]:
        return serialized if isinstance(serialized, dict) else {}

    @classmethod
    def _model_from_payload(
        cls,
        serialized: Any,
        metadata: Mapping[str, Any] | None,
        callback_kwargs: Mapping[str, Any],
    ) -> str:
        serialized_dict = cls._serialized_dict(serialized)
        serialized_kwargs = serialized_dict.get("kwargs")
        serialized_kwargs = serialized_kwargs if isinstance(serialized_kwargs, dict) else {}
        invocation = callback_kwargs.get("invocation_params")
        invocation = invocation if isinstance(invocation, dict) else {}
        candidates = (
            invocation.get("model"),
            invocation.get("model_name"),
            (metadata or {}).get("ls_model_name"),
            serialized_kwargs.get("model"),
            serialized_kwargs.get("model_name"),
            serialized_dict.get("name"),
        )
        for candidate in candidates:
            if candidate:
                return str(candidate)
        ids = serialized_dict.get("id")
        if isinstance(ids, Sequence) and not isinstance(ids, str) and ids:
            return str(ids[-1])
        return "unknown"

    @classmethod
    def _provider_from_payload(
        cls,
        serialized: Any,
        metadata: Mapping[str, Any] | None,
        callback_kwargs: Mapping[str, Any],
    ) -> str:
        invocation = callback_kwargs.get("invocation_params")
        invocation = invocation if isinstance(invocation, dict) else {}
        serialized_dict = cls._serialized_dict(serialized)
        provider = (
            (metadata or {}).get("ls_provider")
            or invocation.get("provider")
            or invocation.get("_type")
            or serialized_dict.get("provider")
        )
        if not provider:
            return "unknown"
        normalized = str(provider).strip().lower().replace(" ", "_")
        return cls._PROVIDER_ALIASES.get(normalized, normalized)

    def _event(self, name: str, body: Any) -> dict[str, Any]:
        # A processor may return a scalar (including None) for an entire
        # chain/tool payload. SpanEvent.body must always be an object.
        if not isinstance(body, Mapping):
            body = {"content": body}
        return {"name": name, "timestamp_ns": self._now_ns(), "body": self._safe(body)}

    def _message_event(self, msg: Any, *, batch_index: int | None = None) -> dict[str, Any]:
        lc_role = getattr(msg, "type", None) or getattr(msg, "role", "unknown")
        role = self._ROLE_MAP.get(str(lc_role), str(lc_role))
        body: dict[str, Any] = {
            "role": role,
            "content": self._content(getattr(msg, "content", None)),
        }
        if batch_index is not None:
            body["batch_index"] = batch_index
        name = getattr(msg, "name", None)
        if self.capture_content and name:
            body["name"] = self._content(str(name))
        message_id = getattr(msg, "id", None)
        if self.capture_content and message_id:
            body["id"] = self._content(str(message_id))

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            additional = getattr(msg, "additional_kwargs", None)
            tool_calls = additional.get("tool_calls") if isinstance(additional, dict) else None
        if tool_calls:
            normalized: list[dict[str, Any]] = []
            for raw_call in tool_calls:
                call = self._safe(raw_call)
                if not isinstance(call, dict):
                    continue
                function = call.get("function")
                payload = function if isinstance(function, dict) else call
                normalized.append(
                    {
                        "id": self._content(call.get("id")),
                        "name": payload.get("name"),
                        "arguments": self._content(payload.get("args", payload.get("arguments"))),
                    }
                )
            body["tool_calls"] = normalized
        tool_call_id = getattr(msg, "tool_call_id", None)
        if self.capture_content and tool_call_id:
            body["tool_call_id"] = self._content(str(tool_call_id))
        return self._event(f"gen_ai.{role}.message", body)

    @staticmethod
    def _token_int(value: Any) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int) and value >= 0:
            return value
        if isinstance(value, float) and value.is_integer() and value >= 0:
            return int(value)
        return None

    def _apply_usage(
        self,
        span: dict[str, Any],
        llm_output: Mapping[str, Any] | None,
        generation_messages: list[Any],
    ) -> None:
        attrs = span["attributes"]
        output = dict(llm_output or {})
        usage_candidates: list[Mapping[str, Any]] = []
        for key in ("token_usage", "usage"):
            candidate = output.get(key)
            if isinstance(candidate, Mapping):
                usage_candidates.append(candidate)
        for message in generation_messages:
            metadata = getattr(message, "usage_metadata", None)
            if isinstance(metadata, Mapping):
                usage_candidates.append(metadata)
            response_metadata = getattr(message, "response_metadata", None)
            if isinstance(response_metadata, Mapping):
                for key in ("token_usage", "usage"):
                    candidate = response_metadata.get(key)
                    if isinstance(candidate, Mapping):
                        usage_candidates.append(candidate)

        # Prefer provider totals per field. Empty/partial usage objects must
        # not hide a valid fallback, and an explicit zero is authoritative.
        for candidate in usage_candidates:
            for target, alias in (
                ("input_tokens", "prompt_tokens"),
                ("output_tokens", "completion_tokens"),
            ):
                field = f"gen_ai.usage.{target}"
                if field in attrs:
                    continue
                count = self._token_int(candidate.get(alias))
                if count is None:
                    count = self._token_int(candidate.get(target))
                if count is not None:
                    attrs[field] = count
                    if self.capture_content and "usage" not in span["atv"]:
                        span["atv"]["usage"] = self._content(candidate)
        model_name = output.get("model_name") or output.get("model")
        response_id = output.get("id")
        for message in generation_messages:
            response_metadata = getattr(message, "response_metadata", None)
            if isinstance(response_metadata, Mapping):
                model_name = (
                    model_name
                    or response_metadata.get("model_name")
                    or response_metadata.get("model")
                )
                response_id = response_id or response_metadata.get("id")
        if model_name:
            attrs["gen_ai.response.model"] = str(model_name)
        if self.capture_content and response_id:
            attrs["gen_ai.response.id"] = self._content(str(response_id))

    # ------------------------------------------------------------ chat / llm
    def on_chat_model_start(
        self,
        serialized,
        messages,
        *,
        run_id,
        parent_run_id=None,
        tags=None,
        metadata=None,
        **kwargs,
    ) -> None:
        model = self._model_from_payload(serialized, metadata, kwargs)
        provider = self._provider_from_payload(serialized, metadata, kwargs)
        serialized_dict = self._serialized_dict(serialized)
        framework_type = None
        ids = serialized_dict.get("id")
        if isinstance(ids, Sequence) and not isinstance(ids, str) and ids:
            framework_type = str(ids[-1])
        span = self._new_span(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=f"chat {model}",
            operation="chat",
            attributes={
                "gen_ai.operation.name": "chat",
                "gen_ai.request.model": model,
                "gen_ai.provider.name": provider,
            },
            framework_span_type=framework_type,
            tags=tags,
            metadata=metadata,
        )
        batches = messages or []
        multiple_batches = len(batches) > 1
        for batch_index, batch in enumerate(batches):
            for message in batch:
                span["events"].append(
                    self._message_event(
                        message,
                        batch_index=batch_index if multiple_batches else None,
                    )
                )

        span["atv"]["input_message_count"] = len(span["events"])
        if multiple_batches:
            span["atv"]["batched"] = True

    def on_llm_start(
        self,
        serialized,
        prompts,
        *,
        run_id,
        parent_run_id=None,
        tags=None,
        metadata=None,
        **kwargs,
    ) -> None:
        model = self._model_from_payload(serialized, metadata, kwargs)
        provider = self._provider_from_payload(serialized, metadata, kwargs)
        span = self._new_span(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=f"text_completion {model}",
            operation="text_completion",
            attributes={
                "gen_ai.operation.name": "text_completion",
                "gen_ai.request.model": model,
                "gen_ai.provider.name": provider,
            },
            tags=tags,
            metadata=metadata,
        )
        for prompt in prompts or []:
            span["events"].append(
                self._event(
                    "gen_ai.user.message",
                    {"role": "user", "content": self._content(prompt)},
                )
            )

        span["atv"]["input_message_count"] = len(span["events"])
        if len(span["events"]) > 1:
            span["atv"]["batched"] = True

    def on_llm_new_token(self, token, *, run_id, chunk=None, **kwargs) -> None:
        span = self._span(run_id)
        if not span:
            return
        span["atv"]["streamed"] = True
        span["atv"]["stream_chunk_count"] = int(
            span["atv"].get("stream_chunk_count", 0)
        ) + 1

    def on_llm_end(self, response: LLMResult, *, run_id, **kwargs) -> None:
        span = self._span(run_id)
        if not span:
            return
        self._record_response(span, response)
        self._finish_span(run_id)

    def _record_response(self, span: dict[str, Any], response: LLMResult) -> None:
        generation_messages: list[Any] = []
        finish_reasons: list[str] = []
        for generation_list in response.generations:
            for generation in generation_list:
                info = getattr(generation, "generation_info", None)
                info = info if isinstance(info, Mapping) else {}
                reason = info.get("finish_reason")
                message = getattr(generation, "message", None)
                if message is not None:
                    generation_messages.append(message)
                    span["events"].append(self._message_event(message))
                    response_metadata = getattr(message, "response_metadata", None)
                    if not reason and isinstance(response_metadata, Mapping):
                        reason = response_metadata.get("finish_reason")
                elif getattr(generation, "text", None) is not None:
                    span["events"].append(
                        self._event(
                            "gen_ai.assistant.message",
                            {
                                "role": "assistant",
                                "content": self._content(getattr(generation, "text", None)),
                            },
                        )
                    )
                if reason:
                    finish_reasons.append(str(reason))
        if finish_reasons:
            span["attributes"]["gen_ai.response.finish_reasons"] = finish_reasons
        self._apply_usage(span, response.llm_output, generation_messages)

    # ------------------------------------------------------------------ tool
    def on_tool_start(
        self,
        serialized,
        input_str,
        *,
        run_id,
        parent_run_id=None,
        tags=None,
        metadata=None,
        inputs=None,
        **kwargs,
    ) -> None:
        serialized_dict = self._serialized_dict(serialized)
        name = str(serialized_dict.get("name") or kwargs.get("name") or "tool")
        description = serialized_dict.get("description")
        attrs: dict[str, Any] = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": name,
            "gen_ai.tool.type": "function",
        }
        if self.capture_content and description:
            attrs["gen_ai.tool.description"] = self._content(str(description))
        span = self._new_span(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=f"execute_tool {name}",
            operation="execute_tool",
            attributes=attrs,
            framework_span_type="Tool",
            tags=tags,
            metadata=metadata,
        )
        body = inputs if inputs is not None else {"input_str": input_str}
        span["events"].append(self._event("gen_ai.tool.input", self._content(body)))

    def on_tool_end(self, output, *, run_id, **kwargs) -> None:
        span = self._span(run_id)
        if span:
            if isinstance(output, ToolMessage):
                event = self._message_event(output)
            else:
                event = self._event(
                    "gen_ai.tool.message",
                    {"role": "tool", "content": self._content(output)},
                )
            span["events"].append(event)
            self._finish_span(run_id)

    # --------------------------------------------------------------- retriever
    def on_retriever_start(
        self,
        serialized,
        query,
        *,
        run_id,
        parent_run_id=None,
        tags=None,
        metadata=None,
        **kwargs,
    ) -> None:
        serialized_dict = self._serialized_dict(serialized)
        name = str(serialized_dict.get("name") or kwargs.get("name") or "retriever")
        span = self._new_span(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=f"retrieval {name}",
            operation="retrieval",
            attributes={
                "gen_ai.operation.name": "retrieval",
                "gen_ai.data_source.id": name,
            },
            framework_span_type="Retriever",
            tags=tags,
            metadata=metadata,
        )
        span["events"].append(
            self._event("gen_ai.retrieval.query", {"query": self._content(query)})
        )

    def on_retriever_end(self, documents, *, run_id, **kwargs) -> None:
        span = self._span(run_id)
        if span:
            docs = list(documents or [])
            span["attributes"]["atv.retrieval.document_count"] = len(docs)
            span["events"].append(
                self._event(
                    "gen_ai.retrieval.documents",
                    {"documents": self._content(docs)},
                )
            )
            self._finish_span(run_id)

    # ----------------------------------------------------------------- chain
    def on_chain_start(
        self,
        serialized,
        inputs,
        *,
        run_id,
        parent_run_id=None,
        tags=None,
        metadata=None,
        name=None,
        **kwargs,
    ) -> None:
        serialized_dict = self._serialized_dict(serialized)
        ids = serialized_dict.get("id")
        fallback = (
            ids[-1]
            if isinstance(ids, Sequence) and not isinstance(ids, str) and ids
            else None
        )
        chain_name = str(name or serialized_dict.get("name") or fallback or "chain")
        is_agent = "AgentExecutor" in chain_name or chain_name in {
            "LangGraph",
            "CompiledStateGraph",
        }
        operation = "invoke_agent" if is_agent else "chain"
        span = self._new_span(
            run_id=run_id,
            parent_run_id=parent_run_id,
            name=chain_name,
            operation=operation,
            attributes={
                "gen_ai.operation.name": operation,
                "gen_ai.agent.name": chain_name,
            },
            framework_span_type=chain_name,
            tags=tags,
            metadata=metadata,
        )
        if chain_name in {"LangGraph", "CompiledStateGraph"}:
            span["atv"]["framework"] = "langgraph"
        body = inputs if isinstance(inputs, Mapping) else {"input": inputs}
        span["events"].append(self._event("gen_ai.agent.input", self._content(body)))

    def on_chain_end(self, outputs, *, run_id, **kwargs) -> None:
        span = self._span(run_id)
        if span:
            body = outputs if isinstance(outputs, Mapping) else {"output": outputs}
            span["events"].append(self._event("gen_ai.agent.output", self._content(body)))
            self._finish_span(run_id)

    # ------------------------------------------- legacy AgentExecutor only ---
    def on_agent_action(self, action, *, run_id, parent_run_id=None, **kwargs) -> None:
        target = self._span(run_id) or self._span(parent_run_id)
        if target:
            target["events"].append(
                self._event(
                    "gen_ai.agent.action",
                    {
                        "tool": getattr(action, "tool", None),
                        "tool_input": self._content(getattr(action, "tool_input", None)),
                    },
                )
            )

    def on_agent_finish(self, finish, *, run_id, parent_run_id=None, **kwargs) -> None:
        target = self._span(run_id) or self._span(parent_run_id)
        if target:
            target["events"].append(
                self._event(
                    "gen_ai.agent.finish",
                    {"output": self._content(getattr(finish, "return_values", None))},
                )
            )

    def on_retry(self, retry_state, *, run_id, **kwargs) -> None:
        span = self._span(run_id)
        if not span:
            return
        attempt = getattr(retry_state, "attempt_number", None)
        outcome = getattr(retry_state, "outcome", None)
        error = None
        if outcome is not None and getattr(outcome, "failed", False):
            try:
                error = self._error_body(outcome.exception())
            except Exception:  # noqa: BLE001
                error = {"type": "RetryError", "message": "retry attempt failed"}
        span["events"].append(
            self._event("atv.retry", {"attempt": attempt, "error": error})
        )

    def on_custom_event(self, name, data, *, run_id, **kwargs) -> None:
        span = self._span(run_id)
        if span:
            span["events"].append(
                self._event(
                    "atv.custom",
                    {"name": self._content(str(name)), "data": self._content(data)},
                )
            )

    # ---- error: on_*_end does NOT fire on exception; finalize span here ----
    def on_llm_error(self, error, *, run_id, **kwargs) -> None:
        span = self._span(run_id)
        response = kwargs.get("response")
        try:
            if span is not None and isinstance(response, LLMResult):
                self._record_response(span, response)
        finally:
            self._finish_span(run_id, status="error", error=self._error_body(error))

    def on_chain_error(self, error, *, run_id, **kwargs) -> None:
        self._finish_span(run_id, status="error", error=self._error_body(error))

    def on_tool_error(self, error, *, run_id, **kwargs) -> None:
        self._finish_span(run_id, status="error", error=self._error_body(error))

    def on_retriever_error(self, error, *, run_id, **kwargs) -> None:
        self._finish_span(run_id, status="error", error=self._error_body(error))

    def _error_body(self, error: BaseException | Any) -> dict[str, Any]:
        try:
            message = str(error) if self.capture_content else ""
        except Exception:  # noqa: BLE001
            message = "[unprintable error]"
        return {"type": type(error).__name__, "message": self._content(message)}
