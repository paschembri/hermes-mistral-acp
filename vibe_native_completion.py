"""Opt-in structured completion on the already-authenticated Vibe ACP session.

Targets Mistral Vibe 3.1.2, whose inference runs in the Rust local harness
(``mistralai_vibe_local_harness``). The ``hermes/v1/complete`` extension runs one
tool-capable completion through the harness's Mistral adapter on the session's own
sign-in, without appending to the session history or running Vibe's agent loop.
"""
import json
from uuid import uuid4

METHOD = "hermes/v1/complete"


def file_result_for_model(raw):
    """Re-encode the read_file display gutter as range metadata, not file text."""
    if not isinstance(raw, str):
        return raw
    try:
        result = json.loads(raw)
    except ValueError:
        return raw
    if (not isinstance(result, dict) or result.get("error") or result.get("success") is False
            or type(result.get("total_lines")) is not int or not isinstance(result.get("content"), str)
            or "first_content_line" in result):
        return raw
    parsed = [line.partition("|") for line in result["content"].split("\n")]
    prefix = parsed[0][0]
    if not prefix.isascii() or not prefix.isdecimal() or len(prefix) > 12:
        return raw
    start = int(prefix)
    if start < 1 or any(number != str(i) or not sep for i, (number, sep, _) in enumerate(parsed, start)):
        return raw
    # This is only the provider's projection. Hermes retains the original
    # numbered result, pagination, truncation markers and all other fields.
    result["content"] = "\n".join(text for _, _, text in parsed)
    result["first_content_line"] = start
    return json.dumps(result, ensure_ascii=False)


def _text_block(text):
    return {"type": "text", "text": text}


def _tool_call_part(call):
    function = call.get("function") or {}
    raw = function.get("arguments")
    if not isinstance(raw, str):
        raw = "{}"
    try:
        arguments = {"type": "json", "raw": raw, "value": json.loads(raw)}
    except ValueError as exc:
        arguments = {"type": "invalid_json", "raw": raw, "error": str(exc)}
    return {"type": "tool_call", "id": call.get("id"), "name": function.get("name"),
            "arguments": arguments}


def prepare_messages(rows):
    """Project Hermes chat rows to harness ``RustMessage`` dicts.

    System/developer -> system, user -> user, assistant -> assistant (text,
    reasoning and tool-call parts), tool -> tool result message. The read_file
    display gutter is moved to ``first_content_line`` metadata for the model.
    """
    messages = []
    tool_names = {}
    for row in rows:
        role = row["role"]
        content = row.get("content")
        if role == "assistant":
            for call in row.get("tool_calls") or ():
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    tool_names[call["id"]] = (call.get("function") or {}).get("name")
        elif role == "tool" and tool_names.get(row.get("tool_call_id")) == "read_file":
            content = file_result_for_model(content)
        if isinstance(content, list):
            if any(not isinstance(p, dict) or p.get("type") != "text" for p in content):
                raise ValueError("Hermes native Vibe mode currently supports text messages only")
            content = "\n".join(p["text"] for p in content)
        if content is not None and not isinstance(content, str):
            raise ValueError("Invalid message content")
        if role in ("system", "developer"):
            if content:
                messages.append({"role": "system", "content": [_text_block(content)]})
        elif role == "user":
            messages.append({"role": "user", "content": [_text_block(content or "")]})
        elif role == "assistant":
            parts = []
            reasoning = row.get("reasoning_content") or row.get("reasoning")
            if reasoning:
                parts.append({"type": "reasoning", "content": [{"type": "text", "text": reasoning}]})
            if content:
                parts.append(_text_block(content))
            parts.extend(_tool_call_part(call) for call in row.get("tool_calls") or ())
            if parts:
                messages.append({"role": "assistant", "content": parts})
        elif role == "tool":
            blocks = [_text_block(content)] if content else []
            messages.append({
                "role": "tool",
                "tool_call_id": row.get("tool_call_id"),
                "name": tool_names.get(row.get("tool_call_id")) or row.get("name"),
                "outcome": "success",
                "content": blocks,
            })
        else:
            raise ValueError(f"Unsupported role {role!r}")
    return messages


def prepare_tools(rows):
    """Project Hermes tool rows to harness ``RustToolDefinition`` dicts."""
    tools = []
    for row in rows:
        function = row.get("function") or {}
        name = function.get("name")
        description = function.get("description") or ""
        if name == "read_file":
            description += (
                " When first_content_line is present, the content field has no display gutter;"
                " use first_content_line as its starting line number. Otherwise, the LINE_NUM|"
                " prefix is metadata, not part of the file; omit it when returning the contents."
            )
        tools.append({"name": name, "description": description,
                      "parameters": function.get("parameters") or {}})
    return tools


def select_tool_defs(tools, tool_choice):
    """Apply Hermes' tool_choice to the harness tool list.

    The Mistral adapter sends ``parallel_tool_calls`` and no ``tool_choice`` field,
    so a forced call is approximated: ``none`` drops the tools, a specific function
    name narrows to that tool, anything else keeps the full list (auto).
    """
    if tool_choice in (None, "auto", "required", "any"):
        return tools
    if tool_choice == "none":
        return []
    if isinstance(tool_choice, dict):
        name = (tool_choice.get("function") or {}).get("name")
        return [t for t in tools if t["name"] == name]
    raise ValueError("Unsupported tool choice")


_ORCHESTRATOR = None


async def _default_orchestrator():
    global _ORCHESTRATOR
    if _ORCHESTRATOR is None:
        from vibe.core.config.default_orchestrator import build_default_orchestrator
        _ORCHESTRATOR = await build_default_orchestrator()
    return _ORCHESTRATOR


async def _resolve_session_runtime(agent, session_id, requested_model):
    """Return (session, provider, model_config, credential_snapshot) for a completion.

    The model comes from the session's live config view (so a session-scoped pick via
    ``session/set_config_option`` is honored); the provider and its sign-in credential
    come from the process-wide orchestrator and platform credential factory.
    """
    from mistralai_vibe_local_harness.vibe import ProviderAuthRequired
    from vibe.app_server._provider_credentials import ProviderCredentialService
    from vibe.core.config import DEFAULT_MISTRAL_API_ENV_KEY

    session = agent._get_session(session_id)
    view = session.app_server.resources.config.current
    active = view.active_model
    if requested_model not in (None, active.alias):
        raise ValueError("Vibe runtime did not activate the requested model")

    orchestrator = await _default_orchestrator()
    schema = orchestrator.config
    model = schema.models.get(active.alias) or schema.get_active_model()
    provider = schema.get_provider_for_model(model)
    if provider.name != "mistral" or provider.api_key_env_var != DEFAULT_MISTRAL_API_ENV_KEY:
        raise ValueError("Hermes native completion requires Vibe's standard Mistral sign-in")

    process = agent._harness_host._process
    service = ProviderCredentialService(
        orchestrator, credentials=None,
        platform_credentials=process.credentials if process is not None else None,
        select_provider=lambda cfg, p=provider: p,
    )
    snapshot = await service.resolve()
    if isinstance(snapshot, ProviderAuthRequired):
        raise ValueError(snapshot.message or "Vibe has no credential for the Mistral provider")
    return session, provider, model, snapshot, schema


def install(agent_class):
    from acp.schema import AgentMessageChunk, AgentThoughtChunk, TextContentBlock
    from mistralai_vibe_local_harness.protocol import (
        RustCompletionResultToolCallPart,
        RustMessage,
        RustReasoningPart,
        RustReasoningTextContent,
        RustTextContentBlock,
        RustToolDefinition,
    )
    from mistralai_vibe_local_harness.vibe import LocalModelRoute, LocalRuntimeAdapterConfig
    from mistralai_vibe_local_harness.vibe.adapters.mistral import execute_mistral_completion
    from pydantic import TypeAdapter
    from vibe.acp.exceptions import InvalidRequestError
    from vibe.core.tools.mcp.registry import MCPRegistry

    original_extension = getattr(agent_class, "ext_method", None)
    message_adapter = TypeAdapter(RustMessage)

    async def extension(self, method, params):
        if method != METHOD:
            if original_extension is None:
                from acp import RequestError
                raise RequestError.method_not_found(f"_{method}")
            return await original_extension(self, method, params)
        try:
            messages = [message_adapter.validate_python(m) for m in prepare_messages(params["messages"])]
            tool_dicts = select_tool_defs(prepare_tools(params.get("tools") or []), params.get("toolChoice"))
            tools = [RustToolDefinition.model_validate(t) for t in tool_dicts]
        except (KeyError, TypeError, ValueError) as exc:
            raise InvalidRequestError(str(exc)) from exc

        requested = params.get("model")
        try:
            session, provider, model, credential, schema = await _resolve_session_runtime(
                self, params.get("sessionId"), requested)
        except ValueError as exc:
            raise InvalidRequestError(str(exc)) from exc

        route = LocalModelRoute(
            model=model.name,
            temperature=(params.get("temperature") if params.get("temperature") is not None
                         else model.temperature),
            top_p=model.top_p,
            thinking=model.thinking,
            max_output_tokens=model.max_output_tokens,
        )
        config = LocalRuntimeAdapterConfig(
            provider=provider.name,
            backend=str(provider.backend),
            api_style=provider.api_style,
            base_url=provider.api_base,
            max_tokens=params.get("maxTokens"),
            reasoning_field_name=provider.reasoning_field_name,
            emits_finish_reason=provider.emits_finish_reason,
            extra_headers=dict(provider.extra_headers),
            project_id=provider.project_id,
            region=provider.region,
            timeout_s=schema.api_timeout,
            stream_idle_timeout_s=schema.api_stream_idle_timeout or None,
            retry_max_elapsed_time_s=schema.api_retry_max_elapsed_time,
            enable_system_trust_store=schema.enable_system_trust_store,
        )

        message_id = str(uuid4())

        async def on_delta(delta):
            if delta.text:
                await self.client.session_update(session_id=session.id, update=AgentMessageChunk(
                    session_update="agent_message_chunk", message_id=message_id,
                    content=TextContentBlock(type="text", text=delta.text),
                ))
            elif delta.reasoning:
                # Forward the model's own reasoning so the client can show progress.
                await self.client.session_update(session_id=session.id, update=AgentThoughtChunk(
                    session_update="agent_thought_chunk", message_id=message_id,
                    content=TextContentBlock(type="text", text=delta.reasoning),
                ))
            # A bare tool-call chunk carries no visible text; the call arrives in the result.

        result = await execute_mistral_completion(
            messages, tools, config, credential, route,
            stream=bool(params.get("stream")),
            on_delta=on_delta if params.get("stream") else None,
        )

        text = "".join(p.text for p in result.parts if isinstance(p, RustTextContentBlock))
        reasoning = "".join(
            item.text for p in result.parts if isinstance(p, RustReasoningPart)
            for item in p.content if isinstance(item, RustReasoningTextContent)
        )
        calls = [{"id": p.id, "function": {"name": p.name, "arguments": p.arguments_json}}
                 for p in result.parts if isinstance(p, RustCompletionResultToolCallPart)]
        usage = result.usage
        return {
            "message": {
                "content": text or None,
                "reasoning_content": reasoning or None,
                "tool_calls": calls or None,
            },
            "model": model.alias,
            "usage": {
                "prompt_tokens": usage.input_tokens,
                "completion_tokens": usage.output_tokens,
                "cached_tokens": usage.cached_input_tokens,
            },
            "finishReason": result.finish_reason,
        }

    async def reject_prompt(self, *args, **kwargs):
        raise InvalidRequestError("The Vibe agent loop is disabled: Hermes owns the tool loop")

    async def no_vibe_mcp_tools(self, *args, **kwargs):
        # Discovery can start a configured stdio server even without a tool call.
        # All MCP processes and tools for this chat belong to Hermes instead.
        return {}

    MCPRegistry.get_tools_async = no_vibe_mcp_tools
    agent_class.ext_method = extension
    agent_class.prompt = reject_prompt
