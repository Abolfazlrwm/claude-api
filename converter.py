"""Zero-dependency Anthropic Messages API <-> OpenAI Chat Completions API converter.

Supports text, system prompts, images, tool_use / tool_result, non-streaming JSON,
and Server-Sent Events (SSE) streaming with accurate token usage extraction.
"""

from __future__ import annotations

import json
import uuid
from typing import Callable


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif "content" in block and isinstance(block["content"], str):
                    parts.append(block["content"])
        return "\n".join(p for p in parts if p)
    return ""


def anthropic_to_openai_request(payload: dict, target_model: str) -> dict:
    """Convert an Anthropic /v1/messages request body to OpenAI /v1/chat/completions."""
    oa_messages: list[dict] = []

    system = payload.get("system")
    if system:
        sys_text = _extract_text(system)
        if sys_text:
            oa_messages.append({"role": "system", "content": sys_text})

    for msg in payload.get("messages", []):
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if isinstance(content, str):
            oa_messages.append({"role": role, "content": content})
            continue

        if not isinstance(content, list):
            oa_messages.append({"role": role, "content": str(content)})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text", "")))
                elif btype == "tool_use":
                    args = block.get("input", {})
                    if not isinstance(args, str):
                        args = json.dumps(args, ensure_ascii=False)
                    tool_calls.append(
                        {
                            "id": block.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {
                                "name": block.get("name", ""),
                                "arguments": args,
                            },
                        }
                    )
            entry: dict = {"role": "assistant", "content": "\n".join(text_parts) if text_parts else None}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            if entry["content"] is None and not tool_calls:
                entry["content"] = ""
            oa_messages.append(entry)
        else:
            # User role: may contain text, image, and tool_result blocks
            user_parts: list[dict] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "tool_result":
                    # Flush any pending user parts before tool message? No, OpenAI expects tool messages
                    # immediately after assistant tool_calls, so append tool message directly.
                    result_content = block.get("content", "")
                    if isinstance(result_content, list):
                        result_content = _extract_text(result_content)
                    elif not isinstance(result_content, str):
                        result_content = json.dumps(result_content, ensure_ascii=False)
                    oa_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": result_content,
                        }
                    )
                elif btype == "text":
                    user_parts.append({"type": "text", "text": str(block.get("text", ""))})
                elif btype == "image":
                    source = block.get("source", {})
                    if source.get("type") == "base64":
                        media = source.get("media_type", "image/png")
                        data = source.get("data", "")
                        user_parts.append(
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{media};base64,{data}"},
                            }
                        )
            if user_parts:
                if all(p["type"] == "text" for p in user_parts):
                    oa_messages.append({"role": "user", "content": "\n".join(p["text"] for p in user_parts)})
                else:
                    oa_messages.append({"role": "user", "content": user_parts})

    oa_req: dict = {
        "model": target_model,
        "messages": oa_messages,
        "stream": bool(payload.get("stream", False)),
    }

    if oa_req["stream"]:
        oa_req["stream_options"] = {"include_usage": True}

    if "max_tokens" in payload and payload["max_tokens"] is not None:
        oa_req["max_tokens"] = payload["max_tokens"]
    if "temperature" in payload and payload["temperature"] is not None:
        oa_req["temperature"] = payload["temperature"]
    if "top_p" in payload and payload["top_p"] is not None:
        oa_req["top_p"] = payload["top_p"]
    if payload.get("stop_sequences"):
        oa_req["stop"] = payload["stop_sequences"]

    if payload.get("tools"):
        oa_tools = []
        for t in payload["tools"]:
            if not isinstance(t, dict) or not t.get("name"):
                continue
            oa_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
                    },
                }
            )
        if oa_tools:
            oa_req["tools"] = oa_tools

    tc = payload.get("tool_choice")
    if isinstance(tc, dict):
        tc_type = tc.get("type")
        if tc_type == "auto":
            oa_req["tool_choice"] = "auto"
        elif tc_type == "any":
            oa_req["tool_choice"] = "required"
        elif tc_type == "tool" and tc.get("name"):
            oa_req["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}

    return oa_req


def _map_finish_reason(reason: str | None) -> str:
    if reason == "tool_calls":
        return "tool_use"
    if reason == "length":
        return "max_tokens"
    if reason == "stop":
        return "end_turn"
    return "end_turn"


def openai_to_anthropic_response(oa_resp: dict, requested_model: str) -> tuple[dict, int, int]:
    """Convert non-streaming OpenAI response JSON to Anthropic Message JSON.
    Returns (anthropic_json, input_tokens, output_tokens).
    """
    choice = (oa_resp.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content_blocks: list[dict] = []

    text = message.get("content")
    if text:
        content_blocks.append({"type": "text", "text": text})

    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            parsed_args = {"raw": raw_args}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                "name": fn.get("name", ""),
                "input": parsed_args if isinstance(parsed_args, dict) else {"value": parsed_args},
            }
        )

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    usage = oa_resp.get("usage") or {}
    in_tok = int(usage.get("prompt_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or 0)

    anth = {
        "id": f"msg_{uuid.uuid4().hex[:16]}",
        "type": "message",
        "role": "assistant",
        "model": requested_model,
        "content": content_blocks,
        "stop_reason": _map_finish_reason(choice.get("finish_reason")),
        "stop_sequence": None,
        "usage": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
        },
    }
    return anth, in_tok, out_tok


def _sse_event(event_name: str, data: dict) -> bytes:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


def stream_openai_to_anthropic(
    resp,
    requested_model: str,
    write_fn: Callable[[bytes], None],
) -> tuple[int, int]:
    """Read OpenAI SSE lines from an http.client.HTTPResponse and emit Anthropic SSE events.
    Returns (input_tokens, output_tokens).
    """
    msg_id = f"msg_{uuid.uuid4().hex[:16]}"
    input_tokens = 0
    output_tokens = 0
    finish_reason = "end_turn"

    # Emit message_start immediately
    write_fn(
        _sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": requested_model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        )
    )

    next_block_index = 0
    text_block_index: int | None = None
    # Map OpenAI tool_call index -> Anthropic content block index
    tool_block_indices: dict[int, int] = {}
    open_blocks: set[int] = set()

    def close_block(idx: int) -> None:
        if idx in open_blocks:
            write_fn(_sse_event("content_block_stop", {"type": "content_block_stop", "index": idx}))
            open_blocks.remove(idx)

    while True:
        raw_line = resp.readline()
        if not raw_line:
            break
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line or not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            chunk = json.loads(data_str)
        except json.JSONDecodeError:
            continue

        usage = chunk.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                input_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                output_tokens = int(usage["completion_tokens"])

        choices = chunk.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        if choice.get("finish_reason"):
            finish_reason = _map_finish_reason(choice["finish_reason"])

        delta = choice.get("delta") or {}

        # Text delta
        text_delta = delta.get("content")
        if text_delta:
            if text_block_index is None:
                text_block_index = next_block_index
                next_block_index += 1
                open_blocks.add(text_block_index)
                write_fn(
                    _sse_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": text_block_index,
                            "content_block": {"type": "text", "text": ""},
                        },
                    )
                )
            write_fn(
                _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": text_block_index,
                        "delta": {"type": "text_delta", "text": text_delta},
                    },
                )
            )

        # Tool call deltas
        for tc in delta.get("tool_calls") or []:
            tc_idx = int(tc.get("index", 0))
            if tc_idx not in tool_block_indices:
                # Close text block if still open
                if text_block_index is not None:
                    close_block(text_block_index)
                block_idx = next_block_index
                next_block_index += 1
                tool_block_indices[tc_idx] = block_idx
                open_blocks.add(block_idx)
                fn = tc.get("function") or {}
                write_fn(
                    _sse_event(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": block_idx,
                            "content_block": {
                                "type": "tool_use",
                                "id": tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}",
                                "name": fn.get("name", ""),
                                "input": {},
                            },
                        },
                    )
                )
            fn = tc.get("function") or {}
            arg_chunk = fn.get("arguments")
            if arg_chunk:
                write_fn(
                    _sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": tool_block_indices[tc_idx],
                            "delta": {"type": "input_json_delta", "partial_json": arg_chunk},
                        },
                    )
                )

    for idx in sorted(list(open_blocks)):
        close_block(idx)

    write_fn(
        _sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": finish_reason, "stop_sequence": None},
                "usage": {"output_tokens": output_tokens},
            },
        )
    )
    write_fn(_sse_event("message_stop", {"type": "message_stop"}))
    return input_tokens, output_tokens


class AnthropicSSEUsageTracker:
    """Extracts input, cache_creation, cache_read, and output tokens from passthrough Anthropic SSE chunks."""

    def __init__(self) -> None:
        self.input_tokens = 0
        self.cache_creation_tokens = 0
        self.cache_read_tokens = 0
        self.output_tokens = 0
        self._buf = ""

    @property
    def total_input_tokens(self) -> int:
        return self.input_tokens + self.cache_creation_tokens + self.cache_read_tokens

    def _consume_usage(self, usage: dict) -> None:
        if not isinstance(usage, dict):
            return
        if usage.get("input_tokens") is not None:
            self.input_tokens = max(self.input_tokens, int(usage["input_tokens"]))
        if usage.get("cache_creation_input_tokens") is not None:
            self.cache_creation_tokens = max(self.cache_creation_tokens, int(usage["cache_creation_input_tokens"]))
        if usage.get("cache_read_input_tokens") is not None:
            self.cache_read_tokens = max(self.cache_read_tokens, int(usage["cache_read_input_tokens"]))
        if usage.get("output_tokens") is not None:
            self.output_tokens = max(self.output_tokens, int(usage["output_tokens"]))

    def feed(self, chunk: bytes) -> None:
        self._buf += chunk.decode("utf-8", errors="ignore")
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line = line.strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if not data_str or data_str == "[DONE]":
                continue
            try:
                ev = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue
            ev_type = ev.get("type")
            if ev_type == "message_start":
                self._consume_usage((ev.get("message") or {}).get("usage") or {})
            elif ev_type == "message_delta":
                self._consume_usage(ev.get("usage") or {})
