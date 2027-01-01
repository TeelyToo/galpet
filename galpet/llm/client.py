"""DeepSeek / Gemini 文本调用。

使用标准库 http.client（Keep-Alive 连接复用 + SSE 流式读取）与 urllib（系统代理回退），
零第三方 SDK 依赖。
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from galpet.config import LLMSettings
from galpet.core.trace import TRACE

log = logging.getLogger(__name__)


class _KeepAlivePool:
    """基于标准库 http.client 的轻量 Keep-Alive 连接池，省去同源重复 TCP/TLS 握手。"""

    def __init__(self, max_per_host: int = 4, idle_ttl: float = 55.0) -> None:
        self._max_per_host = max_per_host
        self._idle_ttl = idle_ttl
        self._lock = threading.Lock()
        self._idle: dict[tuple[str, str, int], list[tuple[http.client.HTTPConnection, float]]] = {}
        self._ssl_ctx = ssl.create_default_context()

    @staticmethod
    def _has_proxy(scheme: str, host: str) -> bool:
        if host in {"127.0.0.1", "localhost", "::1"}:
            return False
        proxies = urllib.request.getproxies()
        if not proxies:
            return False
        if scheme not in proxies and "all" not in proxies:
            return False
        return not urllib.request.proxy_bypass(host)

    @classmethod
    def parse_direct(cls, url: str) -> tuple[str, str, int, str] | None:
        parsed = urllib.parse.urlparse(url)
        scheme = parsed.scheme.lower()
        host = parsed.hostname or ""
        if scheme not in {"http", "https"} or not host:
            return None
        if cls._has_proxy(scheme, host):
            return None
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        return scheme, host, port, path

    def _new_conn(self, scheme: str, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
        if scheme == "https":
            return http.client.HTTPSConnection(host, port, timeout=timeout, context=self._ssl_ctx)
        return http.client.HTTPConnection(host, port, timeout=timeout)

    def acquire(self, scheme: str, host: str, port: int, timeout: float) -> tuple[http.client.HTTPConnection, bool]:
        key = (scheme, host, port)
        now = time.monotonic()
        with self._lock:
            bucket = self._idle.get(key)
            while bucket:
                conn, ts = bucket.pop()
                if now - ts <= self._idle_ttl and conn.sock is not None:
                    conn.timeout = timeout
                    try:
                        conn.sock.settimeout(timeout)
                        return conn, True
                    except OSError:
                        pass
                self._safe_close(conn)
        return self._new_conn(scheme, host, port, timeout), False

    def release(self, scheme: str, host: str, port: int, conn: http.client.HTTPConnection) -> None:
        if conn.sock is None:
            self._safe_close(conn)
            return
        key = (scheme, host, port)
        now = time.monotonic()
        with self._lock:
            bucket = self._idle.setdefault(key, [])
            # 丢弃超时连接，防止池内残留死句柄。
            alive = []
            for old, ts in bucket:
                if now - ts <= self._idle_ttl and old.sock is not None:
                    alive.append((old, ts))
                else:
                    self._safe_close(old)
            if len(alive) >= self._max_per_host:
                self._safe_close(conn)
            else:
                alive.append((conn, now))
            self._idle[key] = alive

    @staticmethod
    def _safe_close(conn: http.client.HTTPConnection) -> None:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass

    def open_post(
        self, scheme: str, host: str, port: int, path: str,
        body: bytes, headers: dict[str, str], timeout: float,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        req_headers = {"Connection": "keep-alive", "Content-Type": "application/json", **headers}
        conn, reused = self.acquire(scheme, host, port, timeout)
        try:
            conn.request("POST", path, body=body, headers=req_headers)
            resp = conn.getresponse()
            return conn, resp
        except (http.client.HTTPException, ConnectionResetError, BrokenPipeError, OSError):
            self._safe_close(conn)
            if not reused:
                raise
            # 复用的空闲连接被服务端回收时，透明重连一次。
            conn = self._new_conn(scheme, host, port, timeout)
            try:
                conn.request("POST", path, body=body, headers=req_headers)
                resp = conn.getresponse()
                return conn, resp
            except Exception:
                self._safe_close(conn)
                raise


_HTTP_POOL = _KeepAlivePool()


class LLMError(RuntimeError):
    """模型调用失败；调用方决定是降级还是跳过。"""


class LLMContextLengthError(LLMError):
    """输入与预留输出超过模型窗口；调用方可缩小完整资料批次后重试。"""


class LLMTimeoutError(LLMError):
    """等待模型响应超时，未收到可提交的结果。"""


def _is_context_length_error(detail: str) -> bool:
    try:
        detail = json.dumps(json.loads(detail), ensure_ascii=False)
    except json.JSONDecodeError:
        # 部分中转返回纯文本错误，仍按原始信息识别。
        detail = str(detail)
    return bool(re.search(
        r"context[_ ](?:length|window)[_ ]exceeded|prompt_too_long|"
        r"maximum context length|context (?:length|window).{0,80}(?:exceed|limit|too long)|"
        r"(?:prompt|input).{0,60}(?:too long|exceeds? .{0,45}(?:token|limit))|"
        r"上下文.{0,20}(?:过长|超出|超过)|输入.{0,20}(?:超过.{0,10}(?:限制|上限)|过长)",
        detail, re.IGNORECASE | re.DOTALL,
    ))


_DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_JSON_MODE_RULE = (
    "\n请输出一个完整的 JSON 对象，遵循任务中给出的字段和 JSON 样例。"
    "不要代码块或解释，不要只返回空白。"
)


def _is_gemini_thinking_config_error(exc: BaseException) -> bool:
    msg = str(exc)
    if "LLM HTTP 400" not in msg:
        return False
    return bool(re.search(
        r"thinking[_ ]?(?:config|budget|level)|thought", msg, re.IGNORECASE,
    ))


def _gemini_thinking_config(model: str, no_think: bool) -> dict[str, Any] | None:
    """将统一的 disable_thinking 映射到各代 Gemini 官方 thinkingConfig 参数。"""
    if not no_think:
        return None
    lower = model.strip().lower()
    if lower.startswith("models/"):
        lower = lower[7:]
    if "gemini-2.5" in lower:
        # 2.5 Pro 最低 thinkingBudget 为 128，2.5 Flash / Flash-Lite 可设为 0 关闭思考。
        return {"thinkingBudget": 128 if "pro" in lower else 0}
    if re.search(r"gemini-[3-9]", lower):
        return {"thinkingLevel": "low" if "pro" in lower else "minimal"}
    return None


def _gemini_tools(tools: list[dict] | None) -> list[dict[str, Any]]:
    """将 OpenAI tools 列表转为 Gemini v1beta functionDeclarations（使用标准 JSON Schema）。"""
    if not tools:
        return []
    declarations: list[dict[str, Any]] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if item.get("type") == "function" else item
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        decl: dict[str, Any] = {"name": str(fn["name"])}
        if fn.get("description"):
            decl["description"] = str(fn["description"])
        params = fn.get("parameters")
        if isinstance(params, dict) and params:
            decl["parametersJsonSchema"] = params
        declarations.append(decl)
    return [{"functionDeclarations": declarations}] if declarations else []


def _gemini_messages(
    messages: list[dict], *, json_mode: bool = False,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """将 OpenAI 风格多轮消息（含 tool_calls / tool / thought_signature）转为 Gemini REST 格式。"""
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    # director 写回 role="tool" 时只带 tool_call_id，不带 name；在此建立反查表。
    call_meta: dict[str, tuple[str, str | None]] = {}

    def append_turn(role: str, parts: list[dict[str, Any]]) -> None:
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": parts})

    for msg in messages:
        role = str(msg.get("role") or "")
        content = msg.get("content")
        if role in {"system", "developer"}:
            if isinstance(content, str) and content.strip():
                system_parts.append(content)
            continue

        if role == "user":
            text = "" if content is None else str(content)
            append_turn("user", [{"text": text}])
            continue

        if role == "assistant":
            parts: list[dict[str, Any]] = []
            text = "" if content is None else str(content)
            calls = msg.get("tool_calls") or []
            if text:
                text_part: dict[str, Any] = {"text": text}
                if msg.get("thought_signature") and not calls:
                    text_part["thoughtSignature"] = msg["thought_signature"]
                parts.append(text_part)
            for idx, tc in enumerate(calls):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                name = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    args = raw_args
                elif isinstance(raw_args, str) and raw_args.strip():
                    try:
                        parsed = json.loads(raw_args)
                        args = parsed if isinstance(parsed, dict) else {}
                    except json.JSONDecodeError:
                        args = {}
                else:
                    args = {}
                call_id = str(tc.get("id") or f"gemini_call_{idx}")
                gemini_id = tc.get("_gemini_id")
                gemini_id_str = str(gemini_id) if gemini_id else None
                call_meta[call_id] = (name, gemini_id_str)
                fc: dict[str, Any] = {"name": name, "args": args}
                if gemini_id_str:
                    fc["id"] = gemini_id_str
                part: dict[str, Any] = {"functionCall": fc}
                if tc.get("thought_signature"):
                    part["thoughtSignature"] = tc["thought_signature"]
                parts.append(part)
            if not parts:
                parts.append({"text": ""})
            append_turn("model", parts)
            continue

        if role == "tool":
            call_id = str(msg.get("tool_call_id") or "")
            meta_name, gemini_id_str = call_meta.get(call_id, ("", None))
            name = str(msg.get("name") or meta_name or "tool")
            raw_content = "" if content is None else str(content)
            resp_obj: dict[str, Any]
            if raw_content.strip():
                try:
                    parsed = json.loads(raw_content)
                    resp_obj = parsed if isinstance(parsed, dict) else {"result": parsed}
                except json.JSONDecodeError:
                    resp_obj = {"result": raw_content}
            else:
                resp_obj = {"result": ""}
            fr: dict[str, Any] = {"name": name, "response": resp_obj}
            if gemini_id_str:
                fr["id"] = gemini_id_str
            # 连续的 role="tool" 自动合并到同一个 user 轮次，符合 Gemini 并行函数响应规范。
            append_turn("user", [{"functionResponse": fr}])

    if json_mode:
        system_parts.append(_JSON_MODE_RULE.strip())
    system_instruction = (
        {"parts": [{"text": "\n\n".join(system_parts)}]}
        if system_parts else None
    )
    if not contents:
        contents = [{"role": "user", "parts": [{"text": ""}]}]
    return system_instruction, contents


def _gemini_parse_parts(
    parts: list[Any], *, call_seq_start: int = 0,
) -> tuple[list[str], list[str], list[dict[str, Any]], str | None]:
    """解析 Gemini candidate.content.parts，区分正文、思考摘要、函数调用与 thoughtSignature。"""
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    text_thought_sig: str | None = None
    seq = call_seq_start

    for part in parts:
        if not isinstance(part, dict):
            continue
        sig = part.get("thoughtSignature")
        if part.get("thought") is True:
            t = part.get("text")
            if isinstance(t, str) and t:
                reasoning_chunks.append(t)
            continue
        if "functionCall" in part and isinstance(part["functionCall"], dict):
            fc = part["functionCall"]
            name = str(fc.get("name") or "")
            raw_args = fc.get("args")
            args_json = json.dumps(
                raw_args if isinstance(raw_args, dict) else {}, ensure_ascii=False,
            )
            gemini_id = fc.get("id")
            call_id = str(gemini_id) if gemini_id else f"gemini_call_{seq}"
            seq += 1
            tc: dict[str, Any] = {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args_json},
            }
            if gemini_id:
                tc["_gemini_id"] = str(gemini_id)
            if isinstance(sig, str) and sig:
                tc["thought_signature"] = sig
            tool_calls.append(tc)
            continue
        t = part.get("text")
        if isinstance(t, str) and t:
            content_chunks.append(t)
        if isinstance(sig, str) and sig:
            text_thought_sig = sig

    return content_chunks, reasoning_chunks, tool_calls, text_thought_sig


def estimate_tokens(text: str) -> int:
    # 无供应商 tokenizer 时使用保守估算；中日文、标点和 emoji 不按英文折算。
    non_ascii = sum(not ch.isascii() for ch in text)
    return max(1, non_ascii * 2 + (len(text) - non_ascii + 2) // 3)


def fit_tokens(text: str, budget: int) -> str:
    if budget <= 0:
        return ""
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if estimate_tokens(text[:mid]) <= budget:
            low = mid
        else:
            high = mid - 1
    return text[:low]


def _history_excerpt(text: str) -> str:
    """超窗时使用本地摘录，保留首尾线索；不再次调用已经超窗的模型。"""
    budget = estimate_tokens(text) // 2
    marker = "\n（部分历史已省略，可按需查记忆）\n"
    if budget <= estimate_tokens(marker) + 32:
        return text
    available = budget - estimate_tokens(marker)
    head = fit_tokens(text, available // 3)
    # 反转仅用于寻找满足预算的后缀，不改变最终文本顺序。
    tail = fit_tokens(text[::-1], available * 2 // 3)[::-1]
    return head + marker + tail


def _compact_prompt(text: str) -> str:
    # 仅缩减回复提示词中明确的历史资料区；玩家问题、当前台词、推进约束保持原样。
    # 整理任务的 JSON 和【新增台词】不可裁剪，否则会错误推进整理游标。
    if "\n【新增台词】\n" in text:
        return text
    history_sections = {
        "陪伴记忆", "记忆目录", "剧情记忆", "角色档案", "关联事实", "联想片段",
        "未验证预测", "你之前说过", "最近原文", "简略记忆", "最近", "工具补充",
    }
    parts = re.split(r"(?m)^【([^】\n]+)】", text)
    for index in range(1, len(parts), 2):
        if parts[index] in history_sections:
            parts[index + 1] = _history_excerpt(parts[index + 1])
    return parts[0] + "".join(
        f"【{parts[index]}】{parts[index + 1]}" for index in range(1, len(parts), 2)
    )


def _compact_messages(messages: list[dict]) -> list[dict]:
    latest_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    result = []
    for index, message in enumerate(messages):
        item = dict(message)
        content = item.get("content")
        if isinstance(content, str) and item.get("role") not in {"system", "developer"}:
            if index < latest_user or item.get("role") == "tool":
                item["content"] = _history_excerpt(content)
            elif index == latest_user:
                item["content"] = _compact_prompt(content)
        # 保留 assistant.tool_calls 与 tool_call_id 的完整配对，不裁剪函数参数。
        result.append(item)
    return result


def extract_json(text: str) -> dict:
    """解析模型返回的 JSON；容忍 Markdown 代码块和前后废话。

    模型偶尔会在 JSON 前后写解释，或在对象后面跟第二段内容；这里按大括号
    配对截取第一个完整对象，而不是简单地从第一个 ``{`` 猜到最后一个 ``}``。
    """
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        candidate = _first_json_object(text)
        if candidate is None:
            raise LLMError("model response is not JSON") from None
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            # 有些模型会在最后一个字段后多写一个逗号；这属于可修复的格式错误。
            repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                data = json.loads(repaired)
            except json.JSONDecodeError as exc:
                raise LLMError(f"invalid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("model response JSON must be an object")
    return data


def _first_json_object(text: str) -> str | None:
    """返回第一个大括号配对完整的 JSON 对象；没有完整对象时返回 None。

    只从第一个 ``{`` 开始配对，不继续扫描后面的嵌套对象：外层 JSON 被截断时，
    里面的 prediction 对象可能是完整的，但那不是一句可用的回复。
    """
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start:index + 1]
    return None


@dataclass(frozen=True)
class LLMClient:
    provider: str
    model: str
    api_key: str = field(repr=False)
    base_url: str = "https://api.deepseek.com/v1"
    temperature: float = 0.8
    max_tokens: int = 8192
    timeout: float = 45.0
    output_retry_max_tokens: int = 8192
    disable_thinking: bool = False

    @classmethod
    def from_config(cls, cfg: LLMSettings) -> "LLMClient | None":
        provider = cfg.provider.lower()
        if provider == "gemini":
            text_model = cfg.text_model.strip()
            gemini_model = cfg.gemini_model.strip()
            model = (
                text_model
                if text_model and (text_model.lower().startswith("gemini") or not gemini_model)
                else gemini_model
            )
        else:
            model = cfg.text_model.strip()
        key = cfg.api_key.strip()
        if not key and cfg.api_key_env:
            key = os.environ.get(cfg.api_key_env, "").strip()
        if not key or not model or (provider != "gemini" and not cfg.base_url):
            return None
        return cls(
            provider=provider,
            model=model,
            api_key=key,
            base_url=cfg.base_url,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout=cfg.timeout_seconds,
            disable_thinking=cfg.disable_thinking,
        )

    def chat(
        self,
        system: str,
        user: str,
        *,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
        disable_thinking: bool | None = None,
    ) -> str:
        if self.provider == "gemini":
            message = self._gemini_chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                json_mode=json_mode, max_tokens=max_tokens, temperature=temperature,
                disable_thinking=disable_thinking,
            )
            return str(message.get("content") or "")
        if self.provider in {"deepseek", "openai"}:
            return self._openai_compatible(
                system, user, json_mode, max_tokens, temperature,
                disable_thinking=disable_thinking,
            )
        raise LLMError(f"unsupported LLM provider: {self.provider}")

    def chat_messages(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
        disable_thinking: bool | None = None,
    ) -> dict:
        """返回统一 OpenAI 格式的 assistant message；DeepSeek/OpenAI 与 Gemini 均支持 tool_calls。"""
        if self.provider == "gemini":
            return self._gemini_chat(
                messages, tools=tools, json_mode=json_mode,
                max_tokens=max_tokens, temperature=temperature,
                disable_thinking=disable_thinking,
            )

        return self._openai_chat(
            messages, tools=tools, json_mode=json_mode,
            max_tokens=max_tokens, temperature=temperature,
            disable_thinking=disable_thinking,
        )

    def _openai_chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
        disable_thinking: bool | None = None,
    ) -> dict:
        """OpenAI 兼容调用，并在思考模型耗尽预算时自动加大 max_tokens 重试。

        deepseek-flash 的 reasoning token 也计入 max_tokens；预算太小时
        content 会变成空串或半截 JSON。这里识别 finish_reason=length 和空
        content，把预算放大后重试，避免上层把“思考没写完”当成模型故障。
        """
        budget = max(64, int(self.max_tokens if max_tokens is None else max_tokens))
        if json_mode:
            # 调用方提供业务字段样例；底层保证所有 JSON 请求都有明确的格式指令。
            messages = [dict(m) for m in messages]
            rule = ('\n请输出一个完整的 JSON 对象，遵循任务中给出的字段和 JSON 样例。'
                    '不要代码块或解释，不要只返回空白。')
            system_index = next((i for i, m in enumerate(messages) if m.get("role") == "system"), None)
            if system_index is None:
                messages.insert(0, {"role": "system", "content": rule})
            else:
                messages[system_index]["content"] = (messages[system_index].get("content") or "") + rule
        url = self.base_url.rstrip("/") + "/chat/completions"
        message: dict = {}
        output_retries = context_retries = 0
        while True:
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": budget,
                "stream": False,
            }
            no_think = self.disable_thinking if disable_thinking is None else bool(disable_thinking)
            if self.provider == "deepseek" and no_think:
                payload["thinking"] = {"type": "disabled"}
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                data = self._post_json(url, payload, {"Authorization": f"Bearer {self.api_key}"})
            except LLMContextLengthError:
                compacted = _compact_messages(messages)
                before = estimate_tokens(json.dumps(messages, ensure_ascii=False))
                after = estimate_tokens(json.dumps(compacted, ensure_ascii=False))
                if context_retries >= 2 or after >= before:
                    raise
                log.warning("模型上下文过长，压缩历史后重试：估算输入 %d -> %d tokens", before, after)
                messages = compacted
                context_retries += 1
                continue
            usage = data.get("usage")
            if isinstance(usage, dict):
                TRACE.emit(
                    "llm_usage", provider=self.provider, model=self.model,
                    prompt_tokens=usage.get("prompt_tokens"),
                    completion_tokens=usage.get("completion_tokens"),
                    total_tokens=usage.get("total_tokens"),
                    cached_tokens=(
                        usage.get("prompt_cache_hit_tokens")
                        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                    ),
                )
            try:
                choice = data["choices"][0]
                message = choice["message"]
                finish_reason = choice.get("finish_reason")
            except (KeyError, IndexError, TypeError) as exc:
                raise LLMError("unexpected chat completion response") from exc
            if not isinstance(message, dict):
                raise LLMError("unexpected chat completion message")
            content = message.get("content")
            has_calls = bool(message.get("tool_calls"))
            empty = not isinstance(content, str) or not content.strip()
            truncated = finish_reason == "length"
            # 空 content 只重试一次；截断则最多重试两次，尽量把完整 JSON 拿回来。
            retry = truncated or (not has_calls and empty and output_retries == 0)
            if not retry or output_retries >= 2:
                if has_calls and truncated:
                    raise LLMError(f"工具调用输出被截断（max_tokens={budget}），不执行不完整调用")
                if json_mode and not has_calls and (empty or truncated):
                    raise LLMError("JSON 输出为空（已重试）" if empty else
                                   f"JSON 输出被截断（max_tokens={budget}），输出预算不足")
                return message
            new_budget = max(budget, min(self.output_retry_max_tokens, max(budget * 3, budget + 256)))
            if new_budget <= budget:
                if truncated:
                    if has_calls:
                        raise LLMError(f"工具调用输出被截断（max_tokens={budget}），不执行不完整调用")
                    if json_mode:
                        raise LLMError(f"JSON 输出被截断（max_tokens={budget}），输出预算不足")
                    return message
                # JSON Output 可能返回全空格，即使已到预算上限也必须重试一次。
                log.warning("模型输出为空，保持 max_tokens=%d 重试", budget)
            else:
                log.warning(
                    "模型输出%s，扩大 max_tokens 重试：%d -> %d",
                    "被截断" if truncated else "为空", budget, new_budget,
                )
            budget = new_budget
            output_retries += 1

    def _openai_compatible(
        self, system, user, json_mode, max_tokens, temperature,
        *, disable_thinking: bool | None = None,
    ) -> str:
        message = self._openai_chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            json_mode=json_mode, max_tokens=max_tokens, temperature=temperature,
            disable_thinking=disable_thinking,
        )
        return str(message.get("content") or "")

    def _gemini_base_url(self) -> str:
        raw = self.base_url.strip()
        if not raw:
            return _DEFAULT_GEMINI_BASE_URL
        parsed = urllib.parse.urlparse(raw)
        # 切换 provider="gemini" 时如果还留着 DeepSeek 默认地址，自动回落到官方 Gemini 端点。
        if (parsed.hostname or "").lower() == "api.deepseek.com":
            return _DEFAULT_GEMINI_BASE_URL
        cleaned = raw.rstrip("/")
        if not parsed.path or parsed.path == "/":
            return cleaned + "/v1beta"
        return cleaned

    def _gemini_url(self, method: str) -> str:
        model = self.model.strip()
        if model.startswith("models/"):
            model = model[7:]
        encoded = urllib.parse.quote(model, safe="-._")
        return f"{self._gemini_base_url()}/models/{encoded}:{method}"

    def _emit_gemini_usage(self, usage: dict[str, Any] | None) -> None:
        if not isinstance(usage, dict):
            return
        candidates = usage.get("candidatesTokenCount")
        thoughts = usage.get("thoughtsTokenCount")
        if isinstance(candidates, int) and isinstance(thoughts, int):
            completion = candidates + thoughts
        else:
            completion = candidates
        TRACE.emit(
            "llm_usage", provider=self.provider, model=self.model,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=completion,
            total_tokens=usage.get("totalTokenCount"),
            cached_tokens=usage.get("cachedContentTokenCount"),
            thoughts_tokens=thoughts,
        )

    def _gemini_build_payload(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None,
        json_mode: bool,
        budget: int,
        temperature: float | None,
        thinking_cfg: dict[str, Any] | None,
    ) -> dict[str, Any]:
        # Gemini REST API 不允许 tools 与 responseMimeType="application/json" 同时出现。
        use_json_mime = bool(json_mode and not tools)
        system_instruction, contents = _gemini_messages(messages, json_mode=use_json_mime)
        gen_cfg: dict[str, Any] = {
            "temperature": self.temperature if temperature is None else temperature,
            "maxOutputTokens": budget,
        }
        if use_json_mime:
            gen_cfg["responseMimeType"] = "application/json"
        if thinking_cfg:
            gen_cfg["thinkingConfig"] = thinking_cfg
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_instruction is not None:
            payload["systemInstruction"] = system_instruction
        gemini_tools = _gemini_tools(tools)
        if gemini_tools:
            payload["tools"] = gemini_tools
            payload["toolConfig"] = {"functionCallingConfig": {"mode": "AUTO"}}
        return payload

    def _gemini_chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
        disable_thinking: bool | None = None,
    ) -> dict:
        """原生 Gemini REST generateContent 调用，支持多轮对话、工具调用、thoughtSignature 与预算重试。"""
        budget = max(64, int(self.max_tokens if max_tokens is None else max_tokens))
        no_think = self.disable_thinking if disable_thinking is None else bool(disable_thinking)
        thinking_cfg = _gemini_thinking_config(self.model, no_think)
        prepared = [dict(m) for m in messages]
        url = self._gemini_url("generateContent")
        headers = {"x-goog-api-key": self.api_key}
        output_retries = context_retries = 0
        while True:
            payload = self._gemini_build_payload(
                prepared, tools=tools, json_mode=json_mode,
                budget=budget, temperature=temperature, thinking_cfg=thinking_cfg,
            )
            try:
                data = self._post_json(url, payload, headers)
            except LLMContextLengthError:
                compacted = _compact_messages(prepared)
                before = estimate_tokens(json.dumps(prepared, ensure_ascii=False))
                after = estimate_tokens(json.dumps(compacted, ensure_ascii=False))
                if context_retries >= 2 or after >= before:
                    raise
                log.warning("Gemini 上下文过长，压缩历史后重试：估算输入 %d -> %d tokens", before, after)
                prepared = compacted
                context_retries += 1
                continue
            except LLMError as exc:
                if thinking_cfg and _is_gemini_thinking_config_error(exc):
                    log.warning("Gemini 模型 %s 不支持 thinkingConfig=%s，已自动移除并重试",
                                self.model, thinking_cfg)
                    thinking_cfg = None
                    continue
                raise

            self._emit_gemini_usage(data.get("usageMetadata"))
            candidates = data.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                block = (data.get("promptFeedback") or {}).get("blockReason")
                if block:
                    raise LLMError(f"Gemini 响应被拦截：{block}")
                if output_retries == 0:
                    log.warning("Gemini 返回空候选，重试一次")
                    output_retries += 1
                    continue
                raise LLMError("unexpected Gemini response")

            cand = candidates[0] if isinstance(candidates[0], dict) else {}
            finish_reason = cand.get("finishReason")
            raw_parts = (cand.get("content") or {}).get("parts") or []
            if not isinstance(raw_parts, list):
                raw_parts = []
            content_chunks, reasoning_chunks, tool_calls, text_sig = _gemini_parse_parts(raw_parts)
            content = "".join(content_chunks)
            message: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning_chunks:
                message["reasoning_content"] = "".join(reasoning_chunks)
            if tool_calls:
                message["tool_calls"] = tool_calls
            if text_sig:
                message["thought_signature"] = text_sig

            has_calls = bool(tool_calls)
            empty = not content.strip()
            truncated = finish_reason == "MAX_TOKENS"
            retry = truncated or (not has_calls and empty and output_retries == 0)
            if not retry or output_retries >= 2:
                if has_calls and truncated:
                    raise LLMError(f"工具调用输出被截断（max_tokens={budget}），不执行不完整调用")
                if json_mode and not has_calls and (empty or truncated):
                    raise LLMError("JSON 输出为空（已重试）" if empty else
                                   f"JSON 输出被截断（max_tokens={budget}），输出预算不足")
                return message

            new_budget = max(budget, min(self.output_retry_max_tokens, max(budget * 3, budget + 256)))
            if new_budget <= budget:
                if truncated:
                    if has_calls:
                        raise LLMError(f"工具调用输出被截断（max_tokens={budget}），不执行不完整调用")
                    if json_mode:
                        raise LLMError(f"JSON 输出被截断（max_tokens={budget}），输出预算不足")
                    return message
                log.warning("Gemini 输出为空，保持 max_tokens=%d 重试", budget)
            else:
                log.warning(
                    "Gemini 输出%s，扩大 max_tokens 重试：%d -> %d",
                    "被截断" if truncated else "为空", budget, new_budget,
                )
            budget = new_budget
            output_retries += 1

    def _gemini_stream_chat_messages(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
        disable_thinking: bool | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[tuple[str, Any]]:
        """原生 Gemini SSE 流式调用（streamGenerateContent?alt=sse）。"""
        budget = max(64, int(self.max_tokens if max_tokens is None else max_tokens))
        no_think = self.disable_thinking if disable_thinking is None else bool(disable_thinking)
        thinking_cfg = _gemini_thinking_config(self.model, no_think)
        prepared = [dict(m) for m in messages]
        url = self._gemini_url("streamGenerateContent?alt=sse")
        headers = {"x-goog-api-key": self.api_key}
        context_retries = 0
        while True:
            payload = self._gemini_build_payload(
                prepared, tools=tools, json_mode=json_mode,
                budget=budget, temperature=temperature, thinking_cfg=thinking_cfg,
            )
            emitted_any = False
            try:
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                tool_calls: list[dict[str, Any]] = []
                text_sig: str | None = None
                finish_reason = None
                block_reason = None
                usage = None
                for event in self._post_sse(url, payload, headers, is_cancelled=is_cancelled):
                    if isinstance(event.get("usageMetadata"), dict):
                        usage = event["usageMetadata"]
                    pf = event.get("promptFeedback")
                    if isinstance(pf, dict) and pf.get("blockReason"):
                        block_reason = pf["blockReason"]
                    candidates = event.get("candidates") or []
                    if not isinstance(candidates, list) or not candidates:
                        continue
                    cand = candidates[0] if isinstance(candidates[0], dict) else {}
                    if cand.get("finishReason"):
                        finish_reason = cand["finishReason"]
                    raw_parts = (cand.get("content") or {}).get("parts") or []
                    if not isinstance(raw_parts, list):
                        continue
                    c_chunks, r_chunks, calls, sig = _gemini_parse_parts(
                        raw_parts, call_seq_start=len(tool_calls),
                    )
                    if r_chunks:
                        reasoning_parts.extend(r_chunks)
                    if calls:
                        tool_calls.extend(calls)
                    if sig:
                        text_sig = sig
                    for piece in c_chunks:
                        content_parts.append(piece)
                        emitted_any = True
                        yield ("delta", piece)

                self._emit_gemini_usage(usage)
                if block_reason and not content_parts and not tool_calls:
                    raise LLMError(f"Gemini 响应被拦截：{block_reason}")
                msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
                if reasoning_parts:
                    msg["reasoning_content"] = "".join(reasoning_parts)
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                if text_sig:
                    msg["thought_signature"] = text_sig
                if msg.get("tool_calls") and finish_reason == "MAX_TOKENS":
                    raise LLMError(f"工具调用输出被截断（max_tokens={budget}），不执行不完整调用")
                yield ("message", msg)
                return
            except LLMContextLengthError:
                if emitted_any:
                    raise
                compacted = _compact_messages(prepared)
                before = estimate_tokens(json.dumps(prepared, ensure_ascii=False))
                after = estimate_tokens(json.dumps(compacted, ensure_ascii=False))
                if context_retries >= 2 or after >= before:
                    raise
                log.warning("Gemini 流式上下文过长，压缩历史后重试：估算输入 %d -> %d tokens", before, after)
                prepared = compacted
                context_retries += 1
            except LLMError as exc:
                if not emitted_any and thinking_cfg and _is_gemini_thinking_config_error(exc):
                    log.warning("Gemini 模型 %s 不支持 thinkingConfig=%s，已自动移除并重试",
                                self.model, thinking_cfg)
                    thinking_cfg = None
                    continue
                raise

    def _post_json(self, url: str, payload: dict, headers: dict[str, str]) -> dict:
        # 传输中断不能当作 JSON 格式错误，也不能解析 partial 作为完整结果。
        # 只重试一次；失败转成 LLMError，让各整理器保留未提交数据并退避。
        for attempt in range(2):
            try:
                return self._post_json_once(url, payload, headers)
            except http.client.HTTPException as exc:
                if attempt == 0:
                    log.warning("模型 HTTP 响应传输中断（%s，model=%s），丢弃不完整响应并重试一次",
                                type(exc).__name__, self.model)
                    continue
                raise LLMError(
                    f"模型 HTTP 响应传输中断（{type(exc).__name__}，model={self.model}）；"
                    "已重试一次，未收到完整响应"
                ) from exc

    def stream_chat_messages(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        json_mode: bool = False,
        max_tokens: int | None = None,
        temperature: float | None = None,
        disable_thinking: bool | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[tuple[str, Any]]:
        """SSE 流式调用；逐块产出 ("delta", text)，最后产出 ("message", assembled_msg)。

        DeepSeek/OpenAI 与 Gemini 均支持原生 SSE 逐句流式输出、tool_calls 与思考内容分离。
        """
        if self.provider == "gemini":
            yield from self._gemini_stream_chat_messages(
                messages, tools=tools, json_mode=json_mode,
                max_tokens=max_tokens, temperature=temperature,
                disable_thinking=disable_thinking, is_cancelled=is_cancelled,
            )
            return

        budget = max(64, int(self.max_tokens if max_tokens is None else max_tokens))
        prepared = [dict(m) for m in messages]
        if json_mode:
            rule = ('\n请输出一个完整的 JSON 对象，遵循任务中给出的字段和 JSON 样例。'
                    '不要代码块或解释，不要只返回空白。')
            system_index = next((i for i, m in enumerate(prepared) if m.get("role") == "system"), None)
            if system_index is None:
                prepared.insert(0, {"role": "system", "content": rule})
            else:
                prepared[system_index]["content"] = (prepared[system_index].get("content") or "") + rule

        url = self.base_url.rstrip("/") + "/chat/completions"
        no_think = self.disable_thinking if disable_thinking is None else bool(disable_thinking)
        context_retries = 0
        while True:
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": prepared,
                "temperature": self.temperature if temperature is None else temperature,
                "max_tokens": budget,
                "stream": True,
            }
            if self.provider == "deepseek" and no_think:
                payload["thinking"] = {"type": "disabled"}
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = "auto"
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                tool_calls_by_index: dict[int, dict[str, Any]] = {}
                finish_reason = None
                usage = None
                for event in self._post_sse(
                    url, payload, {"Authorization": f"Bearer {self.api_key}"},
                    is_cancelled=is_cancelled,
                ):
                    if isinstance(event.get("usage"), dict):
                        usage = event["usage"]
                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice.get("finish_reason")
                    delta = choice.get("delta") or {}
                    rc = delta.get("reasoning_content")
                    if isinstance(rc, str) and rc:
                        reasoning_parts.append(rc)
                    piece = delta.get("content")
                    if isinstance(piece, str) and piece:
                        content_parts.append(piece)
                        yield ("delta", piece)
                    for tc in delta.get("tool_calls") or ():
                        idx = int(tc.get("index", 0))
                        entry = tool_calls_by_index.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            entry["id"] = str(tc["id"])
                        if tc.get("type"):
                            entry["type"] = str(tc["type"])
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += str(fn["arguments"])
                if isinstance(usage, dict):
                    TRACE.emit(
                        "llm_usage", provider=self.provider, model=self.model,
                        prompt_tokens=usage.get("prompt_tokens"),
                        completion_tokens=usage.get("completion_tokens"),
                        total_tokens=usage.get("total_tokens"),
                        cached_tokens=(
                            usage.get("prompt_cache_hit_tokens")
                            or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                        ),
                    )
                msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
                if reasoning_parts:
                    msg["reasoning_content"] = "".join(reasoning_parts)
                if tool_calls_by_index:
                    msg["tool_calls"] = [tool_calls_by_index[i] for i in sorted(tool_calls_by_index)]
                if msg.get("tool_calls") and finish_reason == "length":
                    raise LLMError(f"工具调用输出被截断（max_tokens={budget}），不执行不完整调用")
                yield ("message", msg)
                return
            except LLMContextLengthError:
                compacted = _compact_messages(prepared)
                before = estimate_tokens(json.dumps(prepared, ensure_ascii=False))
                after = estimate_tokens(json.dumps(compacted, ensure_ascii=False))
                if context_retries >= 2 or after >= before:
                    raise
                log.warning("流式模型上下文过长，压缩历史后重试：估算输入 %d -> %d tokens", before, after)
                prepared = compacted
                context_retries += 1

    def _post_sse(
        self, url: str, payload: dict, headers: dict[str, str],
        *, is_cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[dict]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        sse_headers = {"Accept": "text/event-stream", **headers}
        direct = _HTTP_POOL.parse_direct(url)
        conn = None
        resp = None
        reusable = False
        try:
            if direct is not None:
                scheme, host, port, path = direct
                conn, resp = _HTTP_POOL.open_post(scheme, host, port, path, body, sse_headers, self.timeout)
                status = resp.status
                if status >= 400:
                    detail = resp.read().decode("utf-8", errors="replace")
                    if not resp.will_close:
                        _HTTP_POOL.release(scheme, host, port, conn)
                        conn = None
                    error_type = LLMContextLengthError if _is_context_length_error(detail) else LLMError
                    raise error_type(f"LLM HTTP {status}: {detail[:500]}")
            else:
                req = urllib.request.Request(
                    url, data=body, headers={"Content-Type": "application/json", **sse_headers}, method="POST",
                )
                resp = urllib.request.urlopen(req, timeout=self.timeout)

            while True:
                if is_cancelled is not None and is_cancelled():
                    return
                raw_line = resp.readline()
                if not raw_line:
                    reusable = True
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    # 读完尾部空行确保连接干净可复用。
                    while resp.readline():
                        if is_cancelled is not None and is_cancelled():
                            return
                    reusable = True
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    if "error" in event:
                        detail = json.dumps(event["error"], ensure_ascii=False)
                        error_type = LLMContextLengthError if _is_context_length_error(detail) else LLMError
                        raise error_type(f"LLM API error: {detail[:500]}")
                    yield event
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except (http.client.HTTPException, OSError):
                detail = "错误响应正文未完整接收"
            error_type = LLMContextLengthError if _is_context_length_error(detail) else LLMError
            raise error_type(f"LLM HTTP {exc.code}: {detail[:500]}") from exc
        except UnicodeEncodeError as exc:
            raise LLMError(
                "LLM 请求头编码失败：API Key 含非 ASCII 字符，请检查配置或环境变量",
            ) from exc
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            if is_cancelled is not None and is_cancelled():
                return
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
                raise LLMTimeoutError(
                    f"模型流式响应超时（{self.timeout:g} 秒，model={self.model}）"
                ) from exc
            raise LLMError(f"LLM stream failed: {exc}") from exc
        finally:
            if direct is not None and conn is not None:
                if reusable and resp is not None and not resp.will_close:
                    _HTTP_POOL.release(direct[0], direct[1], direct[2], conn)
                else:
                    _HTTP_POOL._safe_close(conn)
            elif resp is not None:
                try:
                    resp.close()
                except Exception:  # noqa: BLE001
                    pass

    def _post_json_once(self, url: str, payload: dict, headers: dict[str, str]) -> dict:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        direct = _HTTP_POOL.parse_direct(url)
        try:
            if direct is not None:
                scheme, host, port, path = direct
                conn, resp = _HTTP_POOL.open_post(scheme, host, port, path, body, headers, self.timeout)
                try:
                    status = resp.status
                    raw = resp.read().decode("utf-8", errors="replace")
                    if not resp.will_close:
                        _HTTP_POOL.release(scheme, host, port, conn)
                        conn = None
                finally:
                    if conn is not None:
                        _HTTP_POOL._safe_close(conn)
                if status >= 400:
                    error_type = LLMContextLengthError if _is_context_length_error(raw) else LLMError
                    raise error_type(f"LLM HTTP {status}: {raw[:500]}")
            else:
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"Content-Type": "application/json", **headers},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except (http.client.HTTPException, OSError):
                # 错误响应的正文也可能中断，仍保留 HTTP 状态，避免重试鉴权等错误。
                detail = "错误响应正文未完整接收"
            error_type = LLMContextLengthError if _is_context_length_error(detail) else LLMError
            raise error_type(f"LLM HTTP {exc.code}: {detail[:500]}") from exc
        except UnicodeEncodeError as exc:
            # HTTP 头只能放 latin-1；配置里的占位 Key 含中文时给出可读错误。
            raise LLMError(
                "LLM 请求头编码失败：API Key 含非 ASCII 字符，请检查配置或环境变量",
            ) from exc
        except http.client.HTTPException:
            # RemoteDisconnected 同时继承 OSError，必须先交给有限重试处理。
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, TimeoutError) or "timed out" in str(reason).lower():
                raise LLMTimeoutError(
                    f"模型响应读取超时（{self.timeout:g} 秒，model={self.model}）；未收到完整响应"
                ) from exc
            raise LLMError(f"LLM request failed: {exc}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError("LLM returned non-JSON HTTP body") from exc
        if not isinstance(data, dict):
            raise LLMError("LLM returned unexpected JSON")
        if "error" in data:
            detail = json.dumps(data["error"], ensure_ascii=False)
            error_type = LLMContextLengthError if _is_context_length_error(detail) else LLMError
            raise error_type(f"LLM API error: {detail[:500]}")
        return data
