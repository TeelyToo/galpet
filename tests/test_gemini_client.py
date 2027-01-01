"""Tests for native Gemini REST API support: tools, multi-turn thoughtSignature, SSE streaming, and retries."""

from __future__ import annotations

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from galpet.agent import TOOLS
from galpet.config import LLMSettings
from galpet.interaction.director import _IncrementalMessagesParser, _assistant_message
from galpet.llm.client import (
    LLMClient,
    _gemini_messages,
    _gemini_thinking_config,
    _gemini_tools,
)
from galpet.memory.compactor import MEMORY_COMMIT_TOOL


class _MockGeminiServer:
    """Local HTTP/1.1 mock of official Gemini v1beta generateContent & streamGenerateContent?alt=sse."""

    def __init__(self) -> None:
        self.new_connections = 0
        self.requests: list[dict] = []
        self.lock = threading.Lock()
        self.stream_gate = threading.Event()
        self.reject_thinking_once = False
        self.truncate_once = False
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                with parent.lock:
                    parent.new_connections += 1

            def log_message(self, fmt, *args):
                pass

            def _send_json(self, status: int, obj: dict) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                rec = {
                    "path": self.path,
                    "api_key": self.headers.get("x-goog-api-key"),
                    "body": body,
                }
                with parent.lock:
                    parent.requests.append(rec)

                gen_cfg = body.get("generationConfig") or {}
                if parent.reject_thinking_once and "thinkingConfig" in gen_cfg:
                    parent.reject_thinking_once = False
                    self._send_json(400, {
                        "error": {
                            "code": 400,
                            "message": "Invalid JSON payload received. Unknown name \"thinkingConfig\"",
                            "status": "INVALID_ARGUMENT",
                        }
                    })
                    return

                if ":streamGenerateContent" in self.path:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()

                    def send_event(obj: dict):
                        data = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
                        self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                        self.wfile.flush()

                    contents_text = json.dumps(body.get("contents", []), ensure_ascii=False)
                    if "SSE_TOOL_TEST" in contents_text:
                        send_event({
                            "candidates": [{
                                "content": {
                                    "role": "model",
                                    "parts": [
                                        {"thought": True, "text": "先查一下角色档案"},
                                        {
                                            "functionCall": {
                                                "id": "gcall_99",
                                                "name": "get_character",
                                                "args": {"name": "莉兹", "detail": "brief"},
                                            },
                                            "thoughtSignature": "sig_sse_tool_1",
                                        },
                                    ],
                                },
                                "finishReason": "STOP",
                            }],
                            "usageMetadata": {
                                "promptTokenCount": 120,
                                "candidatesTokenCount": 25,
                                "thoughtsTokenCount": 15,
                                "totalTokenCount": 160,
                                "cachedContentTokenCount": 60,
                            },
                        })
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                        return

                    chunk1 = '{"messages":[{"say":"Gemini 首句立刻合成！","emotion":"smug","citations":["event:1"]},'
                    chunk2 = '{"say":"第二句流式跟进。","emotion":"neutral","citations":[]}]}'
                    send_event({
                        "candidates": [{"content": {"role": "model", "parts": [
                            {"thought": True, "text": "隐藏思考过程不应透出到正文"},
                        ]}}],
                    })
                    send_event({
                        "candidates": [{"content": {"role": "model", "parts": [{"text": chunk1}]}}],
                    })
                    parent.stream_gate.wait(timeout=3.0)
                    send_event({
                        "candidates": [{
                            "content": {"role": "model", "parts": [{"text": chunk2}]},
                            "finishReason": "STOP",
                        }],
                        "usageMetadata": {
                            "promptTokenCount": 100,
                            "candidatesTokenCount": 30,
                            "totalTokenCount": 130,
                            "cachedContentTokenCount": 80,
                        },
                    })
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return

                # Non-streaming :generateContent
                contents = body.get("contents") or []
                if parent.truncate_once:
                    parent.truncate_once = False
                    self._send_json(200, {
                        "candidates": [{
                            "content": {"role": "model", "parts": [{"text": '{"say":"半截'}]},
                            "finishReason": "MAX_TOKENS",
                        }],
                        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 64, "totalTokenCount": 74},
                    })
                    return

                contents_text = json.dumps(contents, ensure_ascii=False)
                # Multi-turn tool call: round 1 returns functionCall + thoughtSignature; round 2 returns final JSON
                has_fn_response = any(
                    isinstance(p, dict) and "functionResponse" in p
                    for turn in contents for p in (turn.get("parts") or [])
                )
                if "MULTI_TOOL_TEST" in contents_text and not has_fn_response:
                    self._send_json(200, {
                        "candidates": [{
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "functionCall": {"name": "get_character", "args": {"name": "莉兹"}},
                                        "thoughtSignature": "sig_round1_abc",
                                    },
                                    {
                                        "functionCall": {"name": "get_facts", "args": {"subject": "医务室"}},
                                    },
                                ],
                            },
                            "finishReason": "STOP",
                        }],
                        "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20, "totalTokenCount": 70},
                    })
                    return

                if "COMMIT_MEMORY_TEST" in contents_text:
                    self._send_json(200, {
                        "candidates": [{
                            "content": {
                                "role": "model",
                                "parts": [{
                                    "functionCall": {
                                        "name": "commit_memory_batch",
                                        "args": {
                                            "scene_summary": "莉兹潜入医务室",
                                            "scene_detail": "发现监工押送工人",
                                            "characters": [],
                                            "facts": [],
                                            "associations": [],
                                            "delete_events": [],
                                        },
                                    },
                                }],
                            },
                            "finishReason": "STOP",
                        }],
                        "usageMetadata": {"promptTokenCount": 80, "candidatesTokenCount": 40, "totalTokenCount": 120},
                    })
                    return

                self._send_json(200, {
                    "candidates": [{
                        "content": {
                            "role": "model",
                            "parts": [
                                {"thought": True, "text": "内部推理"},
                                {"text": '{"say":"分析：数据已确认。","emotion":"calm"}'},
                            ],
                        },
                        "finishReason": "STOP",
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 40,
                        "candidatesTokenCount": 18,
                        "thoughtsTokenCount": 12,
                        "totalTokenCount": 70,
                        "cachedContentTokenCount": 20,
                    },
                })

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> str:
        self.thread.start()
        return f"http://127.0.0.1:{self.port}/v1beta"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class GeminiClientTests(unittest.TestCase):
    def test_from_config_and_base_url_resolution(self) -> None:
        # Leftover DeepSeek text_model & base_url must NOT hijack provider="gemini"
        cfg = LLMSettings(
            provider="gemini",
            base_url="https://api.deepseek.com/v1",
            text_model="deepseek-flash",
            gemini_model="gemini-2.5-flash",
            api_key="test-key",
        )
        client = LLMClient.from_config(cfg)
        self.assertIsNotNone(client)
        assert client is not None
        self.assertEqual(client.model, "gemini-2.5-flash")
        self.assertEqual(client._gemini_base_url(), "https://generativelanguage.googleapis.com/v1beta")

        # Explicit gemini text_model is respected
        cfg2 = LLMSettings(
            provider="gemini",
            base_url="https://proxy.example.com",
            text_model="gemini-2.5-pro",
            gemini_model="gemini-2.5-flash",
            api_key="test-key",
        )
        client2 = LLMClient.from_config(cfg2)
        assert client2 is not None
        self.assertEqual(client2.model, "gemini-2.5-pro")
        self.assertEqual(client2._gemini_base_url(), "https://proxy.example.com/v1beta")

        # DeepSeek config stays unaffected
        cfg3 = LLMSettings(
            provider="deepseek",
            base_url="https://api.deepseek.com/v1",
            text_model="deepseek-flash",
            api_key="ds-key",
        )
        client3 = LLMClient.from_config(cfg3)
        assert client3 is not None
        self.assertEqual(client3.provider, "deepseek")
        self.assertEqual(client3.model, "deepseek-flash")

    def test_thinking_config_mapping(self) -> None:
        self.assertIsNone(_gemini_thinking_config("gemini-2.5-flash", False))
        self.assertEqual(_gemini_thinking_config("gemini-2.5-flash", True), {"thinkingBudget": 0})
        self.assertEqual(_gemini_thinking_config("gemini-2.5-flash-lite", True), {"thinkingBudget": 0})
        self.assertEqual(_gemini_thinking_config("gemini-2.5-pro", True), {"thinkingBudget": 128})
        self.assertEqual(_gemini_thinking_config("gemini-3.1-flash-lite-preview", True), {"thinkingLevel": "minimal"})
        self.assertEqual(_gemini_thinking_config("gemini-3.0-pro", True), {"thinkingLevel": "low"})
        self.assertIsNone(_gemini_thinking_config("gemini-2.0-flash", True))

    def test_tools_conversion_preserves_json_schema_for_agent_and_compactor(self) -> None:
        agent_tools = _gemini_tools(TOOLS)
        self.assertEqual(len(agent_tools), 1)
        decls = agent_tools[0]["functionDeclarations"]
        self.assertEqual([d["name"] for d in decls], [t["function"]["name"] for t in TOOLS])
        self.assertIn("parametersJsonSchema", decls[0])

        commit_tools = _gemini_tools([MEMORY_COMMIT_TOOL])
        commit_decl = commit_tools[0]["functionDeclarations"][0]
        self.assertEqual(commit_decl["name"], "commit_memory_batch")
        dup_schema = commit_decl["parametersJsonSchema"]["properties"]["delete_events"]["items"]["properties"]["duplicate_of"]
        self.assertEqual(dup_schema["type"], ["integer", "null"])

    def test_messages_conversion_merges_parallel_tools_and_keeps_thought_signature(self) -> None:
        messages = [
            {"role": "system", "content": "你是 Fairy。"},
            {"role": "user", "content": "帮我查查莉兹和医务室"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "g1",
                        "_gemini_id": "g1",
                        "type": "function",
                        "thought_signature": "sig_xyz",
                        "function": {"name": "get_character", "arguments": '{"name":"莉兹"}'},
                    },
                    {
                        "id": "gemini_call_1",
                        "type": "function",
                        "function": {"name": "get_facts", "arguments": '{"subject":"医务室"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "g1", "content": '{"name":"莉兹","brief":"侦探"}'},
            {"role": "tool", "tool_call_id": "gemini_call_1", "content": '["线索A"]'},
        ]
        sys_inst, contents = _gemini_messages(messages, json_mode=True)
        assert sys_inst is not None
        self.assertIn("你是 Fairy。", sys_inst["parts"][0]["text"])
        self.assertIn("JSON", sys_inst["parts"][0]["text"])
        self.assertEqual([c["role"] for c in contents], ["user", "model", "user"])

        model_parts = contents[1]["parts"]
        self.assertEqual(len(model_parts), 2)
        self.assertEqual(model_parts[0]["thoughtSignature"], "sig_xyz")
        self.assertEqual(model_parts[0]["functionCall"]["id"], "g1")
        self.assertNotIn("id", model_parts[1]["functionCall"])

        # Both tool responses merged into a single user turn with resolved names
        tool_parts = contents[2]["parts"]
        self.assertEqual(len(tool_parts), 2)
        self.assertEqual(tool_parts[0]["functionResponse"]["name"], "get_character")
        self.assertEqual(tool_parts[0]["functionResponse"]["id"], "g1")
        self.assertEqual(tool_parts[0]["functionResponse"]["response"], {"name": "莉兹", "brief": "侦探"})
        self.assertEqual(tool_parts[1]["functionResponse"]["name"], "get_facts")
        self.assertEqual(tool_parts[1]["functionResponse"]["response"], {"result": ["线索A"]})

    def test_chat_auth_header_thinking_fallback_and_max_tokens_retry(self) -> None:
        srv = _MockGeminiServer()
        base_url = srv.start()
        try:
            srv.reject_thinking_once = True
            srv.truncate_once = True
            client = LLMClient(
                provider="gemini",
                model="models/gemini-2.5-flash",
                api_key="secret-gemini-key",
                base_url=base_url,
                max_tokens=128,
            )
            out = client.chat("系统提示", "你好", json_mode=True, disable_thinking=True)
            self.assertIn("数据已确认", out)
            # 3 requests: 1) rejected thinkingConfig (400), 2) MAX_TOKENS truncated, 3) escalated budget OK
            self.assertEqual(len(srv.requests), 3)
            self.assertEqual(srv.requests[0]["api_key"], "secret-gemini-key")
            self.assertNotIn("key=", srv.requests[0]["path"])
            self.assertEqual(srv.requests[0]["path"], "/v1beta/models/gemini-2.5-flash:generateContent")
            self.assertEqual(
                srv.requests[0]["body"]["generationConfig"]["thinkingConfig"],
                {"thinkingBudget": 0},
            )
            self.assertNotIn("thinkingConfig", srv.requests[1]["body"]["generationConfig"])
            self.assertGreater(
                srv.requests[2]["body"]["generationConfig"]["maxOutputTokens"],
                srv.requests[1]["body"]["generationConfig"]["maxOutputTokens"],
            )
            # Keep-Alive reused across all 3 requests
            self.assertEqual(srv.new_connections, 1)
        finally:
            srv.close()

    def test_multi_turn_tool_roundtrip_and_compactor_tool_call(self) -> None:
        srv = _MockGeminiServer()
        base_url = srv.start()
        try:
            client = LLMClient(
                provider="gemini",
                model="gemini-2.5-flash",
                api_key="k",
                base_url=base_url,
            )
            messages = [
                {"role": "system", "content": "系统"},
                {"role": "user", "content": "MULTI_TOOL_TEST"},
            ]
            msg1 = client.chat_messages(messages, tools=TOOLS, json_mode=True)
            # json_mode must NOT send responseMimeType when tools are present
            self.assertNotIn("responseMimeType", srv.requests[0]["body"]["generationConfig"])
            self.assertEqual(len(msg1["tool_calls"]), 2)
            self.assertEqual(msg1["tool_calls"][0]["thought_signature"], "sig_round1_abc")

            # Simulate director._assistant_message + tool result append
            messages.append(_assistant_message(msg1))
            messages.append({"role": "tool", "tool_call_id": msg1["tool_calls"][0]["id"], "content": '{"brief":"侦探"}'})
            messages.append({"role": "tool", "tool_call_id": msg1["tool_calls"][1]["id"], "content": '{"facts":[]}'})

            msg2 = client.chat_messages(messages, json_mode=True)
            self.assertIn("数据已确认", msg2["content"])
            self.assertEqual(msg2.get("reasoning_content"), "内部推理")
            # Verify round 2 echoed thoughtSignature back verbatim and sent responseMimeType
            req2 = srv.requests[1]["body"]
            self.assertEqual(req2["generationConfig"]["responseMimeType"], "application/json")
            self.assertEqual(req2["contents"][1]["parts"][0]["thoughtSignature"], "sig_round1_abc")
            self.assertEqual(len(req2["contents"][2]["parts"]), 2)

            # Verify MEMORY_COMMIT_TOOL call works natively
            commit_msg = client.chat_messages(
                [{"role": "system", "content": "整理"}, {"role": "user", "content": "COMMIT_MEMORY_TEST"}],
                tools=[MEMORY_COMMIT_TOOL],
            )
            self.assertEqual(commit_msg["tool_calls"][0]["function"]["name"], "commit_memory_batch")
            parsed_args = json.loads(commit_msg["tool_calls"][0]["function"]["arguments"])
            self.assertEqual(parsed_args["scene_summary"], "莉兹潜入医务室")
        finally:
            srv.close()

    def test_sse_streaming_incremental_delivery_filters_thoughts_and_assembles_tools(self) -> None:
        srv = _MockGeminiServer()
        base_url = srv.start()
        try:
            client = LLMClient(
                provider="gemini",
                model="gemini-3.1-flash-lite-preview",
                api_key="stream-key",
                base_url=base_url,
            )
            parser = _IncrementalMessagesParser(max_chars=60)
            emitted = []
            deltas = []
            final_msg = None

            for kind, val in client.stream_chat_messages(
                [{"role": "system", "content": "系统"}, {"role": "user", "content": "聊聊刚才那句"}],
                json_mode=True,
                disable_thinking=True,
            ):
                if kind == "delta":
                    deltas.append(val)
                    items = parser.feed(val)
                    if items:
                        emitted.extend(items)
                        if len(emitted) == 1:
                            # First utterance MUST arrive before chunk2 is released!
                            self.assertFalse(srv.stream_gate.is_set())
                            srv.stream_gate.set()
                elif kind == "message":
                    final_msg = val

            self.assertEqual([u.say for u in emitted], ["Gemini 首句立刻合成！", "第二句流式跟进。"])
            # Thought summary must NOT leak into deltas, only into reasoning_content
            self.assertNotIn("隐藏思考过程", "".join(deltas))
            assert final_msg is not None
            self.assertEqual(final_msg.get("reasoning_content"), "隐藏思考过程不应透出到正文")
            self.assertEqual(
                srv.requests[0]["path"],
                "/v1beta/models/gemini-3.1-flash-lite-preview:streamGenerateContent?alt=sse",
            )
            self.assertEqual(
                srv.requests[0]["body"]["generationConfig"]["thinkingConfig"],
                {"thinkingLevel": "minimal"},
            )

            # SSE tool_call + thoughtSignature + Keep-Alive reuse
            tool_msg = None
            for kind, val in client.stream_chat_messages(
                [{"role": "user", "content": "SSE_TOOL_TEST"}],
                tools=TOOLS,
            ):
                if kind == "message":
                    tool_msg = val
            assert tool_msg is not None
            self.assertEqual(tool_msg["reasoning_content"], "先查一下角色档案")
            tc = tool_msg["tool_calls"][0]
            self.assertEqual(tc["id"], "gcall_99")
            self.assertEqual(tc["_gemini_id"], "gcall_99")
            self.assertEqual(tc["thought_signature"], "sig_sse_tool_1")
            self.assertEqual(tc["function"]["name"], "get_character")
            self.assertEqual(json.loads(tc["function"]["arguments"]), {"name": "莉兹", "detail": "brief"})
            self.assertEqual(len(srv.requests), 2)
            self.assertEqual(srv.new_connections, 1)
        finally:
            srv.stream_gate.set()
            srv.close()


if __name__ == "__main__":
    unittest.main()
