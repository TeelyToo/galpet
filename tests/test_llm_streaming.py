"""Tests for HTTP Keep-Alive connection reuse, SSE streaming, and incremental JSON messages parsing."""

from __future__ import annotations

import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from galpet.interaction.director import _IncrementalMessagesParser
from galpet.llm.client import LLMClient, _HTTP_POOL


class _KeepAliveSSEServer:
    """Local HTTP/1.1 test server tracking TCP connections and serving both JSON and SSE."""

    def __init__(self) -> None:
        self.new_connections = 0
        self.requests = 0
        self.lock = threading.Lock()
        self.stream_gate = threading.Event()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                with parent.lock:
                    parent.new_connections += 1

            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with parent.lock:
                    parent.requests += 1
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()

                    def send_chunk(text: str):
                        data = text.encode("utf-8")
                        self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                        self.wfile.flush()

                    if body.get("messages") and "TOOL_TEST" in str(body["messages"][-1]):
                        parts = [
                            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "get_fact", "arguments": '{"id":'}}]}}]},
                            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "42}"}}]}, "finish_reason": "tool_calls"}]},
                        ]
                        for p in parts:
                            send_chunk(f"data: {json.dumps(p, ensure_ascii=False)}\n\n")
                        send_chunk("data: [DONE]\n\n")
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                        return

                    chunk1 = '{"messages":[{"say":"第一句立刻送去合成！","emotion":"smug","citations":["event:1"]},'
                    chunk2 = '{"say":"第二句随后到达。","emotion":"neutral","citations":[]}]}'
                    send_chunk(f"data: {json.dumps({'choices': [{'delta': {'content': chunk1}}]}, ensure_ascii=False)}\n\n")
                    parent.stream_gate.wait(timeout=3.0)
                    send_chunk(f"data: {json.dumps({'choices': [{'delta': {'content': chunk2}}]}, ensure_ascii=False)}\n\n")
                    send_chunk(f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 20, 'total_tokens': 30}})}\n\n")
                    send_chunk("data: [DONE]\n\n")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                    return

                resp_bytes = json.dumps({
                    "choices": [{"message": {"role": "assistant", "content": '{"ok":true}'}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.wfile.write(resp_bytes)
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> str:
        self.thread.start()
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class LLMStreamingAndKeepAliveTests(unittest.TestCase):
    def test_incremental_messages_parser_emits_each_object_as_soon_as_closed(self) -> None:
        parser = _IncrementalMessagesParser(max_chars=60)
        full = (
            '```json\n'
            '{"messages": ['
            '{"say": "他说了\\"别动{这里}\\"！", "emotion": "surprised", "citations": ["event:1"], '
            '"prediction": {"text": "接下来会反转", "confidence": 0.7, "basis_line_ids": [1]}}, '
            '{"say": "看来事情不简单。", "emotion": "thinking", "citations": ["association:5"]}'
            ']}\n```'
        )
        # Feed up to right after the first object closes (before second object starts)
        split_at = full.index('}, {"say"') + 1
        first_batch = parser.feed(full[:split_at])
        self.assertEqual(len(first_batch), 1)
        self.assertEqual(first_batch[0].say, '他说了"别动{这里}"！')
        self.assertEqual(first_batch[0].emotion, "surprised")
        self.assertIsNotNone(first_batch[0].prediction)

        # Feed the rest char-by-char
        rest_items = []
        for ch in full[split_at:]:
            rest_items.extend(parser.feed(ch))
        self.assertEqual(len(rest_items), 1)
        self.assertEqual(rest_items[0].say, "看来事情不简单。")
        self.assertEqual(rest_items[0].emotion, "thinking")

    def test_http_keep_alive_reuses_single_connection_across_requests(self) -> None:
        srv = _KeepAliveSSEServer()
        base_url = srv.start()
        try:
            client = LLMClient(provider="openai", model="test", api_key="k", base_url=base_url)
            for _ in range(3):
                out = client.chat("sys", "hi", json_mode=True)
                self.assertIn('"ok"', out)
            self.assertEqual(srv.requests, 3)
            self.assertEqual(srv.new_connections, 1)
        finally:
            srv.close()

    def test_sse_stream_emits_first_utterance_before_stream_finishes_and_reassembles_tools(self) -> None:
        srv = _KeepAliveSSEServer()
        base_url = srv.start()
        try:
            client = LLMClient(provider="openai", model="test", api_key="k", base_url=base_url)
            parser = _IncrementalMessagesParser(max_chars=60)
            emitted = []
            final_msg = None

            for kind, val in client.stream_chat_messages(
                [{"role": "user", "content": "hello"}], json_mode=True,
            ):
                if kind == "delta":
                    items = parser.feed(val)
                    if items:
                        emitted.extend(items)
                        if len(emitted) == 1:
                            # First sentence MUST arrive while second chunk is still blocked behind stream_gate!
                            self.assertFalse(srv.stream_gate.is_set())
                            srv.stream_gate.set()
                elif kind == "message":
                    final_msg = val

            self.assertEqual([u.say for u in emitted], ["第一句立刻送去合成！", "第二句随后到达。"])
            self.assertIsNotNone(final_msg)

            # Verify SSE tool_calls reassembly AND Keep-Alive reuse across consecutive SSE calls
            tool_msg = None
            for kind, val in client.stream_chat_messages(
                [{"role": "user", "content": "TOOL_TEST"}], tools=[],
            ):
                if kind == "message":
                    tool_msg = val
            self.assertEqual(tool_msg["tool_calls"][0]["function"]["name"], "get_fact")
            self.assertEqual(tool_msg["tool_calls"][0]["function"]["arguments"], '{"id":42}')
            self.assertEqual(srv.requests, 2)
            self.assertEqual(srv.new_connections, 1)
        finally:
            srv.stream_gate.set()
            srv.close()


if __name__ == "__main__":
    unittest.main()
