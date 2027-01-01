"""供陪玩对话查询已读剧情的记忆工具。"""

from __future__ import annotations

import json
from galpet.llm.client import estimate_tokens, fit_tokens
from galpet.memory.store import Store

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": "按关键词分页搜索事实、摘要、人物与原文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                    "offset": {"type": "integer"},
                    "detail": {"type": "string", "enum": ["brief", "detailed"]},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_character",
            "description": "查角色档案、事实与关系。",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "detail": {"type": "string", "enum": ["brief", "detailed"]},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_events",
            "description": "按单条 id、around_seq 时间线或 from_seq..to_seq 范围查已读原文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "around_seq": {"type": "integer"},
                    "from_seq": {"type": "integer"},
                    "to_seq": {"type": "integer"},
                    "limit": {"type": "integer"},
                    "offset": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_scene",
            "description": "查最近章节与场景摘要。",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer"},
                    "detail": {"type": "string", "enum": ["brief", "detailed"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_facts",
            "description": "按 id 查单条事实/伏笔，或按 subject 列出相关事实与伏笔。",
            "parameters": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "subject": {"type": "string"},
                    "limit": {"type": "integer"},
                    "offset": {"type": "integer"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "expand_relations",
            "description": "沿人物或事物扩展关联边及证据事件 id。",
            "parameters": {
                "type": "object",
                "properties": {
                    "entity": {"type": "string"},
                    "hops": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["entity"],
            },
        },
    },
]


class MemoryTools:
    def __init__(self, store: Store, game_id: str, branch_id: str, token_budget: int = 1200) -> None:
        self.store = store
        self.game_id = game_id
        self.branch_id = branch_id
        self.token_budget = max(100, token_budget)
        # 同一轮内的工具去重：避免重复调用相同参数或在不同搜索工具间重复返回同一批条目。
        self._call_cache: dict[str, str] = {}
        self._seen_events: set[int] = set()
        self._seen_memory: set[tuple[str, int]] = set()

    def call(self, name: str, args: dict) -> str:
        cache_key = json.dumps({"name": name, "args": args}, ensure_ascii=False, sort_keys=True)
        if cache_key in self._call_cache:
            return json.dumps({
                "cached": True,
                "note": "本轮已返回过相同查询结果，请直接引用先前证据或更换关键词/分页。",
            }, ensure_ascii=False)
        result = self._call(name, args)
        if estimate_tokens(result) <= self.token_budget:
            self._call_cache[cache_key] = result
            return result
        # 保持合法 JSON，明确提示截断；agent 可缩小范围后再次查询。
        excerpt = fit_tokens(result, self.token_budget - 100)
        while True:
            output = json.dumps({"truncated": True, "excerpt": excerpt}, ensure_ascii=False)
            if estimate_tokens(output) <= self.token_budget:
                self._call_cache[cache_key] = output
                return output
            excerpt = excerpt[:len(excerpt) * 3 // 4]

    def _call(self, name: str, args: dict) -> str:
        try:
            detail = args.get("detail", "brief")
            if detail not in {"brief", "detailed"}:
                raise ValueError("detail must be brief or detailed")
            offset = int(args.get("offset", 0))
            if name == "recall_memory":
                return self._recall(str(args.get("query", "")), int(args.get("limit", 5)),
                                    detail, offset)
            if name == "search_memory":
                return self._search_memory(str(args.get("query", "")),
                                           int(args.get("limit", 6)), detail, offset)
            if name == "get_event":
                return self._event(int(args.get("id", 0)))
            if name == "get_events":
                if args.get("id") is not None:
                    return self._event(int(args["id"]))
                if args.get("around_seq") is not None:
                    return self._timeline(args.get("around_seq"),
                                          int(args.get("before", 10)), int(args.get("after", 10)))
                return self._events(int(args.get("from_seq", 0)),
                                    args.get("to_seq"), int(args.get("limit", 20)), offset)
            if name == "timeline":
                return self._timeline(args.get("around_seq"),
                                      int(args.get("before", 12)), int(args.get("after", 12)))
            if name == "get_character":
                return self._character(str(args.get("name", "")), detail)
            if name == "get_scene":
                return self._scene(int(args.get("limit", 8)), detail)
            if name == "expand_relations":
                return self._expand_relations(str(args.get("entity", "")),
                                              int(args.get("hops", 1)), int(args.get("limit", 12)))
            if name == "get_facts":
                if args.get("id") is not None:
                    return self._fact(int(args["id"]))
                return self._facts(str(args.get("subject", "")), int(args.get("limit", 12)), offset)
            if name == "get_fact":
                return self._fact(int(args.get("id", 0)))
            if name == "list_facts":
                return self._facts(str(args.get("subject", "")), int(args.get("limit", 12)), offset)
            if name == "get_predictions":
                return self._predictions()
            return json.dumps({"error": f"unknown tool: {name}"}, ensure_ascii=False)
        except (ValueError, TypeError) as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    def _event_dict(self, row, *, full: bool = True) -> dict:
        return {
            "kind": "event", "id": row["id"], "seq": row["seq"],
            "speaker": row["speaker"], "text": row["text"] if full else _clip(row["text"], 140),
            "scene_label": row["scene_label"], "page_no": row["page_no"],
            "choices": _load_list(row["choices_json"]),
        }

    def _summary_dict(self, row, detail: str) -> dict:
        return {
            "kind": "summary", "id": row["id"], "level": row["level"],
            "from_seq": row["from_seq"], "to_seq": row["to_seq"],
            "text": (row["detail"] or row["text"]) if detail == "detailed" else row["text"],
        }

    def _prioritize_unseen_events(self, rows, limit: int):
        fresh = [r for r in rows if r["id"] not in self._seen_events]
        chosen = fresh[:limit] if fresh else list(rows[:limit])
        self._seen_events.update(r["id"] for r in chosen)
        return chosen

    def _prioritize_unseen_memory(self, hits, limit: int):
        fresh = [r for r in hits if (r["kind"], r["ref_id"]) not in self._seen_memory]
        chosen = fresh[:limit] if fresh else list(hits[:limit])
        self._seen_memory.update((r["kind"], r["ref_id"]) for r in chosen)
        return chosen

    def _recall(self, query: str, limit: int, detail: str = "brief", offset: int = 0) -> str:
        limit = max(1, min(limit, 8))
        offset = max(0, min(offset, 100))
        raw_rows = self.store.search(self.game_id, self.branch_id, query, limit=limit * 2, offset=offset)
        rows = self._prioritize_unseen_events(raw_rows, limit)
        raw_hits, links = self.store.associative_recall(self.game_id, self.branch_id, query, limit=limit * 2)
        hits = self._prioritize_unseen_memory(raw_hits, limit)
        links = links[:limit]
        link_items = []
        for r in links:
            event = self.store.event_for_seq(self.game_id, self.branch_id, r["evidence_seq"])
            link_items.append({
                "kind": "association", "id": r["id"], "source": r["source"],
                "relation": r["relation"], "target": r["target"],
                "evidence_event_id": event["id"] if event else None,
            })
        return json.dumps({
            "offset": offset, "next_offset": offset + len(rows),
            "lines": [self._event_dict(r, full=detail == "detailed") for r in rows],
            "memory": [
                {"kind": r["kind"], "id": r["ref_id"], "seq": r["seq"],
                 "text": r["text"] if detail == "detailed" else _clip(r["text"], 120)} for r in hits
            ],
            "links": link_items,
        }, ensure_ascii=False)

    def _search_memory(self, query: str, limit: int, detail: str = "brief",
                       offset: int = 0) -> str:
        limit = max(1, min(limit, 10))
        offset = max(0, min(offset, 100))
        raw_hits = self.store.search_memory(self.game_id, self.branch_id, query,
                                            limit=limit * 2, offset=offset)
        raw_lines = self.store.search(self.game_id, self.branch_id, query, limit=limit * 2, offset=offset)
        hits = self._prioritize_unseen_memory(raw_hits, limit)
        lines = self._prioritize_unseen_events(raw_lines, limit)
        return json.dumps({
            "offset": offset, "next_offset": offset + max(len(hits), len(lines)),
            "hits": [
                {"kind": r["kind"], "id": r["ref_id"], "seq": r["seq"],
                 "text": r["text"] if detail == "detailed" else _clip(r["text"], 120)}
                for r in hits
            ],
            "lines": [self._event_dict(r, full=detail == "detailed") for r in lines],
        }, ensure_ascii=False)

    def _event(self, event_id: int) -> str:
        row = self.store.get_event(self.game_id, self.branch_id, event_id)
        if not row:
            return json.dumps({"found": False, "kind": "event", "id": event_id},
                              ensure_ascii=False)
        return json.dumps({"found": True, **self._event_dict(row)}, ensure_ascii=False)

    def _events(self, from_seq: int, to_seq, limit: int, offset: int = 0) -> str:
        try:
            end = int(to_seq) if to_seq is not None else None
        except (TypeError, ValueError):
            end = None
        offset = max(0, min(offset, 500))
        rows = self.store.events_range(
            self.game_id, self.branch_id, from_seq=from_seq, to_seq=end,
            offset=offset, limit=limit,
        )
        return json.dumps({
            "offset": offset, "next_offset": offset + len(rows),
            "events": [self._event_dict(r) for r in rows],
        }, ensure_ascii=False)

    def _timeline(self, around_seq, before: int, after: int) -> str:
        try:
            around = int(around_seq) if around_seq is not None else None
        except (TypeError, ValueError):
            around = None
        rows = self.store.timeline(
            self.game_id, self.branch_id, around_seq=around,
            before=max(0, min(before, 30)), after=max(0, min(after, 30)),
        )
        return json.dumps({
            "around_seq": around if around is not None else self.store.cursor(self.game_id, self.branch_id)[1],
            "events": [self._event_dict(r) for r in rows],
        }, ensure_ascii=False)

    def _character(self, name: str, detail: str = "brief") -> str:
        rows = self.store.characters_for_names(
            self.game_id, self.branch_id, {name}, limit=2,
        )
        if not rows:
            return json.dumps({"found": False, "name": name}, ensure_ascii=False)
        row = rows[0]
        facts = self.store.facts_for_subjects(
            self.game_id, self.branch_id, {row["name"]}, limit=6,
        )
        links = self.store.associations_for(
            self.game_id, self.branch_id, {row["name"]}, limit=6,
        )
        return json.dumps({
            "found": True,
            "citation": f"character:{row['name']}",
            "name": row["name"],
            "aliases": _load_list(row["aliases_json"]),
            "traits": row["traits"],
            "detail_level": detail,
            "profile": (row["detail"] or row["profile"]) if detail == "detailed" else row["profile"],
            "facts": [{"kind": "fact", "id": f["id"], "kind_name": f["kind"],
                       "text": f["content"], "evidence": _load_list(f["evidence_json"])}
                      for f in facts] if detail == "detailed" else [],
            "links": [{"kind": "association", "id": x["id"], "source": x["source"],
                       "relation": x["relation"], "target": x["target"]}
                      for x in links] if detail == "detailed" else [],
        }, ensure_ascii=False)

    def _scene(self, limit: int, detail: str = "brief") -> str:
        chapter = self.store.latest_summary(self.game_id, self.branch_id, "chapter")
        scene = self.store.latest_summary(self.game_id, self.branch_id, "scene")
        archive = self.store.latest_summary(self.game_id, self.branch_id, "archive")
        recent = self.store.recent_events(
            self.game_id, self.branch_id, limit=max(1, min(limit, 12)), kinds={"line"},
        )
        scenes = self.store.summaries_page(
            self.game_id, self.branch_id, "scene", limit=max(1, min(limit, 8)),
        )
        return json.dumps({
            "detail_level": detail,
            "archive": self._summary_dict(archive, detail) if archive else None,
            "chapter": self._summary_dict(chapter, detail) if chapter else None,
            "scene": self._summary_dict(scene, detail) if scene else None,
            "scenes": [self._summary_dict(r, detail) for r in scenes],
            "recent": [self._event_dict(r, full=False) for r in recent],
        }, ensure_ascii=False)

    def _expand_relations(self, entity: str, hops: int, limit: int) -> str:
        links = self.store.relation_neighborhood(
            self.game_id, self.branch_id, entity,
            hops=max(1, min(hops, 2)), limit=max(1, min(limit, 20)),
        )
        return json.dumps({"entity": entity, "links": links}, ensure_ascii=False)

    def _fact(self, fact_id: int) -> str:
        row = self.store.fact_by_id(self.game_id, self.branch_id, fact_id)
        if not row:
            return json.dumps({"found": False, "kind": "fact", "id": fact_id},
                              ensure_ascii=False)
        return json.dumps({
            "found": True, "kind": "fact", "id": row["id"], "subject": row["subject"],
            "fact_kind": row["kind"], "content": row["content"],
            "importance": row["importance"], "evidence": _load_list(row["evidence_json"]),
            "last_seen_seq": row["last_seen_seq"],
        }, ensure_ascii=False)

    def _facts(self, subject: str, limit: int, offset: int = 0) -> str:
        offset = max(0, min(offset, 100))
        rows = self.store.facts_for_subject(
            self.game_id, self.branch_id, subject,
            limit=max(1, min(limit, 20)), offset=offset,
        )
        return json.dumps({
            "offset": offset, "next_offset": offset + len(rows),
            "facts": [
                {"kind": "fact", "id": r["id"], "subject": r["subject"],
                 "fact_kind": r["kind"], "content": r["content"],
                 "importance": r["importance"], "last_seen_seq": r["last_seen_seq"]}
                for r in rows
            ],
        }, ensure_ascii=False)

    def _predictions(self) -> str:
        rows = self.store.open_predictions(self.game_id, self.branch_id)[:5]
        return json.dumps([
            {"kind": "prediction", "id": r["id"], "text": _clip(r["text"], 120),
             "confidence": r["confidence"]}
            for r in rows
        ], ensure_ascii=False)


def _clip(text: object, limit: int) -> str:
    value = " ".join(str(text or "").split())
    return value[:limit]


def _load_list(value: object) -> list:
    if not value:
        return []
    try:
        data = json.loads(str(value))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []
