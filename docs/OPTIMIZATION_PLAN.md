# Galpet 近期优化记录与后续路线

按当前本地代码状态维护，完整架构说明见 [运行流程、工具与记忆机制](ARCHITECTURE.md)。本文记录近期已经落地的改造（含具体实现方式与测试覆盖）以及后续待优化项。

---

## Fairy 单角色版

- 桌宠固定使用 Fairy 的角色卡、动态机械眼和中文语音。切换游戏时复用语音服务，剧情记忆仍按游戏隔离。
- 精简了右键菜单和语音播放流程。README 说明了本机文字提取的工作方式，并分别给出《绝区零》的预设用法和其他游戏的手动框选步骤。
- 69 项自动化测试通过。用隐藏窗口和模拟画面验证了菜单、框选保存、取消和恢复默认区域。用模拟服务验证了提问、回复后恢复主动搭话、打断与退出。未连接真实游戏、在线聊天模型或 GPT-SoVITS 服务试听。

## 一、近期已落地更新与实现方式（2026-12-10 ~ 2026-12-11）

### 1. 语音响应速度与多句流式衔接

| 优化项 | 解决的问题 | 实现方式 | 涉及文件 |
| --- | --- | --- | --- |
| **WAV 缓存命中前置** | TTS 服务启动中或暂不可用时，已缓存句子被迫降级纯文字 | 在 `TTSEngine` 新增 `has_cached()` 并在 `_run_job()` 中把 `_read_cache()` 移到等待 `_bootstrap_done`/`_server_ready` 之前；`VoiceSink.prepare()` 与 `speak()` 在缓存命中时直接放行 | [engine.py](../galpet/voice/engine.py), [sink.py](../galpet/voice/sink.py) |
| **权重感知缓存键** | 替换同名 `.ckpt`/`.pth` 权重文件时旧 WAV 缓存不会失效 | `TTSEngine.__init__` 一次性解析 `server_config` YAML 中的 `t2s_weights_path` 与 `vits_weights_path`，将权重文件大小与 `mtime_ns` 写入 `_model_sig` 参与 SHA-1 缓存键 | [engine.py](../galpet/voice/engine.py) |
| **打断即关流** | 玩家新提问打断旧回复时，单路合成线程仍卡在旧句 HTTP 读取上拖慢新首句 | `TTSEngine` 用 `_response_lock` 跟踪当前活动的 `_active_response` 与 `_active_uid`，`cancel()` / `_discard()` 时立即关闭响应句柄，使 `_stream_once()` 立刻抛出 `_StreamCancelled` 释放工作线程 | [engine.py](../galpet/voice/engine.py) |
| **流式读块、预缓冲与热路径去 I/O** | 首块等待偏长；每写一条缓存就全目录扫 4,096 个文件 | `_STREAM_READ_SIZE` 从 8 KiB 调至 4 KiB（约 62.5 ms）；默认 `prebuffer_ms` 从 350 ms 调至 200 ms（已结束的缓存流跳过预缓冲等待）；移出 `_write_cache()` 中的 `prune_voice_cache()`，改由启动与每 10 分钟后台日志维护清理；本地回环复用模块级 `_LOCAL_OPENER` | [engine.py](../galpet/voice/engine.py), [player.py](../galpet/voice/player.py), [logging_policy.py](../galpet/core/logging_policy.py) |
| **首句关闭思考链** | 带推理链的模型首句开口延迟过高 | `LLMClient.chat()` / `chat_messages()` 支持单次调用级 `disable_thinking` 覆盖，`AgentSettings.fast_disable_thinking = True` 默认在首句关闭思考链、后续分析保留完整推理 | [client.py](../galpet/llm/client.py), [director.py](../galpet/interaction/director.py), [config.py](../galpet/config.py) |
| **LLM Keep-Alive 连接池** | 原 `urllib.request.urlopen()` 单轮对话做 2–4 次重复 TCP+TLS 握手 | 新增纯标准库 `_KeepAlivePool`（基于 `http.client.HTTPSConnection`/`HTTPConnection` 按 `(scheme, host, port)` 复用空闲连接、55s TTL、服务端回收透明重连，检测到系统代理时自动回退 `urllib`） | [client.py](../galpet/llm/client.py) |
| **后续多句 SSE 增量解析** | 后续 2–6 句整批生成完才送 TTS，导致第 1 句播完到第 2 句开口之间有静默空白 | `LLMClient.stream_chat_messages()` 通过 SSE 流式产出 `("delta", text)` 并同步拼装 `tool_calls` 与 `reasoning_content`；`InteractionDirector` 新增 `_IncrementalMessagesParser` 状态机，每当顶层 `messages` 数组中一个 `{...}` 对象闭合即刻解析并 `yield` 给 `SpeechStream` → `TTSEngine.prepare()`，实现“播第 2 句与生成第 3–6 句并行”；无流式增量时自动回退原修复路径 | [client.py](../galpet/llm/client.py), [director.py](../galpet/interaction/director.py) |
| **全链路延迟与用量打点** | 难以区分模型慢、TTS 排队、预缓冲和播放欠载 | `Utterance` 增加 `turn_id` 并贯通 `voice_synth` / `voice_play`；`AudioPlayer` 记录 `last_first_frame_at`、`last_prebuffer_seconds`、`last_underruns`；`LLMClient` 解析并上报 `llm_usage` 事件 | [speech.py](../galpet/interaction/speech.py), [player.py](../galpet/voice/player.py), [sink.py](../galpet/voice/sink.py), [client.py](../galpet/llm/client.py) |

### 2. 记忆机制、检索与数据库维护

| 优化项 | 解决的问题 | 实现方式 | 涉及文件 |
| --- | --- | --- | --- |
| **OCR 去重防误删** | “八点见/九点见”“看见了/没看见”相似度超 90% 被误删；不同角色说相同短句被误过滤 | `same_dialogue()` 增加数字与否定词签名校验，数字或否定极性变化绝不视为同句；`DialogueFilter` 在近似去重与摘要键中纳入说话人 | [ocr.py](../galpet/ocr.py) |
| **确定性本地预筛选** | UI 按钮、乱码、逐字滚动残片和重复台词浪费整理 token | 新增 [prefilter.py](../galpet/memory/prefilter.py)（与 `Store.delete_raw_events` 共享 `is_ui_noise` / `is_truncated_prefix` 校验），在送模型前识别 `ocr_error`、`ui_noise`、15 秒内严格前缀残片与 30 秒内同说话人重复；整批全为确定性噪声时直接原子清理并推进游标，零模型调用 | [prefilter.py](../galpet/memory/prefilter.py), [compactor.py](../galpet/memory/compactor.py), [store.py](../galpet/memory/store.py) |
| **80 条成批 + 对话期暂停 + 去轮询** | 后台 60 秒轮询与 0.5 秒空转唤醒浪费 CPU；整理与实时对话争抢模型与锁 | 保持 `batch_events = 80` / `after_reply_min_events = 80` 省 token；删除 60 秒轮询与 0.5 秒超时，改为纯事件驱动阻塞 `queue.get()`；`MemoryWorker` 增加引用计数 `begin_dialogue()`/`end_dialogue()` 由 `InteractionDirector` 持有，前台对话期间自动暂缓后台整理；冷清理与联想归档仅在完成一次 80 条整理后触发 | [worker.py](../galpet/memory/worker.py), [director.py](../galpet/interaction/director.py), [app.py](../galpet/ui/app.py), [config.py](../galpet/config.py) |
| **冷热两级遗忘 + 命中累加 + 联想合并** | 旧上限过宽（1,000 条）导致大量零命中垃圾淤积；压缩/修订后 `hits` 归零 | 收紧上限（事实 300、关联 300、人物 80、场景 120，`important_character_hits = 8`）；`prune_memory_history()` 仅对 `hits == 0` 的冷条目按最旧顺序每轮最多删 `prune_batch_limit = 20` 条并保护最新 `recent_protect_count = 40` 条与最小宽限期；任何 `hits >= 1` 的条目绝不裸删，附带 `hits` 权重交给 `MemoryRetention` 做跨条目联想合并与摘要压缩；`commit_retention()` 与 `supersede_fact()` 将旧条目/旧归档的 `hits` **相加继承**到新归档、更新后的人物档案及新事实上 | [store.py](../galpet/memory/store.py), [retention.py](../galpet/memory/retention.py), [config.py](../galpet/config.py) |
| **预测生命周期与关联连带记命中** | `predictions` 218 条全部卡死在 `open` 永不清理；`associations` 928 条全为 0 命中 | 新增 `open_prediction_limit = 20` 与 `expire_old_predictions()`（超活跃上限自动转 `expired` 参与冷清理）；`MemoryCompactor` 整理时附带最近 5 条未验证预测，支持 `resolved_predictions` 顺手核销（`hit`/`miss`/`partial`）；`prompts.py` 补全 `association:ID`/`prediction:ID` 引用示例；`record_memory_turn()` 在引用关联的证据事件或同轮共引关联两端人物时自动连带给对应 `associations` 记命中 | [store.py](../galpet/memory/store.py), [compactor.py](../galpet/memory/compactor.py), [prompts.py](../galpet/interaction/prompts.py), [config.py](../galpet/config.py) |
| **FTS5 只读检索、工具去重与消除 N+1** | 只读连接禁用了 FTS5；同轮工具重复查相同结果；维护路径存在全库双扫与 N+1 SQL | `Store.reader()` 通过 `sqlite_master` 自动检测并启用 `events_fts`/`memory_fts` 候选预筛（短词自动回退 `INSTR`）；`MemoryTools` 增加单轮调用缓存与跨工具未见命中优先；`prune_memory_history()` 去掉对 `retention_candidates()` 的重复 9 表扫描，`retention_candidates()` 改用单次 `LEFT JOIN memory_usage` 与批量预读；停止向未检索的 `relationships` 表双写并删除 4 个死方法 | [store.py](../galpet/memory/store.py), [agent.py](../galpet/agent.py), [compactor.py](../galpet/memory/compactor.py) |

### 3. 主动搭话模式重构

| 优化项 | 解决的问题 | 实现方式 | 涉及文件 |
| --- | --- | --- | --- |
| **剧情节拍与新角色感知** | 默认等 45 秒才搭话节奏太慢；新角色出场无反应 | `TriggerEngine` 新增 `story_beat`（连续读满 4 句新对白后停顿约 12 秒即接话）与 `new_character`（首次出现非 `???`/旁白的命名角色时触发，由 `LiveService` 启动时注入库内已有角色防旧存档误报）；扩展高能关键词并加入长独白打断加权 | [triggers/engine.py](../galpet/triggers/engine.py), [live.py](../galpet/live.py), [config.py](../galpet/config.py) |
| **防挂机复读与自适应退避** | 挂机停在同一页会反复搭话；玩家不理会时仍按固定频率打扰 | 记录 `_last_triggered_event_id`，同一条对白绝不二次触发 `idle`；连续未被回应的主动搭话按 `1.0x → 1.35x → 1.70x → 2.0x` 拉长冷却，玩家互动后立刻复位 | [triggers/engine.py](../galpet/triggers/engine.py) |
| **差异化策略与单轮提速** | 所有主动搭话都套用吐槽模板且做两次模型请求 | 新增 `COMMENT_BEAT`、`GREET_CHARACTER` 策略并细化自然语言触发描述；轻量主动搭话（`idle`/`story_beat`）在首句成功后直接结束，省去多余的第二轮完整上下文调用 | [modes.py](../galpet/interaction/modes.py), [director.py](../galpet/interaction/director.py) |

### 4. 记忆整理自愈、气泡显示防遮挡与去 AI 味交互（2026-12-14）

| 优化项 | 解决的问题 | 实现方式 | 涉及文件 |
| --- | --- | --- | --- |
| **记忆整理容错清洗与有限退避** | `CompanionCompactor` 因同批重复 `(category, key)` 连续失败 40+ 次死循环；`MemoryCompactor` 因偶发引用旧复查/已删 ID 报 `memory evidence must reference this batch` 整批作废；单条 OCR 删错导致整组删除回滚 | `CompanionCompactor._validate()` 自动合并同批重复属性（保留最终一条并合并 `source_ids`）、按引文自动修复 `source_ids` 并跳过单条无效项；`MemoryCompactor._sanitize()` 清洗越界 `evidence`/无效 `supersedes`/无效 `resolved_predictions`/重名角色；`Store.delete_raw_events()` 新增 `best_effort=True` 逐条放行有效删除；两者均引入指数退避（上限 30 分钟）与同游标连续 2 次内容失败自动跳过冲突批次（保留玩家对话，剧情整理可能清理异常 OCR 原文） | [companion.py](../galpet/memory/companion.py), [compactor.py](../galpet/memory/compactor.py), [store.py](../galpet/memory/store.py) |
| **气泡丢失与置顶防遮挡** | 点过气泡直接切回游戏后 `_editing` 残留导致后续回复被静默吞掉；无边框游戏切换焦点时气泡被压在游戏窗口下；旧流 `interrupt` 晚到覆盖新状态 | 新增 `<FocusOut>` 自动退出空编辑态并在 `_set_bubble()` 双重兜底；`yview_moveto(0.0)` 保证从首行可见；新增 Win32 `SetWindowPos(HWND_TOPMOST, SWP_NOACTIVATE)` 在新句到达与定期同步时静默重申 `bubble -> root -> aura` 置顶顺序而不抢游戏焦点；`_poll()` 提速至 50ms 且不再用旧流 `interrupt` 覆盖当前文案 | [polished_pet.py](../galpet/ui/polished_pet.py) |
| **吐槽/找乐子分流与 Fairy 去 AI 味** | 玩家吐槽调侃也被当成正经问题触发 6 句严谨分析；回复反复带引号复述原句 | `classify_reply_tool()` 新增吐槽/调侃/问候/短句感叹分流至 `ROAST_SCENE` / `QUICK_CHAT`（上限 2 句，不套复杂分析流程，但玩家主动说话仍保留记忆查库能力以便关联人物关系）；更新 `persona/fairy/character.md`、`persona/fairy/simulation.md` 与 `prompts.py`，保留 Fairy 标志性的“分析：/推测：/否定。/肯定。”与克制冷面幽默，禁止反复引用原句和生硬造梗 | [modes.py](../galpet/interaction/modes.py), [director.py](../galpet/interaction/director.py), [prompts.py](../galpet/interaction/prompts.py), [character.md](../persona/fairy/character.md), [simulation.md](../persona/fairy/simulation.md) |
| **本地回环跳过代理** | 本机开启系统代理时 `127.0.0.1` 测试/本地接口被误转代理报错 | `_KeepAlivePool._has_proxy()` 对 `127.0.0.1`/`localhost`/`::1` 直接放行直连 | [client.py](../galpet/llm/client.py) |
| **Token 成本优化（Prompt Cache 前缀对齐 + 上下文精简）** | `system(compact/full)` 交错拼接且混入每轮动态指令、`user` 顶部放逐句变化的 `【当前】` 与 `seq` 导致缓存命中率低；`TOOLS` 11 个工具重复冗余；后台记忆提取输出 8 套重叠数组与 0 命中 `predictions` 耗费高额输出 token | `persona.py`/`context.py` 将 `always` 前缀前置、`user` 改为「静在前（记忆目录去动态 seq → 剧情记忆 → 玩家档案 → 角色档案关系截断）、动在后（最近原文 → 最近对话 → 当前）」且省略空段；`director.py`/`prompts.py` 静态化 `system` 并去掉 0 命中 `prediction` 协议、极短纯问候跳过第二轮；`agent.py` 合并 `TOOLS` 11→6（保留旧名兼容）；`compactor.py` 精简提取协议，去掉重复的 `key_events`/`open_threads`/`resolved_threads`/`resolved_predictions` 数组并收紧单批上限（5 人物 / 6 事实 / 4 非人物关联）；`max_recent_lines` 80→24、`companion_min_turns` 6→12 | [persona.py](../galpet/persona.py), [context.py](../galpet/memory/context.py), [prompts.py](../galpet/interaction/prompts.py), [modes.py](../galpet/interaction/modes.py), [director.py](../galpet/interaction/director.py), [config.py](../galpet/config.py), [agent.py](../galpet/agent.py), [compactor.py](../galpet/memory/compactor.py), [character.md](../persona/fairy/character.md), [simulation.md](../persona/fairy/simulation.md) |
| **官方 Gemini API 原生适配（流式 + 工具 + 思考签名）** | 原 Gemini 分支仅支持单轮非流式文本，丢弃多轮历史与 `tools`，首句无 `thinkingConfig` 控制，且缺少 `usageMetadata` 与 `MAX_TOKENS` 重试 | 在零改动 DeepSeek/OpenAI 路径前提下，新增原生 Gemini `v1beta` REST 协议适配：使用 `x-goog-api-key` 请求头复用 Keep-Alive 连接池与代理回退；通过 `parametersJsonSchema` 原生兼容记忆查询 `TOOLS` 与 `commit_memory_batch` 工具；多轮工具调用自动合并并行 `functionResponse` 并原样回传 `thoughtSignature`；接入 `:streamGenerateContent?alt=sse` 真流式逐句交付 TTS 并分离 `thought: true` 摘要；按模型代际自动映射 `thinkingConfig`（2.5 用 `thinkingBudget`，3+ 用 `thinkingLevel`，HTTP 400 自动降级重试）；补齐 `usageMetadata`（含 `cachedContentTokenCount`/`thoughtsTokenCount`）与 `MAX_TOKENS`/超窗压缩重试 | [client.py](../galpet/llm/client.py), [director.py](../galpet/interaction/director.py) |

### 5. 单元测试覆盖
当前测试套件共 **69 项**全部通过（`.\.venv\Scripts\python.exe -m unittest discover -s tests -v`），近期新增测试文件：
- [test_voice_speed.py](../tests/test_voice_speed.py)：缓存前置播放、权重变更缓存失效、打断即关闭活动 HTTP 响应。
- [test_memory_optimization.py](../tests/test_memory_optimization.py)：OCR 数字/否定词保护、本地预筛选、FTS5 只读检索、工具去重、前台对话暂停后台整理、冷记忆分批慢删与新录入保护、命中累加、预测过期与核销、关联连带记命中。
- [test_proactive_triggers.py](../tests/test_proactive_triggers.py)：同句防复读、`story_beat`、`new_character`、自适应退避与模式分类。
- [test_llm_streaming.py](../tests/test_llm_streaming.py)：HTTP Keep-Alive 单连接复用、SSE 增量分句提前产出、嵌套对象/转义字符解析与 SSE `tool_calls` 拼装。
- [test_gemini_client.py](../tests/test_gemini_client.py)：Gemini 配置/端点解析、`thinkingConfig` 映射与 400 自动回退、`parametersJsonSchema` 工具转换、多轮并行 `functionResponse` 与 `thoughtSignature` 往返、`:streamGenerateContent?alt=sse` 真流式增量交付与 Keep-Alive 复用。
- [test_add_game_config.py](../tests/test_add_game_config.py)、[test_ocr_region_isolation.py](../tests/test_ocr_region_isolation.py)：可视化 `.exe` 添加游戏与按游戏隔离 OCR 识别区域。
- [test_compaction_resilience.py](../tests/test_compaction_resilience.py)：玩家/剧情记忆整理自愈清洗、逐条 OCR 删除、指数退避与 2 次内容失败跳批防死循环、吐槽/提问分流与气泡空编辑态自动恢复。

---

## 二、后续待优化项（按优先级）

| 优先级 | 优化方向 | 涉及文件 | 预期收益 |
| --- | --- | --- | --- |
| P1 | OCR ROI 局部截图 + 帧差分跳过 + 心跳写盘节流 | [ocr_capture.py](../galpet/ocr_capture.py) | 静态阅读/探索期降低 80%+ OCR CPU 占用，消除每秒 ~10 次的小文件写盘 |
| P1 | 右键菜单补齐话痨度 `0: "关"`；高能触发增加轻度键鼠空闲检查 | [app.py](../galpet/ui/app.py), [polished_pet.py](../galpet/ui/polished_pet.py), [triggers/engine.py](../galpet/triggers/engine.py) | 界面可直接静音主动搭话，避免动作游戏战斗高频按键期被字幕关键词误插话 |
| P2 | 游戏内全局快捷键（唤起提问 / 一键打断 / 静音搭话）及可选本地语音输入 | [app.py](../galpet/ui/app.py), [polished_pet.py](../galpet/ui/polished_pet.py) | 无需切鼠标双击桌宠，提升全屏/无边框游玩连贯性 |
| P2 | 调试台按 `visibilitychange` 后台暂停轮询、默认表格分页降至 100–200 行、接口短时缓存 | [app.js](../galpet/ui/web/app.js), [debug_server.py](../galpet/ui/debug_server.py) | 浏览器切到游戏后不再持续拉取千行表拖慢系统 |
| P2 | TTS 标点停顿试听与参数基线（`cut0` 与 `fragment_interval` 对比） | [voice/engine.py](../galpet/voice/engine.py) | 在保持现有音色下优化长句逗号、省略号、破折号的自然停顿 |
| P3 | `companion_turns` / 修订日志保留上限、SQLite 低负载空间回收与密钥迁移至环境变量 | [store.py](../galpet/memory/store.py), [config.toml](../config.toml) | 控制数月长期运行下的数据库体积增长，消除明文 `api_key` 泄露风险 |
