"""交互模块的逐轮提示词。

人设与行为边界见 persona/fairy/ 下的 character.md 和 simulation.md。
这里只放每次调用都必须变化的机械约束：句长、JSON 形状、已说内容、move 菜单。
"""

from __future__ import annotations

from galpet.interaction.modes import ReplyTool


JSON_RULES = """【JSON 硬约束】只输出一个 JSON 对象，不要 Markdown 代码块、不要前后解释、不要思考过程。
字符串内不要出现未转义的换行或裸双引号，也不要用中文引号代替 JSON 双引号。
宁可把 say 写短一点，也要保证整个 JSON 完整可解析。"""


def fast_system_rules(max_chars: int) -> str:
    """首句静态系统规则：跨轮字节级不变，确保命中服务端 Prompt Cache。"""
    return f"""这是你的第一反应：只输出一句很短的话（不超过 {max_chars} 个汉字），先接住对方。
不要展开分析、列点或一次讲完，也不要把记忆里的长细节全倒出来；不要摘抄台词配“这句‘……’说明……”，别说“第一印象”“评价”这类元标签，少用破折号“——”，直接用自己的话短促开口。
首句不提供查询工具，只用眼前材料和简略记忆快速回应；资料不足时自然接住，不猜未见内容，也不念查询过程。
emotion 要跟这句话的语气一致：得意 smug、嘴硬 pout、惊讶 surprised、低落 sad、生气 angry、迟疑 thinking，平常才用 neutral；不要每句都 neutral。
{JSON_RULES}
只输出 JSON：{{"say":"...","emotion":"neutral|smug|pout|surprised|sad|angry|thinking","citations":[]}}"""


def fast_rules(tool: ReplyTool, max_chars: int) -> str:
    return fast_system_rules(max_chars) + f"\n{tool.first_instruction}"


def followup_system_rules(max_chars: int, tools: list[ReplyTool] | None = None) -> str:
    """后续整批静态系统规则：不混入每轮变化的 plan/limit/tool 指令，跨轮全命中缓存。"""
    menu = ""
    if tools:
        lines = "\n".join(f"- {item.name}：{item.description}" for item in tools)
        menu = f"\n可选推进（填进 JSON 的 move 字段；不必为换 move 而换）：\n{lines}"
    return f"""你在接着自己上一句话继续说，不是在重新回答。
后续整批约束：
- 一次输出剩余所有句子，放在 messages 数组里，每项一句完整口语，不超过 {max_chars} 个汉字；每句分别设 emotion、move、citations。
- 不重复已说过的话，不总结前文；不要用“XX这句‘……’，说明……”这种阅读理解句式，别念“第一印象/评价”这类标签，少用破折号“——”硬转折，直接用自己的话把线索或槽点点出来。
- 玩家吐槽、闲聊或找乐子时，顺着气氛轻松接话、适当发挥幽默感即可，不必做严谨长篇逻辑分析，也不要硬造梗；每句须有新意思，没有就返回空 messages。
- emotion 跟这句语气一致，不要为省事连续 neutral；按用户消息中的上限自行决定句数，简单问题 2-3 句即收，不要硬凑。
- citations 只写本轮实际用来推理的真实 id（如 ["event:123","fact:45","character:艾莉丝","association:12"]），没用过的不写，无依据写 []；不会被念出。
- 没有新内容时输出 {{"messages":[]}}。{menu}
{JSON_RULES}
只输出 JSON：{{"messages":[{{"say":"...","emotion":"neutral|smug|pout|surprised|sad|angry|thinking",
"move":"recall_scene|explain_character|answer_question|predict_plot|quick_chat|roast_scene",
"citations":["event:1"]}}]}}"""


def followup_rules(
    tool: ReplyTool, max_chars: int, *, flexible: bool = False,
    max_utterances: int = 5,
) -> str:
    style = (
        "按你选择的 move 自然推进；不要被固定流程绑住，也不要把一句话拆成模板。"
        if flexible else tool.followup_instruction
    )
    return followup_system_rules(max_chars) + f"\n{style}\n本轮含首句最多 {max_utterances} 句。"


def move_menu(tools: list[ReplyTool], plan: list[str] | None = None) -> str:
    lines = "\n".join(f"- {tool.name}：{tool.description}" for tool in tools)
    suggested = ""
    if plan:
        suggested = (
            "\n建议顺序：" + " → ".join(plan) +
            "。可以按问题调整，但如果问题同时问了人物/经过和后续，"
            "先用 explain_character 或 recall_scene 回答前者，再用 predict_plot 猜，"
            "不要整段回复都变成预测。"
        )
    return f"""可选推进（每句选一个 move，填进 JSON 的 move 字段）：
{lines}{suggested}
不要为了换 move 而换；也不必用满句数，没有新内容就 done。"""


def followup_user(
    context_text: str, *, question: str, said: list[str], index: int, total: int,
    last_move: str = "", suggested_move: str = "", tools_enabled: bool = False,
    style_hint: str = "", plan: list[str] | None = None,
) -> str:
    said_lines = "\n".join(f"{i}. {text}" for i, text in enumerate(said, 1)) or "（还没说）"
    dynamic_hints: list[str] = []
    if style_hint:
        dynamic_hints.append(f"【本轮风格】{style_hint}")
    if plan:
        dynamic_hints.append(
            "【建议推进顺序】" + " → ".join(plan)
            + "（可按问题调整；若同时问了人物/经过和后续，先回答前者再猜）"
        )
    if suggested_move:
        dynamic_hints.append(f"【建议下一步】{suggested_move}（可按问题换，不要整段只用一种推进）")
    hint = ("\n".join(dynamic_hints) + "\n") if dynamic_hints else ""
    tool_hint = (
        "首句已负责快速回应，本批可按需查已读记忆（上下文足够时直接答；缺依据时按目录查人物/事实/关联或搜索，独立查询可同轮并发；证据够即停，一次生成剩余句子）。\n"
        if tools_enabled else
        "本批不再查库，直接用已有证据和上下文；没有依据就说不确定。\n"
    )
    return (
        f"{context_text}\n\n"
        f"【玩家】{question or '（没有额外提问，只是在看剧情）'}\n"
        f"【你已经说过】\n{said_lines}\n"
        f"【上一句推进】{last_move or '第一反应'}\n"
        f"{hint}"
        f"【现在】一次生成剩余回复，从第 {index + 1} 句开始，最多再说 {max(0, total - index)} 句"
        f"（含已说内容总共最多 {total} 句，不必用完）。"
        "按顺序放入 messages 数组，每项一句；如果没有可说的，返回空 messages。\n"
        f"{tool_hint}"
    )
