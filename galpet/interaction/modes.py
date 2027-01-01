"""不同回复要求的“回复工具”。

每类问题带自己的提示词、句数上限、记忆详细度和是否允许查记忆。
分类只用关键词，不额外调用模型，保证第一句的延迟不受分类影响。
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ReplyTool:
    name: str
    description: str
    max_utterances: int
    detail: str  # brief / detailed / auto
    allow_tools: bool
    first_instruction: str
    followup_instruction: str


QUICK_CHAT = ReplyTool(
    name="quick_chat",
    description="短聊、闲聊、顺口接话，最多两句。",
    max_utterances=2,
    detail="brief",
    allow_tools=False,
    first_instruction="顺着玩家的语气自然接话，一句短促有态度的反应；不用端着做严谨分析，也别复述原句。",
    followup_instruction="可按需查人物关系或前情补一句轻松的看法、调侃或反问，不用严谨剖析，也不用硬造梗；没新意思就返回空 messages。",
)

PET_CHAT = ReplyTool(
    name="quick_chat",
    description="直接和玩家斗嘴、闲聊互动，最多两句。",
    max_utterances=2,
    detail="brief",
    allow_tools=False,
    first_instruction="玩家在直接和你（Fairy）互动或斗嘴；直接接住对方对你的评价或调侃，不要撇下玩家自顾自聊剧情。",
    followup_instruction="接着顺着和玩家的互动回一两句（可自信反驳、嘴硬或带点冷面幽默，必要时顺手拿眼前剧情当例子证明自己有用），绝不要转去复述或总结剧情；没新意思就返回空 messages。",
)

ANSWER_QUESTION = ReplyTool(
    name="answer_question",
    description="回答玩家的问题；直接给判断、顺手补一句点子，像正常聊天。",
    max_utterances=3,
    detail="brief",
    allow_tools=True,
    first_instruction="先自然接住问题，用自己的话给一句短判断或反应；不要照抄角色原句，也不要一次说完。",
    followup_instruction="像一起看剧情那样用自己的话补原因或看法；不要按固定报告格式，不要反复引用台词原句。",
)

RECALL_SCENE = ReplyTool(
    name="recall_scene",
    description="回顾经过、原因、证据或伏笔；用自己的话按时间线说清楚。",
    max_utterances=5,
    detail="detailed",
    allow_tools=True,
    first_instruction="先给一句自然的回顾开头，别一次倒完；如果玩家还要你猜后续，先把经过说清楚。",
    followup_instruction="用自己的话补经过、因果或关键细节，不要照抄大段台词原句；一句一个点，不确定就直说。",
)

EXPLAIN_CHARACTER = ReplyTool(
    name="explain_character",
    description="说明人物身份、性格、关系；用自己的话概括，不摘抄原句。",
    max_utterances=4,
    detail="detailed",
    allow_tools=True,
    first_instruction="直接用自己的话说对这个人的判断或身份；如果玩家还要你猜后续，第一句先别猜。",
    followup_instruction="再补性格、动机或关系；用自己的话概括行为，不要写“这句‘……’说明……”；信息不足就直说。",
)

PREDICT_PLOT = ReplyTool(
    name="predict_plot",
    description="基于已读内容猜后续，口语自然，最多三句。",
    max_utterances=3,
    detail="brief",
    allow_tools=False,
    first_instruction="先接住玩家的猜测，给一句短促有立场的反应，别急着列长理由。",
    followup_instruction="用自己的话给一两个靠谱或带点推测感的猜测，绝不剧透未读内容。",
)

ROAST_SCENE = ReplyTool(
    name="roast_scene",
    description="一起吐槽或调侃当前人物/桥段，轻松接话，最多两句。",
    max_utterances=2,
    detail="brief",
    allow_tools=False,
    first_instruction="接住眼前的槽点，用自己的话来一句利落的吐槽或反应；别复述原句，别正经长篇分析。",
    followup_instruction="可按需查人物关系或前情再补一句自然调侃或轻判断，点到为止，不要严谨说教，也不要硬造梗；没新点子就结束。",
)

COMMENT_BEAT = ReplyTool(
    name="comment_beat",
    description="顺着刚看完的一小段剧情随口接一句。",
    max_utterances=1,
    detail="brief",
    allow_tools=False,
    first_instruction="顺着刚才这段对话随口接一句（反问、吐槽或直接下个短判断），不要摘抄原句，也不要用“这说明”。",
    followup_instruction="无需继续展开。",
)

GREET_CHARACTER = ReplyTool(
    name="greet_character",
    description="对刚露面的新角色随口提一句最抓眼的地方，最多两句。",
    max_utterances=2,
    detail="brief",
    allow_tools=False,
    first_instruction="新角色刚露面，直接挑最抓眼或古怪的地方短促说一句或反问一句；绝不说“第一印象”“给个评价”这类词，不编造未读设定。",
    followup_instruction="只有看出明显反常或和前情有联系才补一句短判断，绝不总结刚才发生了什么；没有就返回空 messages。",
)

# 让模型在回复过程中自行选择推进方式；描述会直接进入后续句提示词。
MOVE_BY_NAME = {
    tool.name: tool
    for tool in (RECALL_SCENE, EXPLAIN_CHARACTER, ANSWER_QUESTION,
                 PREDICT_PLOT, QUICK_CHAT, ROAST_SCENE, COMMENT_BEAT, GREET_CHARACTER)
}
MOVE_ORDER = (RECALL_SCENE, EXPLAIN_CHARACTER, ANSWER_QUESTION,
              PREDICT_PLOT, QUICK_CHAT, ROAST_SCENE)


def get_reply_tool(name: str) -> ReplyTool | None:
    return MOVE_BY_NAME.get(name)


# “剧透”常出现在“不要剧透”里，不能单独作为预测意图。
_PREDICT_WORDS = ("猜", "后面", "接下来", "以后", "结局", "会不会")
_RECALL_WORDS = ("回顾", "经过", "刚才", "发生了什么", "详细", "为什么",
                 "证据", "之前", "前面", "来龙去脉", "怎么回事", "伏笔")
_CHARACTER_WORDS = ("是谁", "关系", "人设", "性格", "介绍", "什么样的人",
                    "怎么样的人", "身份")
_QUESTION_WORDS = ("?", "？", "吗", "什么", "怎么", "为啥", "啥意思", "哪",
                   "谁", "多少", "几个", "解释", "分析", "整理", "总结", "讲讲", "说说")
_BANTER_WORDS = (
    "哈哈", "笑死", "乐死", "找乐子", "离谱", "好装", "真装", "能装", "装模作样",
    "好烦", "好搞笑", "搞笑", "太草", "抽象", "绷不住", "难绷", "逆天", "无语",
    "好欠", "演起来", "太会演", "又来了", "太扯", "鬼扯", "吐槽", "调侃",
    "牛逼", "好中二", "中二", "好家伙", "卧槽", "我靠", "啥玩意", "双标",
    "好拖", "好无聊", "服了", "真逗", "笑发财", "有病",
)
_GREETING_WORDS = (
    "在吗", "你好", "早安", "晚安", "辛苦了", "谢谢", "感谢",
    "闭嘴", "别吵", "安静", "等一下", "停一下", "继续",
)
_SINGLE_SENTENCE_GREETINGS = frozenset({
    "在吗", "在不在", "你好", "嗨", "哈喽", "早", "早安", "早上好",
    "午安", "晚安", "拜拜", "再见", "辛苦了", "谢谢", "谢谢你", "感谢",
    "多谢", "闭嘴", "别吵", "别说话", "安静", "安静点", "安静一下",
    "等一下", "稍等", "停", "停一下", "继续", "好的", "收到", "明白", "ok",
})
_GREETING_STRIP_RE = re.compile(r"^(?:fairy|小助手|助手)[,，:：\s]*|[\s，。！？!?,~～…·呀啊哈嘛呢吧哦呐啦]+$", re.IGNORECASE)


_PET_TEASE_WORDS = (
    "废物", "智障", "人工智障", "笨蛋", "好笨", "真笨", "好蠢", "真蠢", "傻",
    "没用", "行不行", "卡了吗", "卡住了", "死机", "坏掉了", "电费", "夸夸你",
    "喜欢你", "讨厌你", "真厉害", "真聪明", "好聪明", "好棒", "真棒", "傲娇",
    "嘴硬", "发呆", "睡着", "在干嘛", "干嘛呢", "不说话",
)
_PET_PLOT_EXCLUDE = (
    "剧情", "角色", "故事", "这作", "这段", "这句", "这个", "那个", "这人",
    "他", "她", "它", "分析", "解释", "讲讲", "说说", "整理", "总结", "谁", "哪",
)
_PET_DIRECT_RE = re.compile(
    r"^(?:(?:fairy|小助手|助手)[,，:：\s]*)?(?:你是|你是不是|你真|你好|你太|你行|你在|你干|你怎么|你卡|你坏|你别|你喜欢|你讨厌)",
    re.IGNORECASE,
)


def _is_serious_question(user_text: str) -> bool:
    return any(word in user_text for word in _QUESTION_WORDS)


def _is_pet_direct_chat(user_text: str) -> bool:
    """玩家直接和桌宠斗嘴、夸奖、调侃或聊桌宠自身状态，而非询问剧情/角色。"""
    if len(user_text) > 20:
        return False
    if any(word in user_text for word in _PET_PLOT_EXCLUDE):
        return False
    if any(word in user_text for word in _PET_TEASE_WORDS):
        return True
    return bool(_PET_DIRECT_RE.match(user_text))


def is_single_sentence_greeting(user_text: str) -> bool:
    """仅对极短、明确只需一句回应的纯问候或静默/控制指令返回 True。

    普通吐槽、剧情评论或带追问的句子绝不命中，避免误跳过第二轮查库回复。
    """
    raw = user_text.strip()
    if not raw or len(raw) > 10:
        return False
    cleaned = _GREETING_STRIP_RE.sub("", raw).strip().lower()
    return cleaned in _SINGLE_SENTENCE_GREETINGS


def classify_reply_tool(trigger_kind: str, user_text: str = "") -> ReplyTool:
    """按触发类型和玩家措辞选第一句从哪种推进开始；不调用模型。

    同时问了人物/回顾和后续时，先从理解开始，不要直接一路猜；
    玩家在吐槽、调侃或随口闲聊时走轻量接梗模式，避免端着架子做长篇分析。
    """
    text = user_text.strip()
    if not text:
        if trigger_kind == "story_beat":
            return COMMENT_BEAT
        if trigger_kind == "new_character":
            return GREET_CHARACTER
        if trigger_kind == "intensity":
            return ROAST_SCENE
        if trigger_kind == "idle":
            return QUICK_CHAT
        return QUICK_CHAT

    has_predict = any(word in text for word in _PREDICT_WORDS)
    has_recall = any(word in text for word in _RECALL_WORDS)
    has_character = any(word in text for word in _CHARACTER_WORDS)
    if has_recall:
        return RECALL_SCENE
    if has_character:
        return EXPLAIN_CHARACTER
    if has_predict:
        return PREDICT_PLOT

    if is_single_sentence_greeting(text):
        return QUICK_CHAT
    if _is_pet_direct_chat(text):
        return PET_CHAT
    if len(text) <= 12 and any(word in text for word in _GREETING_WORDS):
        return QUICK_CHAT
    is_question = _is_serious_question(text)
    if any(word in text for word in _BANTER_WORDS) and not is_question:
        return ROAST_SCENE
    # 短句随口吐槽/感叹（无明确疑问词）走轻量接话，不做正经查库分析。
    if len(text) <= 16 and not is_question:
        return QUICK_CHAT
    return ANSWER_QUESTION


def suggest_flow(user_text: str, start: ReplyTool) -> list[str]:
    """给模型一个建议的推进顺序；模型仍可在每句覆盖 move。"""
    if not user_text:
        return [start.name]
    has_predict = any(word in user_text for word in _PREDICT_WORDS)
    has_recall = any(word in user_text for word in _RECALL_WORDS)
    has_character = any(word in user_text for word in _CHARACTER_WORDS)

    plan = [start.name]
    if has_character:
        _append_once(plan, EXPLAIN_CHARACTER.name)
    if has_recall:
        _append_once(plan, RECALL_SCENE.name)
    if has_character or has_recall:
        _append_once(plan, ANSWER_QUESTION.name)
    if has_predict:
        _append_once(plan, PREDICT_PLOT.name)
    _append_once(plan, QUICK_CHAT.name)
    return plan


def _append_once(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)
