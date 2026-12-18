"""语音呼名共用的文本工具：句首呼名匹配与播报文本清洗。

被 voice_agents（配置驱动的呼名分发：command 子进程 / queue 任务中转）使用。
"""

import re

VOICE_HINT = "（回复会被语音播报：请用中文口语简短回答，不超过 80 字，不要用 Markdown、列表或代码块。）"

# 招呼语按长度降序，避免 hi 先吃掉 hey/hei 的开头
_GREETINGS = ("hey", "hei", "hi", "嗨", "嘿")
# 句首的引语：允许「问一下 hermes 现在几点」「请问 hermes …」这类自然说法。
# 不收单字「对/和」：如「对 hermes 这个工具你怎么看」会被当成呼名任务派给 agent（muse 评审组合风险）。
_LEAD_INS = ("帮我问问", "帮我问一下", "帮我问", "问一下", "问下", "问问", "请问", "麻烦", "找", "叫", "让", "跟")
_ASCII_ALNUM = re.compile(r"[A-Za-z0-9]")
_ASCII_TOKEN = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]")
_SEP = r"[\s,，、.。!！?？:：]*"
_TRAILING_PUNCT = " \t\r\n,，、.。!！?？:："


def _name_pattern(name: str):
    tokens = _ASCII_TOKEN.findall(name)
    if not tokens:
        return None
    body = r"\s*".join(re.escape(t) for t in tokens)
    if _ASCII_ALNUM.match(tokens[0]):
        body = r"(?<![A-Za-z0-9])" + body
    if _ASCII_ALNUM.match(tokens[-1]):
        body = body + r"(?![A-Za-z0-9])"
    return body


def _prefix_pattern() -> str:
    words = sorted(set(_GREETINGS) | set(_LEAD_INS), key=len, reverse=True)
    alts = "|".join(re.escape(w) for w in words)
    return rf"(?:(?:{alts}){_SEP})*"


def match_call(text: str, names):
    """句首呼名匹配。命中返回 (content, only_name)，未命中返回 None。

    规则：句首允许招呼语与引语任意组合（「嗨」「问一下」「请问」），再跟称呼；
    称呼后允许标点/空格；英文称呼结尾不得紧跟字母数字（"hermescode" 不算）。
    names 必须是非空列表；按长度降序匹配。
    """
    if not text or not names:
        return None
    stripped = text.strip()
    if not stripped:
        return None
    prefix = _prefix_pattern()
    for name in sorted([str(n).strip() for n in names if str(n).strip()], key=len, reverse=True):
        try:
            body = _name_pattern(name)
            if body is None:
                continue
            pattern = re.compile(
                rf"^{prefix}{body}{_SEP}(?P<rest>.*)$",
                re.IGNORECASE | re.DOTALL,
            )
            found = pattern.match(stripped)
        except re.error:
            # 坏配置（名字含正则异常字符等）不得让对话每句都挂掉：跳过该名。
            continue
        if not found:
            continue
        rest = found.group("rest").strip().strip(_TRAILING_PUNCT).strip()
        return rest, not rest
    return None


def clean_reply(text: str, max_chars: int = 300) -> str:
    """去掉 Markdown 记号并压成一行，供语音播报。"""
    if not text:
        return ""
    out = text.strip()
    out = re.sub(r"```[\s\S]*?```", " ", out)
    out = re.sub(r"^#{1,6}\s*", "", out, flags=re.MULTILINE)
    out = re.sub(r"[*_`>#]+", "", out)
    out = re.sub(r"^\s*[-+]\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"^\s*\d+[.)]\s+", "", out, flags=re.MULTILINE)
    out = re.sub(r"\s+", " ", out).strip()
    if max_chars and len(out) > max_chars:
        out = out[:max_chars].rstrip("，,、；;：: ") + "。"
    return out
