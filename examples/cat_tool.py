"""画小猫工具。

提供一个纯 Python（零依赖）的字符画小猫生成器，包装成 pyagent 的 ``Tool``，
可以直接交给 agent 使用。

支持的风格（style）：
    - sitting   坐着的猫（默认）
    - face      只有一个猫脸
    - sleeping  睡觉的猫

支持的表情（mood）：
    - happy     开心（默认）
    - sleepy    困
    - surprised 惊讶

输出是一段 ASCII 字符画（string），可以直接 print。
"""

from __future__ import annotations

from typing import Any

from pyagent.tool import Tool


class CatError(Exception):
    """画猫时抛出的错误。"""


# ---------------------------------------------------------------------------
# 字符画模板
# ---------------------------------------------------------------------------

# 每个风格对应若干行；{eye} 会被替换成表情的眼睛。
_TEMPLATES: dict[str, list[str]] = {
    "sitting": [
        r" /\_/\ ",
        r"( {eye}   {eye} )",
        r"(  w  )",
        r"( ~~~~ )",
        r" U    U",
    ],
    "face": [
        r" /\_/\ ",
        r"( {eye}   {eye} )",
        r"(  w  )",
        r" > ^ < ",
    ],
    "sleeping": [
        r" /\_/\ ",
        r"( {eye}   {eye} )",
        r"(  w  )",
        r" U----U",
        r"  z z z",
    ],
}

# 表情 -> 眼睛
_MOODS: dict[str, str] = {
    "happy": "^",
    "sleepy": "-",
    "surprised": "O",
}

_ALL_STYLES = set(_TEMPLATES)
_ALL_MOODS = set(_MOODS)


# ---------------------------------------------------------------------------
# 核心实现（纯函数，方便单测）
# ---------------------------------------------------------------------------


def normalize_style(style: Any) -> str:
    """校验并规范化风格名。"""
    if not isinstance(style, str):
        raise CatError(f"style must be a string, got {type(style).__name__}")
    normalized = style.strip().lower()
    if normalized not in _ALL_STYLES:
        raise CatError(
            f"unknown style {style!r}; expected one of {sorted(_ALL_STYLES)}"
        )
    return normalized


def normalize_mood(mood: Any) -> str:
    """校验并规范化表情名。"""
    if not isinstance(mood, str):
        raise CatError(f"mood must be a string, got {type(mood).__name__}")
    normalized = mood.strip().lower()
    if normalized not in _ALL_MOODS:
        raise CatError(f"unknown mood {mood!r}; expected one of {sorted(_ALL_MOODS)}")
    return normalized


def draw_cat(style: str = "sitting", mood: str = "happy", name: str = "") -> str:
    """画一只猫，返回字符画字符串。

    Args:
        style: 风格，见 ``_TEMPLATES``。
        mood: 表情，见 ``_MOODS``。
        name: 可选的名字，非空时会在猫下面加一行。
    """
    style = normalize_style(style)
    mood = normalize_mood(mood)

    if name is not None and not isinstance(name, str):
        raise CatError(f"name must be a string, got {type(name).__name__}")

    eye = _MOODS[mood]
    lines = [line.replace("{eye}", eye) for line in _TEMPLATES[style]]
    if name:
        lines.append(f"  -- {name.strip()} --")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# pyagent Tool 封装
# ---------------------------------------------------------------------------


class CatTool(Tool):
    name = "draw_cat"
    description = (
        "Draw a small ASCII-art cat. "
        "Choose a style (sitting, face, sleeping) and a mood "
        "(happy, sleepy, surprised); optionally give the cat a name. "
        "Returns the picture as a multi-line string."
    )
    inputs = {
        "style": {
            "type": "string",
            "description": "One of: sitting, face, sleeping",
            "nullable": True,
        },
        "mood": {
            "type": "string",
            "description": "One of: happy, sleepy, surprised",
            "nullable": True,
        },
        "name": {
            "type": "string",
            "description": "Optional cat name, printed under the picture",
            "nullable": True,
        },
    }
    output_type = "string"

    def forward(
        self,
        style: str | None = None,
        mood: str | None = None,
        name: str | None = None,
    ) -> str:
        return draw_cat(
            style="sitting" if style is None else style,
            mood="happy" if mood is None else mood,
            name="" if name is None else name,
        )


def cat_picture(style: str | None = None, mood: str | None = None, name: str | None = None) -> str:
    """便捷函数入口。"""
    return CatTool()(style=style, mood=mood, name=name)


__all__ = [
    "CatError",
    "CatTool",
    "cat_picture",
    "draw_cat",
    "normalize_mood",
    "normalize_style",
]
