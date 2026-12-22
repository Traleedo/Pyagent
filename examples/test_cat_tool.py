"""cat_tool 的单元测试。

运行：
    python -m pytest test_cat_tool.py -v
"""

from __future__ import annotations

import pytest

from pyagent.tool.tool import ToolExecutionError

from cat_tool import (
    CatError,
    CatTool,
    cat_picture,
    draw_cat,
    normalize_mood,
    normalize_style,
)


@pytest.fixture
def tool():
    return CatTool()


# ---------------------------------------------------------------------------
# 纯函数：draw_cat
# ---------------------------------------------------------------------------


def test_draw_cat_default():
    pic = draw_cat()
    assert pic
    assert len(pic.splitlines()) == 5
    # 默认风格 sitting + happy 的眼睛
    assert "^   ^" in pic
    assert "w" in pic


def test_draw_cat_all_styles():
    for style in ("sitting", "face", "sleeping"):
        pic = draw_cat(style=style)
        assert pic.strip()
        assert "(" in pic and ")" in pic


def test_draw_cat_face_style():
    pic = draw_cat(style="face")
    assert len(pic.splitlines()) == 4
    assert "> ^ <" in pic


def test_draw_cat_sleeping_style():
    pic = draw_cat(style="sleeping")
    lines = pic.splitlines()
    assert len(lines) == 5
    assert "z z z" in lines[-1]


def test_draw_cat_moods_change_eyes():
    assert "^" in draw_cat(mood="happy")
    assert "-" in draw_cat(mood="sleepy")
    assert "O" in draw_cat(mood="surprised")
    assert draw_cat(mood="happy") != draw_cat(mood="sleepy")


def test_draw_cat_with_name():
    pic = draw_cat(name="Tom")
    assert pic.splitlines()[-1] == "  -- Tom --"


def test_draw_cat_without_name_has_no_footer():
    assert "--" not in draw_cat()


def test_draw_cat_is_case_and_space_insensitive():
    assert draw_cat(style="  FACE ") == draw_cat(style="face")
    assert draw_cat(mood="Sleepy") == draw_cat(mood="sleepy")


def test_draw_cat_is_deterministic():
    assert draw_cat() == draw_cat()


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["dog", "", "  ", 3, None])
def test_normalize_style_rejects_bad(bad):
    with pytest.raises(CatError):
        normalize_style(bad)


@pytest.mark.parametrize("bad", ["angry", "", 3, None])
def test_normalize_mood_rejects_bad(bad):
    with pytest.raises(CatError):
        normalize_mood(bad)


def test_draw_cat_rejects_bad_style():
    with pytest.raises(CatError, match="unknown style"):
        draw_cat(style="dog")


def test_draw_cat_rejects_bad_mood():
    with pytest.raises(CatError, match="unknown mood"):
        draw_cat(mood="angry")


def test_draw_cat_rejects_non_string_name():
    with pytest.raises(CatError, match="name must be a string"):
        draw_cat(name=42)


# ---------------------------------------------------------------------------
# Tool 封装
# ---------------------------------------------------------------------------


def test_tool_defaults(tool):
    assert tool() == draw_cat()


def test_tool_style_and_mood(tool):
    assert tool(style="face", mood="surprised") == draw_cat(
        style="face", mood="surprised"
    )


def test_tool_with_name(tool):
    assert tool(name="Mimi").endswith("-- Mimi --")


def test_tool_none_arguments_use_defaults(tool):
    assert tool(style=None, mood=None, name=None) == draw_cat()


def test_tool_reports_bad_style_as_tool_error(tool):
    with pytest.raises(ToolExecutionError, match="unknown style"):
        tool(style="dog")


def test_tool_reports_bad_mood_as_tool_error(tool):
    with pytest.raises(ToolExecutionError, match="unknown mood"):
        tool(mood="angry")


def test_tool_convenience_function():
    assert cat_picture(style="sleeping", mood="sleepy") == draw_cat(
        style="sleeping", mood="sleepy"
    )


def test_tool_metadata_is_valid():
    t = CatTool()
    assert t.name == "draw_cat"
    assert t.output_type == "string"
    assert set(t.inputs) == {"style", "mood", "name"}


def test_tool_prompt_block():
    prompt = CatTool().to_tool_calling_prompt()
    assert "draw_cat" in prompt
    assert "style" in prompt


def test_tool_output_is_plain_text(tool):
    pic = tool()
    assert isinstance(pic, str)
    assert "\\" in pic  # 猫耳朵里的反斜杠
