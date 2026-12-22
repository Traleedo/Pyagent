"""Tests for the MatrixTool PyAgent tool."""

import json

import pytest

from matrix_tool import MatrixTool


@pytest.fixture()
def tool():
    return MatrixTool()


# --- add -------------------------------------------------------------------


def test_add(tool):
    result = tool.forward("add", "[[1,2],[3,4]]", "[[5,6],[7,8]]")
    assert json.loads(result) == [[6, 8], [10, 12]]


def test_add_non_square(tool):
    result = tool.forward("add", "[[1,2,3]]", "[[4,5,6]]")
    assert json.loads(result) == [[5, 7, 9]]


# --- multiply --------------------------------------------------------------


def test_multiply(tool):
    result = tool.forward("multiply", "[[1,2],[3,4]]", "[[5,6],[7,8]]")
    assert json.loads(result) == [[19, 22], [43, 50]]


def test_multiply_rectangular(tool):
    result = tool.forward("multiply", "[[1,2,3],[4,5,6]]", "[[7,8],[9,10],[11,12]]")
    assert json.loads(result) == [[58, 64], [139, 154]]


# --- transpose -------------------------------------------------------------


def test_transpose_square(tool):
    result = tool.forward("transpose", "[[1,2],[3,4]]")
    assert json.loads(result) == [[1, 3], [2, 4]]


def test_transpose_rectangular(tool):
    result = tool.forward("transpose", "[[1,2,3],[4,5,6]]")
    assert json.loads(result) == [[1, 4], [2, 5], [3, 6]]


# --- determinant -----------------------------------------------------------


def test_determinant_2x2(tool):
    result = tool.forward("determinant", "[[1,2],[3,4]]")
    assert float(result) == pytest.approx(-2.0)


def test_determinant_3x3(tool):
    result = tool.forward("determinant", "[[6,1,1],[4,-2,5],[2,8,7]]")
    assert float(result) == pytest.approx(-306.0)


def test_determinant_1x1(tool):
    result = tool.forward("determinant", "[[7]]")
    assert float(result) == pytest.approx(7.0)


# --- error cases -----------------------------------------------------------


def test_error_unknown_operation(tool):
    with pytest.raises(ValueError, match="Unknown operation"):
        tool.forward("invert", "[[1,2],[3,4]]")


def test_error_add_shape_mismatch(tool):
    with pytest.raises(ValueError, match="shape mismatch"):
        tool.forward("add", "[[1,2],[3,4]]", "[[1,2,3]]")


def test_error_multiply_dimension_mismatch(tool):
    with pytest.raises(ValueError, match="dimension mismatch"):
        tool.forward("multiply", "[[1,2,3],[4,5,6]]", "[[1,2],[3,4]]")


def test_error_determinant_non_square(tool):
    with pytest.raises(ValueError, match="square"):
        tool.forward("determinant", "[[1,2,3],[4,5,6]]")


def test_error_missing_matrix_b_for_add(tool):
    with pytest.raises(ValueError, match="matrix_b is required"):
        tool.forward("add", "[[1,2],[3,4]]")


def test_error_missing_matrix_b_for_multiply(tool):
    with pytest.raises(ValueError, match="matrix_b is required"):
        tool.forward("multiply", "[[1,2],[3,4]]")


def test_error_non_rectangular(tool):
    with pytest.raises(ValueError, match="rectangular"):
        tool.forward("transpose", "[[1,2],[3]]")


def test_error_non_numeric_entry(tool):
    with pytest.raises(ValueError, match="not numeric"):
        tool.forward("transpose", "[[1,\"a\"],[3,4]]")


def test_error_invalid_json(tool):
    with pytest.raises(ValueError, match="invalid JSON"):
        tool.forward("transpose", "not json")


# --- tool contract ---------------------------------------------------------


def test_tool_definition_is_valid(tool):
    tool.validate_arguments()


def test_call_is_wrapped_by_base_class():
    tool = MatrixTool()
    assert json.loads(tool("transpose", "[[1,2]]")) == [[1], [2]]
