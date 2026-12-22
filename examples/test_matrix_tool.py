"""matrix_tool 的单元测试。

运行：
    python -m pytest test_matrix_tool.py -v
"""

from __future__ import annotations

import math

import pytest

from pyagent.tool.tool import ToolExecutionError

from matrix_tool import (
    MatrixError,
    MatrixTool,
    add,
    determinant,
    identity,
    inverse,
    matrix_operation,
    multiply,
    power,
    scale,
    subtract,
    transpose,
)


def approx_matrix(m, tol=1e-9):
    """把矩阵转成 nested approx，用于浮点比较。"""
    return [[pytest.approx(v, abs=tol) for v in row] for row in m]


@pytest.fixture
def tool():
    return MatrixTool()


# ---------------------------------------------------------------------------
# 加法 / 减法
# ---------------------------------------------------------------------------


def test_add():
    a = [[1, 2], [3, 4]]
    b = [[5, 6], [7, 8]]
    assert add(a, b) == [[6, 8], [10, 12]]


def test_add_shape_mismatch():
    with pytest.raises(MatrixError, match="same shape"):
        add([[1, 2]], [[1], [2]])


def test_subtract():
    a = [[5, 6], [7, 8]]
    b = [[1, 2], [3, 4]]
    assert subtract(a, b) == [[4, 4], [4, 4]]


def test_subtract_shape_mismatch():
    with pytest.raises(MatrixError):
        subtract([[1, 2], [3, 4]], [[1, 2, 3]])


# ---------------------------------------------------------------------------
# 乘法
# ---------------------------------------------------------------------------


def test_multiply_2x2():
    a = [[1, 2], [3, 4]]
    b = [[5, 6], [7, 8]]
    assert multiply(a, b) == [[19, 22], [43, 50]]


def test_multiply_rectangular():
    a = [[1, 2, 3], [4, 5, 6]]  # 2x3
    b = [[7, 8], [9, 10], [11, 12]]  # 3x2
    assert multiply(a, b) == [[58, 64], [139, 154]]
    assert transpose(multiply(a, b)) == [[58, 139], [64, 154]]


def test_multiply_identity_is_neutral():
    a = [[1, 2, 3], [4, 5, 6]]
    assert multiply(a, identity(3)) == a
    assert multiply(identity(2), a) == a


def test_multiply_by_scalar():
    assert multiply([[1, 2], [3, 4]], 2) == [[2, 4], [6, 8]]
    assert scale([[1, 2]], 0.5) == [[0.5, 1.0]]


def test_multiply_shape_mismatch():
    with pytest.raises(MatrixError, match="shape mismatch"):
        multiply([[1, 2, 3]], [[1, 2], [3, 4]])  # (1,3) x (2,2)


# ---------------------------------------------------------------------------
# 转置
# ---------------------------------------------------------------------------


def test_transpose():
    assert transpose([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]


def test_transpose_involution():
    a = [[1, 2, 3], [4, 5, 6]]
    assert transpose(transpose(a)) == a


def test_transpose_square():
    assert transpose([[1, 2], [3, 4]]) == [[1, 3], [2, 4]]


# ---------------------------------------------------------------------------
# 行列式
# ---------------------------------------------------------------------------


def test_determinant_1x1():
    assert determinant([[7]]) == 7.0


def test_determinant_2x2():
    assert determinant([[1, 2], [3, 4]]) == -2.0


def test_determinant_3x3():
    m = [[6, 1, 1], [4, -2, 5], [2, 8, 7]]
    assert determinant(m) == -306.0


def test_determinant_singular_is_zero():
    assert determinant([[1, 2], [2, 4]]) == 0.0


def test_determinant_triangular():
    assert determinant([[1, 2, 3], [0, 5, 6], [0, 0, 9]]) == 45.0


def test_determinant_identity():
    for n in (1, 3, 5):
        assert determinant(identity(n)) == 1.0


def test_determinant_requires_square():
    with pytest.raises(MatrixError, match="square"):
        determinant([[1, 2, 3], [4, 5, 6]])


# ---------------------------------------------------------------------------
# 逆矩阵
# ---------------------------------------------------------------------------


def test_inverse_2x2():
    a = [[4, 7], [2, 6]]
    assert inverse(a) == approx_matrix([[0.6, -0.7], [-0.2, 0.4]])


def test_inverse_3x3_roundtrip():
    a = [[1, 2, 3], [0, 1, 4], [5, 6, 0]]
    inv = inverse(a)
    assert multiply(a, inv) == approx_matrix(identity(3))
    assert multiply(inv, a) == approx_matrix(identity(3))


def test_inverse_diagonal():
    a = [[2, 0], [0, 4]]
    assert inverse(a) == approx_matrix([[0.5, 0.0], [0.0, 0.25]])


def test_inverse_singular_raises():
    with pytest.raises(MatrixError, match="singular"):
        inverse([[1, 2], [2, 4]])


def test_inverse_requires_square():
    with pytest.raises(MatrixError, match="square"):
        inverse([[1, 2, 3], [4, 5, 6]])


# ---------------------------------------------------------------------------
# 单位矩阵 / 幂
# ---------------------------------------------------------------------------


def test_identity():
    assert identity(1) == [[1.0]]
    assert identity(3) == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def test_identity_rejects_bad_size():
    for bad in (0, -1, 2.5, True, "3"):
        with pytest.raises(MatrixError):
            identity(bad)


def test_power_zero_is_identity():
    a = [[1, 2], [3, 4]]
    assert power(a, 0) == identity(2)


def test_power_one():
    a = [[1, 2], [3, 4]]
    assert power(a, 1) == a


def test_power_three():
    a = [[1, 2], [3, 4]]
    assert power(a, 3) == [[37, 54], [81, 118]]
    assert power(a, 3) == multiply(multiply(a, a), a)


def test_power_negative_is_inverse_power():
    a = [[2, 0], [0, 4]]
    assert power(a, -1) == approx_matrix(inverse(a))
    assert power(a, -2) == approx_matrix([[0.25, 0.0], [0.0, 0.0625]])


def test_power_requires_square():
    with pytest.raises(MatrixError, match="square"):
        power([[1, 2, 3]], 2)


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [[]],
        [1, 2, 3],
        [[1, 2], [3]],
        [[1, 2], [3, "4"]],
        [[1, 2], [3, None]],
        [[1, 2], [3, True]],
        "not a matrix",
        None,
    ],
)
def test_parse_rejects_bad_matrix(bad):
    with pytest.raises(MatrixError):
        transpose(bad)


def test_negative_zero_is_cleaned():
    assert subtract([[0]], [[0]]) == [[0.0]]
    assert math.copysign(1, transpose([[0.0]])[0][0]) == 1.0


def test_roundoff_is_cleaned():
    # 0.1+0.2 类误差不应泄漏到结果里
    assert add([[0.1]], [[0.2]]) == [[0.3]]


# ---------------------------------------------------------------------------
# Tool 封装
# ---------------------------------------------------------------------------


def test_tool_add(tool):
    assert tool("add", a=[[1, 2]], b=[[3, 4]]) == [[4.0, 6.0]]


def test_tool_multiply_scalar(tool):
    assert tool("multiply", a=[[1, 2]], b=3) == [[3.0, 6.0]]


def test_tool_transpose(tool):
    assert tool("transpose", a=[[1, 2, 3], [4, 5, 6]]) == [
        [1.0, 4.0],
        [2.0, 5.0],
        [3.0, 6.0],
    ]


def test_tool_determinant(tool):
    assert tool("determinant", a=[[1, 2], [3, 4]]) == -2.0


def test_tool_inverse(tool):
    assert tool("inverse", a=[[4, 7], [2, 6]]) == approx_matrix(
        [[0.6, -0.7], [-0.2, 0.4]]
    )


def test_tool_identity(tool):
    assert tool("identity", n=2) == [[1.0, 0.0], [0.0, 1.0]]


def test_tool_power(tool):
    assert tool("power", a=[[1, 2], [3, 4]], n=2) == [[7.0, 10.0], [15.0, 22.0]]


def test_tool_operation_is_case_insensitive(tool):
    assert tool("  ADD ", a=[[1]], b=[[2]]) == [[3.0]]


def test_tool_unknown_operation(tool):
    with pytest.raises(ToolExecutionError, match="unknown operation"):
        tool("solve", a=[[1]])


def test_tool_missing_arguments(tool):
    with pytest.raises(ToolExecutionError, match="requires the 'a' argument"):
        tool("transpose")
    with pytest.raises(ToolExecutionError, match="requires the 'b' argument"):
        tool("add", a=[[1]])
    with pytest.raises(ToolExecutionError, match="requires the 'n' argument"):
        tool("identity")


def test_tool_reports_shape_errors_as_tool_errors(tool):
    with pytest.raises(ToolExecutionError, match="same shape"):
        tool("add", a=[[1, 2]], b=[[1]])


def test_tool_convenience_function():
    assert matrix_operation("determinant", a=[[1, 2], [3, 4]]) == -2.0
    assert matrix_operation("multiply", a=[[1, 2]], b=[[3], [4]]) == [[11.0]]


def test_tool_metadata_is_valid():
    # 构造时会走 validate_after_init，字段类型/签名不对会直接抛错
    t = MatrixTool()
    assert t.name == "matrix_operation"
    assert t.output_type == "any"
    assert set(t.inputs) == {"operation", "a", "b", "n"}


def test_tool_prompt_block():
    prompt = MatrixTool().to_tool_calling_prompt()
    assert "matrix_operation" in prompt
    assert "operation" in prompt
