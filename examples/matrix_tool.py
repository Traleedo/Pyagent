"""矩阵运算工具。

提供一个纯 Python（零依赖）的矩阵运算实现，包装成 pyagent 的 ``Tool``，
可以直接交给 agent 使用。

支持的运算：
    - add        矩阵加法
    - subtract   矩阵减法
    - multiply   矩阵乘法（含矩阵 × 标量）
    - transpose  转置
    - determinant 行列式（高斯消元 O(n^3)）
    - inverse    逆矩阵（伴随矩阵法 + 高斯消元，奇异矩阵报错）
    - identity   单位矩阵
    - power      矩阵幂（square matrix，n >= 0）

约定的数据表示：矩阵 = List[List[number]]，形状一致才算“是矩阵”。
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from pyagent.tool import Tool

Matrix = list[list[float]]

# 浮点比较容差：用于判定行列式为 0 / 元素相等
EPS = 1e-12


class MatrixError(Exception):
    """矩阵运算中抛出的错误。"""


# ---------------------------------------------------------------------------
# 基础校验与工具函数
# ---------------------------------------------------------------------------


def _is_number(x: Any) -> bool:
    # bool 是 int 的 subclass，矩阵元素不接受 True/False 冒充数字
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _parse_matrix(data: Any, name: str = "matrix") -> Matrix:
    """校验并规范化矩阵输入，返回 float 二维列表。

    Args:
        data: 期望是 List[List[number]]，也接受 tuple。
        name: 报错时使用的参数名。
    """
    if not isinstance(data, (list, tuple)):
        raise MatrixError(f"{name} must be a list of rows, got {type(data).__name__}")
    if len(data) == 0:
        raise MatrixError(f"{name} must not be empty")

    rows: Matrix = []
    width: int | None = None
    for i, row in enumerate(data):
        if not isinstance(row, (list, tuple)):
            raise MatrixError(
                f"{name} row {i} must be a list of numbers, got {type(row).__name__}"
            )
        if len(row) == 0:
            raise MatrixError(f"{name} row {i} must not be empty")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise MatrixError(
                f"{name} is ragged: row 0 has {width} columns but row {i} has {len(row)}"
            )
        for j, value in enumerate(row):
            if not _is_number(value):
                raise MatrixError(
                    f"{name}[{i}][{j}] must be a number, got {type(value).__name__}"
                )
        rows.append([float(v) for v in row])
    return rows


def _shape(m: Matrix) -> tuple[int, int]:
    return len(m), len(m[0])


def _clean(value: float) -> float:
    """清理浮点噪声（-0.0 和接近整数的误差）。

    采用相对容差：``1e-12`` 量级的绝对误差在 ``0.1 + 0.2`` 这类运算里也会出现，
    所以按数值大小缩放后判断，避免把普通计算误差留在结果里。
    """
    if abs(value) < EPS:
        return 0.0
    nearest = round(value)
    tolerance = max(EPS, abs(value) * 1e-12)
    if abs(value - nearest) < tolerance:
        return float(nearest)
    return value


def _clean_matrix(m: Matrix) -> Matrix:
    return [[_clean(v) for v in row] for row in m]


def _validated(m: Any, op: str) -> Matrix:
    """纯函数入口的输入校验：用户可能直接调用它们，不能假设已规整。"""
    return _parse_matrix(m, f"{op} operand")


def _require_same_shape(a: Matrix, b: Matrix, op: str) -> None:
    if _shape(a) != _shape(b):
        raise MatrixError(
            f"{op} requires matrices of the same shape, "
            f"got {_shape(a)} and {_shape(b)}"
        )


def _require_square(m: Matrix, op: str) -> None:
    r, c = _shape(m)
    if r != c:
        raise MatrixError(f"{op} requires a square matrix, got shape ({r}, {c})")


# ---------------------------------------------------------------------------
# 核心运算（纯函数，方便单测）
# ---------------------------------------------------------------------------


def add(a: Matrix, b: Matrix) -> Matrix:
    _require_same_shape(a, b, "matrix addition")
    return _clean_matrix([[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)])


def subtract(a: Matrix, b: Matrix) -> Matrix:
    _require_same_shape(a, b, "matrix subtraction")
    return _clean_matrix([[x - y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)])


def scale(a: Matrix, k: float) -> Matrix:
    return _clean_matrix([[v * k for v in row] for row in a])


def multiply(a: Matrix, b: Matrix) -> Matrix:
    """矩阵乘法；当 b 是标量（number）时做数乘。"""
    if _is_number(b):
        return scale(a, float(b))

    ar, ac = _shape(a)
    br, bc = _shape(b)
    if ac != br:
        raise MatrixError(
            f"matrix multiplication shape mismatch: ({ar},{ac}) x ({br},{bc}); "
            f"left columns must equal right rows"
        )

    # 把 b 转置成 b^T，内积就是一行 · 一列
    bt = [[b[r][c] for r in range(br)] for c in range(bc)]
    return _clean_matrix(
        [[sum(x * y for x, y in zip(row_a, col_b)) for col_b in bt] for row_a in a]
    )


def transpose(a: Matrix) -> Matrix:
    r, c = _shape(a)
    return _clean_matrix([[a[i][j] for i in range(r)] for j in range(c)])


def identity(n: int) -> Matrix:
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        raise MatrixError(f"identity size must be a positive integer, got {n!r}")
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _forward_elimination(m: Matrix) -> tuple[Matrix, int]:
    """对 m 的副本做高斯消元（部分主元法）。

    Returns:
        (上三角矩阵 U, 主元交换次数)
    """
    n = len(m)
    u = [row[:] for row in m]
    swaps = 0

    for col in range(n):
        # 选绝对值最大的行作为主元，提高数值稳定性
        pivot = max(range(col, n), key=lambda r: abs(u[r][col]))
        if abs(u[pivot][col]) < EPS:
            continue  # 该列全为 0，行列式为 0
        if pivot != col:
            u[col], u[pivot] = u[pivot], u[col]
            swaps += 1

        pivot_value = u[col][col]
        for row in range(col + 1, n):
            factor = u[row][col] / pivot_value
            if factor == 0.0:
                continue
            u[row][col] = 0.0
            for k in range(col + 1, n):
                u[row][k] -= factor * u[col][k]
    return u, swaps


def determinant(a: Matrix) -> float:
    _require_square(a, "determinant")
    u, swaps = _forward_elimination(a)
    det = -1.0 if swaps % 2 else 1.0
    for i in range(len(u)):
        det *= u[i][i]
    return _clean(det)


def inverse(a: Matrix) -> Matrix:
    """高斯-约当消元求逆矩阵。奇异矩阵（行列式为 0）抛 MatrixError。"""
    _require_square(a, "inverse")
    n = len(a)
    # 增广矩阵 [A | I]
    aug = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < EPS:
            raise MatrixError("matrix is singular (not invertible): no inverse exists")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]

        pivot_value = aug[col][col]
        aug[col] = [v / pivot_value for v in aug[col]]

        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if abs(factor) < EPS:
                continue
            aug[row] = [v - factor * p for v, p in zip(aug[row], aug[col])]

    return _clean_matrix([row[n:] for row in aug])


def power(a: Matrix, n: int) -> Matrix:
    """矩阵幂 A^n（n >= 0；A^0 = I，负指数用逆矩阵）。"""
    _require_square(a, "matrix power")
    if not isinstance(n, int) or isinstance(n, bool):
        raise MatrixError(f"exponent must be an integer, got {n!r}")
    if n < 0:
        return power(inverse(a), -n)
    result = identity(len(a))
    base = a
    while n > 0:
        if n & 1:
            result = multiply(result, base)
        n >>= 1
        if n:
            base = multiply(base, base)
    return _clean_matrix(result)


# ---------------------------------------------------------------------------
# pyagent Tool 封装
# ---------------------------------------------------------------------------


class MatrixTool(Tool):
    name = "matrix_operation"
    description = (
        "Perform matrix arithmetic on numeric matrices (list-of-lists). "
        "Supported operations: add, subtract, multiply (matrix or scalar), "
        "transpose, determinant, inverse, identity, power. "
        "Returns the resulting matrix (or a scalar for determinant/identity size)."
    )
    inputs = {
        "operation": {
            "type": "string",
            "description": (
                "One of: add, subtract, multiply, transpose, determinant, "
                "inverse, identity, power"
            ),
        },
        "a": {
            "type": "array",
            "description": "First matrix as list of lists of numbers",
            "nullable": True,
        },
        "b": {
            "type": "array",
            "description": (
                "Second operand for binary operations (matrix); "
                "ignored for unary operations"
            ),
            "nullable": True,
        },
        "n": {
            "type": "integer",
            "description": "Size for identity or exponent for power",
            "nullable": True,
        },
    }
    output_type = "any"

    _BINARY_OPS = {"add", "subtract", "multiply"}
    _UNARY_OPS = {"transpose", "determinant", "inverse"}
    _ALL_OPS = _BINARY_OPS | _UNARY_OPS | {"identity", "power"}

    def forward(
        self,
        operation: str,
        a: Any = None,
        b: Any = None,
        n: int | None = None,
    ) -> Any:
        if not isinstance(operation, str):
            raise MatrixError(f"operation must be a string, got {type(operation).__name__}")
        op = operation.strip().lower()
        if op not in self._ALL_OPS:
            raise MatrixError(
                f"unknown operation {operation!r}; expected one of {sorted(self._ALL_OPS)}"
            )

        if op == "identity":
            if n is None:
                raise MatrixError("identity requires the 'n' argument")
            return identity(n)

        if a is None:
            raise MatrixError(f"operation {op!r} requires the 'a' argument")
        left = _parse_matrix(a, "a")

        if op in self._BINARY_OPS:
            if b is None:
                raise MatrixError(f"operation {op!r} requires the 'b' argument")
            # multiply 允许 b 是标量；其余二元运算要求 b 是矩阵
            if op == "multiply" and _is_number(b):
                return multiply(left, b)
            right = _parse_matrix(b, "b")
            return {"add": add, "subtract": subtract, "multiply": multiply}[op](
                left, right
            )

        if op == "transpose":
            return transpose(left)
        if op == "determinant":
            return determinant(left)
        if op == "inverse":
            return inverse(left)
        if op == "power":
            if n is None:
                raise MatrixError("power requires the 'n' argument")
            return power(left, n)

        raise MatrixError(f"unhandled operation {op!r}")  # pragma: no cover


def matrix_operation(operation: str, a: Any = None, b: Any = None, n: Any = None):
    """便捷函数入口。"""
    return MatrixTool()(operation, a=a, b=b, n=n)


__all__ = [
    "Matrix",
    "MatrixError",
    "MatrixTool",
    "matrix_operation",
    "add",
    "subtract",
    "scale",
    "multiply",
    "transpose",
    "identity",
    "determinant",
    "inverse",
    "power",
]
