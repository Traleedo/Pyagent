"""Matrix operations tool for PyAgent."""

from __future__ import annotations

import json
from typing import Any

from pyagent.tool import Tool


def _parse_matrix(raw: Any, label: str) -> list[list[float]]:
    """Parse a JSON string (or already-decoded value) into a validated 2D numeric matrix."""
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{label}: invalid JSON ({exc})") from exc
    else:
        data = raw

    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"{label}: matrix must be a non-empty 2D list of numbers.")

    width: int | None = None
    matrix: list[list[float]] = []
    for row_index, row in enumerate(data):
        if not isinstance(row, list) or len(row) == 0:
            raise ValueError(
                f"{label}: row {row_index} must be a non-empty list of numbers."
            )
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError(
                f"{label}: matrix must be rectangular; row {row_index} has "
                f"{len(row)} entries but expected {width}."
            )
        checked_row: list[float] = []
        for col_index, value in enumerate(row):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"{label}: entry at row {row_index}, column {col_index} is not "
                    f"numeric: {value!r}."
                )
            checked_row.append(value)
        matrix.append(checked_row)

    return matrix


def _shape(matrix: list[list[float]]) -> tuple[int, int]:
    return len(matrix), len(matrix[0])


class MatrixTool(Tool):
    name = "matrix"
    description = (
        "Perform basic linear-algebra operations on numeric matrices given as JSON "
        "2D lists. Supports element-wise addition ('add'), matrix multiplication "
        "('multiply'), transposition ('transpose') and the determinant of a square "
        "matrix ('determinant'). Returns the result as a JSON string; the determinant "
        "is returned as a stringified float."
    )
    inputs = {
        "operation": {
            "type": "string",
            "description": "one of: add | multiply | transpose | determinant",
        },
        "matrix_a": {
            "type": "string",
            "description": "JSON 2D list, e.g. [[1,2],[3,4]]",
        },
        "matrix_b": {
            "type": "string",
            "description": "JSON 2D list; required for add and multiply",
            "optional": True,
        },
    }
    output_type = "string"

    def forward(
        self,
        operation: str,
        matrix_a: str,
        matrix_b: str | None = None,
    ) -> str:
        op = str(operation).strip().lower()
        if op not in ("add", "multiply", "transpose", "determinant"):
            raise ValueError(
                f"Unknown operation {operation!r}. Valid operations are: "
                f"add, multiply, transpose, determinant."
            )

        a = _parse_matrix(matrix_a, "matrix_a")
        b = _parse_matrix(matrix_b, "matrix_b") if matrix_b is not None else None

        if op == "transpose":
            rows, cols = _shape(a)
            result = [[a[r][c] for r in range(rows)] for c in range(cols)]
            return json.dumps(result)

        if op == "determinant":
            rows, cols = _shape(a)
            if rows != cols:
                raise ValueError(
                    f"determinant requires a square matrix, but matrix_a is "
                    f"{rows}x{cols}."
                )
            return str(float(_determinant(a)))

        if b is None:
            raise ValueError(
                f"matrix_b is required for the '{op}' operation but was not provided."
            )

        if op == "add":
            a_rows, a_cols = _shape(a)
            b_rows, b_cols = _shape(b)
            if (a_rows, a_cols) != (b_rows, b_cols):
                raise ValueError(
                    f"add shape mismatch: matrix_a is {a_rows}x{a_cols} but "
                    f"matrix_b is {b_rows}x{b_cols}; shapes must be identical."
                )
            result = [
                [a[r][c] + b[r][c] for c in range(a_cols)] for r in range(a_rows)
            ]
            return json.dumps(result)

        # op == "multiply"
        a_rows, a_cols = _shape(a)
        b_rows, b_cols = _shape(b)
        if a_cols != b_rows:
            raise ValueError(
                f"multiply dimension mismatch: matrix_a is {a_rows}x{a_cols} but "
                f"matrix_b is {b_rows}x{b_cols}; the number of columns of matrix_a "
                f"({a_cols}) must equal the number of rows of matrix_b ({b_rows})."
            )
        result = [
            [
                sum(a[r][k] * b[k][c] for k in range(a_cols))
                for c in range(b_cols)
            ]
            for r in range(a_rows)
        ]
        return json.dumps(result)


def _determinant(matrix: list[list[float]]) -> float:
    """Compute the determinant via recursive cofactor expansion."""
    n = len(matrix)
    if n == 1:
        return float(matrix[0][0])
    if n == 2:
        return float(
            matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
        )
    total = 0.0
    for col in range(n):
        minor = [
            [row[c] for c in range(n) if c != col]
            for row in matrix[1:]
        ]
        sign = 1 if col % 2 == 0 else -1
        total += sign * matrix[0][col] * _determinant(minor)
    return float(total)
