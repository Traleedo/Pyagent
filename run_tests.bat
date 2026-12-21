@echo off
rem ============================================================
rem  PyAgent one-click test runner
rem  Prefers the project .venv when present (editable install);
rem  falls back to the pinned system Python 3.10 so conda 3.9 /
rem  Windows Store aliases on PATH cannot interfere.
rem  Extra args are passed to pytest, e.g.:  run_tests.bat -k planning -v
rem ============================================================
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m pytest tests %*
) else if exist "C:\Users\1\AppData\Local\Programs\Python\Python310\python.exe" (
    "C:\Users\1\AppData\Local\Programs\Python\Python310\python.exe" -m pytest tests %*
) else (
    py -3.10 -m pytest tests %*
)
