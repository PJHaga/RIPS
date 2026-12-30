@echo off
:: RIPS — Rust-based Inference model Preparation System
:: Windows batch wrapper that dispatches to the Python backend.
setlocal

set SCRIPT_DIR=%~dp0
set PYTHON_DIR=%SCRIPT_DIR%python
set PYTHON=python

REM Check if Python is available
%PYTHON% --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python not found on PATH.
    exit /b 1
)

REM Set PYTHONPATH so the rips_python package can be found
set PYTHONPATH=%PYTHON_DIR%;%PYTHONPATH%

REM Dispatch to Python backend
%PYTHON% -m rips_python.cli %*
endlocal
