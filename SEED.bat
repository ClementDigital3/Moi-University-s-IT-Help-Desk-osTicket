@echo off
rem ===================================================================
rem  Put demonstration tickets in the queue.
rem
rem  An empty queue is a weak opening: the per-team table, the hand-off
rem  list and the reassignment rate all need tickets before any of them
rem  says anything. This submits seven and works some of them.
rem
rem  The categories and teams come from running the real models. The
rem  tickets themselves are written examples.
rem
rem  Double-click to add them. To clear the queue first:
rem      SEED.bat --reset
rem ===================================================================

setlocal
cd /d "%~dp0"
title Seeding the queue

chcp 65001 >nul 2>&1
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PY=%~dp0windows\python\python.exe"
if not exist "%PY%" (
  echo.
  echo   The Windows runtime is not on this drive: %PY%
  echo.
  pause
  exit /b 1
)

set "HF_HOME=%~dp0model-cache"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "TOKENIZERS_PARALLELISM=false"

echo.
echo   Scoring the demonstration tickets with the real models.
echo   This takes a moment.
echo.

"%PY%" -m tools.seed_demo %*

echo.
pause
endlocal
