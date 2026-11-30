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
rem  To clear the queue first, open a Command Prompt here:
rem      SEED.bat --reset
rem ===================================================================

cd /d "%~dp0"
title Seeding the queue
chcp 65001 >nul 2>&1

call "%~dp0windows\_runtime.bat"
if not defined PY (
  pause
  exit /b 1
)

echo.
echo   Scoring the demonstration tickets with the real models.
echo.

"%PY%" -m tools.seed_demo %*

echo.
pause
