@echo off
rem ===================================================================
rem  Does this drive work on THIS Windows machine?
rem
rem  Double-click this before the presentation, on the computer you
rem  will present from. It loads every package and scores a real
rem  ticket, then says WORKS or PROBLEM in plain words.
rem
rem  This matters because the drive is assembled on a Linux machine,
rem  which cannot run Windows binaries -- so this is the first time
rem  they are actually executed.
rem ===================================================================

setlocal
cd /d "%~dp0"
title Checking this machine

chcp 65001 >nul 2>&1
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PY=%~dp0windows\python\python.exe"
if not exist "%PY%" (
  echo.
  echo   PROBLEM: the Windows runtime is not on this drive.
  echo   Expected: %PY%
  echo.
  echo   The windows\ folder did not copy, or this drive was built
  echo   for Linux only.
  echo.
  pause
  exit /b 1
)

set "HF_HOME=%~dp0model-cache"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "TOKENIZERS_PARALLELISM=false"

echo.
echo   Checking. Loading PyTorch takes a moment the first time.
echo.

"%PY%" -m tools.windows_selftest

echo.
pause
endlocal
