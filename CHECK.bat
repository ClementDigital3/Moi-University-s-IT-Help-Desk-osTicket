@echo off
rem ===================================================================
rem  Does this drive work on THIS Windows computer?
rem
rem  Double-click this BEFORE the presentation, on the machine you will
rem  present from. It loads every package, does real arithmetic with
rem  numpy, runs a forward pass through PyTorch, opens the ticket
rem  database and scores a ticket through all three models. The last
rem  line says WORKS or PROBLEM in plain words.
rem
rem  This matters because the drive is assembled on a Linux machine,
rem  which cannot execute Windows binaries. This is the first time
rem  numpy, scipy, scikit-learn, pandas and torch actually run.
rem ===================================================================

cd /d "%~dp0"
title Checking this computer
chcp 65001 >nul 2>&1

call "%~dp0windows\_runtime.bat"
if not defined PY (
  pause
  exit /b 1
)

echo.
echo   Checking. Loading PyTorch takes a moment the first time.
echo.

"%PY%" -m tools.windows_selftest

echo.
pause
