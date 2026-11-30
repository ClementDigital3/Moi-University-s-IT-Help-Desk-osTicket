@echo off
rem ===================================================================
rem  ICT Help Desk prototype -- Windows launcher
rem  Eliud Tuwei - MSc IT - Moi University
rem
rem  Double-click this file. Nothing needs to be installed on the
rem  computer: no Python, no administrator rights, no internet.
rem
rem  The first run unpacks the runtime to this computer's own disk and
rem  takes a minute or two. Every run after that starts in seconds.
rem
rem  To use a different port, open a Command Prompt here:
rem      RUN.bat 8010
rem ===================================================================

cd /d "%~dp0"
title ICT Help Desk prototype
chcp 65001 >nul 2>&1

call "%~dp0windows\_runtime.bat"
if not defined PY (
  pause
  exit /b 1
)

set "PORT=%~1"
if "%PORT%"=="" set "PORT=8000"

if not exist "%~dp0results\deploy\end_to_end.joblib" (
  echo.
  echo   WARNING: the trained models are missing from results\deploy\.
  echo   The pages will load but nothing can be scored.
  echo.
  pause
)

echo.
echo   ICT Help Desk prototype
echo   %~dp0
echo.
echo   Loading the models. This takes about half a minute, and the
echo   browser opens by itself when it is ready.
echo.
echo   Keep this window open -- it IS the server. Closing it stops.
echo.

"%PY%" -m models.end_to_end.serve --port %PORT% --open /submit

echo.
echo   Stopped.
echo.
pause
