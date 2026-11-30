@echo off
rem ===================================================================
rem  ICT Help Desk prototype -- Windows launcher
rem  Eliud Tuwei - MSc IT - Moi University
rem
rem  Double-click this file. Nothing needs to be installed: Python and
rem  every package are on this drive, in windows\.
rem
rem  To use a different port, drag this onto a Command Prompt and add it:
rem      RUN.bat 8010
rem ===================================================================

setlocal
cd /d "%~dp0"
title ICT Help Desk prototype

rem UTF-8. The console is cp1252 by default, and several of the tools print
rem characters it cannot encode -- which stops them with an encoding error
rem rather than anything that explains itself.
chcp 65001 >nul 2>&1
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

set "PORT=%~1"
if "%PORT%"=="" set "PORT=8000"

set "PY=%~dp0windows\python\python.exe"

if not exist "%PY%" (
  echo.
  echo   The Windows runtime is not on this drive.
  echo.
  echo   Expected:  %PY%
  echo.
  echo   This drive was built without it, or the folder did not copy.
  echo   Rebuild it with:  make usb-windows DRIVE=...
  echo.
  pause
  exit /b 1
)

if not exist "%~dp0results\deploy\end_to_end.joblib" (
  echo.
  echo   The trained models are missing from results\deploy\.
  echo   The pages will load but nothing can be scored.
  echo.
  pause
)

rem The model travels in model-cache\. Without these it would look for it on
rem huggingface.co, and on a venue network that lets nothing out that does not
rem fail -- it hangs, with no message.
set "HF_HOME=%~dp0model-cache"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "TOKENIZERS_PARALLELISM=false"

echo.
echo   ICT Help Desk prototype
echo   %~dp0
echo.
echo   Loading the models. This takes about half a minute the first time,
echo   and the browser opens by itself when it is ready.
echo.

"%PY%" -m models.end_to_end.serve --port %PORT% --open /submit

echo.
echo   Stopped.
echo.
pause
endlocal
