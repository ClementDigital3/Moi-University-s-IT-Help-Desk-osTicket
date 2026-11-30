@echo off
rem ===================================================================
rem  Shared setup for RUN.bat, CHECK.bat and SEED.bat.
rem  Not meant to be double-clicked on its own.
rem
rem  Does two things and sets %PY% for the caller:
rem
rem   1. Unpacks windows-runtime.zip to this computer's own disk, once.
rem      It is not run from the drive because a USB stick writes at about
rem      2.5 MB/s and reads little better; Python would be loading
rem      hundreds of megabytes of packages across that link every single
rem      launch. Unpacked locally it starts in seconds. This is the same
rem      thing START.sh does on Linux, for the same reason.
rem
rem   2. Rewrites the interpreter's import path so it points at THIS
rem      drive. The embeddable Python reads its whole sys.path from that
rem      one file and ignores PYTHONPATH, and the drive letter changes
rem      from machine to machine -- so it is written fresh each run
rem      rather than baked in when the drive was made.
rem
rem  No setlocal here on purpose: the variables have to survive back to
rem  whichever script called this one.
rem ===================================================================

set "DRIVE=%~dp0.."
set "RTHOME=%LOCALAPPDATA%\msc-ticket-ml"
set "RT=%RTHOME%\windows-runtime"
set "PY=%RT%\python\python.exe"
set "ZIP=%~dp0..\windows-runtime.zip"

if exist "%PY%" goto :writepath

if not exist "%ZIP%" (
  echo.
  echo   PROBLEM: windows-runtime.zip is not on this drive.
  echo   Expected: %ZIP%
  echo.
  echo   The drive was built without the Windows runtime, or the file
  echo   did not copy. Rebuild it with:  make usb DRIVE=...
  echo.
  set "PY="
  goto :eof
)

echo.
echo   First run on this computer.
echo   Unpacking the runtime to %RTHOME%
echo   (about 850 MB; a minute or two, and only this once)
echo.

if not exist "%RTHOME%" mkdir "%RTHOME%" 2>nul

rem tar.exe ships with Windows 10 1803 and later and reads zip files.
tar -xf "%ZIP%" -C "%RTHOME%" 2>nul
if exist "%PY%" goto :unpacked

rem Older Windows: fall back to PowerShell.
echo   (using PowerShell instead)
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "Expand-Archive -LiteralPath '%ZIP%' -DestinationPath '%RTHOME%' -Force" 2>nul

if not exist "%PY%" (
  echo.
  echo   PROBLEM: could not unpack the runtime.
  echo.
  echo   Unpack it by hand instead: open %ZIP%
  echo   and copy the windows-runtime folder inside it into
  echo   %RTHOME%
  echo.
  set "PY="
  goto :eof
)

:unpacked
echo   Unpacked.
echo.

:writepath
rem sys.path, in order: the standard library, the interpreter folder, the
rem packages, and this drive -- so `import models` and `import shared` find
rem the project wherever the drive happens to be mounted.
> "%RT%\python\python312._pth" echo python312.zip
>>"%RT%\python\python312._pth" echo .
>>"%RT%\python\python312._pth" echo ..\packages
>>"%RT%\python\python312._pth" echo %~dp0..
>>"%RT%\python\python312._pth" echo import site

rem The model travels on the drive. Without these it looks for it on
rem huggingface.co, and on a locked-down network that hangs rather than fails.
set "HF_HOME=%~dp0..\model-cache"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "TOKENIZERS_PARALLELISM=false"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
goto :eof
