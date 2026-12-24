@echo off
rem Installs Packing List Autoflow on Windows 7, for the Windows user who starts this file. No administrator is needed.
rem Everything is in the folder "files" beside it; nothing is loaded from the internet.
setlocal EnableExtensions DisableDelayedExpansion
title Packing List Autoflow
set "HERE=%~dp0"
echo.
echo   Packing List Autoflow @VERSION@ for Windows 7
echo   Please keep this window open. It closes by itself.
echo.
if not exist "%SystemRoot%\SysWOW64" set "WHY=This PC has a 32-bit Windows. The program needs a 64-bit Windows." & goto failed
if not exist "%HERE%files\python\python.exe" set "WHY=First click the downloaded file with the right mouse button and choose Extract All. Then start Install in the new folder." & goto failed
if not exist "%HERE%files\@FILE@" set "WHY=First click the downloaded file with the right mouse button and choose Extract All. Then start Install in the new folder." & goto failed
"%HERE%files\python\python.exe" -c "import ctypes, hashlib, zipfile, zlib" >nul 2>nul
if errorlevel 1 (
  echo   Windows needs a free update from Microsoft first. Search for it by its number:
  echo   KB3063858   for 64-bit Windows 7 with Service Pack 1
  set "WHY=Install the update KB3063858, restart the PC and start this file again."
  goto failed
)
"%HERE%files\python\python.exe" "%HERE%files\setup.py" "%HERE%files\@FILE@" @SHA256@ @VERSION@
if errorlevel 1 goto stopped
exit /b 0

:failed
echo.
echo   Not installed.
echo   %WHY%
:stopped
echo.
if not defined PACKFLOW_NO_MESSAGES pause
exit /b 1
