@echo off
rem Installs Packing List Autoflow for the Windows user who starts this file. No administrator is needed.
rem It loads one file from GitHub (or takes it from the folder of this file), checks it, unpacks it and starts the program.
setlocal EnableExtensions DisableDelayedExpansion
title Packing List Autoflow
set "VERSION=@VERSION@"
set "FILE=PackingListAutoflow-%VERSION%.zip"
set "HASH=@SHA256@"
set "LINK=@LINK@"
set "SYS=%SystemRoot%\System32"
set "ROOT=%LOCALAPPDATA%\Programs\PackingListAutoflow"
set "BESIDE=%~dp0%FILE%"
echo.
echo   Packing List Autoflow %VERSION%
echo   Please keep this window open. It closes by itself.
echo.

if not exist "%SystemRoot%\SysWOW64" set "WHY=This PC has a 32-bit Windows. The program needs a 64-bit Windows 10 or 11." & goto failed
if not exist "%SYS%\curl.exe" set "WHY=This Windows is too old for this file. For Windows 7, download Packing-List-Autoflow-for-Windows-7.zip from the same page." & goto failed
if not exist "%SYS%\tar.exe" set "WHY=This Windows is too old for this file. For Windows 7, download Packing-List-Autoflow-for-Windows-7.zip from the same page." & goto failed

md "%ROOT%\downloads" 2>nul
md "%ROOT%\versions" 2>nul
cd /d "%ROOT%\downloads" || (set "WHY=The folder for the program cannot be made." & goto failed)

if exist "%BESIDE%" copy /y "%BESIDE%" "%FILE%" >nul
call :check
if defined GOOD goto unpack
echo   1 of 3  Loading the program, @MB@ MB
for /l %%N in (1,1,5) do call :load
if not defined GOOD set "WHY=The program could not be loaded. Check the internet connection and start this file again." & goto failed

:unpack
echo   2 of 3  Unpacking and checking. This can take some minutes.
cd /d "%ROOT%\versions"
if exist "%VERSION%.new" rd /s /q "%VERSION%.new"
md "%VERSION%.new"
cd "%VERSION%.new" || (set "WHY=The folder for the program cannot be made." & goto failed)
"%SYS%\tar.exe" -xf "..\..\downloads\%FILE%"
if errorlevel 1 set "WHY=The program could not be unpacked. Is the disk full?" & goto failed
"python\python.exe" -m packflow.update --self-test
if errorlevel 1 set "WHY=The program does not run on this PC. The reason is in the line above." & goto failed
cd ..
if exist "%VERSION%.old" rd /s /q "%VERSION%.old"
if exist "%VERSION%" ren "%VERSION%" "%VERSION%.old" || (set "WHY=The program is open. Close its window, wait one minute, and start this file again." & goto failed)
for /l %%N in (1,1,20) do if exist "%VERSION%.new" ren "%VERSION%.new" "%VERSION%" 2>nul || "%SYS%\ping.exe" -n 2 127.0.0.1 >nul
if not exist "%VERSION%\python\python.exe" set "WHY=Another program holds the new files. Restart the PC and start this file again." & goto failed
if exist "%VERSION%.old" rd /s /q "%VERSION%.old" 2>nul

echo   3 of 3  Making the icon on the desktop
cd /d "%SystemRoot%"
"%ROOT%\versions\%VERSION%\python\python.exe" "%ROOT%\versions\%VERSION%\install.py"
if errorlevel 1 set "WHY=The last step did not work. Restart the PC and start this file again." & goto failed
del "%ROOT%\downloads\%FILE%" 2>nul
exit /b 0

:load
if defined GOOD goto :eof
"%SYS%\curl.exe" -# -L -f -C - -o "%FILE%" "%LINK%"
if errorlevel 1 (
  "%SYS%\ping.exe" -n 4 127.0.0.1 >nul
  goto :eof
)
call :check
if not defined GOOD del "%FILE%" 2>nul
goto :eof

:check
set "GOT="
set "GOOD="
if not exist "%FILE%" goto :eof
for /f "skip=1 delims=" %%H in ('%SYS%\certutil.exe -hashfile "%FILE%" SHA256') do if not defined GOT set "GOT=%%H"
if /i "%GOT: =%"=="%HASH%" set "GOOD=yes"
goto :eof

:failed
echo.
echo   Not installed.
echo   %WHY%
echo.
if not defined PACKFLOW_NO_MESSAGES pause
exit /b 1
