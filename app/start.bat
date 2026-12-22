@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0" || exit /b 1
set "SETUP_LOG=%CD%\launch-setup.log"

call :find_uv
if defined UV_EXE goto check_python

echo Программа uv не найдена.
where /q winget.exe
if errorlevel 1 goto manual
choice /C YN /N /M "Установить uv через winget? [Y/N]: "
if errorlevel 2 goto cancelled
if not errorlevel 1 goto cancelled
winget install --id astral-sh.uv --exact --source winget
set "WINGET_RC=%errorlevel%"
call :find_uv
if defined UV_EXE goto check_python
if not "%WINGET_RC%"=="0" goto manual
goto reopen

:check_python
echo Проверка Python 3.12.
"%UV_EXE%" python find --offline --no-python-downloads 3.12 >"%SETUP_LOG%" 2>&1
if not errorlevel 1 goto prepare
echo Установка Python 3.12.
"%UV_EXE%" python install 3.12 >"%SETUP_LOG%" 2>&1
if errorlevel 1 goto python_error

:prepare
echo Проверка библиотек.
"%UV_EXE%" sync --locked --python 3.12 --offline >"%SETUP_LOG%" 2>&1
if not errorlevel 1 goto launch
echo Загрузка библиотек.
"%UV_EXE%" sync --locked --python 3.12 >"%SETUP_LOG%" 2>&1
if errorlevel 1 goto setup_error

:launch
if not exist ".venv\Scripts\python.exe" goto setup_error
echo Запуск приложения.
".venv\Scripts\python.exe" launch.py %*
if errorlevel 1 goto launch_error
exit /b 0

:find_uv
set "UV_EXE="
for /f "delims=" %%U in ('where.exe uv.exe 2^>nul') do if not defined UV_EXE set "UV_EXE=%%U"
if defined UV_EXE exit /b 0
if exist "%LOCALAPPDATA%\Microsoft\WinGet\Links\uv.exe" set "UV_EXE=%LOCALAPPDATA%\Microsoft\WinGet\Links\uv.exe"
if defined UV_EXE exit /b 0
if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if defined UV_EXE exit /b 0
for /f "delims=" %%U in ('powershell.exe -NoLogo -NoProfile -NonInteractive -Command "[Console]::OutputEncoding=[Text.Encoding]::UTF8; $env:Path=[Environment]::ExpandEnvironmentVariables([Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User') + ';' + $env:Path); $a=@(Get-Command uv.exe -CommandType Application -ErrorAction SilentlyContinue); if($a.Count){$a[0].Source; exit}; $p=Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages\astral-sh.uv_Microsoft.Winget.Source_8wekyb3d8bbwe'; if(Test-Path -LiteralPath $p){$a=@(Get-ChildItem -LiteralPath $p -Filter 'uv.exe' -File -Recurse -ErrorAction SilentlyContinue); if($a.Count){$a[0].FullName}}" 2^>nul') do if not defined UV_EXE set "UV_EXE=%%U"
exit /b 0

:reopen
echo uv не найдена после установки. Закройте окно и запустите run.bat снова.
echo Проверка в новом терминале: uv --version
goto wait_error

:manual
echo Не удалось установить uv через winget.
echo https://docs.astral.sh/uv/getting-started/installation/
goto wait_error

:python_error
echo Не удалось установить Python 3.12. Проверьте подключение и свободное место.
echo Ручная установка: uv python install 3.12
goto show_log

:setup_error
echo Не удалось установить библиотеки. Проверьте подключение и свободное место.
goto show_log

:show_log
echo Журнал: app/launch-setup.log
if exist "%SETUP_LOG%" type "%SETUP_LOG%"
goto wait_error

:launch_error
echo Ошибка запуска приложения. Подробности выше.
goto wait_error

:cancelled
echo Установка отменена.
:wait_error
pause
exit /b 1
