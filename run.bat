@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
call "app\start.bat" %*
set "RC=%errorlevel%"
popd
exit /b %RC%
