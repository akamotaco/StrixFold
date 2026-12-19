@echo off
setlocal
chcp 65001 >nul 2>&1
set "SCRIPT_DIR=%~dp0"

where python >nul 2>&1
if %ERRORLEVEL%==0 (
    python "%SCRIPT_DIR%relay_helper.py" %*
    goto :done
)

where py >nul 2>&1
if %ERRORLEVEL%==0 (
    py -3 "%SCRIPT_DIR%relay_helper.py" %*
    goto :done
)

echo [ERROR] Python 3.10 이상을 찾을 수 없습니다. Anaconda Prompt에서 실행하거나 Python을 설치해 주세요.
pause
exit /b 1

:done
exit /b %ERRORLEVEL%
