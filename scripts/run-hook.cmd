@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_ROOT=%%~fI"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"

if exist "%USERPROFILE%\.local\bin\agy-tokens-hook.exe" (
    "%USERPROFILE%\.local\bin\agy-tokens-hook.exe" %*
    exit /b
)
if exist "%REPO_ROOT%\.venv\Scripts\agy-tokens-hook.exe" (
    "%REPO_ROOT%\.venv\Scripts\agy-tokens-hook.exe" %*
    exit /b
)
where agy-tokens-hook >nul 2>&1
if not errorlevel 1 (
    agy-tokens-hook %*
    exit /b
)
where uv >nul 2>&1
if not errorlevel 1 (
    uv run --directory "%REPO_ROOT%" agy-tokens-hook %*
    exit /b
)
rem Fail open so the hook never blocks Antigravity.
echo {"decision": "allow"}
exit /b 0
