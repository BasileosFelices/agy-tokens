@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "REPO_ROOT=%%~fI"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"

if exist "%USERPROFILE%\.local\bin\agy-tokens-mcp.exe" (
    "%USERPROFILE%\.local\bin\agy-tokens-mcp.exe" %*
    exit /b
)
if exist "%REPO_ROOT%\.venv\Scripts\agy-tokens-mcp.exe" (
    "%REPO_ROOT%\.venv\Scripts\agy-tokens-mcp.exe" %*
    exit /b
)
where agy-tokens-mcp >nul 2>&1
if not errorlevel 1 (
    agy-tokens-mcp %*
    exit /b
)
where uv >nul 2>&1
if not errorlevel 1 (
    uv run --directory "%REPO_ROOT%" agy-tokens-mcp %*
    exit /b
)
>&2 echo agy-tokens-mcp not found. Run 'uv tool install --editable %REPO_ROOT%' or 'uv sync'.
exit /b 1
