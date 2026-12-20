@echo off
cd /d "%~dp0"
if exist "pyro_hearth.exe" (
    start "" "pyro_hearth.exe" %*
) else if exist "target\release\pyro_hearth.exe" (
    start "" "target\release\pyro_hearth.exe" %*
) else (
    echo Chua tim thay pyro_hearth.exe. Dang build ban Release...
    cargo build --release --locked
    if %errorlevel% equ 0 start "" "target\release\pyro_hearth.exe" %*
)
