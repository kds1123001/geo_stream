@echo off
setlocal EnableDelayedExpansion
set "PATH=C:\mingw64\mingw64\bin;%PATH%"
set "ROOT=%~dp0"
set "ZSTD_DIR=%ROOT%c_backend\zstd\lib"

if not exist "%ZSTD_DIR%\zstd.h" (
    echo ERROR: Missing %ZSTD_DIR%\zstd.h
    exit /b 1
)

if exist "%ROOT%geo_core.dll" del /f /q "%ROOT%geo_core.dll"

set "SRC_LIST="%ROOT%c_backend\geo_core.c""
for %%D in (common compress decompress) do (
    if exist "%ZSTD_DIR%\%%D" (
        for %%F in ("%ZSTD_DIR%\%%D\*.c") do (
            set "SRC_LIST=!SRC_LIST! "%%F""
        )
        for %%S in ("%ZSTD_DIR%\%%D\*.S") do (
            set "SRC_LIST=!SRC_LIST! "%%S""
        )
    )
)

echo Compiling geo_core.dll with GCC + Zstd...
gcc -O3 -shared -fPIC ^
    -DZSTD_DISABLE_ASM ^
    -I"%ROOT%c_backend" ^
    -I"%ZSTD_DIR%" ^
    -I"%ZSTD_DIR%\common" ^
    -I"%ZSTD_DIR%\compress" ^
    -I"%ZSTD_DIR%\decompress" ^
    %SRC_LIST% -o "%ROOT%geo_core.dll" -lm

if %ERRORLEVEL% NEQ 0 (
    echo ERROR: gcc compilation failed.
    exit /b 1
)

echo Built geo_core.dll with Zstd successfully.