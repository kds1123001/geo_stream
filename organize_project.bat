@echo off
setlocal
cd /d "%~dp0"

mkdir build 2>nul
mkdir geo_pkg 2>nul
mkdir legacy 2>nul
mkdir data 2>nul
mkdir outputs 2>nul

if exist "build_c.bat" move /Y "build_c.bat" "build\" >nul
if exist "geo_core.dll" move /Y "geo_core.dll" "build\" >nul

if exist "bridge.py" move /Y "bridge.py" "geo_pkg\" >nul
if exist "lidar_feed.py" move /Y "lidar_feed.py" "geo_pkg\" >nul
if exist "gl_viewer.py" move /Y "gl_viewer.py" "geo_pkg\" >nul

for %%f in (octree.py renderer.py scheduler.py tile_format.py visualizer.py) do (
    if exist "%%f" move /Y "%%f" "legacy\" >nul
)

if exist "sample_iceland_lidar.csv" move /Y "sample_iceland_lidar.csv" "data\" >nul

for %%g in (*.gstream *.gstream.idx *.gif) do (
    if exist "%%g" move /Y "%%g" "outputs\" >nul
)

echo [geo_stream] Folder reorganization complete.
dir /b
endlocal