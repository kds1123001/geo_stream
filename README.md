# geo_stream

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat&logo=python&logoColor=white)
![C Backend](https://img.shields.io/badge/C%20Backend-ZSTD%20%7C%20GTL1-lightgrey?style=flat&logo=c&logoColor=black)
![OpenGL](https://img.shields.io/badge/OpenGL-3.3%20Core-blue?style=flat&logo=opengl&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows-0078D6?style=flat&logo=windows&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active%20Prototype-orange?style=flat)
![License](https://img.shields.io/badge/License-MIT-brightgreen?style=flat)

A hybrid **Python + C (Zstd) + OpenGL 3.3** terrain streaming and LiDAR visualization prototype. It encodes 3D terrain and point-cloud tiles into a compact binary stream format (`GTL1` inside `.gstream` / `.gstream.idx` files), exports turntable GIF previews, and renders both shaded heightfields and raw LiDAR point clouds in real time using GLFW and modern OpenGL shaders.

---

## Why I Built This

Most GIS/LiDAR toolchains on Windows either require heavyweight C++ builds (`PDAL`, `GDAL`) or pull in massive game-engine dependencies just to inspect a point cloud. `geo_stream` is a lightweight experiment in wiring together:

1. **A fast native C encoder/decoder (`geo_core.dll`)** backed by Zstd compression and Morton 3D spatial indexing.
2. **A pure-Python + NumPy LiDAR feeder (`lidar_feed.py`)** that reads local `.las`, `.laz`, `.csv`, `.xyz`, or `.npy` files (plus a distinct offline fallback scan when no file is provided) and converts irregular point clouds into regular heightfield meshes.
3. **A custom OpenGL 3.3 viewer (`gl_viewer.py`)** with ridged multifractal terrain, cavity ambient occlusion, micro-grain normal perturbation, water speculars, sky dome, transparent clouds, and day/sunset lighting toggles.

---

## Project Structure

```text
C:\Users\Lenovo\geo_stream\
├── main.py                  # Main interactive entrypoint (Normal & Advanced + GIF + GL)
├── README.md                # You are here
├── .gitignore               # Ignores __pycache__, *.gstream*, *.gif, build artifacts
├── organize_project.bat     # One-click script to sort files into the layout below
├── c_backend/               # C source files for tile encoding/decoding (GTL1 + Zstd)
├── build/
│   ├── build_c.bat          # Windows native build script for geo_core.dll
│   └── geo_core.dll         # Compiled C shared library loaded via ctypes
├── geo_pkg/
│   ├── bridge.py            # ctypes wrapper around geo_core.dll + stream index I/O
│   ├── lidar_feed.py        # LiDAR file loader, USGS 3DEP metadata query & gridder
│   └── gl_viewer.py         # OpenGL 3.3 viewer (TerrainTileMesh, PointCloudBatch, Sky/Clouds)
├── legacy/                  # Earlier pure-Python prototypes kept for reference
│   ├── octree.py
│   ├── renderer.py
│   ├── scheduler.py
│   ├── tile_format.py
│   └── visualizer.py
├── data/
│   └── sample_iceland_lidar.csv   # 25,000-point test LiDAR cloud (x,y,z,r,g,b)
└── outputs/
    ├── geo_world.gstream          # Compressed binary tile stream
    ├── geo_world.gstream.idx      # Companion offset/byte-length index
    └── lidar_terrain.gif          # Generated turntable preview GIF
```

---

## Prerequisites

- **OS:** Windows 10/11 (the pre-compiled `geo_core.dll` and `build_c.bat` target Windows).
- **Python:** 3.10 or newer.
- **Required Python packages:**
  ```bat
  pip install numpy glfw PyOpenGL Pillow
  ```
- **Optional (only if you want to load real `.las` / `.laz` government LiDAR files):**
  ```bat
  pip install laspy lazrs
  ```
  *(CSV, XYZ, TXT, and NPY point clouds work out of the box with just `numpy`.)*

---

## Quick Start Tutorial

`geo_stream` uses a single declarative **`geo_stream.toml`** config and a zero-dependency **`build.py`** runner (Python 3.11+ stdlib `tomllib`) to organize folders, compile the native C/Zstd backend (`geo_core.dll` / `.so` / `.dylib`), verify the Python bridge, and launch the app.

### 1. Build the Entire System (from `geo_stream.toml`)

Run the command for your OS/shell from the project root:

- **Windows (CMD):**
  ```bat
  cd /d C:\Users\Lenovo\geo_stream
  python build.py --install-deps
  ```
- **Windows (PowerShell):**
  ```powershell
  Set-Location "C:\Users\Lenovo\geo_stream"
  python build.py --install-deps
  ```
- **Linux / macOS / Unix (sh / bash / zsh):**
  ```bash
  cd /path/to/geo_stream
  python3 build.py --install-deps
  ```

Optional flags:
- `--skip-native` — Organize folders and verify `geo_core` without recompiling C sources.
- `--run` — Automatically launch `main.py` right after the build succeeds.
- `--config path/to/custom.toml` — Use an alternate TOML configuration.

### 2. Run the App

- **Windows (CMD):**
  ```bat
  cd /d C:\Users\Lenovo\geo_stream
  python main.py
  ```
- **Windows (PowerShell):**
  ```powershell
  Set-Location "C:\Users\Lenovo\geo_stream"
  python main.py
  ```
- **Linux / macOS / Unix:**
  ```bash
  cd /path/to/geo_stream
  python3 main.py
  ```

*(Or combine build + launch in one command with `python build.py --run` / `python3 build.py --run`.)*

### 3. Choose a Mode

When prompted:
```text
=== geo_stream mode ===
1) normal   - Standard grid + Zstd tile + GIF & OpenGL viewer
2) advanced - Live LiDAR feed + Zstd stream + GIF & OpenGL viewer
Choose mode [normal/advanced] (default: advanced):
```

- **`normal` mode:** Generates a `128 × 128` procedural terrain grid, compresses it into `outputs/geo_world.gstream`, reads it back through the index, exports `outputs/lidar_terrain.gif`, and optionally opens the OpenGL viewer.
- **`advanced` mode:** Queries the public USGS The National Map (3DEP) API for open LiDAR product metadata, ingests a local or simulated live LiDAR stream in batches, persists every compressed batch into `outputs/geo_world.gstream`, exports an animated GIF, and streams live batches directly into the running OpenGL window.

### 4. Feed a LiDAR File (in `advanced` mode)

At the prompt:
```text
LiDAR source path (blank = live stream):
```

- **Option A — Use the included test file:**
  - Windows (CMD / PowerShell): `data\sample_iceland_lidar.csv`
  - Linux / macOS / Unix: `data/sample_iceland_lidar.csv`
  *(25,000 points in `x,y,z,r,g,b` format.)*
- **Option B — Use your own file:** Drag and drop any `.csv`, `.xyz`, `.npy`, `.las`, or `.laz` file into your terminal.
- **Option C — Leave blank:** Runs the offline stepped-mesa/canyon simulated airborne LiDAR scan feed so you can test live batching without downloading anything.

### 5. Explore in the OpenGL Viewer

| Input | Action |
| :--- | :--- |
| **Arrow Keys** (`↑` `↓` `←` `→`) | Fly forward / backward / strafe left / right |
| **`E` / `Q`** | Move camera up / down |
| **Left-Click + Drag** | Look around (yaw / pitch) |
| **`M`** | Shaded surface mesh mode (default) |
| **`P`** | Point cloud mode (renders raw LiDAR points if loaded) |
| **`W`** | Wireframe mode |
| **`T`** | Toggle Day / Sunset lighting |
| **`Esc`** | Close viewer |

## Rebuilding the C Backend (`geo_core.dll`)

If you edit anything inside `c_backend/`, rebuild the native DLL using:

```bat
cd /d C:\Users\Lenovo\geo_stream\build
build_c.bat
```

`geo_pkg/bridge.py` checks `build/geo_core.dll` first and falls back to the project root if needed.

---

## Honesty & Scope

Let's be straightforward about what this project actually is—and what it isn't:

- **What works well right now:**
  - Compressing and indexing 3D terrain/point-cloud tiles through a real C + Zstd binary stream (`GTL1` / `.gstream` / `.gstream.idx`).
  - Reading real local `.csv`, `.xyz`, `.npy`, and (with `laspy`/`lazrs`) `.las`/`.laz` LiDAR files, normalizing coordinates, gridding irregular clouds onto a regular heightfield with neighbor hole-filling, and rendering them in OpenGL 3.3.
  - Exporting standalone turntable GIFs with Pillow without needing headless OpenGL context hacks.
  - Querying the USGS 3DEP National Map REST API (`tnmaccess.nationalmap.gov`) to check for real public LiDAR product matches in a bounding box.

- **What is mocked or simplified:**
  - **Blank LiDAR input is NOT live satellite/government streaming.** The USGS 3DEP API call currently fetches *catalog metadata* (match counts), not raw streaming `.laz`/COPC tiles directly over HTTP. When you leave the path blank, `lidar_feed.py` runs a distinct deterministic procedural mesa/canyon scan generator so you can test the batch-streaming pipeline offline.
  - **No full LOD octree paging yet in the GL viewer.** The older `legacy/octree.py` and `legacy/scheduler.py` prototypes aren't wired into the live OpenGL frustum-culling loop yet; the viewer decodes and uploads all incoming batches up front or one batch per frame.
  - **2.5D heightfield gridding.** Converting irregular LiDAR points onto a regular `grid_res × grid_res` mesh fills scan gaps cleanly for shaded terrain rendering, but it smooths out vertical overhangs, trees, and building walls. Use **`P` (point mode)** when you want to inspect the raw ungridded geometry.
  - **CPU-side GIF rendering.** The GIF exporter uses a simple NumPy painter's-algorithm projection loop, so it's portable everywhere Pillow is installed, but it won't look identical to the GPU shader output.

- **Known limitations:**
  - Windows-first build (`build_c.bat` and `.dll`). Linux/macOS would need a `.so`/`.dylib` build script.
  - Large multi-million-point `.las`/`.laz` clouds are capped via `max_points` (default `80,000` in `load_lidar_file`) to keep RAM and startup times snappy.

---

## Roadmap

- [ ] Direct HTTP streaming / range-requests against USGS 3DEP Cloud Optimized Point Clouds (COPC).
- [ ] Real file/directory watcher to tail newly appended LiDAR points in real time.
- [ ] Re-wire frustum-culled octree LOD streaming from `legacy/` into `gl_viewer.py`.
- [ ] Add a `CMakeLists.txt` or `Makefile` for cross-platform builds.
- [ ] Keyboard toggle to swap between raw gridded LiDAR surface and base reference terrain.

---

## License

MIT — hack on it, break it, build something cooler with it.

## credits 

I personally lowk didnt use any sort of ai to refine it if you use ai to open an issue i personally have no problem with it since ai just did solve the riemann hypothesis but i still am pretty anti-ai but please if you contri a feature or smth describe how much you used ai off anf did you review it or not.
