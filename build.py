# build.py
from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_config(config_path: Path) -> dict:
    with config_path.open("rb") as f:
        return tomllib.load(f)


def organize_layout(cfg: dict) -> None:
    for d in cfg.get("directories", {}).get("create", []):
        (ROOT / d).mkdir(parents=True, exist_ok=True)

    for src_name, dst_dir in cfg.get("layout", {}).get("moves", {}).items():
        src = ROOT / src_name
        dst = ROOT / dst_dir / src_name
        if src.is_file() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            print(f"[move] {src_name} -> {dst_dir}/")

    for pattern, dst_dir in cfg.get("layout", {}).get("globs", {}).items():
        for src in ROOT.glob(pattern):
            dst = ROOT / dst_dir / src.name
            if src.is_file() and not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
                print(f"[move] {src.name} -> {dst_dir}/")


def detect_os_key() -> str:
    sys_name = platform.system().lower()
    if sys_name == "windows":
        return "windows"
    if sys_name == "darwin":
        return "darwin"
    if sys_name == "linux":
        return "linux"
    return "unix"


def build_native(cfg: dict) -> Path:
    native = cfg["native"]
    os_key = detect_os_key()
    os_cfg = native[os_key]

    compiler = shutil.which(os_cfg["compiler"])
    if not compiler:
        raise RuntimeError(
            f"Compiler '{os_cfg['compiler']}' not found in PATH for {os_key}."
        )

    out_dir = ROOT / native["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / os_cfg["output"]

    sources = [str(ROOT / native["source"])]
    for zdir in native.get("zstd_src_dirs", []):
        sources.extend(str(p) for p in sorted((ROOT / zdir).glob("*.c")))

    cmd = [
        compiler,
        *os_cfg.get("flags", []),
        f"-I{ROOT / native['zstd_include']}",
        *sources,
        *os_cfg.get("libs", []),
        "-o",
        str(out_path),
    ]
    print(f"[build] ({os_key}) {os_cfg['compiler']} -> {out_path.relative_to(ROOT)}")
    subprocess.run(cmd, check=True)
    return out_path


def install_python_deps(cfg: dict) -> None:
    pkgs = cfg.get("python", {}).get("packages", [])
    if not pkgs:
        return
    print(f"[pip] Installing: {', '.join(pkgs)}")
    subprocess.run([sys.executable, "-m", "pip", "install", *pkgs], check=True)


def verify_bridge() -> None:
    pkg_dir = str(ROOT / "geo_pkg")
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    import bridge  # noqa: PLC0415

    print(f"[ok] Loaded {bridge._LIB_PATH} (zstd {bridge.zstd_version()})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build geo_stream from geo_stream.toml")
    parser.add_argument("--config", default="geo_stream.toml", help="Path to TOML config")
    parser.add_argument("--install-deps", action="store_true", help="Install Python deps")
    parser.add_argument("--skip-native", action="store_true", help="Skip compiling C library")
    parser.add_argument("--run", action="store_true", help="Launch main.py after building")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    organize_layout(cfg)
    if args.install_deps:
        install_python_deps(cfg)
    if not args.skip_native:
        build_native(cfg)
    verify_bridge()

    if args.run:
        entry = ROOT / cfg["project"]["entry"]
        subprocess.run([sys.executable, str(entry)], check=True)


if __name__ == "__main__":
    main()