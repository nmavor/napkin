"""Package the local Debian 13/Python 3.13 build. No network, weights or user state."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from napkin import release

SDK = Path(os.environ["ROCM_PATH"]).resolve()
ENGINE = ROOT / "kernels/qwen4-35b-a3b"
BINARIES = ("libnapkin-engine.so", "napkin-resident")
SMOKES = ("gfx1150-smoke", "qwen4-npu-smoke")


def stage(fs):
    app = fs / "opt/napkin"
    dst = app / "kernels" / ENGINE.name
    dst.mkdir(parents=True)
    if release.alvo_do_build(ENGINE) != "gfx1150" or not release.recibo_confere(ENGINE, BINARIES):
        raise SystemExit("Expected a verified gfx1150 build of Qwen4")
    for name in (*BINARIES, "build-receipt.tsv", "package-receipt.json"):
        shutil.copy(ENGINE / name, dst / name)
    manifest = json.loads((ROOT / "models/engines/qwen4-35b-a3b.json").read_text())
    for item in manifest["artefatos"]:
        src = ENGINE / item["caminho"]
        if not src.resolve().is_relative_to(ENGINE):
            raise SystemExit(f"Invalid path: {src}")
        # E3 descriptors contain installation-specific absolute paths.
        if src.suffix != ".e3" and hashlib.sha256(src.read_bytes()).hexdigest() != item["sha256"]:
            raise SystemExit(f"Hash mismatch: {src}")
        path = dst / item["caminho"]
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, path)
    for name in ("models", "napkin"):
        shutil.copytree(ROOT / name, app / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("LICENSE", "requirements.txt", "pyproject.toml"):
        shutil.copy(ROOT / name, app)

    usrbin = fs / "usr/bin"
    usrbin.mkdir(parents=True)
    python = Path("/usr/bin/python3.13")
    shutil.copy(python, usrbin / "python3")
    stdlib = Path("/usr/lib/python3.13")
    deps = ROOT / ".venv/lib/python3.13/site-packages"
    ignore = shutil.ignore_patterns("__pycache__", "sitecustomize.py", "*.pyc", "_virtualenv.*")
    shutil.copytree(stdlib, fs / "usr/lib/python3.13", ignore=ignore, symlinks=True)
    shutil.copytree(deps, fs / "opt/deps", ignore=ignore, symlinks=True)
    for name in SMOKES:
        shutil.copy(ROOT / ".venv/bin" / name, usrbin)

    # Only the runtime dependency closure, not the compiler or the entire SDK.
    rocm = fs / "opt/rocm"
    (rocm / ".info").mkdir(parents=True)
    shutil.copy(SDK / ".info/version", rocm / ".info")
    (rocm / "lib").mkdir()
    # The resident uses dlopen(RTLD_GLOBAL) before loading each engine.
    for name in ("libhiprtc.so.7", "libhiprtc-builtins.so.7"):
        shutil.copy(SDK / "lib" / name, rocm / "lib" / name)
    targets = [python, *stdlib.glob("lib-dynload/*.so"), *deps.rglob("*.so"),
               *(ENGINE / b for b in BINARIES), *(usrbin / b for b in SMOKES)]
    libs = subprocess.check_output(["ldd", *targets], text=True)
    if "=> not found" in libs:
        raise SystemExit([line for line in libs.splitlines() if "not found" in line])
    for name, filename in set(re.findall(r"(\S+) => (/\S+)", libs)):
        src = Path(filename).resolve()
        if src.is_relative_to(SDK):
            path = rocm / "lib" / name
        elif src.is_relative_to(Path("/usr/lib/x86_64-linux-gnu")):
            if name in {"libc.so.6", "libm.so.6", "libdl.so.2", "librt.so.1", "libpthread.so.0"}:
                continue
            path = fs / "usr/lib/x86_64-linux-gnu" / name
        elif src.is_relative_to(deps):
            continue
        else:
            raise SystemExit(f"Unrecognized library location: {src}")
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Pass a new local image tag")
    with tempfile.TemporaryDirectory(prefix="napkin-") as context:
        stage(Path(context) / "rootfs")
        shutil.copy(HERE / "Dockerfile", context)
        subprocess.run(["sudo", "-n", "docker", "build", "--network=none", "--pull=false",
                        "-t", sys.argv[1], context], check=True)
