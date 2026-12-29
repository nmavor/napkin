# Building NAPKIN

The engine that `napkin pull` installs is all you need to run NAPKIN. This page is for compiling it yourself.

## Compile the engine

```powershell
.\napkin pull qwen3.8-flash-next                     # 1. the weights and the files that are not compiled here
.\napkin build qwen3.8-flash-next                    # 2. replaces the two engine binaries with your build
.\napkin resident --fast --model qwen3.8-flash-next  # 3. loads the weights with your build
```

`napkin build <model> --dry-run` prints the compiler commands without running them. The binaries go to `kernels\<model id>`, with
`build-receipt.tsv` (tool versions, commands and SHA-256) and the logs in `build-logs\`.

| Part of the engine | Where it comes from |
| :--- | :--- |
| `napkin-engine.dll` and `napkin-resident.exe` on Windows, `libnapkin-engine.so` and `napkin-resident` on Linux | `napkin build` |
| NPU kernels, draft vocabulary and the DFlash2 drafter of the Qwen models | Only the package of `napkin pull`. [tools/](../tools/README.md) shows how the first two are made |

A later `napkin pull` keeps your build and says so. To go back to the published engine, delete `kernels\<model id>\build-receipt.tsv` and run
`napkin pull` again.

## What you need

**Linux.** ROCm 10.3, as in [Linux and WSL2](GUIDE.md#linux-and-wsl2). Without any ROCm on the machine, `napkin build` offers to install it.

**Windows.** The first build asks before it installs the ROCm development files (about 2 GB). You also need:

| Tool | How to get it |
| :--- | :--- |
| MSVC Build Tools and the Windows SDK | `winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"` |
| XRT SDK, for the NPU | The XRT SDK for Windows in `C:\Xilinx\XRT`, or in the folder of `XILINX_XRT` |

`napkin doctor` shows what is missing. Building does not require a live NPU. Running any model does, on both operating systems.

## Experimental Linux build for the Radeon 890M

This checkout also accepts `NAPKIN_GPU_ARCH=gfx1150` for the 16-CU Radeon 890M in WGP mode.
The default remains `gfx1151`. Use a separate checkout for each architecture: they share the same
output names. A local build records its target in `build-receipt.tsv`. The published binaries target
`gfx1151`; the experimental path only uses the auxiliary assets from the release package.

From the repository root, with Python dependencies installed and `ROCM_PATH` pointing to a HIP SDK
that includes `lib/llvm/bin/clang++` and gfx1150 device libraries:

```bash
export NAPKIN_GPU_ARCH=gfx1150
./napkin.sh build qwen4-35b-a3b --dry-run
./napkin.sh build qwen4-35b-a3b
./napkin.sh doctor --model qwen4-35b-a3b
```

The build needs no model files. `doctor` checks the KFD render node for the target and includes GTT
in the GPU capacity estimate. GTT shares system RAM. The catalog still checks for 64 GB GPU capacity
and 128 GB installed RAM. See [the 96 GiB test and its limits](GFX1150.md) for how the
Qwen4 weights were prepared separately. The experimental CLI
requires Strix Point `1022:17f0` revision `0x10` with firmware `1.1.2.64` or newer.
Use `amdnpu/17f0_10/npu_7.sbin` for this device. The `17f0_11` example in GUIDE.md
is for Strix Halo. Eco mode is disabled on this target.

### Optional hardware test without model files

The smoke test verifies the PCI address, checks two weight compression round trips, and compares
one Qwen4 fused expert with a CPU reference using synthetic weights. It does not run the NPU or
load a language model. Verify cooling and device ownership first. Use the current ROCr index and
PCI address of the 890M, which can change after a reboot. `ROCR_VISIBLE_DEVICES` controls enumeration;
it provides no device isolation. Leave architecture overrides unset.

```bash
"$ROCM_PATH/lib/llvm/bin/clang++" --offload-arch=gfx1150 -DNAPKIN_GFX1150=1 \
  --hip-path="$ROCM_PATH" --rocm-path="$ROCM_PATH" \
  --rocm-device-lib-path="$ROCM_PATH/lib/llvm/amdgcn/bitcode" \
  -O3 -std=c++20 -Ikernels -I"$ROCM_PATH/include" -L"$ROCM_PATH/lib" \
  -Wl,-rpath,"$ROCM_PATH/lib" --hip-link tests/gfx1150_smoke.hip -o .venv/bin/gfx1150-smoke
ROCR_VISIBLE_DEVICES="${GPU_INDEX:?verify the 890M ROCr index}" \
  .venv/bin/gfx1150-smoke "${GPU_PCI:?verify the 890M PCI address}"
```

### Qwen4 runtime image for Debian 13 / Radeon 890M

Use a dedicated Python 3.13 `.venv` created with `/usr/bin/python3`, the local ROCm build and the
GPU smoke binary above. The packaging script copies that environment, including its dependencies,
and uses the local `debian:13-slim` base. Review the environment before packaging. Keep this image
local. It contains the native Qwen4 engine, 16 E3 programs, HIP runtime and CLI. Weights stay outside.

```bash
# Downloads the verified engine auxiliary files; retains the local gfx1150 binaries.
.venv/bin/python -B -c 'from napkin import cli; cli.instalar_motor("qwen4-35b-a3b")'
g++ -std=c++17 -O2 tests/qwen4_npu_smoke.cpp -o .venv/bin/qwen4-npu-smoke
image=local/napkin-qwen4:gfx1150-1da9856-r2
.venv/bin/python -B docker/gfx1150/build.py "$image"
sudo docker run --rm --network none --read-only --cap-drop ALL --security-opt no-new-privileges \
  --device /dev/accel/accel0 --ulimit memlock=134217728:134217728 \
  --entrypoint /usr/bin/timeout "$image" 15s qwen4-npu-smoke
```

The NPU test submits the Qwen4 `M256 K2048 N4096` dense prefill program twice with synthetic
inputs and checks every BF16 result. The 128 MiB memlock limit is for this test only. The
GPU test uses the 890M's verified render node and PCI address, e.g.:

```bash
sudo docker run --rm --network none --read-only --tmpfs /tmp --cap-drop ALL \
  --security-opt no-new-privileges --device /dev/kfd --device /dev/dri/renderD129 \
  --entrypoint /usr/bin/timeout "$image" 20s gfx1150-smoke 0000:c9:00.0
```

For a single isolated text test, first verify cooling, device ownership, memory headroom and
`weights/qwen4-35b-a3b` (converted Quark weights with the vision tower and matching MTP).
The example assumes `renderD129` is the only exposed render device and the files are readable by
UID 1000. The container runs a loopback-only server, validates the answer and checks for the engine's
completed NPU command receipt. No host port is published. `doctor` will still report the catalog
memory mismatch on 96 GB systems; the server checks actual available memory after loading the weights.
Qwen4 expects the vision tower inside the engine package even for text requests, so the same
vision directory is mounted read-only a second time. The verified run used a 35 GiB container
limit, with at least another 12 GiB available before startup. GTT shares system RAM and the
container limit alone does not account for all driver allocations.

```bash
sudo docker run --rm --network none --cap-drop ALL --security-opt no-new-privileges \
  --memory 35g --cpus 8 --ulimit memlock=34359738368:34359738368 \
  --device /dev/kfd --device /dev/dri/renderD129 --device /dev/accel/accel0 \
  --mount type=bind,src="$PWD/weights",dst=/weights,readonly \
  --mount type=bind,src="$PWD/weights/qwen4-35b-a3b/vision",dst=/opt/napkin/kernels/qwen4-35b-a3b/vision,readonly \
  --mount type=bind,src="$PWD/docker/gfx1150/inference.py",dst=/opt/napkin/inference.py,readonly \
  --entrypoint /usr/bin/timeout "$image" -k 20s 900s python3 -u inference.py
```

For the 128K retrieval test, replace `--memory 35g` with `--memory 33g -e TEST_CONTEXT=131072`
and `900s` with `4300s`. This uses one BF16 KV slot and the same `--fast` resident. The diagnostic
sizes a synthetic log with the checkpoint tokenizer and chat template to 131,008 input tokens,
reserving 64 tokens for the answer. It checks three codes in order (beginning, middle and end),
the server's reported input length, and NPU participation over the first 63 full 2,048-token blocks.
The elapsed time covers the whole HTTP request, including output generation. It is a single
functional check. The script samples GPU temperature, GTT usage and system memory every second.

### Local Qwen4 speed comparison

`docker/gfx1150/speed.py` compares the isolated engine with a vLLM endpoint serving `qwen4-35b-hi2`
directly (`fast` in the test results). Verify it is idle, the endpoint and GPU
mapping are current, and cooling and memory checks pass before running. The benchmark sends
synthetic prompts only. It makes no changes to routing. The local run uses the 128K Docker command
above with an additional read-only bind of `docker/gfx1150/speed.py` to `/opt/napkin/speed.py`;
replace `python3 -u inference.py` with `python3 -u speed.py local --long`. Run the V620 side
from this checkout on the client host. Set `NAPKIN_BENCH_URL` to a trusted vLLM origin
that exposes `/metrics`, `/v1/models` and `/v1/chat/completions`. The script logs the origin.

```bash
export NAPKIN_BENCH_URL=http://127.0.0.1:8000  # replace with your test endpoint
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 .venv/bin/python -Bu docker/gfx1150/speed.py fast --long
```

Omit `--long` on both sides for just the short and 4K tests. Each backend gets a 32-token
warmup, then three trials per prompt with 128 output tokens. `--long` adds two trials of the
131,008-token retrieval task with a 32-token response cap. Compare the prompt hashes, usage,
cached token counts and `valid` fields before using the medians. Time to first token is measured
at the first nonempty streamed text. `decode_tps` estimates output rate as `(tokens - 1)` divided
by the interval from first to last visible text chunk. Streaming can group multiple tokens.
`effective_input_tps` divides input tokens by time to first visible text including HTTP overhead.
These are client observations of two different deployments, with different checkpoints,
quantization, KV formats and runtimes.

## Compare your build with the release

The same sources give the same binaries in any folder, if the tools are the same: the ROCm version (and its folder, on Linux), MSVC and the
Windows SDK. Compare the SHA-256 lines of `build-receipt.tsv` with `release` → `binarios` in `models\engines\<model id>.json`.

## Tests

The tests run on the CPU, without a model:

```bash
pip install pytest
PYTHONPATH=. pytest -q tests/
```

## Repository layout

| Folder | Content |
| :--- | :--- |
| `napkin/` | The `napkin` command: download, build, resident, server, and the weight converters |
| `napkin/server/` | The adapter between the engine and the HTTP server: batching, prefix cache, tokenizers, images |
| `kernels/native/gfx1151/` | GPU kernels |
| `kernels/host_win/` | Engine and resident code that runs on the CPU, for Windows and Linux |
| `models/` | Model catalog and, for each model, the engine package with its files and SHA-256 |
| `installer/` | Installers for Windows and Linux |
| `benchmarks/` | Recorded results, prompts, and the scripts that render the report and the charts |
| `tests/` | Tests that need no GPU |
| `tools/` | How the NPU kernels and the draft vocabulary are made |

## Render the benchmark tables and the charts

```powershell
pip install matplotlib
python benchmarks\grafico_readme.py                                                 # the chart of README.md and BENCHMARKS.md
python benchmarks\grafico_readme.py --tabelas                                       # the speed tables of the same two pages
python benchmarks\gerar_graficos.py                                                 # the v1.0.0 charts of benchmarks\HISTORY.md
python benchmarks\run_benchmarks.py --output-markdown benchmarks\BENCHMARKS_144.md  # the v1.0.0 tables of benchmarks\HISTORY.md
```
