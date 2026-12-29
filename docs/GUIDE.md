# NAPKIN Guide

Everything the [README](../README.md) leaves out. The commands are for Windows PowerShell; on Linux and WSL2, use `./napkin.sh`
instead of `.\napkin`.

- [Requirements](#requirements)
- [Linux and WSL2](#linux-and-wsl2)
- [Which ROCm NAPKIN uses](#which-rocm-napkin-uses)
- [Downloading models](#downloading-models)
- [Loading and serving](#loading-and-serving)
- [Slots, context and memory](#slots-context-and-memory)
- [Switching the model from the chat](#switching-the-model-from-the-chat)
- [API details](#api-details)
- [Network access](#network-access)
- [Claude Code](#claude-code)
- [Updating from an old clone](#updating-from-an-old-clone)

## Requirements

`napkin doctor` checks every item of this table and says what to fix. It works before you install anything.

| Component | Windows 11 |
| :--- | :--- |
| **Processor** | AMD Ryzen AI Max+ 395 (`gfx1151` GPU and XDNA 2 NPU) with 128 GB of memory |
| **Windows** | Windows 11, build 22000 or later |
| **Memory split** | 64 GB assigned to the GPU (Variable Graphics Memory, or UMA frame buffer in the BIOS) |
| **Page file** | 64 GB or more |
| **Graphics driver** | AMD Adrenalin `32.0.32029.2010` or later |
| **NPU driver** | Required for every model. Tested with AMD XRT driver `32.0.20102.4480` |
| **Disk** | 123 GB for Qwen3.8-Flash-Next, 42 GB for Qwen4-35B-A3B, 60 GB for Mistral 5 Nano |
| **Python** | 3.12 (`winget install -e --id Python.Python.3.12`) |
| **Power**, only to repeat our numbers | High performance plan, CPU boost off, and 93 W for SPL, sPPT and fPPT. `napkin doctor` warns about any limit other than 85 W, the one of our tests up to v2.7.0; it is not an error |

`installer\install.ps1` installs the rest: the Python packages inside `.venv`, and ROCm 10.3 once per user, in a folder that all the
clones share. You can run it again at any time.

Keep the Windows session unlocked while you measure: a locked session makes the GPU about 3.7 times slower.

## Linux and WSL2

All models require the XDNA 2 NPU. On native Linux the engine uses the `amdxdna` driver directly, without the XRT SDK.
**Keep the IOMMU enabled.** The driver needs it to access the NPU on the Ryzen AI Max+ 395. Check `cat /proc/cmdline` for
`iommu=off` or `amd_iommu=off`. If either is present, remove it from the kernel boot options and reboot.

Run `./napkin.sh doctor` and check the NPU line. The user running the engine needs read and write access to `/dev/accel/accel0`.
In a container, the host must expose this device as well as the GPU. If WSL2 only exposes the GPU, use native Windows or Linux instead.

| Component | Requirement |
| :--- | :--- |
| **ROCm** | 10.3: `amdrocm-core-sdk10.3-gfx1151` in `/opt/rocm`, from the AMD [release-candidate repository](https://rc.repo.amd.com/rocm/core/packages/), or the wheels of `install.sh --install-rocm-wheel`. Do not use 10.2 on WSL2: it hangs with several kernels queued ([TheRock#10097](https://github.com/ROCm/TheRock/issues/10097)) |
| **System libraries** | glibc 2.38 and the libstdc++ of GCC 13.2, or later (Ubuntu 24.04 has both). On an older system, [compile the engine](BUILDING.md) |
| **Kernel** | 7.0 or later on native Linux: older ones do not load the current NPU firmware |
| **NPU firmware** | `1.1.2.65` or later, on native Linux ([how to install it](#npu-firmware-on-linux)) |
| **Python** | 3.12 or later |

`napkin pull` installs the engine of the system it runs on. When the published engine cannot run on your machine, it says why, installs
the other files and points to `napkin build`.

For file access and development on WSL2 (not a substitute for NPU access):

- If the weights folder is on a Windows drive, such as `G:\NAPKIN\weights`, NAPKIN finds it as `/mnt/g/NAPKIN/weights`.
- For the large models, set `memory=96GB` under `[wsl2]` in `%USERPROFILE%\.wslconfig` and run `wsl --shutdown`.

### NPU firmware on Linux

**Check the PCI revision first.** The commands below apply only to Strix Halo (`1022:17f0`, revision `0x11`).
For the experimental Radeon 890M port on Strix Point (`1022:17f0`, revision `0x10`), use
[`amdnpu/17f0_10`](https://gitlab.com/kernel-firmware/linux-firmware/-/tree/main/amdnpu/17f0_10).
Linux firmware maps that device's `npu_7.sbin` to `npu.sbin.1.1.2.64`. This version passed the
Qwen4 E3 kernel test. Do not install `17f0_11` files on it.

```bash
cat /sys/class/accel/accel0/device/{vendor,device,revision,fw_version}
readlink -f /lib/firmware/amdnpu/17f0_10/npu_7.sbin
```

For a future Strix Point update, check the [WHENCE mapping](https://gitlab.com/kernel-firmware/linux-firmware/-/blob/main/WHENCE)
for `amdnpu/17f0_10/npu_7.sbin`. Prefer a distribution package containing that exact target and link.
Back up both the file and symlink, including any overrides in `/lib/firmware/updates`. On Debian derivatives
check `apt-cache policy firmware-amd-graphics` and the package file list first; older packages only include
the legacy `npu.sbin`. During a maintenance window, stop NPU users, install the verified update, rebuild
the initramfs if it contains the firmware and reboot. Verify `fw_version` and repeat the E3 test.
For rollback restore the saved file and link, rebuild the initramfs if applicable and reboot.

#### Strix Halo only (revision 0x11)

The `linux-firmware` package of Ubuntu 24.04 only has version `1.0.0.166`. With it the engine starts, but the first NPU batch fails and the
request returns HTTP 500. Check the version that is loaded:

```bash
cat /sys/class/accel/accel0/device/fw_version
```

If it is older than `1.1.2.65`, install the current one from the official
[linux-firmware](https://gitlab.com/kernel-firmware/linux-firmware/-/tree/main/amdnpu/17f0_11) repository, with the engine stopped:

```bash
d=/lib/firmware/updates/amdnpu/17f0_11
sudo mkdir -p $d
sudo curl -fL -o $d/npu.sbin.1.1.2.65 https://gitlab.com/kernel-firmware/linux-firmware/-/raw/main/amdnpu/17f0_11/npu.sbin.1.1.2.65
echo "3e3c996ef1e562e96ee4c4d90faa9faf1132c72da3af1bcf35d592cc34903fed  $d/npu.sbin.1.1.2.65" | sha256sum -c
sudo ln -sfn npu.sbin.1.1.2.65 $d/npu_7.sbin
sudo modprobe -r amdxdna && sudo modprobe amdxdna
```

Then check the version again. The driver loads this file at every boot; nothing is written to the chip. Keep the name `npu_7.sbin`: kernels
before 7.0 only look for `npu.sbin` and cannot use this firmware. `./napkin.sh doctor` warns when the version is too old.

## Which ROCm NAPKIN uses

The default is ROCm 10.3 on both systems. If `ROCM_PATH` is set, NAPKIN uses that folder. Otherwise it looks in these places, and a
ROCm 10.3 in any of them comes before another version:

1. `/opt/rocm`, on Linux.
2. The ROCm wheels inside `.venv`, where old versions of the installer put them.
3. The shared folder: `%LOCALAPPDATA%\NAPKIN\rocm-<version>` on Windows, and `~/.local/share/napkin/rocm-<version>` on Linux (or
   `$XDG_DATA_HOME/napkin/rocm-<version>`).

On Windows, an engine only runs with the ROCm series that compiled it, so `napkin resident` skips the folders of other series. You can
delete the folder of a version you no longer use.

## Downloading models

```powershell
.\napkin pull                     # menu: Enter = the recommended model, a number = one model, a = all
.\napkin pull qwen4-35b-a3b       # one model by id
.\napkin pull all                 # every model that fits this machine
```

`pull` downloads the weights from Hugging Face and the engine from [GitHub Releases](https://github.com/mavizao/napkin/releases), and
checks every engine file by SHA-256. It continues an interrupted download, and it does not download again what you already have. The
Qwen4-35B-A3B weights are converted during the download, with NumPy only.

When a release uses newer MTP weights, the list of `pull` says `MTP update available`, and `pull` downloads only them (1.7 GB on
Qwen4-35B-A3B). Load the weights again to use them. The MTP proposes the drafted tokens, and the model still checks each one.

The weights can be on another drive:

```powershell
.\napkin config --weights-dir G:\NAPKIN\weights
.\napkin config                                    # shows the folder in use
.\napkin config --reset                            # back to weights\ in the repository
```

The environment variable `NAPKIN_WEIGHTS_DIR` comes before this setting.

## Importing other versions of the models

`napkin import` takes another version of one of the three models, such as a fine-tune, a merge or a LoRA, and converts it to the exact
format of the engine. The variant runs on the engine of its base model, with the same speed features.

```powershell
.\napkin import <owner>/<model> --dry-run             # shows the plan and writes nothing
.\napkin import <owner>/<model>                       # asks before it starts
.\napkin import <owner>/<model> --file Q8_0           # one of the GGUF files of the source, by part of its name
.\napkin import D:\models\my-finetune --name My-Model
```

You do not need to download the official model. The import installs the engine if it is missing, and the plan shows its size. If the
official model is on the disk, everything the source shares with it is copied from there. If not, the import reads those parts from Hugging
Face while it converts, and does not keep the official model.

The source can be:

- a Hugging Face repository, as `<owner>/<model>`, `<owner>/<model>@<revision>` or its URL;
- a folder, a `.safetensors` file or a `.gguf` file on this machine;
- `modelscope:<owner>/<model>`, `ollama:<model>`, or an https link to a `.gguf` file.

| Format of the source | Result |
| :--- | :--- |
| BF16 or F16, in safetensors or GGUF | The best: the same conversion as the official weights |
| GGUF Q8_0, FP8, MXFP4, MLX with 8 bits | Practically the same |
| GGUF with 4 to 6 bits, NVFP4, AWQ, packed INT4, MLX with 4 to 6 bits | Works, with a warning: the loss of the source adds to the one of the engine format |
| 3 bits or less | Refused, unless you pass `--allow-lossy` |
| LoRA in safetensors, trained on the official model | Added to the official BF16 weights |
| EXL3, PyTorch `.bin`, GPTQ, bitsandbytes, LoRA in GGUF, DoRA | Refused, with the reason |

A variant takes the same disk space and the same GPU memory as its base model, whatever the size of the source. The number of layers, the
hidden size and the number of experts must be the ones of the base model, so a pruned model does not work. Neither does a changed vocabulary.
Settings such as the RoPE base or the number of active experts are fixed in the engine: the import warns when the source has other ones.
In MLX, Mistral 5 Nano is read with the tensor names of `mlx-vlm`, which `mlx-community` uses.

The plan says where three parts come from. The MTP weights, the vision tower and the n-gram table come from the source when it has them in good
condition, and from the base model when it does not. The chat template is always the one of the base model, because the server knows it.

An interrupted import continues when you run the same command again. The result is the folder `<weights folder>\<variant id>`, and the variant
appears in `napkin serve`, in the chat and in the API, even with the server running. To remove a variant, unload it and delete its folder.

After an update of NAPKIN, `napkin pull <variant id>` updates the engine of the variant and downloads no weights. `napkin pull all` would also
download the official models.

## Loading and serving

```powershell
.\napkin serve                                     # asks for the model, the mode, the slots and the KV cache
```

Or in two steps, without questions:

```powershell
.\napkin resident --fast --model qwen3.8-flash-next
.\napkin serve --model qwen3.8-flash-next --slots 2 --context 131072
```

- `resident` loads the weights and leaves them in GPU memory, in the background. `resident --stop` frees them.
- `serve` starts the HTTP server. Ctrl+C stops the server; the weights stay loaded. It takes the mode, normal or `--fast`, from the
  resident.
- In both modes the engine requires an NPU session, including for imported models. There is no GPU-only mode. The GPU still decodes
  tokens and handles short prompts that do not fill an NPU block. On Qwen, `--fast` offloads projections, shared experts and routed MoE
  across every layer for long prompts; normal mode offloads part of the first layer. Mistral uses its own zero-drain NPU pipeline.

### Eco mode (`--eco-mode`)

`--eco-mode` runs any of the three models (`qwen4-35b-a3b`, `qwen3.8-flash-next`, `mistral-5-nano`) under **40 W** (default **36 W**
SPL/sPPT/fPPT) while shifting additional prefill work onto the ~0.5 W XDNA 2 NPU:

```powershell
.\napkin serve --fast --eco-mode --model qwen4-35b-a3b
.\napkin resident --fast --eco-mode --model mistral-5-nano
```

- Requires `--fast`.
- **Automatic power management and restore:** on Windows 11, NAPKIN validates your active G-Helper profile, records its exact limits in
  a local guard file before applying 36 W, and restores the original limits automatically on `Ctrl+C` (when owned by `serve`) or
  `napkin resident --stop`. On native Linux, it writes `power1_cap` in `amdgpu` hwmon and restores the saved value on exit.
- **Thermals and acoustics:** during sustained 16k–32k prefill at 35 W median, GPU temperature drops by **27–30 °C** (`56–58 °C` vs
  `83–89 °C` at 93 W) and fan speed drops from `2,975 RPM` to `2,045–2,361 RPM`, while Qwen4-35B-A3B still sustains **2,429 tok/s**
  prefill and **130 tok/s** code decode. See [BENCHMARKS.md](../BENCHMARKS.md#eco-mode---eco-mode-36-w-cap-speed-thermals--acoustics).

## Slots, context and memory

A slot is one request in progress. `--slots` is 1, 2 or 4 (4 by default on the Qwen models, 1 on Mistral 5 Nano), and `--context` is the
number of tokens of each slot. Without `--context`, NAPKIN takes the largest that fits the free memory. A combination that does not fit is
refused, with the numbers.

Free memory that NAPKIN asks for before it starts each combination, with the weights already loaded and the default KV cache. On
Qwen3.8-Flash-Next it includes a safety margin, so the engine uses less than this:

| Slots × context | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Mistral 5 Nano |
| :--- | ---: | ---: | ---: |
| `1 × 65,536` | 17.6 GiB GPU, 10.7 GiB RAM | 6.1 GiB GPU, 0.7 GiB RAM | 5.3 GiB GPU, 3.1 GiB RAM |
| `1 × 131,072` | 22.0 GiB GPU, 12.7 GiB RAM | 7.9 GiB GPU, 0.6 GiB RAM | 5.2 GiB GPU, 3.1 GiB RAM |
| `1 × 262,144` | 28.3 GiB GPU, 16.7 GiB RAM | 11.5 GiB GPU, 0.5 GiB RAM | 6.0 GiB GPU, 3.1 GiB RAM |
| `2 × 131,072` | 29.6 GiB GPU, 16.9 GiB RAM | 11.5 GiB GPU, 0.7 GiB RAM | 6.2 GiB GPU, 3.2 GiB RAM |
| `4 × 65,536` | 29.4 GiB GPU, 16.9 GiB RAM | 12.1 GiB GPU, 0.9 GiB RAM | 6.5 GiB GPU, 3.2 GiB RAM |
| `4 × 131,072` | needs `fp8` | 18.6 GiB GPU, 0.7 GiB RAM | 8.2 GiB GPU, 3.2 GiB RAM |
| `4 × 262,144` | needs `fp8` | 31.7 GiB GPU, 0.7 GiB RAM | 11.1 GiB GPU, 3.2 GiB RAM |

**KV cache.** `--kv-cache bf16` is the default of the Qwen models. `--kv-cache fp8` halves the memory of the KV cache, so longer contexts
fit. Mistral 5 Nano always uses `fp8`.

**Longer contexts.** `--kv-pool` sets how many tokens all the slots share. A request waits for its turn when the pool is full.

```powershell
.\napkin serve --model qwen3.8-flash-next --slots 4 --context 262144 --kv-cache fp8 --kv-pool 786432
.\napkin serve --model qwen3.8-flash-next --slots 4 --context 524288 --kv-cache fp8 --kv-pool 786432 --yarn
.\napkin serve --model qwen4-35b-a3b --slots 4 --context 1048576 --kv-cache fp8 --kv-pool 2097152
```

`--yarn` extends Qwen3.8-Flash-Next beyond the 262,144 tokens it was trained for. Qwen4-35B-A3B goes to 1,048,576 without it.

## Switching the model from the chat

The selectors at the top of the chat page change the model, the mode, the slots and the context without leaving the browser. They list the
models you have downloaded. The server stops, `napkin serve` loads the new model and starts the server again, and the page shows each
step. If the new combination does not fit, the previous model comes back. A generation in progress blocks the switch.

## API details

The server is [`llm-http-server`](https://github.com/mavizao/llm-http-server). Its README describes the routes and the parameters. On
NAPKIN:

- `temperature`, `top_p`, `top_k` and `seed` work on the GPU. Without `temperature`, the default is `0.7`. With `temperature: 0`, the
  output is greedy.
- The same `seed` gives the same text only when the other requests in progress are also the same. The distribution does not depend on them.
- **Thinking levels.** The chat shows only the levels that the model has: `low`, `medium` and `xhigh` on Qwen3.8-Flash-Next, `low`, `high`
  and `xhigh` on Qwen4-35B-A3B, `low`, `high` and `max` on Mistral 5 Nano. In the OpenAI APIs,
  a `reasoning_effort` that the model does not have becomes the closest one; inside `chat_template_kwargs` it is an error. The Anthropic API
  ignores `output_config.effort` and uses the default level of the model.
- **Images and scanned PDF files.** A request takes up to 2,048 image tokens, for all the images of the conversation together. Each scanned
  page of a PDF becomes an image, which takes up to 1,400 tokens and at least about 500. Four pages fit when they come in the same file, with
  less detail in each one. Sent one at a time, a page has more detail, but only two fit in a conversation. In a PDF that also has pages with
  text, the text is always read, and a note tells the model which scanned pages it did not get. Mistral 5 Nano takes images only in user
  messages: in the result of a tool, a scanned page becomes a note.
- `thinking_budget`, `anti_loop`, `ignore_eos` and `cache_prompt` are supported. `cache_prompt: false` reads the whole prompt again.
- `POST /v1/completions` takes a prompt without the chat template, as text or as token ids. On the Qwen models it returns up to 20 log
  probabilities per token (`logprobs`); these requests do not use speculative decoding. Mistral 5 Nano answers `logprobs` with an error.
- The answer lists in the `x-ignored-parameters` header the parameters that NAPKIN does not support, such as `min_p`.

## Network access

The server listens on `127.0.0.1`. To reach it from other machines, name the hosts that clients use and set a token:

```powershell
.\napkin serve --host 0.0.0.0 --allow-external --allowed-hosts localhost,192.168.0.10 --token-file token.txt
```

The token can also be in the `NAPKIN_API_TOKEN` variable. The chat and the dashboard ask for it once. Traffic is plain HTTP: on a network you
do not trust, put a TLS proxy in front.

## Claude Code

`claude-wrapper.ps1` (Windows) and `claude-wrapper.sh` (Linux) start [Claude Code](https://claude.com/claude-code) on your local model:

```powershell
.\claude-wrapper.ps1                                                  # Qwen3.8-Flash-Next, 262,144 tokens of context
.\claude-wrapper.ps1 -Model Mistral-5-Nano -ContextTokens 65536
.\claude-wrapper.ps1 -Thinking -p "Summarize the modules of this repository."
```

```bash
./claude-wrapper.sh --model Qwen4-35B-A3B --context-tokens 131072
```

- **Give it the context of your slots.** Claude Code compacts the conversation at 80% of `-ContextTokens`. With the default of 262,144, start
  the server with `--slots 1`; with `4 × 65,536`, pass `-ContextTokens 65536`.
- Thinking is off by default, which is faster. `-Thinking` turns it on.
- Every other option goes to Claude Code as you typed it.
- The wrapper sets its variables only for the program it starts. Your Claude account and your other sessions do not change.

## Updating from an old clone

A clone made before December 20, 2026 answers `git pull` with "refusing to merge unrelated histories". Fix it once, and save your own changes
first, because the second command discards them:

```powershell
git fetch origin
git reset --hard origin/main
```

If `napkin serve` says that `llm-http-server` is not installed, run the installer again.
