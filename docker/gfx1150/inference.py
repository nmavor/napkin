"""Run *inside* a fresh, network-isolated container with /weights mounted read-only."""
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

MODEL = "qwen4-35b-a3b"
CLI = [sys.executable, "-m", "napkin"]
URL = "http://127.0.0.1:8080"
GIB = 1 << 30
GPU = Path("/sys/class/drm/renderD129/device")
CONTEXT = int(os.environ.get("TEST_CONTEXT", "65536"))
if CONTEXT not in (65536, 131072):
    raise ValueError("Expected TEST_CONTEXT=65536 or 131072")


def long_prompt(weights="/weights"):
    """Measure the complete chat template and reserve 64 positions for the reply."""
    from napkin.server.motor.real import TokenizadorCheckpoint
    tok = TokenizadorCheckpoint(f"{weights}/{MODEL}", {"enable_thinking": False})
    target = 131072 - 64
    start = ("Keep the three archive codes for a question after the records.\n"
             "The opening archive code is MARBLE.\n")
    middle = "The middle archive code is LANTERN.\n"
    end = ("The closing archive code is ORBIT.\n"
           "What are the opening, middle and closing archive codes, in that order? "
           "Reply with only the three uppercase words separated by spaces.")
    sites = ["lake", "bridge", "dock", "orchard", "hill", "beach", "forest"]
    weather = ["mild", "clear", "rainy", "foggy", "windy", "warm", "cold", "sunny"]
    lines = [f"Record {i}: the weather at the {sites[i%7]} was {weather[i%8]}, "
             f"with {i*13%97} visitors.\n" for i in range(9000)]

    def make(n):
        return start + "".join(lines[:n//2]) + middle + "".join(lines[n//2:n])

    def count(text):
        return len(tok.preparar_prompt([{"role": "user", "content": text}]).ids)

    n = 6500
    for _ in range(6):
        base = make(n)
        gap = target - count(base + end)
        if 0 <= gap <= 64:
            text = base + " note"*gap + end
            if count(text) == target:
                print("Templated prompt tokens:", target, "records:", n)
                return text
        n += (gap - 20) // 20
    raise RuntimeError("Could not size the 128K prompt")


def monitor(done):
    peak_gtt = peak_temp = 0
    low = float("inf")
    sensor = next(GPU.glob("hwmon/hwmon*/temp1_input"))
    while not done.is_set():
        mem = {line.split(":")[0]: int(line.split()[1])*1024
               for line in Path("/proc/meminfo").read_text().splitlines()}
        available = (mem["MemAvailable"] - mem["Unevictable"])/GIB
        temp = int(sensor.read_text())/1000
        gtt = int((GPU / "mem_info_gtt_used").read_text())/GIB
        peak_gtt, peak_temp, low = max(peak_gtt, gtt), max(peak_temp, temp), min(low, available)
        if available < 11 or temp >= 90:
            print("Stopping: available GiB", available, "GPU °C", temp, flush=True)
            os.kill(os.getpid(), signal.SIGINT)
            break
        done.wait(1)
    print(f"Sampled peak GTT {peak_gtt:.2f} GiB, peak GPU {peak_temp:.1f} C, "
          f"minimum MemAvailable less unevictable {low:.2f} GiB")


def get(path, data=None, timeout=5):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(URL + path, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as res:
        return json.load(res)


def tail(path):
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 3500))
        text = f.read().decode(errors="replace")
    print(path, re.sub(r"napkin-[a-f0-9]{32}", "[control]", text))


def check_headroom():
    mem = {line.split(":")[0]: int(line.split()[1])*1024
           for line in Path("/proc/meminfo").read_text().splitlines()}
    available = mem["MemAvailable"] - mem["Unevictable"]
    gtt = int((GPU / "mem_info_gtt_total").read_text()) - int((GPU / "mem_info_gtt_used").read_text())
    print(f"Before load: RAM less unevictable {available/GIB:.1f} GiB, GTT free {gtt/GIB:.1f} GiB")
    # 19.7 GiB resident + 6.13/7.91 GiB GPU profile, plus host tables and transient buffers.
    # Reserve 12 GiB beyond the complete container budget, including shared GTT.
    limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
    if limit == "max" or int(limit) > 48*GIB:
        raise RuntimeError("Use --memory 48g or less")
    if available < int(limit) + 12*GIB or gtt < 36*GIB:
        raise RuntimeError("Insufficient headroom for the isolated test")
    if (GPU / "device").read_text().strip() != "0x150e" or Path("/dev/dri/renderD128").exists():
        raise RuntimeError("Expected only the verified Radeon 890M")
    if set(os.listdir("/sys/class/net")) != {"lo"}:
        raise RuntimeError("Use --network none")


def infer(server):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"Server exited: {server.returncode}")
        try:
            get("/health")
            break
        except (urllib.error.URLError, TimeoutError):
            time.sleep(1)
    else:
        raise RuntimeError("Server readiness timeout")
    model = get("/v1/models")["data"][0]["id"]
    print("Loaded model:", model)
    if "qwen4" not in model.lower():
        raise RuntimeError("Unexpected model")
    # The first full 2048-token block includes the lookup value.
    prompt = ("The archive code is MARBLE. Remember it for the question after the records.\n"
              + "".join(f"Record {i}: the weather was mild and the lake was calm.\n" for i in range(180))
              + "What was the archive code at the beginning? Reply with only the code.")
    long = CONTEXT == 131072
    if long:
        prompt = long_prompt()
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": 0, "max_tokens": 64 if long else 16, "stream": False,
               "chat_template_kwargs": {"enable_thinking": False}}
    started = time.monotonic()
    response = get("/v1/chat/completions", payload, timeout=3600 if long else 240)
    answer = response["choices"][0]["message"]["content"].strip()
    print("Reply:", repr(answer), "usage:", response["usage"],
          "elapsed_s:", round(time.monotonic() - started, 2))
    receipts = []
    for path in Path("dados").rglob("stderr-HOST.bin"):
        for line in path.read_text(errors="replace").splitlines():
            if line.startswith(("RESULTADO NPU REQUISICAO", "batch_NPU")):
                print(line[:500])
                receipts.append(line)
    if not any(re.search(r"comandos_consumidos=[1-9]\d* .*estado=QUIESCENTE", s) for s in receipts):
        raise RuntimeError("No completed NPU prefill receipt")
    if long:
        if response["usage"]["prompt_tokens"] != 131008:
            raise RuntimeError("Incorrect prompt length")
        if not any("total=129024 base=0 state=open" in s for s in receipts):
            raise RuntimeError("Expected 63 full NPU blocks")
        if re.findall(r"[A-Z]+", answer.upper()) != ["MARBLE", "LANTERN", "ORBIT"]:
            raise RuntimeError("Archive codes did not match")
    elif response["usage"]["prompt_tokens"] < 2048 or answer.strip(" .") != "MARBLE":
        raise RuntimeError("Unexpected prompt length or answer")


def main(workload=infer):
    check_headroom()
    done = threading.Event()
    watcher = threading.Thread(target=monitor, args=(done,), daemon=True)
    watcher.start()
    server = None
    with open("dados/server.log", "wb") as log:
        try:
            subprocess.run([*CLI, "resident", "--model", MODEL, "--fast"], check=True, timeout=360)
            registry = json.loads(Path("dados/residente/compartilhado.json").read_text())
            print("Resident ready:", registry["estado"]["pronto"])
            server = subprocess.Popen([*CLI, "serve", "--model", MODEL, "--slots", "1",
                                       "--context", str(CONTEXT), "--host", "127.0.0.1",
                                       "--metrics-db", "/tmp/test.db"],
                                      stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            workload(server)
        finally:
            done.set()
            watcher.join()
            if server is not None and server.poll() is None:
                os.killpg(server.pid, signal.SIGINT)
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGTERM)
            if Path("dados/residente/compartilhado.json").exists():
                subprocess.run([*CLI, "resident", "--stop"], timeout=65, check=True)
            if sys.exc_info()[0]:
                for glob in ("server.log", "residente/*.log", "**/stderr-HOST.bin"):
                    for path in Path("dados").glob(glob):
                        tail(path)
            print("Final GTT usage (GiB):", round(int((GPU / "mem_info_gtt_used").read_text())/GIB, 2))


if __name__ == "__main__":
    main()
