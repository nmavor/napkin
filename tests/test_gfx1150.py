"""CPU-only checks for the opt-in Radeon 890M path."""

import sys
from pathlib import Path

import pytest

from napkin import build, cli, plataforma, release


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux HIP port")


@pytest.mark.parametrize("arch", ["gfx1150", "gfx1151"])
@pytest.mark.parametrize("model", ["qwen4-35b-a3b", "qwen3.8-flash-next", "mistral-5-nano"])
def test_dry_run(monkeypatch, capsys, tmp_path, arch, model):
    monkeypatch.delenv("NAPKIN_GPU_ARCH", raising=False)
    if arch == "gfx1150":
        monkeypatch.setenv("NAPKIN_GPU_ARCH", arch)
    (tmp_path / "lib").mkdir()
    (tmp_path / "lib/libamdhip64.so").touch()
    monkeypatch.setattr(build, "localizar_rocm_linux", lambda **kw: tmp_path)
    assert build.build(model, ensaio=True) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == (2 if model.startswith("mistral") else len(build.TUS_DLL_QWEN) + 2)
    for line in lines:
        assert line.count("--offload-arch=") == 1
        assert f"--offload-arch={arch}" in line
        assert ("-DNAPKIN_GFX1150=1" in line) == (arch == "gfx1150" and "-x hip" in line)


def test_unsupported_arch(monkeypatch):
    monkeypatch.setenv("NAPKIN_GPU_ARCH", "gfx1030")
    with pytest.raises(SystemExit, match="NAPKIN_GPU_ARCH"):
        build.build("qwen4-35b-a3b", ensaio=True)
    monkeypatch.setenv("NAPKIN_GPU_ARCH", "gfx1150")
    monkeypatch.setattr(sys, "platform", "win32")
    with pytest.raises(SystemExit, match="Linux"):
        plataforma.alvo_gpu()


def test_kfd_uses_matching_render_node(monkeypatch):
    monkeypatch.setenv("NAPKIN_GPU_ARCH", "gfx1150")
    apu = dict(gfx_target_version="110500", drm_render_minor="130", simd_count="32",
               simd_per_cu="2", wave_front_size="32")
    dgpu = dict(gfx_target_version="100300", drm_render_minor="128")
    monkeypatch.setattr(cli, "gpus_kfd", lambda: [dgpu, apu])
    assert cli.dispositivos_memoria_linux() == [Path("/sys/class/drm/renderD130/device")]
    for invalid in ([dgpu], [apu, apu], [dict(apu, simd_count="24")], [dict(apu, drm_render_minor="")]):
        with pytest.raises(RuntimeError):
            cli.gpu_alvo_kfd(invalid)


def test_reject_wrong_binary(monkeypatch, tmp_path):
    monkeypatch.setenv("NAPKIN_GPU_ARCH", "gfx1150")
    model = {"id": "qwen4-35b-a3b"}
    binary = tmp_path / cli.NOME_EXECUTAVEL_RESIDENTE
    binary.touch()
    manifest = {"binarios": dict.fromkeys(plataforma.nomes_artefatos_build())}
    assert "gfx1151" in release._recusa_binarios(manifest)
    with pytest.raises(SystemExit, match="targets gfx1151"):
        cli.resolver_kernels(model, str(tmp_path))
    (tmp_path / build.NOME_RECIBO).write_text("gpu_arch\tgfx1150\n", encoding="utf-8")
    assert cli.resolver_kernels(model, str(tmp_path)) == str(binary)
    monkeypatch.delenv("NAPKIN_GPU_ARCH")
    with pytest.raises(SystemExit, match="targets gfx1150"):
        cli.resolver_kernels(model, str(tmp_path))


@pytest.mark.parametrize("rev, fw, expected", [
    ("0x10", "1.0.0.63", "fail"), ("0x10", "?", "fail"), ("0x10", "1.1.2.64", "ok"),
    ("0x11", "1.1.2.64", "fail"), ("?", "1.1.2.64", "fail"),
])
def test_npu_firmware(monkeypatch, rev, fw, expected):
    monkeypatch.setenv("NAPKIN_GPU_ARCH", "gfx1150")
    monkeypatch.setattr(cli, "gpu_do_windows", lambda: False)
    monkeypatch.setattr(cli, "npu_disponivel", lambda *args: (True, ""))
    fields = {"vendor": "0x1022", "device": "0x17f0", "revision": rev, "fw_version": fw}
    monkeypatch.setattr(Path, "read_text", lambda self, **kw: fields[self.name])
    monkeypatch.setattr(cli, "conferir_gpu", lambda: cli.Resultado("GPU", "warn", "experimental"))
    assert cli.conferir_npu().estado == expected
    if expected == "fail":
        with pytest.raises(SystemExit, match="firmware"):
            cli.validar_politica_npu_modelo({"id": "qwen4-35b-a3b"}, {"lote": {"lote_rota": "NPU_entrada"}})


def test_no_eco_or_memory_override(monkeypatch):
    monkeypatch.setenv("NAPKIN_GPU_ARCH", "gfx1150")
    with pytest.raises(SystemExit, match="eco-mode"):
        cli.validar_modo_eco_modelo({"id": "qwen4-35b-a3b"})
    monkeypatch.setattr(cli, "ler_memoria", lambda: (47, 96))
    assert cli.conferir_memoria("qwen4-35b-a3b").estado == "fail"
