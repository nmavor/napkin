FROM debian:13-slim
COPY rootfs/ /
ENV ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib \
    NAPKIN_GPU_ARCH=gfx1150 NAPKIN_WEIGHTS_DIR=/weights NAPKIN_RUNTIME_DIR=/opt/napkin/dados/run \
    PYTHONPATH=/opt/deps PYTHONDONTWRITEBYTECODE=1 HOME=/tmp \
    OPENBLAS_NUM_THREADS=1
WORKDIR /opt/napkin
RUN mkdir -p dados /weights && chown 1000:1000 dados && \
    python3 -c 'from pathlib import Path; from napkin import pacote; p=Path.cwd()/"kernels/qwen4-35b-a3b"; [pacote.reescrever_e3(f) for f in (p/"npu").glob("*.e3")]; assert not pacote.conferir_pacote(dict(pacote.carregar_molde(p.name), visao=None), p)'
USER 1000:1000
RUN python3 -c 'import ctypes, numpy, tokenizers, llm_http_server, gguf, ssl, PIL.Image, pypdfium2; ctypes.CDLL("libhiprtc.so.7", ctypes.RTLD_GLOBAL); ctypes.CDLL("kernels/qwen4-35b-a3b/libnapkin-engine.so")' && \
    python3 -m napkin --help >/dev/null
ENTRYPOINT ["python3", "-m", "napkin"]
CMD ["doctor", "--model", "qwen4-35b-a3b"]
