// Opt-in Linux test. Requires the expected PCI address and exactly one visible GPU.
#include "host_win/verificar_gpu.h"
#include "host_win/memoria_processo_posix.h"
#define MK395_INCLUIR_COMPRESSOR_BITPACK_INT8 1
#include "native/gfx1151/bitpack_int8_lossless.h"
#include "native/gfx1151/mxfp4_delta_e8m0.h"
#define MK395_MODELO_QWEN4_35B_A3B
#include "native/gfx1151/f3_gdn/gdn_w8a16.h"
#include "native/gfx1151/lote_real_m16/moe_m16.h"
#include <algorithm>
#include <iostream>

static_assert(napkin_gpu::wgps == 8);

static void check(hipError_t status) {
    if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}

// One synthetic Qwen4 expert, four tokens. Each MXFP4 weight is 1 * 2^-11.
static void check_qwen4() {
    using namespace megakernel::lote_real_m16;
    using Shape = FormaMoEFundido<1>;
    static_assert(MOE_FUNDIDO && Shape::GRADE == 32 && f3moe::OCULTO == 2048);
    constexpr unsigned scales = (f3moe::N_EXPERTS + 1) * f3moe::BYTES_ESCALA;
    uint8_t *raw, *w;
    check(hipMalloc(&raw, scales));
    check(hipMemset(raw, 116, scales));
    auto packed = mxfp4_delta_e8m0::comprimir_um_banco_moe_delta_e8m0_hip<scales / 256>(raw, scales, "Qwen4");
    check(hipFree(raw));
    auto s = packed.ptr_dev;
    check(hipMalloc(&w, f3moe::BYTES_PESO));
    check(hipMemset(w, 0x22, f3moe::BYTES_PESO));
    f3moe::BancoExperts bank{w, w, w, s, s, s};
    f3moe::TabelaSlots slots{}, *table;
    slots.n_slots = 1;
    slots.n_compactos = slots.slot[0].n_tok = 4;
    std::vector<_Float16> input(4 * f3moe::OCULTO);
    for (int t = 0; t < 4; ++t) {
        slots.slot[0].tok[t] = t;
        slots.slot[0].coef[t] = 1.f;
        std::fill_n(input.data() + t * f3moe::OCULTO, f3moe::OCULTO, _Float16(t - 1));
    }
    FilaMoE* queue;
    uint4* x;
    _Float16* h;
    float* y;
    std::vector<float> output(input.size());
    check(hipMalloc(&table, sizeof(slots)));
    check(hipMemcpy(table, &slots, sizeof(slots), hipMemcpyHostToDevice));
    check(hipMalloc(&queue, sizeof(*queue)));
    check(hipMemset(queue, 0, sizeof(*queue)));
    check(hipMalloc(&x, input.size() * sizeof(_Float16)));
    check(hipMemcpy(x, input.data(), input.size() * sizeof(_Float16), hipMemcpyHostToDevice));
    check(hipMalloc(&h, 4 * f3moe::INTER * sizeof(_Float16)));
    check(hipMalloc(&y, output.size() * sizeof(float)));
    check(hipMemset(y, 0xff, output.size() * sizeof(float)));
    hipLaunchKernelGGL((moe_fundido_lote_m16<1>), dim3(Shape::GRADE), dim3(Shape::ONDAS * 32),
                       0, nullptr, bank, table, queue, x, h, y);
    check(hipGetLastError());
    check(hipMemcpy(output.data(), y, output.size() * sizeof(float), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < output.size(); ++i) {
        const float a = float(input[i]);
        const float expected = float(_Float16(a * a / (1.f + std::exp(-a)))) * f3moe::INTER / 2048.f;
        if (output[i] != expected)
            throw std::runtime_error("Fused MoE mismatch at " + std::to_string(i) + ": " +
                                     std::to_string(output[i]) + " vs " + std::to_string(expected));
    }
    for (void* p : std::vector<void*>{s, w, table, queue, x, h, y}) check(hipFree(p));
    std::cout << "PASS: Qwen4 fused MoE, " << output.size() << " outputs match CPU\n";
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("Expected PCI address, e.g. 0000:c9:00.0");
    char bdf[32]{};
    check(hipDeviceGetPCIBusId(bdf, sizeof(bdf), 0));
    if (std::string_view(bdf) != argv[1]) throw std::runtime_error("Unexpected PCI address");
    hipDeviceProp_t p{};
    check(hipGetDeviceProperties(&p, 0));
    std::cout << bdf << ' ' << p.name << ' ' << p.gcnArchName << " wave=" << p.warpSize
              << " multiprocessors=" << p.multiProcessorCount << std::endl;
    verificar_gpu_napkin();
    if (megakernel::host_win::detalhe_mem_posix::localizar_device_amdgpu().filename() != bdf)
        throw std::runtime_error("Memory telemetry selected the wrong device");

    constexpr uint32_t n = 65536;
    std::vector<uint8_t> input(n);
    uint8_t* gpu = nullptr;
    check(hipMalloc(&gpu, n));
    for (unsigned i = 0; i < n; ++i) {
        const int magnitude = 1 << (4 + (i / 32) % 4);
        input[i] = int((i * 31u) % (2 * magnitude)) - magnitude;
    }
    check(hipMemcpy(gpu, input.data(), n, hipMemcpyHostToDevice));
    auto bits = bitpack_int8_lossless::comprimir_um_banco_bitpack_int8_hip(
        reinterpret_cast<int8_t*>(gpu), 256, 256, 256, "smoke");
    check(hipFree(bits.ptr_dev));
    for (unsigned i = 0; i < n; ++i) input[i] = i % 97 ? 120 + i % 4 : 87;
    check(hipMemcpy(gpu, input.data(), n, hipMemcpyHostToDevice));
    auto delta = mxfp4_delta_e8m0::comprimir_um_banco_moe_delta_e8m0_hip<n / 256>(gpu, n, "smoke");
    check(hipFree(delta.ptr_dev));
    check(hipFree(gpu));
    check(hipDeviceSynchronize());
    std::cout << "PASS: INT8 and Delta-E8M0 round trips, " << n << " bytes each\n";
    check_qwen4();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
