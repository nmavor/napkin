#pragma once
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include "../native/gfx1151/alvo_gpu.h"

// O residente e as threads do motor usam o dispositivo lógico 0.
inline void verificar_gpu_napkin() {
#if defined(NAPKIN_GFX1150)
    hipDeviceProp_t p{};
    int dispositivos = 0;
    if (std::getenv("HSA_OVERRIDE_GFX_VERSION") ||
        hipGetDeviceCount(&dispositivos) != hipSuccess || dispositivos != 1 ||
        hipGetDeviceProperties(&p, 0) != hipSuccess ||
        std::string_view(p.gcnArchName).substr(0, 7) != "gfx1150" ||
        (p.gcnArchName[7] != '\0' && p.gcnArchName[7] != ':') ||
        // HIP em modo WGP relata 8 multiprocessadores para as 16 CUs da 890M.
        p.warpSize != 32 || p.multiProcessorCount != napkin_gpu::wgps)
        throw std::runtime_error("Experimental build requires Radeon 890M (gfx1150, 8 WGPs, wave32) "
                                 "as the only visible HIP device without an architecture override");
#endif
}
