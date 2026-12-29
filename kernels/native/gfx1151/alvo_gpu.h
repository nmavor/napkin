#pragma once

// As duas passagens do clang (host e device) precisam da mesma geometria.
namespace napkin_gpu {
#if defined(NAPKIN_GFX1150)
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1150__)
#error "NAPKIN_GFX1150 requires --offload-arch=gfx1150"
#endif
inline constexpr unsigned wgps = 8;  // Radeon 890M, 16 CUs
#else
inline constexpr unsigned wgps = 20; // Radeon 8060S, 40 CUs
#endif
}
