// Temporary draw classifiers for renderer experiments; unset switches leave every draw untouched.
#pragma once

#include <cstdint>

namespace mkwvk::render_skip {

constexpr uint64_t kFlowWaterPrograms[] = {
    0xffbbbce750243eb1ull,
    0xf308ffc6713fa5eaull,
};

inline bool shadow_map_target(int colors, bool depth16, uint32_t width, uint32_t height) {
    return colors == 0 && depth16 && width != 0 && width == height;
}

inline bool shadow_mask_program(uint64_t key) {
    return key == 0x590952439f58fc96ull || key == 0xd8180bd8c6ecc77bull || key == 0x1e26755d8cb22dc8ull ||
           key == 0x99e9ef57bd48daa9ull || key == 0x3427a1dbefd5e02cull;
}

inline bool flow_water_program(uint64_t key) {
    for (uint64_t water : kFlowWaterPrograms)
        if (water == key) return true;
    return false;
}

inline bool shadow_mask_draw(int colors, bool rgba8, uint32_t channel_mask, uint32_t blend_rgb) {
    // The game's light mask uses MIN blending; G, B and A carry shadow terms.
    constexpr uint32_t kMinBlend = 4;
    constexpr uint32_t kShadowChannels = 0xe;
    return colors > 0 && rgba8 && (channel_mask & kShadowChannels) && blend_rgb == kMinBlend;
}

}  // namespace mkwvk::render_skip
