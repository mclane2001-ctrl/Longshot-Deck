#pragma once

#include <cstdint>

namespace mkwvk::desc_reuse {

struct StageMasks {
    uint8_t tex = 0;
    uint8_t ssbo = 0;
    uint8_t ubo = 0;
};

inline void note_stage(StageMasks& masks, int stage, bool tex, bool ssbo, bool ubo) {
    if (stage < 0 || stage >= 8) return;
    const uint8_t bit = (uint8_t)(1u << stage);
    if (tex) masks.tex |= bit;
    if (ssbo) masks.ssbo |= bit;
    if (ubo) masks.ubo |= bit;
}

inline bool generations_match(const StageMasks& masks, const uint64_t* tex_before, const uint64_t* tex_now,
                              const uint64_t* ssbo_before, const uint64_t* ssbo_now, const uint64_t* ubo_before,
                              const uint64_t* ubo_now, bool allow_ubo_diff) {
    if (!tex_now || !ssbo_now || (!allow_ubo_diff && !ubo_now)) return false;
    for (int stage = 0; stage < 8; stage++) {
        const uint8_t bit = (uint8_t)(1u << stage);
        if ((masks.tex & bit) && tex_before[stage] != tex_now[stage]) return false;
        if ((masks.ssbo & bit) && ssbo_before[stage] != ssbo_now[stage]) return false;
        if (!allow_ubo_diff && (masks.ubo & bit) && ubo_before[stage] != ubo_now[stage]) return false;
    }
    return true;
}

} // namespace mkwvk::desc_reuse
