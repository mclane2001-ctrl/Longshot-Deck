// SPDX-License-Identifier: GPL-3.0-or-later
// (longshot, fragment-only port of upstream PR #4311) Mesa RADV Wave64 unpinning policy for subgroup-free fragment stages,
// plus pipeline preparation coverage versioning by effective subgroup-pinning policy. Compute-shader Wave64 unpinning is
// not part of this port: compute stages stay pinned by compute_pin.h and the device policy has no compute Wave64 flag.
//
// On RDNA 2/3/4 (Steam Deck / RADV), pinning subgroup-free shaders to Wave32 caps SIMD occupancy at 16 Wave32 = 512
// threads/SIMD, whereas letting RADV run native Wave64 achieves up to 1024 threads/SIMD (2x latency hiding) on
// small-to-medium shaders. Very large fragment shaders with high register/Phi pressure (e.g. > 27k words / > 620 Phis
// fragment shaders like 773f/f28b) stay pinned to Wave32 to prevent SGPR/VGPR spills. Unscanned stages (Stage::words == 0)
// never unpin so preparation, identifier-based loading, and dispatch always agree on eligibility.
//
// Plain C++ header with no Vulkan dependencies: gpu/vk/tests/compute/wave64_policy.cpp tests every boundary.
#pragma once

#include <cstddef>
#include <cstdint>

namespace wave64_policy {

// Bump kPolicyRev (1..15) whenever any limit below changes so pin_policy_tag() re-warms caches under the new limits.
constexpr uint32_t kPolicyRev = 1u;

constexpr uint64_t kFragMaxWords = 27000u;
constexpr uint32_t kFragMaxPhis = 620u;

struct FragInfo {
    uint64_t words = 0;       // Stage::words; 0 means unscanned
    uint32_t phis = 0;        // Stage::phis
    bool lane_free = false;   // Stage::lane_free (fallback_lanes::spirv_lane_free on stage SPIR-V)
    bool sees_lanes = true;   // compute_pin::sees_lanes_ops on Stage::info
};

/// Whether a fragment stage should skip the 32-lane subgroup pin and run native Wave64 (enabled: dev.policy.frag_wave64).
/// The metrics are the translated stage's (Stage::words/phis/lane_free) before #4313's load-time fragment passes run:
/// those passes add no subgroup operations (lane_free stays conservative), while their small word/Phi changes are not
/// reflected in these limits.
inline bool frag_unpin(bool enabled, const FragInfo& f) {
    if (!enabled) return false;
    if (!f.lane_free || f.sees_lanes) return false;
    if (f.words == 0u || f.words > kFragMaxWords) return false;
    if (f.phis > kFragMaxPhis) return false;
    return true;
}

/// Compact non-zero tag (high 4 bits = policy_rev 1..15, low 4 bits = mode 1..6) when the effective pipeline
/// subgroup-pinning policy differs from the legacy default (fragment pinned; compute Lanes on Mesa Intel, All elsewhere),
/// or 0 when it matches the legacy default. Compute stages have no Wave64-hot mode here: their effective mode is All or
/// Lanes. Versioned into warmed_stamp() (longshot_prepared.bin) and longshot_pipelines.bin.built without changing
/// program_cache_stamp() (longshot_programs.bin).
/// compute_pin_setting: 0 = Auto (or unrecognized), 1 = All, 2 = Lanes (the compute_pin setting).
inline uint32_t pin_policy_tag(bool intel_mesa, bool frag_wave64, int compute_pin_setting, uint32_t policy_rev = kPolicyRev) {
    const bool is_all = compute_pin_setting == 1;
    const bool is_lanes = compute_pin_setting == 2;
    const bool is_auto = !is_all && !is_lanes;
    // Effective compute pinning mode: 0 = All, 2 = Lanes (no Wave64-hot compute mode in this port).
    const uint32_t eff_comp = (is_lanes || (is_auto && intel_mesa)) ? 2u : 0u;
    const uint32_t legacy_comp = intel_mesa ? 2u : 0u;
    if (!frag_wave64 && eff_comp == legacy_comp) return 0u;
    const uint32_t mode = 1u + (frag_wave64 ? 1u : 0u) + 2u * eff_comp;
    return ((policy_rev & 0xFu) << 4) | mode;
}

// Versioning of longshot_pipelines.bin.built word 2 (compute coverage):
// When policy_tag == 0 (legacy default), word 2 stays the raw ComputePlan::coverage() verbatim for full compatibility with
// existing .built markers. When policy_tag != 0 (1..255), the top 32 bits carry a 24-bit magic ("W64") + 8-bit policy_tag
// (4-bit kPolicyRev + 4-bit mode), and the low 32 bits carry raw_coverage (bit 0 still distinguishes ComputePlan::every == 1
// from listed hashes << 1).
constexpr uint64_t kCoveragePolicyMagic = 0x573634ull;
constexpr unsigned kCoverageTagShift = 32u;
constexpr uint64_t kCoverageTagMask = 0xFFull;
constexpr unsigned kCoverageMagicShift = 40u;
constexpr uint64_t kCoverageMask = (1ull << kCoverageTagShift) - 1ull;

inline uint64_t encode_coverage(uint64_t raw_coverage, uint32_t policy_tag) {
    if (policy_tag == 0u) return raw_coverage;
    return (kCoveragePolicyMagic << kCoverageMagicShift) |
           ((uint64_t)(policy_tag & kCoverageTagMask) << kCoverageTagShift) |
           (raw_coverage & kCoverageMask);
}

inline bool coverage_matches(size_t rec_words, uint64_t rec_cov, uint64_t want_raw_coverage,
                             bool want_all, bool prepare_only, uint32_t want_policy_tag,
                             uint64_t every_sentinel = 1u, bool want_fallback = false,
                             uint64_t fallback_mask = 0u) {
    if (want_policy_tag == 0u) {
        if (rec_words == 3) {
            const uint64_t magic = rec_cov >> kCoverageMagicShift;
            const uint32_t tag = (uint32_t)((rec_cov >> kCoverageTagShift) & kCoverageTagMask);
            if (magic == kCoveragePolicyMagic && tag != 0u) return false;
            const bool is_every_fb = fallback_mask != 0u && rec_cov == (every_sentinel ^ fallback_mask);
            if (is_every_fb || (rec_cov == every_sentinel && !want_fallback)) return true;
        }
        if (prepare_only) return rec_words == 3 && rec_cov == want_raw_coverage;
        return rec_words == 2 || !want_all;
    }
    if (rec_words < 3) return false;
    if ((rec_cov >> kCoverageMagicShift) != kCoveragePolicyMagic) return false;
    if ((uint32_t)((rec_cov >> kCoverageTagShift) & kCoverageTagMask) != (want_policy_tag & kCoverageTagMask)) return false;
    const uint64_t cov = rec_cov & kCoverageMask;
    const uint64_t every_masked = every_sentinel & kCoverageMask;
    const bool is_every_fb = fallback_mask != 0u && cov == ((every_sentinel ^ fallback_mask) & kCoverageMask);
    if (is_every_fb || (cov == every_masked && !want_fallback)) return true;
    if (prepare_only) return cov == (want_raw_coverage & kCoverageMask);
    return !want_all;
}

}   // namespace wave64_policy
