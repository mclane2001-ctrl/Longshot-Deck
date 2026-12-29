// SPDX-License-Identifier: GPL-3.0-or-later
// (longshot, fragment-only port of upstream PR #4311) Tests for gpu/vk/wave64_policy.h: RADV Fragment Wave64 unpinning
// boundaries, compute Wave64 unpinning staying disabled, pipeline coverage policy versioning, patched fragment metadata
// recomputation, device policy defaults, and wiring.
#include "check.h"
#include "source_text.h"
#include "gpu/vk/compute_pin.h"
#include "gpu/vk/fallback_lanes.h"
#include "gpu/vk/fallback_size_policy.h"
#include "cut/wave64_policy.inc"   // (gpu/vk/wave64_policy.h, whole: gpu/vk/tests/compute/cuts.toml)
#include <vector>

using namespace wave64_policy;

namespace {
// Minimal valid SPIR-V header + optional extra instructions, for testing patched fragment metadata recomputation.
std::vector<uint32_t> make_spirv(std::initializer_list<std::vector<uint32_t>> insts) {
    std::vector<uint32_t> w = {0x07230203u, 0x00010500u, 0u, 100u, 0u};
    for (const auto& inst : insts) w.insert(w.end(), inst.begin(), inst.end());
    return w;
}
uint32_t op_word(uint32_t op, uint32_t len) { return (len << 16) | (op & 0xFFFFu); }
}   // namespace

TEST_CASE("Fragment Wave64 unpinning policy") {
    auto frag = [](uint64_t words, uint32_t phis, bool lane_free = true, bool sees_lanes = false) {
        FragInfo f{};
        f.words = words;
        f.phis = phis;
        f.lane_free = lane_free;
        f.sees_lanes = sees_lanes;
        return f;
    };

    // Representative Market fragment shaders: small/medium subgroup-free -> Wave64
    CHECK(frag_unpin(true, frag(4739, 85)));      // d818
    CHECK(frag_unpin(true, frag(10200, 210)));    // 1a74
    CHECK(frag_unpin(true, frag(17963, 381)));    // a8f3
    CHECK(frag_unpin(true, frag(26747, 608)));    // 9380 (<= 27000w, <= 620p)

    // Large fragment shaders stay pinned to Wave32 to avoid SGPR spills
    CHECK_FALSE(frag_unpin(true, frag(32453, 719)));         // f28b
    CHECK_FALSE(frag_unpin(true, frag(38524, 664)));         // 773f
    CHECK_FALSE(frag_unpin(true, frag(39003, 878, false)));  // e3be (also uses subgroup ops)

    // Exact thresholds and unscanned (words == 0) guard
    CHECK(frag_unpin(true, frag(kFragMaxWords, kFragMaxPhis)));
    CHECK_FALSE(frag_unpin(true, frag(kFragMaxWords + 1u, kFragMaxPhis)));
    CHECK_FALSE(frag_unpin(true, frag(kFragMaxWords, kFragMaxPhis + 1u)));
    CHECK_FALSE(frag_unpin(true, frag(0u, 0u)));

    // Subgroup ops and disabled policy must keep Wave32 pin
    CHECK_FALSE(frag_unpin(true, frag(5000, 50, false, false)));
    CHECK_FALSE(frag_unpin(true, frag(5000, 50, true, true)));
    CHECK_FALSE(frag_unpin(false, frag(5000, 50)));
}

TEST_CASE("Patched fragment SPIR-V recomputes metadata so subgroup ops retain Wave32 pin") {
    // Plain fragment SPIR-V (no subgroup ops): lane_free == true -> eligible for Wave64.
    std::vector<uint32_t> spv = make_spirv({
        {op_word(245u, 4u), 1u, 2u, 3u},   // OpPhi
    });
    const auto scan_frag = [](const std::vector<uint32_t>& code) {
        FragInfo f{};
        f.words = code.size();
        f.phis = fallback_size::spirv_phis(code.data(), code.size());
        f.lane_free = fallback_lanes::spirv_lane_free(code.data(), code.size());
        f.sees_lanes = false;
        return f;
    };
    const FragInfo before = scan_frag(spv);
    CHECK(before.lane_free);
    CHECK(before.phis == 1u);
    CHECK(frag_unpin(true, before));

    // Patching with rt_refl_lookup-style subgroup ballot (339) or quad swap (366) flips lane_free -> false -> stays Wave32.
    std::vector<uint32_t> with_ballot = spv;
    with_ballot.insert(with_ballot.end(), {op_word(339u, 5u), 1u, 10u, 2u, 3u});   // OpGroupNonUniformBallot
    const FragInfo after_ballot = scan_frag(with_ballot);
    CHECK_FALSE(after_ballot.lane_free);
    CHECK_FALSE(frag_unpin(true, after_ballot));

    std::vector<uint32_t> with_quad = spv;
    with_quad.insert(with_quad.end(), {op_word(366u, 5u), 1u, 11u, 2u, 3u});       // OpGroupNonUniformQuadSwap
    const FragInfo after_quad = scan_frag(with_quad);
    CHECK_FALSE(after_quad.lane_free);
    CHECK_FALSE(frag_unpin(true, after_quad));
}

TEST_CASE("Compute Wave64 unpinning stays disabled in this fragment-only port") {
    // RADV's legacy compute_pin policy is All: a subgroup-free compute load with no shared memory still stays pinned.
    compute_pin::Uses u;
    u.invocations = 128;
    CHECK_MESSAGE(compute_pin::needed(compute_pin::Mode::All, true, u), "compute program stopped being pinned");
    compute_pin::Uses small = u;
    small.invocations = 64;
    CHECK(compute_pin::needed(compute_pin::Mode::All, true, small));

    const std::string hdr = read_repo_file("gpu/vk/wave64_policy.h");
    for (const char* absent : {"ComputeInfo", "compute_unpin", "compute_scan_eligible", "compute_needs_scan", "kComputeMax"})
        CHECK_MESSAGE(!src_has(hdr, absent), absent, " leaked into the fragment-only header");

    const std::string draw = read_repo_file("gpu/vk/vk_draw.cpp");
    for (const char* absent : {"radv_compute_wave64_unpin", "compute_wave64_needs_scan", "compute_wave64_hot", "kFlagWave64"})
        CHECK_MESSAGE(!src_has(draw, absent), absent, " leaked into vk_draw.cpp");
    CHECK_MESSAGE(!src_has(src_block(draw, "bool compute_pin_needed(const Program& p) {"), "wave64"),
                  "compute_pin_needed consults Wave64 policy");

    const std::string policy = read_repo_file("gpu/vk/device_policy.h");
    const std::string policy_struct = src_block(policy, "struct DevicePolicy {");
    CHECK_MESSAGE(!src_has(policy_struct, "compute_wave64"), "device policy has a compute Wave64 field");
    CHECK_MESSAGE(!src_has(src_block(policy, "template <class Get> void device_policy_env("), "wave64"),
                  "device policy environment sets Wave64");
    CHECK_MESSAGE(!src_has(policy, "compute_wave64_hot"), "device policy mentions compute Wave64");

    const std::string switches = read_repo_file("gpu/vk/switches.def");
    CHECK_FALSE(src_has(switches, "FRAG_WAVE64"));
    CHECK_FALSE(src_has(switches, "COMPUTE_WAVE64"));
    CHECK_FALSE(src_has(read_repo_file("gpu/vk/module_ids.h"), "kFlagWave64"));
    CHECK_FALSE(src_has(read_repo_file("gpu/vk/vk_programs.cpp"), "compute_wave64"));
    CHECK_FALSE(src_has(read_repo_file("gpu/vk/vk_progcache.cpp"), "compute_wave64"));
    CHECK_FALSE(src_has(read_repo_file("gpu/vk/compute_pin.h"), "WAVE64"));
    CHECK_FALSE(src_has(read_repo_file("game/mods/renderer-settings/mod.toml"), "WAVE64"));
}

TEST_CASE("Pipeline preparation coverage versioning by effective pinning policy") {
    // Legacy defaults produce tag 0 on both non-Intel (All) and Mesa Intel (Lanes).
    CHECK(pin_policy_tag(false, false, 0) == 0u);
    CHECK(pin_policy_tag(false, false, 1) == 0u);
    CHECK(pin_policy_tag(true, false, 0) == 0u);
    CHECK(pin_policy_tag(true, false, 2) == 0u);

    // Every distinct non-legacy effective policy on RADV produces a distinct non-zero tag.
    const uint32_t tag_frag = pin_policy_tag(false, true, 0);
    const uint32_t tag_frag_all = pin_policy_tag(false, true, 1);
    const uint32_t tag_lanes = pin_policy_tag(false, false, 2);
    const uint32_t tag_frag_lanes = pin_policy_tag(false, true, 2);
    const uint32_t tag_intel_all = pin_policy_tag(true, false, 1);
    CHECK(tag_frag != 0u);
    CHECK(tag_lanes != 0u);
    CHECK(tag_frag_lanes != 0u);
    CHECK(tag_intel_all != 0u);
    CHECK(tag_frag != tag_lanes);
    CHECK(tag_frag != tag_frag_lanes);
    CHECK(tag_lanes != tag_frag_lanes);
    CHECK(tag_frag == tag_frag_all);   // compute_pin=All leaves only fragment Wave64

    // Bumping policy_rev produces a distinct tag for non-legacy policies and invalidates markers written under older limits,
    // while legacy defaults still return 0 regardless of revision.
    CHECK(pin_policy_tag(false, false, 0, kPolicyRev + 1u) == 0u);
    CHECK(pin_policy_tag(true, false, 0, kPolicyRev + 1u) == 0u);
    const uint32_t tag_frag_next = pin_policy_tag(false, true, 0, kPolicyRev + 1u);
    CHECK(tag_frag_next != 0u);
    CHECK(tag_frag_next != tag_frag);
    CHECK(tag_frag_next != tag_lanes);

    // Coverage encoding preserves raw coverage for tag 0 and rejects any tag mismatch.
    constexpr uint64_t kEvery = 1u;
    constexpr uint64_t kListed = 0x123456789ABCDEF0ull;
    CHECK(encode_coverage(kEvery, 0u) == kEvery);
    CHECK(encode_coverage(kListed, 0u) == kListed);
    const uint64_t cov_frag_every = encode_coverage(kEvery, tag_frag);
    const uint64_t cov_frag_listed = encode_coverage(kListed, tag_frag);
    CHECK(cov_frag_every != kEvery);
    CHECK(coverage_matches(3, cov_frag_every, kListed, false, false, tag_frag, kEvery));
    CHECK(coverage_matches(3, cov_frag_listed, kListed, false, true, tag_frag, kEvery));
    // Changing the pinning policy (fragment Wave64 or compute_pin=Lanes) invalidates play and Builder markers.
    CHECK_FALSE(coverage_matches(3, cov_frag_every, kListed, false, false, tag_lanes, kEvery));
    CHECK_FALSE(coverage_matches(3, cov_frag_listed, kListed, false, true, tag_lanes, kEvery));
    CHECK_FALSE(coverage_matches(3, cov_frag_every, kListed, false, false, tag_frag_lanes, kEvery));
    // Upgrading from a legacy (tag 0) marker to fragment Wave64 invalidates legacy 2-word and 3-word markers.
    CHECK_FALSE(coverage_matches(2, 0u, kListed, false, false, tag_frag, kEvery));
    CHECK_FALSE(coverage_matches(3, kEvery, kListed, false, false, tag_frag, kEvery));
    CHECK_FALSE(coverage_matches(3, kListed, kListed, false, false, tag_frag, kEvery));
    // Turning fragment Wave64 off (tag_frag -> 0) invalidates the tagged marker.
    CHECK_FALSE(coverage_matches(3, cov_frag_every, kListed, false, false, 0u, kEvery));
    CHECK_FALSE(coverage_matches(3, cov_frag_listed, kListed, false, false, 0u, kEvery));
    // Bumping policy_rev invalidates existing markers so caches re-warm under new limits.
    CHECK_FALSE(coverage_matches(3, cov_frag_every, kListed, false, false, tag_frag_next, kEvery));
    CHECK_FALSE(coverage_matches(3, cov_frag_listed, kListed, false, true, tag_frag_next, kEvery));
    CHECK(coverage_matches(3, encode_coverage(kEvery, tag_frag_next), kListed, false, false, tag_frag_next, kEvery));

    // Mesh-fallback coverage bit (kFallbackWarmed) composes with non-zero policy tags.
    constexpr uint64_t kFb = 0x46414c4c4241434eull;
    const uint64_t cov_frag_every_fb = encode_coverage(kEvery ^ kFb, tag_frag);
    const uint64_t cov_frag_listed_fb = encode_coverage(kListed ^ kFb, tag_frag);
    CHECK_FALSE(coverage_matches(3, cov_frag_every, kEvery ^ kFb, true, true, tag_frag, kEvery, true, kFb));
    CHECK(coverage_matches(3, cov_frag_every_fb, kEvery ^ kFb, true, true, tag_frag, kEvery, true, kFb));
    CHECK(coverage_matches(3, cov_frag_every_fb, kListed ^ kFb, false, true, tag_frag, kEvery, true, kFb));
    CHECK(coverage_matches(3, cov_frag_every_fb, kEvery, true, false, tag_frag, kEvery, false, kFb));
    CHECK_FALSE(coverage_matches(3, cov_frag_listed, kListed ^ kFb, false, true, tag_frag, kEvery, true, kFb));
    CHECK(coverage_matches(3, cov_frag_listed_fb, kListed ^ kFb, false, true, tag_frag, kEvery, true, kFb));
    CHECK_FALSE(coverage_matches(3, cov_frag_every_fb, kEvery ^ kFb, true, true, tag_lanes, kEvery, true, kFb));
}

TEST_CASE("renderer, device policy, RT patching, and docs wiring for fragment-only RADV Wave64") {
    const std::string draw = read_repo_file("gpu/vk/vk_draw.cpp");
    const std::string policy = read_repo_file("gpu/vk/device_policy.h");
    const std::string shader_h = read_repo_file("gpu/vk/vk_shader.h");
    const std::string rt_lit = read_repo_file("gpu/vk/vk_rt_lit.cpp");
    const std::string prep_doc = read_repo_file("docs/dev/reference/shader-preparation.md");

    // Device policy: fragment Wave64 is on for Mesa RADV RDNA 2/3/4 only, with no environment switch in this port.
    CHECK(src_has(policy, "bool frag_wave64 = false;"));
    CHECK(src_has(policy, "const bool radv_rdna2_plus = f.radv() && (f.rdna2() || f.rdna3() || f.rdna4());"));
    CHECK(src_has(policy, "p.frag_wave64 = radv_rdna2_plus;"));
    CHECK(src_has(policy, "l.flag(\"frag_wave64\", p.frag_wave64);"));
    CHECK_FALSE(src_has(src_block(policy, "template <class Get> void device_policy_env("), "frag_wave64"));
    CHECK_FALSE(src_has(policy, "RX_VK_FRAG_WAVE64"));
    CHECK_FALSE(src_has(read_repo_file("gpu/vk/switches.def"), "RX_VK_FRAG_WAVE64"));

    // Stage::words reused, no duplicate spv_words field.
    CHECK_FALSE(src_has(shader_h, "spv_words"));

    // vk_draw.cpp reads dev.policy and st.words, gates only fragment stages, and leaves compute_pin_needed alone.
    const std::string frag_fn = src_block(draw, "bool radv_frag_wave64_unpin(");
    CHECK(src_has(frag_fn, "VK_SHADER_STAGE_FRAGMENT_BIT"));
    CHECK(src_has(frag_fn, "dev.policy.frag_wave64"));
    CHECK(src_has(frag_fn, "st.words"));
    CHECK(src_has(frag_fn, "st.lane_free"));
    CHECK_FALSE(src_has(frag_fn, "getenv("));
    CHECK(src_has(src_block(draw, "VkPipeline build_graphics(const Program& p, const NvnState& s, const Targets& at, VkPrimitiveTopology topo, int part, bool* cold) {"),
                  "if (!radv_frag_wave64_unpin(st)) pin_subgroup(si);"));
    CHECK(src_has(src_block(draw, "uint32_t pipeline_pin_policy_tag() {"), "dev.policy.frag_wave64"));
    CHECK(src_has(src_block(draw, "uint32_t pipeline_pin_policy_tag() {"), "settings_start().compute_pin"));
    CHECK_FALSE(src_has(src_block(draw, "bool compute_pin_needed(const Program& p) {"), "wave64"));

    // Start-mode warm and .built coverage versioned by pipeline_pin_policy_tag().
    const std::string start_fn = src_block(draw, "static bool start_needs_spirv_warm() {");
    CHECK(src_has(start_fn, "spirv_module_ids_tag() != 0 || pipeline_pin_policy_tag() != 0"));
    CHECK(src_has(src_block(draw, "uint64_t warmed_stamp("), "pipeline_pin_policy_tag()"));
    CHECK(src_has(src_block(draw, "void precompile_built_write("), "wave64_policy::encode_coverage("));
    CHECK(src_has(src_block(draw, "bool precompile_covers_notes() {"), "wave64_policy::coverage_matches("));

    // vk_rt_lit.cpp recomputes patched fragment metadata.
    const std::string rt_make = src_block(rt_lit, "std::unique_ptr<Program> make(const Program& plain, int bits) {");
    CHECK(src_has(rt_make, "if (k == fragment && ok)"));
    CHECK(src_has(rt_make, "fallback_lanes::spirv_lane_free(code.data(), code.size())"));
    CHECK(src_has(rt_make, "fallback_size::spirv_phis(code.data(), code.size())"));
    CHECK(src_has(rt_make, "st.words ="));

    // Docs describe the fragment-only policy and policy tag; no compute Wave64 claim.
    CHECK(src_has(prep_doc, "pin_policy_tag"));
    CHECK(src_has(prep_doc, "fragment-only"));
    CHECK(src_has(prep_doc, "Compute-shader Wave64 unpinning is not enabled"));
}
