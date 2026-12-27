// The conversion-specific transfer->indirect barrier (vk_texture.cpp, cut): narrow on native mesh shaders and compute
// fallback by default, full with RX_VK_FALLBACK_BARRIERS=0, without turning on the global fallback barrier gate for other
// stage barriers; and note_pass_start_clean's conversion path.
#include "std_all.h"
#include "check.h"

using VkCommandBuffer = void*;
using VkPipelineStageFlags2 = uint64_t;
using VkAccessFlags2 = uint64_t;
constexpr int VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 = 1, VK_STRUCTURE_TYPE_DEPENDENCY_INFO = 2;
constexpr VkPipelineStageFlags2 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT = 1;
constexpr VkPipelineStageFlags2 VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT = 2;
constexpr VkPipelineStageFlags2 VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT = 4;
constexpr VkPipelineStageFlags2 VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT = 8;
constexpr VkAccessFlags2 VK_ACCESS_2_MEMORY_WRITE_BIT = 1;
constexpr VkAccessFlags2 VK_ACCESS_2_TRANSFER_WRITE_BIT = 4;
constexpr VkAccessFlags2 VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT = 8;
struct VkMemoryBarrier2 {
    int type;
    VkPipelineStageFlags2 srcStageMask = 0, dstStageMask = 0;
    VkAccessFlags2 srcAccessMask = 0, dstAccessMask = 0;
};
struct VkDependencyInfo {
    int type;
    uint32_t memoryBarrierCount = 0;
    VkMemoryBarrier2* pMemoryBarriers = nullptr;
};

bool fallback_narrow = false;   // (fallback_narrow_barriers_on(), native mesh default off)
bool fallback_narrow_barriers_on() { return fallback_narrow; }
thread_local VkCommandBuffer last_barrier_cmd = nullptr;
thread_local uint64_t work_epoch = 0;
thread_local uint64_t last_barrier_epoch = 0;
thread_local bool other_work_since_barrier = true;
thread_local VkCommandBuffer last_frag_cmd = nullptr;
thread_local uint64_t last_frag_epoch = 0;
std::atomic<int64_t> st_stage_barriers{0}, st_barriers_left_out{0};
bool env_on(const char*) { return false; }   // (dedupe stays on)
struct GprofSpan {
    GprofSpan(VkCommandBuffer, const char*) {}
};
struct FullRecord {
    VkCommandBuffer cmd;
    std::string why;
};
std::vector<FullRecord> full_barriers;
void full_barrier(VkCommandBuffer cmd, const char* why = nullptr) {
    full_barriers.push_back({cmd, why ? why : "barrier (other)"});
    last_barrier_cmd = cmd;
    last_barrier_epoch = work_epoch;
    other_work_since_barrier = false;
}
struct BarrierRecord {
    VkCommandBuffer cmd;
    VkPipelineStageFlags2 src_stage = 0, dst_stage = 0;
    VkAccessFlags2 src_access = 0, dst_access = 0;
};
std::vector<BarrierRecord> barriers;
void vkCmdPipelineBarrier2(VkCommandBuffer cmd, const VkDependencyInfo* d) {
    const VkMemoryBarrier2& b = d->pMemoryBarriers[0];
    barriers.push_back({cmd, b.srcStageMask, b.dstStageMask, b.srcAccessMask, b.dstAccessMask});
    work_epoch++;
}

#include "cut/mesh_conv_barrier.inc"

namespace {
constexpr const char* kConvWhy = "barrier (after the indirect mesh draws' arguments)";
}

TEST_CASE("the conversion barrier is transfer->indirect and env gated without enabling the fallback gate") {
    VkCommandBuffer cmd = reinterpret_cast<VkCommandBuffer>(1);
    const auto reset = [&] {
        barriers.clear();
        full_barriers.clear();
        last_barrier_cmd = nullptr;
        last_barrier_epoch = 0;
        work_epoch = 10;
        other_work_since_barrier = true;
        last_frag_cmd = nullptr;
        last_frag_epoch = 0;
    };

    // Native mesh, switch unset: the conversion barrier is narrow transfer->indirect, but stage_barrier stays full for
    // its unrelated callers (fallback_narrow_barriers_on() remains off with mesh shaders).
    {
        ScopedEnv env("RX_VK_FALLBACK_BARRIERS", nullptr);
        fallback_narrow = false;
        reset();
        mesh_conv_barrier(cmd, kConvWhy);
        REQUIRE(barriers.size() == 1);
        CHECK(full_barriers.empty());
        CHECK(barriers[0].src_stage == VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);
        CHECK(barriers[0].src_access == VK_ACCESS_2_TRANSFER_WRITE_BIT);
        CHECK(barriers[0].dst_stage == VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT);
        CHECK(barriers[0].dst_access == VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

        reset();
        stage_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, "stage target");
        CHECK(barriers.empty());
        REQUIRE(full_barriers.size() == 1);
        CHECK(full_barriers[0].why == "stage target");
    }

    // Compute fallback, switch unset: both the conversion barrier and the existing stage barrier are narrow.
    {
        ScopedEnv env("RX_VK_FALLBACK_BARRIERS", nullptr);
        fallback_narrow = true;
        reset();
        mesh_conv_barrier(cmd, kConvWhy);
        REQUIRE(barriers.size() == 1);
        CHECK(full_barriers.empty());
        const size_t converted = barriers.size();
        stage_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, "stage target");
        CHECK(barriers.size() == converted + 1);
        CHECK(full_barriers.empty());
    }

    // RX_VK_FALLBACK_BARRIERS=0: the conversion barrier falls back to full_barrier().
    {
        ScopedEnv env("RX_VK_FALLBACK_BARRIERS", "0");
        fallback_narrow = false;
        reset();
        mesh_conv_barrier(cmd, kConvWhy);
        CHECK(barriers.empty());
        REQUIRE(full_barriers.size() == 1);
        CHECK(full_barriers[0].why == kConvWhy);

        reset();
        stage_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, "stage target");
        CHECK(barriers.empty());
        REQUIRE(full_barriers.size() == 1);
    }
    fallback_narrow = false;
}

TEST_CASE("the conversion barrier keeps its full-barrier dedupe") {
    VkCommandBuffer cmd = reinterpret_cast<VkCommandBuffer>(1);
    ScopedEnv env("RX_VK_FALLBACK_BARRIERS", nullptr);
    fallback_narrow = false;
    barriers.clear();
    full_barriers.clear();
    work_epoch = 7;
    last_barrier_cmd = cmd;
    last_barrier_epoch = 7;
    const int64_t left_out = st_barriers_left_out.load();
    mesh_conv_barrier(cmd, kConvWhy);
    CHECK(barriers.empty());
    CHECK(full_barriers.empty());
    CHECK(st_barriers_left_out.load() == left_out + 1);
    fallback_narrow = false;
}

TEST_CASE("note_pass_start_clean handles conversion narrow work without broadening other callers") {
    VkCommandBuffer cmd = reinterpret_cast<VkCommandBuffer>(1);
    const auto reset = [&] {
        last_barrier_cmd = cmd;
        work_epoch = 5;
        last_barrier_epoch = 4;
        other_work_since_barrier = true;
        last_frag_cmd = nullptr;
        last_frag_epoch = 0;
    };
    const auto clean = [&] { return !other_work_since_barrier && last_frag_cmd == cmd && last_frag_epoch == work_epoch; };

    // Native mesh, switch unset: conversion work is marked clean, unrelated non-conversion callers are not allowed.
    {
        ScopedEnv env("RX_VK_FALLBACK_BARRIERS", nullptr);
        fallback_narrow = false;
        reset();
        note_pass_start_clean(cmd, false);
        CHECK(other_work_since_barrier);
        CHECK(last_frag_cmd == nullptr);
        note_pass_start_clean(cmd, true);
        CHECK(clean());
    }

    // Native mesh, RX_VK_FALLBACK_BARRIERS=0: the full barrier path handles bookkeeping; this helper stays a no-op.
    {
        ScopedEnv env("RX_VK_FALLBACK_BARRIERS", "0");
        fallback_narrow = false;
        reset();
        note_pass_start_clean(cmd, true);
        CHECK(other_work_since_barrier);
        CHECK(last_frag_cmd == nullptr);
    }

    // Compute fallback, switch unset and =0: behavior matches the previous fallback_narrow_barriers_on() gate.
    {
        ScopedEnv env("RX_VK_FALLBACK_BARRIERS", nullptr);
        fallback_narrow = true;
        reset();
        note_pass_start_clean(cmd, true);
        CHECK(clean());
    }
    {
        ScopedEnv env("RX_VK_FALLBACK_BARRIERS", "0");
        fallback_narrow = false;
        reset();
        note_pass_start_clean(cmd, true);
        CHECK(other_work_since_barrier);
        CHECK(last_frag_cmd == nullptr);
    }
    fallback_narrow = false;
}
