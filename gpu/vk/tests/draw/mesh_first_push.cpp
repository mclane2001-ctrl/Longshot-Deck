// (longshot) Native task draws push mesh_first only when RX_VK_MESH_FIRST is on and the shader reads it: the predicate, the
// direct and indirect pushes for first_task 0 and nonzero, and no push-cache invalidation for a shader that reads none.
// (The switch is read once in a process, so the cases that set it run in child processes.)
#include "self_run.h"
#include "std_all.h"
#include <stdexcept>
#include "source_text.h"
#include "gpu/vk/compat/longshot_env.h"

using VkCommandBuffer = void*;
using VkBuffer = uint64_t;
using VkPipelineLayout = int;
using VkShaderStageFlags = int;
using VkShaderStageFlagBits = int;
constexpr VkBuffer VK_NULL_HANDLE = 0;
constexpr VkShaderStageFlagBits VK_SHADER_STAGE_VERTEX_BIT = 1;
constexpr VkShaderStageFlagBits VK_SHADER_STAGE_FRAGMENT_BIT = 16;
constexpr VkShaderStageFlagBits VK_SHADER_STAGE_TASK_BIT_EXT = 64;
constexpr VkShaderStageFlagBits VK_SHADER_STAGE_MESH_BIT_EXT = 128;
namespace Shader::Backend::SPIRV {
constexpr uint32_t MESH_FIRST_PUSH_OFFSET = 32;
}
struct Stage {
    VkShaderStageFlagBits vk_stage;
};
struct Program {
    bool mesh = false, fallback = false;
    VkPipelineLayout layout = 1;
    VkShaderStageFlags push_stages = VK_SHADER_STAGE_TASK_BIT_EXT;
    std::vector<Stage> stages;
};
struct CmdBound {
    bool push_valid = true;
};
VkBuffer mesh_args_buffer = VK_NULL_HANDLE;
uint32_t* mesh_args_words = nullptr;
uint64_t mesh_args_address = 0;
bool args_ready = false;
int ready_calls = 0, take_calls = 0;
uint32_t take_at = 1;
bool mesh_args_ready() { ready_calls++; return args_ready; }
uint32_t mesh_args_take(uint32_t n) {
    take_calls++;
    (void)n;
    return take_at;
}
struct PushCall {
    VkCommandBuffer cmd;
    VkPipelineLayout layout;
    VkShaderStageFlags stages;
    uint32_t offset, size;
    uint64_t value;
};
std::vector<PushCall> pushes;
void vkCmdPushConstants(VkCommandBuffer cmd, VkPipelineLayout layout, VkShaderStageFlags stages, uint32_t offset, uint32_t size, const void* values) {
    uint64_t value = 0;
    if (size == 8 && values) std::memcpy(&value, values, 8);
    pushes.push_back({cmd, layout, stages, offset, size, value});
}

#include "cut/mesh_first_push.inc"

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static Program task_program() {
    Program p;
    p.mesh = true;
    p.stages = {{VK_SHADER_STAGE_TASK_BIT_EXT}, {VK_SHADER_STAGE_MESH_BIT_EXT}};
    return p;
}
static Program mesh_only_program() {
    Program p;
    p.mesh = true;
    p.stages = {{VK_SHADER_STAGE_MESH_BIT_EXT}};
    return p;
}

static constexpr uint32_t kWritten = 0xdeadbeefu;
static void reset_direct(std::vector<uint32_t>& words) {
    pushes.clear();
    ready_calls = take_calls = 0;
    args_ready = true;
    take_at = 5;
    std::fill(words.begin(), words.end(), kWritten);
    mesh_args_words = words.data();
    mesh_args_address = 0x7000;
    mesh_args_buffer = 0x1234;
}
static bool ring_untouched(const std::vector<uint32_t>& words) {
    return std::all_of(words.begin(), words.end(), [](uint32_t w) { return w == kWritten; });
}

static void check_disabled() {
    Program task = task_program();
    Program mesh_only = mesh_only_program();
    Program fallback_task = task_program();
    fallback_task.fallback = true;
    Program graphics;
    graphics.stages = {{VK_SHADER_STAGE_VERTEX_BIT}, {VK_SHADER_STAGE_FRAGMENT_BIT}};
    require(!mesh_first_push_used(task), "disabled switch was treated as read");
    require(!mesh_first_push_used(mesh_only), "mesh-only program was treated as a reader");
    require(!mesh_first_push_used(fallback_task), "fallback program was treated as a reader");
    require(!mesh_first_push_used(graphics), "graphics program was treated as a reader");

    task.layout = 0x10;
    VkCommandBuffer cmd = reinterpret_cast<VkCommandBuffer>(1);
    std::vector<uint32_t> words(64 * 4, kWritten);
    for (uint32_t first_task : {0u, 17u}) {
        reset_direct(words);
        CmdBound cb;
        mesh_first_push_direct(cmd, task, cb, first_task);
        require(pushes.empty(), "disabled direct draw pushed mesh_first");
        require(cb.push_valid, "disabled direct draw invalidated the push cache");
        require(ready_calls == 0, "disabled direct draw asked for the ring");
        require(take_calls == 0, "disabled direct draw took a ring entry");
        require(ring_untouched(words), "disabled direct draw wrote the ring");
    }

    reset_direct(words);
    CmdBound indirect;
    mesh_first_push_indirect(cmd, task, indirect, mesh_args_buffer, 112);
    require(pushes.empty(), "disabled indirect draw pushed mesh_first");
    require(indirect.push_valid, "disabled indirect draw invalidated the push cache");
}

static void check_enabled() {
    Program task = task_program();
    task.layout = 0x10;
    Program mesh_only = mesh_only_program();
    Program fallback_task = task_program();
    fallback_task.fallback = true;
    Program graphics;
    graphics.stages = {{VK_SHADER_STAGE_VERTEX_BIT}, {VK_SHADER_STAGE_FRAGMENT_BIT}};
    require(mesh_first_push_used(task), "enabled switch was not treated as read");
    require(!mesh_first_push_used(mesh_only), "mesh-only program was treated as a reader");
    require(!mesh_first_push_used(fallback_task), "fallback program was treated as a reader");
    require(!mesh_first_push_used(graphics), "graphics program was treated as a reader");

    VkCommandBuffer cmd = reinterpret_cast<VkCommandBuffer>(1);
    std::vector<uint32_t> words(64 * 4, kWritten);

    reset_direct(words);
    {
        CmdBound cb;
        mesh_first_push_direct(cmd, task, cb, 0);
        require(pushes.size() == 1, "enabled direct draw (first_task 0) did not push");
        require(pushes[0].cmd == cmd && pushes[0].layout == task.layout && pushes[0].stages == task.push_stages,
                "direct push (first_task 0) used different command, layout or stages");
        require(pushes[0].offset == Shader::Backend::SPIRV::MESH_FIRST_PUSH_OFFSET && pushes[0].size == 8,
                "direct push (first_task 0) used a different offset or size");
        require(pushes[0].value == mesh_args_address + 12, "direct push (first_task 0) used another entry");
        require(!cb.push_valid, "enabled direct push (first_task 0) kept the push cache valid");
        require(ready_calls == 1, "enabled direct draw (first_task 0) did not check the ring once");
        require(take_calls == 0, "enabled direct draw (first_task 0) took a ring entry");
        require(ring_untouched(words), "enabled direct draw (first_task 0) wrote the ring");
    }

    reset_direct(words);
    take_at = 9;
    {
        CmdBound cb;
        mesh_first_push_direct(cmd, task, cb, 23);
        require(pushes.size() == 1, "enabled direct draw (first_task 23) did not push");
        require(pushes[0].value == mesh_args_address + 9 * 16 + 12, "direct push (first_task 23) used another entry");
        require(!cb.push_valid, "enabled direct push (first_task 23) kept the push cache valid");
        require(ready_calls == 1 && take_calls == 1, "direct draw (first_task 23) ring calls wrong");
        require(words[9 * 4 + 3] == 23, "direct draw (first_task 23) did not write first_task");
        size_t changed = 0;
        for (uint32_t w : words) changed += w != kWritten;
        require(changed == 1, "direct draw (first_task 23) wrote more than first_task");
    }

    reset_direct(words);
    args_ready = false;
    {
        CmdBound cb;
        mesh_first_push_direct(cmd, task, cb, 7);
        require(pushes.empty(), "direct draw without the ring pushed");
        require(cb.push_valid, "direct draw without the ring invalidated the push cache");
        require(ready_calls == 1 && take_calls == 0, "direct draw without the ring took an entry");
        require(ring_untouched(words), "direct draw without the ring wrote it");
    }

    reset_direct(words);
    {
        CmdBound cb;
        mesh_first_push_direct(cmd, mesh_only, cb, 7);
        require(pushes.empty(), "mesh-only direct draw pushed mesh_first");
        require(cb.push_valid, "mesh-only direct draw invalidated the push cache");
        require(ready_calls == 0 && take_calls == 0, "mesh-only direct draw used the ring");
    }

    task.layout = 0x20;
    reset_direct(words);
    {
        CmdBound cb;
        mesh_first_push_indirect(cmd, task, cb, mesh_args_buffer, 112);
        require(pushes.size() == 1, "enabled indirect draw did not push");
        require(pushes[0].cmd == cmd && pushes[0].layout == task.layout && pushes[0].stages == task.push_stages,
                "indirect push used different command, layout or stages");
        require(pushes[0].offset == Shader::Backend::SPIRV::MESH_FIRST_PUSH_OFFSET && pushes[0].size == 8,
                "indirect push used a different offset or size");
        require(pushes[0].value == mesh_args_address + 112 + 12, "indirect push used another address");
        require(!cb.push_valid, "enabled indirect push kept the push cache valid");
    }

    reset_direct(words);
    {
        CmdBound cb;
        mesh_first_push_indirect(cmd, task, cb, mesh_args_buffer + 1, 112);
        require(pushes.empty(), "indirect draw with arguments elsewhere pushed");
        require(cb.push_valid, "indirect draw with arguments elsewhere invalidated the push cache");
    }

    reset_direct(words);
    mesh_args_buffer = VK_NULL_HANDLE;
    {
        CmdBound cb;
        mesh_first_push_indirect(cmd, task, cb, VK_NULL_HANDLE, 112);
        require(pushes.empty(), "indirect draw without a ring pushed");
        require(cb.push_valid, "indirect draw without a ring invalidated the push cache");
    }

    reset_direct(words);
    {
        CmdBound cb;
        mesh_first_push_indirect(cmd, mesh_only, cb, mesh_args_buffer, 112);
        require(pushes.empty(), "mesh-only indirect draw pushed mesh_first");
        require(cb.push_valid, "mesh-only indirect draw invalidated the push cache");
    }
}

static int fixture_main(const std::string& mode) {
    try {
        if (mode == "disabled") check_disabled();
        else if (mode == "enabled") check_enabled();
        else throw std::runtime_error("unknown fixture case");
        std::printf("PASS %s\n", mode.c_str());
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s: %s\n", mode.c_str(), e.what());
        return 1;
    }
}
static int run_case(const char* c) { return fixture_main(c); }

TEST_CASE("mesh-first pushes are skipped when RX_VK_MESH_FIRST is off and preserved when on") {
    for (const char* env : {static_cast<const char*>(nullptr), "0"}) {
        ScopedEnv e("RX_VK_MESH_FIRST", env);
        const SelfRun r = run_self("disabled");
        CHECK_MESSAGE(r.status == 0, r.out);
    }
    {
        ScopedEnv e("RX_VK_MESH_FIRST", "1");
        const SelfRun r = run_self("enabled");
        CHECK_MESSAGE(r.status == 0, r.out);
    }
}

TEST_CASE("mesh-first gating is wired into layout, full push and native draws") {
    const std::string draw = read_repo_file("gpu/vk/vk_draw.cpp");
    const std::string layout = src_block(draw, "void ensure_layout(Program& p) {");
    CHECK(src_has(layout, "if (mesh_first_push_used(p)) p.uses_push = true;"));
    CHECK(!src_has(layout, "VK_SHADER_STAGE_TASK_BIT_EXT) != 0;"));
    const std::string push = src_block(draw, "void push_constants(");
    CHECK(src_has(push, "at && mesh_first_push_used(p) && mesh_args_ready()"));
    CHECK(src_has(draw, "mesh_first_push_indirect(cmd, p, cb, mesh_args.buffer, mesh_args.offset);"));
    CHECK(src_has(draw, "mesh_first_push_direct(cmd, p, cb, d.first_task);"));
    const std::string native_draw = src_block(draw, "void draw(VkCommandBuffer cmd, NvnState& s, const DrawArgs& d) {");
    CHECK(!src_has(native_draw, "Shader::Backend::SPIRV::MESH_FIRST_PUSH_OFFSET"));
}
LS_SELF_MAIN(run_case)
