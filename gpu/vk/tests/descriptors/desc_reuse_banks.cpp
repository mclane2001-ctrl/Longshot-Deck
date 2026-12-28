// Descriptor reuse over the production vk_draw.cpp cuts (desc_stages_record/match, DescBound, program_ubo_delta_safe):
// UBO handles and storage tables, c0/c2 dependencies, secondary banks, handle programs, malformed fallback, the
// direct UBO-only delta restrictions, stage 6/7 pointer-table invalidation, clearing the recorded masks and widening.
#include "check.h"
#include "std_all.h"
#include "gpu/vk/desc_reuse.h"
namespace desc_reuse = mkwvk::desc_reuse;

struct Stage {
    int nvn_stage = 1;
    Shader::Info info;
};
struct Program {
    std::vector<Stage> stages;
    mutable std::atomic<int8_t> ubo_delta_safe{-1};
};
struct NvnState {
    uint64_t tex_gen[8]{}, ssbo_gen[8]{}, ubo_gen[8]{};
    uint64_t bind_gen = 0;
};
const uint64_t* state_ubo_gen(const NvnState& s) { return s.ubo_gen; }
struct DescWriter {
    uint64_t build_id = 0;
};
DescWriter g_dw;
DescWriter& dw() { return g_dw; }

#include "cut/desc_reuse_bound.inc"
;
#include "cut/desc_reuse_stages.inc"
#include "cut/desc_reuse_delta.inc"

namespace {

using Op = Shader::HandleOp;
constexpr uint32_t kProgram = ~0U;

Shader::Info tex_info(uint32_t bank, uint32_t secondary = 0, bool has_secondary = false, uint32_t program = kProgram) {
    Shader::Info info;
    Shader::TextureDescriptor d{};
    d.cbuf_index = bank, d.cbuf_offset = 0x20;
    d.secondary_cbuf_index = secondary, d.secondary_cbuf_offset = 0x40;
    d.has_secondary = has_secondary;
    d.count = 1, d.size_shift = 3;
    d.handle_program = program;
    info.texture_descriptors.push_back(d);
    return info;
}
Shader::Info storage_info(uint32_t bank, uint32_t offset = 0x100, uint32_t count = 1) {
    Shader::Info info;
    info.storage_buffers_descriptors.push_back({bank, offset, count, false});
    return info;
}
Shader::Info cbuf_info(uint32_t bank, uint32_t count = 1) {
    Shader::Info info;
    info.constant_buffer_descriptors.push_back({bank, count});
    return info;
}
std::vector<uint32_t> code(std::initializer_list<uint32_t> words) { return std::vector<uint32_t>(words); }
uint32_t word(Op o) { return (uint32_t)o; }

std::unique_ptr<Program> make_program(int stage, Shader::Info info) {
    auto p = std::make_unique<Program>();
    p->stages.push_back(Stage{stage, std::move(info)});
    return p;
}

NvnState base_state() {
    NvnState s;
    for (int i = 0; i < 8; i++) s.tex_gen[i] = 100 + i, s.ssbo_gen[i] = 200 + i, s.ubo_gen[i] = 300 + i;
    s.bind_gen = 999;
    return s;
}

DescBound record(const NvnState& s, const Program& p) {
    DescBound b;
    g_dw.build_id = 41;
    desc_stages_record(b, s, p);
    return b;
}

template <class F>
bool matches_after(const DescBound& b, const NvnState& s, const Program& p, bool allow, F change) {
    NvnState n = s;
    change(n);
    return desc_stages_match(b, n, p, allow);
}

uint8_t bit(int stage) { return (uint8_t)(1u << stage); }

}   // namespace

TEST_CASE("c0 and c2 descriptors move reuse with their own generation") {
    const NvnState s = base_state();
    {
        auto p = make_program(0, storage_info(0, 0x40, 2));
        const DescBound b = record(s, *p);
        CHECK(desc_stages_match(b, s, *p, false));
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[0]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[0]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[0]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.bind_gen++; }));
    }
    {
        auto p = make_program(1, tex_info(2));
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[0]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.bind_gen++; }));
    }
    {
        // (a c2 constant-buffer descriptor reads the texture bank, not the UBO generation)
        auto p = make_program(3, cbuf_info(2));
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[3]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[3]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[3]++; }));
    }
    {
        // (c1 is static for the same program: no generation change rebuilds it)
        auto p = make_program(1, cbuf_info(1));
        const DescBound b = record(s, *p);
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) {
            for (int i = 0; i < 8; i++) n.tex_gen[i]++, n.ssbo_gen[i]++, n.ubo_gen[i]++;
            n.bind_gen++;
        }));
        CHECK(matches_after(b, s, *p, true, [](NvnState& n) { n.bind_gen++; }));
    }
}

TEST_CASE("UBO handle and storage-table stale-cache cases") {
    const NvnState s = base_state();
    {
        // (a texture handle read from UBO c3: a rebind of that stage's UBO invalidates both the full and delta reuse)
        auto p = make_program(1, tex_info(3));
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(!matches_after(b, s, *p, true, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[0]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.bind_gen++; }));
        CHECK(!desc_stages_match(b, s, *p, true));   // (the UBO delta cannot refresh an indirect UBO handle)
    }
    {
        // (a storage table (descriptor address/size) read from UBO c4)
        auto p = make_program(2, storage_info(4));
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[2]++; }));
        CHECK(!matches_after(b, s, *p, true, [](NvnState& n) { n.ubo_gen[2]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[2]++; }));
        CHECK(!desc_stages_match(b, s, *p, true));
    }
    {
        // (a handle program reading its handle through a dynamic bank offset from UBO c3)
        Shader::Info info = tex_info(1, 0, false, 0);
        info.handle_programs.push_back(code({word(Op::Index), word(Op::CbufDynamic), 3}));
        auto p = make_program(1, info);
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(!matches_after(b, s, *p, true, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[0]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[1]++; }));
    }
}

TEST_CASE("secondary banks are tracked in recorded reuse") {
    const NvnState s = base_state();
    {
        auto p = make_program(1, tex_info(1, 2, true));
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[1]++; }));
    }
    {
        // (a secondary bank in the uniform bank range is indirect)
        auto p = make_program(1, tex_info(1, 3, true));
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(!matches_after(b, s, *p, true, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[1]++; }));
    }
    {
        Shader::Info info;
        Shader::TextureBufferDescriptor d{};
        d.cbuf_index = 1, d.secondary_cbuf_index = 0, d.has_secondary = true;
        d.cbuf_offset = 0x20, d.secondary_cbuf_offset = 0x40, d.count = 1, d.size_shift = 3;
        info.texture_buffer_descriptors.push_back(d);
        auto p = make_program(1, info);
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[1]++; }));
    }
    {
        // (a secondary bank is not read when the handle comes from a handle program)
        auto p = make_program(1, tex_info(1, 0, true, 0));
        p->stages[0].info.handle_programs.push_back(code({word(Op::Cbuf), 2, 0x20}));
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[1]++; }));
    }
}

TEST_CASE("handle-program dependencies are recorded and malformed programs fall back") {
    const NvnState s = base_state();
    {
        auto p = make_program(1, tex_info(1, 0, false, 0));
        p->stages[0].info.handle_programs.push_back(code({word(Op::Cbuf), 2, 0x20}));
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[1]++; }));
    }
    {
        auto p = make_program(2, tex_info(1, 0, false, 0));
        p->stages[0].info.handle_programs.push_back(code({word(Op::Index), word(Op::CbufDynamic), 0}));
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[2]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[2]++; }));
    }
    {
        // (Storage operation: binding 0's descriptor reads c2, which maps to the stage's tex generation)
        Shader::Info info = tex_info(1, 0, false, 0);
        info.storage_buffers_descriptors.push_back({2, 0x80, 1, false});
        info.handle_programs.push_back(code({word(Op::Index), word(Op::Storage), 0}));
        auto p = make_program(1, info);
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[1]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[1]++; }));
    }
    {
        // (Storage operation from UBO c3: indirect UBO dependency)
        Shader::Info info = tex_info(1, 0, false, 0);
        info.storage_buffers_descriptors.push_back({3, 0x80, 1, false});
        info.handle_programs.push_back(code({word(Op::Index), word(Op::Storage), 0}));
        auto p = make_program(1, info);
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(!matches_after(b, s, *p, true, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(!desc_stages_match(b, s, *p, true));
    }
    {
        // (malformed: truncated Cbuf)
        auto p = make_program(1, tex_info(1, 0, false, 0));
        p->stages[0].info.handle_programs.push_back(code({word(Op::Cbuf), 3}));
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[1]++; }));
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.bind_gen++; }));
        CHECK(!matches_after(b, s, *p, true, [](NvnState& n) { n.bind_gen++; }));
        CHECK(!desc_stages_match(b, s, *p, true));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[0]++; }));
    }
    {
        // (malformed: trailing stack value, unknown opcode)
        for (auto c : {code({word(Op::Index), word(Op::Index)}), code({999})}) {
            auto p = make_program(3, tex_info(1, 0, false, 0));
            p->stages[0].info.handle_programs.push_back(c);
            const DescBound b = record(s, *p);
            CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[3]++; }));
            CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[3]++; }));
            CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[3]++; }));
            CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.bind_gen++; }));
            CHECK(!matches_after(b, s, *p, true, [](NvnState& n) { n.tex_gen[3]++; }));
        }
    }
    {
        // (a handle program index with no program)
        auto p = make_program(1, tex_info(1, 0, false, 2));
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.bind_gen++; }));
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[1]++; }));
        CHECK(!desc_stages_match(b, s, *p, true));
    }
    {
        // (a Storage binding index with no descriptor)
        Shader::Info info = tex_info(1, 0, false, 0);
        info.handle_programs.push_back(code({word(Op::Index), word(Op::Storage), 0}));
        auto p = make_program(1, info);
        const DescBound b = record(s, *p);
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[1]++; }));
        CHECK(!matches_after(b, s, *p, true, [](NvnState& n) { n.bind_gen++; }));
    }
}

TEST_CASE("stage 6/7 c0 pointer-table bindings invalidate reuse") {
    const NvnState s = base_state();
    for (int stage : {6, 7}) {
        auto p = make_program(stage, storage_info(0, 0x880, 3));
        const DescBound b = record(s, *p);
        CHECK(desc_stages_match(b, s, *p, false));
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.bind_gen++; }));
        CHECK(!matches_after(b, s, *p, false, [stage](NvnState& n) { n.ssbo_gen[stage]++; }));
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[0]++; }));
        CHECK(matches_after(b, s, *p, false, [stage](NvnState& n) { n.tex_gen[stage]++; }));
        CHECK(matches_after(b, s, *p, false, [stage](NvnState& n) { n.ubo_gen[stage]++; }));
        // (a constant buffer descriptor at c0 reads the same stage 6/7 driver bank)
        auto cp = make_program(stage, cbuf_info(0));
        const DescBound cb = record(s, *cp);
        CHECK(!matches_after(cb, s, *cp, false, [](NvnState& n) { n.bind_gen++; }));
        CHECK(!matches_after(cb, s, *cp, false, [stage](NvnState& n) { n.ssbo_gen[stage]++; }));
    }
    {
        // (c0 on stages 0..4 does not depend on the pointer table's bind generation)
        auto p = make_program(4, storage_info(0, 0x880, 3));
        const DescBound b = record(s, *p);
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) { n.bind_gen++; }));
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[4]++; }));
    }
}

TEST_CASE("program_ubo_delta_safe keeps only direct UBO programs") {
    {
        auto p = make_program(1, cbuf_info(3));
        CHECK(program_ubo_delta_safe(*p));
        CHECK(program_ubo_delta_safe(*p));   // (cached)
    }
    CHECK(program_ubo_delta_safe(*make_program(1, cbuf_info(18))));
    CHECK(program_ubo_delta_safe(*make_program(1, tex_info(2))));   // (a c2 direct read is compared by tex_gen, not the delta's UBO entries)
    {
        auto p = make_program(1, tex_info(3));
        CHECK(!program_ubo_delta_safe(*p));
        CHECK(!program_ubo_delta_safe(*p));   // (cached)
    }
    CHECK(!program_ubo_delta_safe(*make_program(1, tex_info(3))));
    CHECK(!program_ubo_delta_safe(*make_program(1, storage_info(3))));
    CHECK(!program_ubo_delta_safe(*make_program(1, tex_info(1, 3, true))));
    {
        Shader::Info info = tex_info(1, 0, false, 0);
        info.handle_programs.push_back(code({word(Op::Cbuf), 1, 0}));
        CHECK(!program_ubo_delta_safe(*make_program(1, info)));
    }
    {
        Shader::Info info;
        Shader::ImageDescriptor d{};
        d.cbuf_index = 2, d.count = 1;
        info.image_descriptors.push_back(d);
        CHECK(!program_ubo_delta_safe(*make_program(1, info)));
    }
    CHECK(!program_ubo_delta_safe(*make_program(5, cbuf_info(3))));
    CHECK(!program_ubo_delta_safe(*make_program(6, storage_info(0, 0x880, 3))));
    CHECK(!program_ubo_delta_safe(*make_program(7, storage_info(0, 0x880, 3))));
    CHECK(!program_ubo_delta_safe(*make_program(6, cbuf_info(0))));
    CHECK(!program_ubo_delta_safe(*make_program(7, cbuf_info(0))));
    CHECK(program_ubo_delta_safe(*make_program(0, storage_info(0, 0x880, 3))));
    {
        // (existing restrictions remain)
        CHECK(!program_ubo_delta_safe(*make_program(1, storage_info(0, 0xff0))));
        CHECK(!program_ubo_delta_safe(*make_program(1, storage_info(0, 0x80000000u | 0x100))));
        auto written = make_program(1, storage_info(0));
        written->stages[0].info.storage_buffers_descriptors[0].is_written = true;
        CHECK(!program_ubo_delta_safe(*written));
        auto bounds = make_program(1, cbuf_info(3));
        bounds->stages[0].info.native_global_bounds = true;
        CHECK(!program_ubo_delta_safe(*bounds));
    }
    {
        // (two stages: one indirect UBO read anywhere rejects the whole program)
        auto p = make_program(0, cbuf_info(3));
        p->stages.push_back(Stage{1, tex_info(3)});
        CHECK(!program_ubo_delta_safe(*p));
    }
    {
        // (more than 8 stages cannot be represented in the masks)
        auto p = std::make_unique<Program>();
        for (int i = 0; i < 9; i++) p->stages.push_back(Stage{i % 8, cbuf_info(3)});
        CHECK(!program_ubo_delta_safe(*p));
    }
}

TEST_CASE("stage 5 compute programs are never reused") {
    const NvnState s = base_state();
    auto empty = std::make_unique<Program>();
    empty->stages.push_back(Stage{5, Shader::Info{}});
    const DescBound b = record(s, *empty);
    CHECK(!desc_stages_match(b, s, *empty, false));
    CHECK(!desc_stages_match(b, s, *empty, true));
    auto ubo = make_program(5, cbuf_info(3));
    const DescBound bu = record(s, *ubo);
    CHECK(!desc_stages_match(bu, s, *ubo, false));
    CHECK(!desc_stages_match(bu, s, *ubo, true));
    // (the recorded stage mask alone refuses reuse even with no dependency bits)
    DescBound stale;
    stale.stage_mask = bit(5);
    CHECK(!desc_stages_match(stale, s, *empty, false));
    CHECK(!desc_stages_match(stale, s, *empty, true));
}

TEST_CASE("record clears its masks and records the build and bind generation") {
    const NvnState s = base_state();
    g_dw.build_id = 77;
    DescBound b;
    b.stage_masks.tex = 0xff;
    b.stage_masks.ssbo = 0xff;
    b.stage_mask = 0x55;
    b.bind = 0;
    auto p0 = make_program(0, storage_info(0));
    desc_stages_record(b, s, *p0);
    CHECK(b.build_id == 77);
    CHECK(b.bind == s.bind_gen);
    CHECK(b.stage_mask == bit(0));
    CHECK(b.stage_masks.ssbo == bit(0));
    CHECK(b.stage_masks.tex == 0);
    // (recording a different program on the same DescBound clears the old masks)
    auto p1 = make_program(1, cbuf_info(2));
    desc_stages_record(b, s, *p1);
    CHECK(b.stage_mask == bit(1));
    CHECK(b.stage_masks.ssbo == 0);
    CHECK(b.stage_masks.tex == bit(1));
    CHECK(matches_after(b, s, *p1, false, [](NvnState& n) { n.ssbo_gen[0]++; }));
    CHECK(!matches_after(b, s, *p1, false, [](NvnState& n) { n.tex_gen[1]++; }));
}

TEST_CASE("widening: unrelated stages and generations still permit reuse") {
    const NvnState s = base_state();
    {
        auto p = make_program(0, storage_info(0));
        p->stages.push_back(Stage{1, tex_info(2)});
        const DescBound b = record(s, *p);
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) {
            n.ssbo_gen[1]++;
            n.tex_gen[0]++;
            n.ubo_gen[0]++;
            n.ubo_gen[1]++;
            n.tex_gen[7]++;
            n.bind_gen++;
        }));
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[0]++; }));
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.tex_gen[1]++; }));
    }
    {
        auto p = make_program(1, cbuf_info(3));
        const DescBound b = record(s, *p);
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) {
            n.tex_gen[1]++;
            n.ssbo_gen[1]++;
            n.ubo_gen[0]++;
            n.ubo_gen[7]++;
            n.bind_gen++;
        }));
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, true, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, true, [](NvnState& n) { n.bind_gen++; }));
        CHECK(matches_after(b, s, *p, true, [](NvnState& n) { n.ssbo_gen[1]++; }));
        CHECK(matches_after(b, s, *p, true, [](NvnState& n) { n.tex_gen[1]++; }));
    }
    {
        // (the UBO delta still compares the tex/ssbo banks of descriptors sharing the set with a direct UBO)
        Shader::Info info = cbuf_info(3);
        Shader::TextureDescriptor d{};
        d.cbuf_index = 2, d.cbuf_offset = 0x20, d.count = 1, d.size_shift = 3;
        info.texture_descriptors.push_back(d);
        auto p = make_program(1, info);
        const DescBound b = record(s, *p);
        CHECK(matches_after(b, s, *p, true, [](NvnState& n) { n.ubo_gen[1]++; }));
        CHECK(!matches_after(b, s, *p, true, [](NvnState& n) { n.tex_gen[1]++; }));
    }
    {
        auto p = make_program(6, storage_info(0, 0x880, 3));
        const DescBound b = record(s, *p);
        CHECK(matches_after(b, s, *p, false, [](NvnState& n) {
            n.tex_gen[0]++;
            n.tex_gen[6]++;
            n.ubo_gen[6]++;
            n.ssbo_gen[0]++;
        }));
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.ssbo_gen[6]++; }));
        CHECK(!matches_after(b, s, *p, false, [](NvnState& n) { n.bind_gen++; }));
    }
}
