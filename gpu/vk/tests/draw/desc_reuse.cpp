// Bank-based descriptor reuse masks (gpu/vk/desc_reuse.h, whole): every descriptor list and secondary bank, handle
// programs over Cbuf/CbufDynamic/Storage, malformed and truncated fallbacks, stage 5, the direct UBO-only delta,
// stage 6/7 pointer-table bindings, and widening (unrelated generation changes keep reuse).
#include "check.h"
#include "std_all.h"
#include "cut/desc_reuse_header.inc"

using namespace mkwvk::desc_reuse;
using Shader::HandleOp;

namespace {

constexpr uint32_t kProgram = ~0U;

Shader::TextureDescriptor tex(uint32_t bank, uint32_t secondary = 0, bool has_secondary = false, uint32_t program = kProgram) {
    Shader::TextureDescriptor d{};
    d.cbuf_index = bank, d.cbuf_offset = 0x20;
    d.secondary_cbuf_index = secondary, d.secondary_cbuf_offset = 0x40;
    d.has_secondary = has_secondary;
    d.count = 1, d.size_shift = 3;
    d.handle_program = program;
    return d;
}

Shader::TextureBufferDescriptor texbuf(uint32_t bank, uint32_t secondary = 0, bool has_secondary = false, uint32_t program = kProgram) {
    Shader::TextureBufferDescriptor d{};
    d.cbuf_index = bank, d.cbuf_offset = 0x20;
    d.secondary_cbuf_index = secondary, d.secondary_cbuf_offset = 0x40;
    d.has_secondary = has_secondary;
    d.count = 1, d.size_shift = 3;
    d.handle_program = program;
    return d;
}

Shader::ImageDescriptor image(uint32_t bank, uint32_t program = kProgram) {
    Shader::ImageDescriptor d{};
    d.cbuf_index = bank, d.cbuf_offset = 0x20;
    d.count = 1, d.size_shift = 3;
    d.handle_program = program;
    return d;
}

Shader::ImageBufferDescriptor imagebuf(uint32_t bank, uint32_t program = kProgram) {
    Shader::ImageBufferDescriptor d{};
    d.cbuf_index = bank, d.cbuf_offset = 0x20;
    d.count = 1, d.size_shift = 3;
    d.handle_program = program;
    return d;
}

Shader::StorageBufferDescriptor storage(uint32_t bank, uint32_t offset = 0x100, uint32_t count = 1) {
    return {bank, offset, count, false};
}

Shader::ConstantBufferDescriptor cbuf(uint32_t bank, uint32_t count = 1) { return {bank, count}; }

struct Generations {
    uint64_t tex[8]{}, ssbo[8]{}, ubo[8]{}, bind = 0;
};

Generations gens(uint64_t base = 100) {
    Generations g;
    for (int i = 0; i < 8; i++) g.tex[i] = base + i, g.ssbo[i] = base + 10 + i, g.ubo[i] = base + 20 + i;
    g.bind = base + 30;
    return g;
}

bool match(const StageMasks& m, const Generations& a, const Generations& b, bool allow_ubo_diff = false) {
    return generations_match(m, a.tex, b.tex, a.ssbo, b.ssbo, a.ubo, b.ubo, a.bind, b.bind, allow_ubo_diff);
}

// (changes one generation of a copy of a; every "unrelated" change must still match)
bool changed_tex(const StageMasks& m, const Generations& a, int stage) {
    auto b = a;
    b.tex[stage]++;
    return match(m, a, b);
}
bool changed_ssbo(const StageMasks& m, const Generations& a, int stage) {
    auto b = a;
    b.ssbo[stage]++;
    return match(m, a, b);
}
bool changed_ubo(const StageMasks& m, const Generations& a, int stage) {
    auto b = a;
    b.ubo[stage]++;
    return match(m, a, b);
}
bool changed_bind(const StageMasks& m, const Generations& a) {
    auto b = a;
    b.bind++;
    return match(m, a, b);
}

uint8_t bit(int stage) { return (uint8_t)(1u << stage); }
uint32_t op(HandleOp o) { return (uint32_t)o; }
std::vector<uint32_t> code(std::initializer_list<uint32_t> words) { return std::vector<uint32_t>(words); }

}   // namespace

TEST_CASE("c0, c2 and c3..c18 read their own generations") {
    const Generations g0 = gens();
    {
        Shader::Info info;
        info.constant_buffer_descriptors.push_back(cbuf(3));
        const StageMasks m = stage_masks(1, info);
        CHECK(m.tex == 0);
        CHECK(m.ssbo == 0);
        CHECK(m.ubo == bit(1));
        CHECK(m.indirect_ubo == 0);
        CHECK(m.bind == 0);
        CHECK(!changed_ubo(m, g0, 1));
        CHECK(changed_ubo(m, g0, 2));
        CHECK(changed_tex(m, g0, 1));
        CHECK(changed_ssbo(m, g0, 1));
        CHECK(changed_bind(m, g0));
        // (a direct uniform buffer is the UBO delta's own: it may change its content, not rebind)
        auto b = g0;
        b.ubo[1]++;
        CHECK(match(m, g0, b, true));
        CHECK(!match(m, g0, b, false));
    }
    {
        Shader::Info info;
        info.constant_buffer_descriptors.push_back(cbuf(18));
        const StageMasks m = stage_masks(4, info);
        CHECK(m.ubo == bit(4));
        CHECK(m.indirect_ubo == 0);
        CHECK(!changed_ubo(m, g0, 4));
        CHECK(changed_ubo(m, g0, 3));
    }
    {
        Shader::Info info;
        info.constant_buffer_descriptors.push_back(cbuf(0));
        const StageMasks m = stage_masks(2, info);
        CHECK(m.ssbo == bit(2));
        CHECK(m.bind == 0);
        CHECK(!changed_ssbo(m, g0, 2));
        CHECK(changed_ssbo(m, g0, 1));
        CHECK(changed_tex(m, g0, 2));
        CHECK(changed_ubo(m, g0, 2));
        CHECK(changed_bind(m, g0));
    }
    {
        Shader::Info info;
        info.constant_buffer_descriptors.push_back(cbuf(2));
        const StageMasks m = stage_masks(3, info);
        CHECK(m.tex == bit(3));
        CHECK(m.ubo == 0);
        CHECK(m.indirect_ubo == 0);
        CHECK(!changed_tex(m, g0, 3));
        CHECK(changed_tex(m, g0, 2));
        CHECK(changed_ssbo(m, g0, 3));
        CHECK(changed_ubo(m, g0, 3));
    }
    {
        // (c1 is the program's own: static for the same program)
        Shader::Info info;
        info.constant_buffer_descriptors.push_back(cbuf(1));
        info.texture_descriptors.push_back(tex(1));
        const StageMasks m = stage_masks(1, info);
        CHECK(m.tex == 0);
        CHECK(m.ssbo == 0);
        CHECK(m.ubo == 0);
        CHECK(m.indirect_ubo == 0);
        CHECK(m.bind == 0);
        auto b = g0;
        for (int i = 0; i < 8; i++) b.tex[i]++, b.ssbo[i]++, b.ubo[i]++;
        b.bind++;
        CHECK(match(m, g0, b, false));
        CHECK(match(m, g0, b, true));
    }
    {
        // (c0 on task/mesh stages goes through the pointer table cached by bind_gen)
        for (int stage : {6, 7}) {
            Shader::Info info;
            info.storage_buffers_descriptors.push_back(storage(0, 0x880, 3));
            const StageMasks m = stage_masks(stage, info);
            CHECK(m.ssbo == bit(stage));
            CHECK(m.bind == bit(stage));
            CHECK(!changed_ssbo(m, g0, stage));
            CHECK(!changed_bind(m, g0));
            CHECK(changed_ssbo(m, g0, 5));
            CHECK(changed_tex(m, g0, stage));
            CHECK(changed_ubo(m, g0, stage));
        }
        Shader::Info info;
        info.storage_buffers_descriptors.push_back(storage(0, 0x880, 3));
        const StageMasks m = stage_masks(4, info);
        CHECK(m.ssbo == bit(4));
        CHECK(m.bind == 0);
        CHECK(changed_bind(m, g0));   // (c0 on stages 0..4 is independent of the pointer table)
    }
    {
        // (a c0 constant bank descriptor on stage 6/7 reads the same pointer-table driver bank)
        Shader::Info info;
        info.constant_buffer_descriptors.push_back(cbuf(0));
        for (int stage : {6, 7}) {
            const StageMasks m = stage_masks(stage, info);
            CHECK(m.ssbo == bit(stage));
            CHECK(m.bind == bit(stage));
            CHECK(!changed_bind(m, g0));
        }
    }
    {
        // (an unsupported bank is conservative)
        Shader::Info info;
        info.storage_buffers_descriptors.push_back(storage(19));
        const StageMasks m = stage_masks(1, info);
        for (uint8_t f : {m.tex, m.ssbo, m.ubo, m.indirect_ubo, m.bind}) CHECK(f == bit(1));
        CHECK(!changed_tex(m, g0, 1));
        CHECK(!changed_ssbo(m, g0, 1));
        CHECK(!changed_ubo(m, g0, 1));
        CHECK(!changed_bind(m, g0));
        CHECK(changed_tex(m, g0, 0));
        CHECK(!match(m, g0, [&] { auto b = g0; b.ubo[1]++; return b; }(), true));
    }
}

TEST_CASE("c3..c18 reads that are not direct UBO descriptors are indirect") {
    const Generations g0 = gens();
    for (uint32_t bank : {3u, 4u, 10u, 18u}) {
        struct Case {
            Shader::Info info;
        } c;
        c.info.storage_buffers_descriptors.push_back(storage(bank));
        const StageMasks m = stage_masks(2, c.info);
        CHECK(m.ubo == bit(2));
        CHECK(m.indirect_ubo == bit(2));
        CHECK(!changed_ubo(m, g0, 2));
        auto b = g0;
        b.ubo[2]++;
        CHECK(!match(m, g0, b, true));   // (the UBO delta cannot rebind a handle or storage address read from a UBO)
        CHECK(changed_tex(m, g0, 2));
        CHECK(changed_ssbo(m, g0, 2));
        CHECK(changed_bind(m, g0));
    }
}

TEST_CASE("every descriptor list and secondary bank is scanned") {
    const Generations g0 = gens();
    {
        Shader::Info info;
        info.texture_buffer_descriptors.push_back(texbuf(0, 2, true));
        const StageMasks m = stage_masks(1, info);
        CHECK(m.ssbo == bit(1));
        CHECK(m.tex == bit(1));
        CHECK(m.ubo == 0);
        CHECK(!changed_ssbo(m, g0, 1));
        CHECK(!changed_tex(m, g0, 1));
        CHECK(changed_bind(m, g0));
    }
    {
        Shader::Info info;
        info.texture_descriptors.push_back(tex(1, 2, true));
        const StageMasks m = stage_masks(3, info);
        CHECK(m.tex == bit(3));
        CHECK(!changed_tex(m, g0, 3));
        CHECK(changed_ssbo(m, g0, 3));
        CHECK(changed_ubo(m, g0, 3));
    }
    {
        Shader::Info info;
        info.texture_descriptors.push_back(tex(1, 3, true));
        const StageMasks m = stage_masks(3, info);
        CHECK(m.ubo == bit(3));
        CHECK(m.indirect_ubo == bit(3));
        CHECK(!changed_ubo(m, g0, 3));
        auto b = g0;
        b.ubo[3]++;
        CHECK(!match(m, g0, b, true));
    }
    {
        Shader::Info info;
        info.image_buffer_descriptors.push_back(imagebuf(2));
        info.image_descriptors.push_back(image(3));
        const StageMasks m = stage_masks(4, info);
        CHECK(m.tex == bit(4));
        CHECK(m.ubo == bit(4));
        CHECK(m.indirect_ubo == bit(4));
        CHECK(!changed_tex(m, g0, 4));
        CHECK(!changed_ubo(m, g0, 4));
    }
    {
        Shader::Info info;
        info.texture_buffer_descriptors.push_back(texbuf(2));
        const StageMasks m = stage_masks(5, info);   // (stage 5 is conservative)
        for (uint8_t f : {m.tex, m.ssbo, m.ubo, m.indirect_ubo, m.bind}) CHECK(f == bit(5));
    }
    {
        // (count 0 descriptors read nothing)
        Shader::Info info;
        auto d = tex(2);
        d.count = 0;
        info.texture_descriptors.push_back(d);
        const StageMasks m = stage_masks(1, info);
        CHECK(m.tex == 0);
        CHECK(m.ssbo == 0);
        CHECK(m.ubo == 0);
        CHECK(m.indirect_ubo == 0);
        CHECK(m.bind == 0);
    }
    {
        // (a shared descriptor with a secondary bank depends on both)
        Shader::Info info;
        info.constant_buffer_descriptors.push_back(cbuf(4));
        info.storage_buffers_descriptors.push_back(storage(0));
        info.texture_buffer_descriptors.push_back(texbuf(2, 0, true));
        info.texture_descriptors.push_back(tex(2, 3, true));
        info.image_buffer_descriptors.push_back(imagebuf(2));
        info.image_descriptors.push_back(image(2));
        const StageMasks m = stage_masks(2, info);
        CHECK(m.tex == bit(2));
        CHECK(m.ssbo == bit(2));
        CHECK(m.ubo == bit(2));
        CHECK(m.indirect_ubo == bit(2));
        CHECK(m.bind == 0);
        CHECK(!changed_tex(m, g0, 2));
        CHECK(!changed_ssbo(m, g0, 2));
        CHECK(!changed_ubo(m, g0, 2));
        CHECK(changed_bind(m, g0));
    }
}

TEST_CASE("handle programs map Cbuf, CbufDynamic and Storage to their banks") {
    const Generations g0 = gens();
    {
        Shader::Info info;
        info.texture_descriptors.push_back(tex(1, 0, false, 0));   // (primary is c1: only the program's bank matters)
        info.handle_programs.push_back(code({op(HandleOp::Cbuf), 2, 0x20}));
        const StageMasks m = stage_masks(1, info);
        CHECK(m.tex == bit(1));
        CHECK(m.ssbo == 0);
        CHECK(m.ubo == 0);
        CHECK(m.indirect_ubo == 0);
        CHECK(m.bind == 0);
        CHECK(!changed_tex(m, g0, 1));
        CHECK(changed_ssbo(m, g0, 1));
        CHECK(changed_ubo(m, g0, 1));
        auto b = g0;
        b.ubo[1]++;
        CHECK(match(m, g0, b, true));
    }
    {
        // (a handle program replaces both the primary and the secondary cbuf reads)
        Shader::Info info;
        info.texture_descriptors.push_back(tex(1, 0, true, 0));
        info.handle_programs.push_back(code({op(HandleOp::Cbuf), 2, 0x20}));
        const StageMasks m = stage_masks(1, info);
        CHECK(m.tex == bit(1));
        CHECK(m.ssbo == 0);
        CHECK(changed_ssbo(m, g0, 1));
    }
    {
        Shader::Info info;
        info.texture_descriptors.push_back(tex(1, 0, false, 0));
        info.handle_programs.push_back(code({op(HandleOp::Index), op(HandleOp::CbufDynamic), 3}));
        const StageMasks m = stage_masks(1, info);
        CHECK(m.ubo == bit(1));
        CHECK(m.indirect_ubo == bit(1));
        CHECK(m.tex == 0);
        CHECK(m.ssbo == 0);
        CHECK(m.bind == 0);
        CHECK(!changed_ubo(m, g0, 1));
        auto b = g0;
        b.ubo[1]++;
        CHECK(!match(m, g0, b, true));
        CHECK(changed_tex(m, g0, 1));
        CHECK(changed_ssbo(m, g0, 1));
    }
    {
        Shader::Info info;
        info.texture_descriptors.push_back(tex(1, 0, false, 0));
        info.handle_programs.push_back(code({op(HandleOp::Cbuf), 0, 0x20}));
        const StageMasks m = stage_masks(6, info);
        CHECK(m.ssbo == bit(6));
        CHECK(m.bind == bit(6));
        CHECK(m.tex == 0);
        CHECK(m.ubo == 0);
        CHECK(!changed_bind(m, g0));
        CHECK(!changed_ssbo(m, g0, 6));
    }
    {
        // (Storage maps its binding to that storage descriptor's cbuf bank)
        Shader::Info info;
        info.storage_buffers_descriptors.push_back(storage(6));
        info.handle_programs.push_back(code({op(HandleOp::Index), op(HandleOp::Storage), 0}));
        StageMasks direct;
        note_handle_program(direct, 2, info, 0);
        CHECK(direct.ubo == bit(2));
        CHECK(direct.indirect_ubo == bit(2));
        CHECK(direct.tex == 0);
        CHECK(direct.ssbo == 0);
        CHECK(direct.bind == 0);
        info.texture_descriptors.push_back(tex(1, 0, false, 0));
        const StageMasks m = stage_masks(2, info);
        CHECK(m.ubo == bit(2));
        CHECK(m.indirect_ubo == bit(2));
        CHECK(!changed_ubo(m, g0, 2));
        auto b = g0;
        b.ubo[2]++;
        CHECK(!match(m, g0, b, true));
    }
    {
        // (Storage from c0 uses the storage generation; on stage 6/7 it is the pointer table too)
        Shader::Info info;
        info.storage_buffers_descriptors.push_back(storage(0));
        info.handle_programs.push_back(code({op(HandleOp::Index), op(HandleOp::Storage), 0}));
        StageMasks direct;
        note_handle_program(direct, 6, info, 0);
        CHECK(direct.ssbo == bit(6));
        CHECK(direct.bind == bit(6));
        CHECK(direct.tex == 0);
        CHECK(direct.ubo == 0);
    }
    {
        // (a valid program using Select, Tee, Load and arithmetic keeps its recovered bank)
        Shader::Info info;
        info.texture_descriptors.push_back(tex(1, 0, false, 0));
        info.handle_programs.push_back(code({op(HandleOp::Immediate), 1, op(HandleOp::Immediate), 2, op(HandleOp::Cbuf), 3, 0x20,
                                             op(HandleOp::Select), op(HandleOp::Immediate), 0, op(HandleOp::Add),
                                             op(HandleOp::Tee), 0, op(HandleOp::Load), 0, op(HandleOp::Add)}));
        const StageMasks m = stage_masks(1, info);
        CHECK(m.ubo == bit(1));
        CHECK(m.indirect_ubo == bit(1));
    }
    {
        // (handle programs on image, texture-buffer and image-buffer descriptors are scanned too)
        Shader::Info img;
        img.image_descriptors.push_back(image(1, 0));
        img.handle_programs.push_back(code({op(HandleOp::Cbuf), 2, 0x20}));
        const StageMasks mi = stage_masks(1, img);
        CHECK(mi.tex == bit(1));
        CHECK(mi.ssbo == 0);
        CHECK(!changed_tex(mi, g0, 1));
        CHECK(changed_ssbo(mi, g0, 1));
        CHECK(changed_ubo(mi, g0, 1));

        Shader::Info tbuf;
        tbuf.texture_buffer_descriptors.push_back(texbuf(1, 0, false, 0));
        tbuf.handle_programs.push_back(code({op(HandleOp::Index), op(HandleOp::CbufDynamic), 3}));
        const StageMasks mtb = stage_masks(1, tbuf);
        CHECK(mtb.ubo == bit(1));
        CHECK(mtb.indirect_ubo == bit(1));
        CHECK(mtb.tex == 0);
        CHECK(!changed_ubo(mtb, g0, 1));
        CHECK(changed_tex(mtb, g0, 1));
        CHECK(changed_ssbo(mtb, g0, 1));

        Shader::Info ibuf;
        ibuf.image_buffer_descriptors.push_back(imagebuf(1, 0));
        ibuf.handle_programs.push_back(code({op(HandleOp::Cbuf), 0, 0x20}));
        const StageMasks mib = stage_masks(1, ibuf);
        CHECK(mib.ssbo == bit(1));
        CHECK(mib.bind == 0);
        CHECK(mib.tex == 0);
        CHECK(!changed_ssbo(mib, g0, 1));
        CHECK(changed_bind(mib, g0));
        CHECK(changed_tex(mib, g0, 1));
    }
}

TEST_CASE("constant buffer descriptors span consecutive banks") {
    const Generations g0 = gens();
    {
        // (index 2 count 2: c2 reads the texture generation and c3 a direct uniform buffer)
        Shader::Info info;
        info.constant_buffer_descriptors.push_back(cbuf(2, 2));
        const StageMasks m = stage_masks(1, info);
        CHECK(m.tex == bit(1));
        CHECK(m.ubo == bit(1));
        CHECK(m.indirect_ubo == 0);
        CHECK(m.ssbo == 0);
        CHECK(!changed_tex(m, g0, 1));
        CHECK(!changed_ubo(m, g0, 1));
        auto b = g0;
        b.ubo[1]++;
        CHECK(match(m, g0, b, true));
        b.tex[1]++;
        CHECK(!match(m, g0, b, true));
    }
    {
        // (index 1 count 2: c1 is static, c2 reads the texture generation)
        Shader::Info info;
        info.constant_buffer_descriptors.push_back(cbuf(1, 2));
        const StageMasks m = stage_masks(1, info);
        CHECK(m.tex == bit(1));
        CHECK(m.ubo == 0);
        CHECK(m.indirect_ubo == 0);
        CHECK(!changed_tex(m, g0, 1));
        CHECK(changed_ubo(m, g0, 1));
        CHECK(changed_ssbo(m, g0, 1));
    }
    {
        // (index 18 count 2 reaches the unsupported bank 19: conservative all bits)
        Shader::Info info;
        info.constant_buffer_descriptors.push_back(cbuf(18, 2));
        const StageMasks m = stage_masks(2, info);
        for (uint8_t f : {m.tex, m.ssbo, m.ubo, m.indirect_ubo, m.bind}) CHECK(f == bit(2));
        CHECK(!changed_tex(m, g0, 2));
        CHECK(!changed_bind(m, g0));
        CHECK(changed_tex(m, g0, 1));
        CHECK(!match(m, g0, [&] { auto b = g0; b.ubo[2]++; return b; }(), true));
    }
}

TEST_CASE("malformed, truncated and missing handle programs depend on every generation") {
    const Generations g0 = gens();
    struct Bad {
        const char* name;
        std::vector<uint32_t> program;
    };
    std::vector<Bad> bad = {
        {"empty program", code({})},
        {"truncated Immediate", code({op(HandleOp::Immediate)})},
        {"truncated Cbuf index", code({op(HandleOp::Cbuf), 3})},
        {"truncated CbufDynamic", code({op(HandleOp::CbufDynamic)})},
        {"truncated Storage", code({op(HandleOp::Storage)})},
        {"truncated Tee", code({op(HandleOp::Tee)})},
        {"truncated Load", code({op(HandleOp::Load)})},
        {"unknown opcode", code({999})},
        {"stack underflow", code({op(HandleOp::Add)})},
        {"two final values", code({op(HandleOp::Index), op(HandleOp::Index)})},
        {"stack overflow", code({})},
    };
    for (int i = 0; i < 65; i++) bad.back().program.push_back((uint32_t)HandleOp::Immediate), bad.back().program.push_back(0);
    for (const Bad& b : bad) {
        INFO(b.name);
        Shader::Info info;
        info.texture_descriptors.push_back(tex(1, 0, false, 0));
        info.handle_programs.push_back(b.program);
        const StageMasks m = stage_masks(1, info);
        for (uint8_t f : {m.tex, m.ssbo, m.ubo, m.indirect_ubo, m.bind}) CHECK(f == bit(1));
        CHECK(!changed_tex(m, g0, 1));
        CHECK(!changed_ssbo(m, g0, 1));
        CHECK(!changed_ubo(m, g0, 1));
        CHECK(!changed_bind(m, g0));
        CHECK(changed_tex(m, g0, 0));   // (only the malformed program's stage is widened)
        auto gb = g0;
        gb.ubo[1]++;
        CHECK(!match(m, g0, gb, true));
    }
    {
        // (a handle program index with no program)
        Shader::Info info;
        info.texture_descriptors.push_back(tex(1, 0, false, 4));
        const StageMasks m = stage_masks(1, info);
        for (uint8_t f : {m.tex, m.ssbo, m.ubo, m.indirect_ubo, m.bind}) CHECK(f == bit(1));
    }
    {
        // (a Storage binding out of range)
        Shader::Info info;
        info.handle_programs.push_back(code({op(HandleOp::Index), op(HandleOp::Storage), 0}));
        StageMasks m;
        note_handle_program(m, 1, info, 0);
        for (uint8_t f : {m.tex, m.ssbo, m.ubo, m.indirect_ubo, m.bind}) CHECK(f == bit(1));
    }
}

TEST_CASE("stage 5 is never reused and null generations fail closed") {
    const Generations g0 = gens();
    Shader::Info empty;
    const StageMasks m5 = stage_masks(5, empty);
    for (uint8_t f : {m5.tex, m5.ssbo, m5.ubo, m5.indirect_ubo, m5.bind}) CHECK(f == bit(5));
    CHECK(!match(m5, g0, g0, false));
    CHECK(!match(m5, g0, g0, true));
    CHECK(stage_masks(0, empty).tex == 0);
    CHECK(stage_masks(0, empty).ssbo == 0);
    CHECK(stage_masks(0, empty).ubo == 0);
    CHECK(stage_masks(0, empty).bind == 0);

    StageMasks tm, um, bm;
    note_stage(tm, 1, true, false, false);
    note_stage(um, 1, false, false, true);
    note_stage(bm, 6, false, false, false, false, true);
    const uint64_t* t0 = g0.tex;
    const uint64_t* s0 = g0.ssbo;
    const uint64_t* u0 = g0.ubo;
    CHECK(generations_match(tm, t0, t0, s0, s0, u0, u0, g0.bind, g0.bind, false));
    CHECK(generations_match(tm, t0, t0, s0, s0, u0, u0, g0.bind, g0.bind + 1, false));
    CHECK(!generations_match(tm, nullptr, t0, s0, s0, u0, u0, g0.bind, g0.bind, false));
    CHECK(!generations_match(tm, t0, nullptr, s0, s0, u0, u0, g0.bind, g0.bind, false));
    CHECK(!generations_match(tm, t0, t0, nullptr, s0, u0, u0, g0.bind, g0.bind, false));
    CHECK(!generations_match(tm, t0, t0, s0, nullptr, u0, u0, g0.bind, g0.bind, false));
    CHECK(!generations_match(um, t0, t0, s0, s0, nullptr, u0, g0.bind, g0.bind, false));
    CHECK(!generations_match(um, t0, t0, s0, s0, u0, nullptr, g0.bind, g0.bind, false));
    CHECK(generations_match(um, t0, t0, s0, s0, u0, nullptr, g0.bind, g0.bind, true));
    CHECK(!generations_match(bm, t0, t0, s0, s0, u0, u0, g0.bind, g0.bind + 1, false));
    CHECK(!generations_match(bm, t0, t0, s0, s0, u0, u0, g0.bind, g0.bind + 1, true));
}

TEST_CASE("unrelated generations do not block reuse") {
    const Generations g0 = gens();
    {
        Shader::Info info;
        info.image_buffer_descriptors.push_back(imagebuf(2));
        const StageMasks m = stage_masks(1, info);
        auto b = g0;
        for (int i = 0; i < 8; i++) {
            if (i != 1) b.tex[i]++;
            b.ssbo[i]++;
            b.ubo[i]++;
        }
        b.bind++;
        CHECK(match(m, g0, b, false));
        CHECK(!match(m, g0, [&] { auto c = g0; c.tex[1]++; return c; }(), false));
    }
    {
        Shader::Info info;
        info.storage_buffers_descriptors.push_back(storage(0));
        const StageMasks m = stage_masks(0, info);
        auto b = g0;
        for (int i = 0; i < 8; i++) {
            b.tex[i]++;
            if (i != 0) b.ssbo[i]++;
            b.ubo[i]++;
        }
        b.bind++;
        CHECK(match(m, g0, b, false));
        CHECK(!match(m, g0, [&] { auto c = g0; c.ssbo[0]++; return c; }(), false));
    }
    {
        // (direct UBO-only delta allows the uniform binding's generation to change, but not unrelated ones)
        Shader::Info info;
        info.constant_buffer_descriptors.push_back(cbuf(3));
        const StageMasks m = stage_masks(1, info);
        auto b = g0;
        for (int i = 0; i < 8; i++) {
            b.tex[i]++;
            b.ssbo[i]++;
            if (i != 1) b.ubo[i]++;
        }
        b.bind++;
        CHECK(match(m, g0, b, false));
        b.ubo[1]++;
        CHECK(!match(m, g0, b, false));
        CHECK(match(m, g0, b, true));
        auto b2 = g0;
        b2.bind++;
        CHECK(match(m, g0, b2, true));
        b2.tex[1]++;
        CHECK(match(m, g0, b2, true));   // (a direct UBO-only program has no tex/ssbo bank dependency)
    }
    {
        // (stage 6/7 c0 pointer-table dependencies are bind_gen alone when the ssbo generation is unchanged)
        Shader::Info info;
        info.storage_buffers_descriptors.push_back(storage(0, 0x880, 3));
        const StageMasks m = stage_masks(6, info);
        auto b = g0;
        for (int i = 0; i < 8; i++) {
            if (i != 6) {
                b.tex[i]++;
                b.ssbo[i]++;
                b.ubo[i]++;
            }
        }
        CHECK(match(m, g0, b, false));
        b.bind++;
        CHECK(!match(m, g0, b, false));
    }
}
