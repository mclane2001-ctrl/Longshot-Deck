// The binding-operation generations of the replay state ops (vk_replay.cpp apply_state, cut with its payload
// readers) and the descriptor reuse decisions they move (gpu/vk/desc_reuse.h): bind operations bump only their own
// bank's generation for their own stage, unchanged rebinds leave it, and unrelated generation changes keep reuse.
#include "check.h"
#include "std_all.h"
#include <cstddef>
#include "gpu/vk/desc_reuse.h"
#include "gpu/vk/vk_state.h"
using namespace mkwvk;

[[maybe_unused]] static void logf(const char*, ...) {}
[[maybe_unused]] static bool env_on(const char*) { return false; }
[[maybe_unused]] static bool dump_on() { return false; }
[[maybe_unused]] static int dump_seq() { return 0; }
[[maybe_unused]] static void log_stage_bind(uint32_t, int) {}
struct CondNote {
    int64_t present;
    uint64_t addr, x, y;
    int mode;
    bool on;
};
[[maybe_unused]] static CondNote cond_ring[1 << 15];
[[maybe_unused]] static uint32_t cond_ring_at = 0;
[[maybe_unused]] static int64_t presents_now = 0;
struct Host {
    bool gpu_read(uint64_t, void*, uint64_t) { return true; }
};
[[maybe_unused]] Host host_object;
[[maybe_unused]] Host* host = &host_object;
[[maybe_unused]] static void note_rebound(const nvn_prog&) {}

#include "cut/desc_reuse_apply_payload.inc"
#include "cut/desc_reuse_apply_state.inc"

namespace {

template <class T>
std::vector<uint8_t> bytes_of(const T& v) {
    std::vector<uint8_t> b(sizeof v, 0);
    std::memcpy(b.data(), &v, sizeof v);
    return b;
}

bool apply(NvnState& s, uint32_t op, const std::vector<uint8_t>& b, uint64_t* gens) {
    return apply_state<false>(s, op, b.data(), (uint32_t)b.size(), [&] { return gens; }, [](uint64_t, uint64_t&) {});
}

std::vector<uint8_t> handles_bytes(int32_t stage, int32_t first, int32_t n, std::initializer_list<uint64_t> hs) {
    nvn_p_bind_handles p{};
    p.stage = stage, p.first = first, p.n = n;
    int i = 0;
    for (uint64_t h : hs) p.h[i++] = h;
    return bytes_of(p);
}

Shader::Info stage_info_texture(uint32_t bank) {
    Shader::Info info;
    Shader::TextureDescriptor d{};
    d.cbuf_index = bank, d.cbuf_offset = 0x20, d.count = 1, d.size_shift = 3;
    info.texture_descriptors.push_back(d);
    return info;
}
Shader::Info stage_info_storage(uint32_t bank, uint32_t offset = 0x100, uint32_t count = 1) {
    Shader::Info info;
    info.storage_buffers_descriptors.push_back({bank, offset, count, false});
    return info;
}
Shader::Info stage_info_cbuf(uint32_t bank) {
    Shader::Info info;
    info.constant_buffer_descriptors.push_back({bank, 1});
    return info;
}

struct Snapshot {
    uint64_t tex[8], ssbo[8], ubo[8], bind;
};
Snapshot take(const NvnState& s, const uint64_t* u) {
    Snapshot x{};
    for (int i = 0; i < 8; i++) x.tex[i] = s.tex_gen[i], x.ssbo[i] = s.ssbo_gen[i], x.ubo[i] = u[i];
    x.bind = s.bind_gen;
    return x;
}
bool kept(const mkwvk::desc_reuse::StageMasks& m, const Snapshot& before, const NvnState& s, const uint64_t* u,
          bool allow_ubo_diff = false) {
    return mkwvk::desc_reuse::generations_match(m, before.tex, s.tex_gen, before.ssbo, s.ssbo_gen, before.ubo, u, before.bind,
                                                s.bind_gen, allow_ubo_diff);
}

}   // namespace

TEST_CASE("binding ops bump their own bank's generation for their stage") {
    NvnState s{};
    uint64_t gens[8]{};
    // (uniform buffer: the stage's UBO generation, not the index's)
    nvn_p_bind_buf ub{2, 1, 0x1000, 0x100};
    CHECK(apply(s, NOP_BIND_UBO, bytes_of(ub), gens));
    CHECK(s.bind_gen == 1);
    CHECK(gens[2] == 1);
    CHECK(gens[1] == 0);
    CHECK(s.ssbo_gen[2] == 0);
    CHECK(s.tex_gen[2] == 0);
    CHECK(s.ubo[2][1].stage == 2);
    CHECK(s.ubo[2][1].index == 1);
    CHECK(s.ubo[2][1].addr == 0x1000);
    CHECK(s.ubo[2][1].size == 0x100);
    CHECK(apply(s, NOP_BIND_UBO, bytes_of(ub), gens));   // (same binding again: nothing moved)
    CHECK(s.bind_gen == 1);
    CHECK(gens[2] == 1);
    ub.addr = 0x2000;
    CHECK(apply(s, NOP_BIND_UBO, bytes_of(ub), gens));
    CHECK(s.bind_gen == 2);
    CHECK(gens[2] == 2);
    CHECK(s.ssbo_gen[2] == 0);
    // (storage buffer: the stage's ssbo generation, not the UBO generation)
    nvn_p_bind_buf sb{3, 2, 0x3000, 0x80};
    CHECK(apply(s, NOP_BIND_SSBO, bytes_of(sb), gens));
    CHECK(s.bind_gen == 3);
    CHECK(s.ssbo_gen[3] == 3);
    CHECK(gens[3] == 0);
    CHECK(s.ssbo_gen[2] == 0);
    CHECK(s.ssbo[3][2].addr == 0x3000);
    CHECK(apply(s, NOP_BIND_SSBO, bytes_of(sb), gens));
    CHECK(s.bind_gen == 3);
    CHECK(s.ssbo_gen[3] == 3);
    sb.size = 0x40;
    CHECK(apply(s, NOP_BIND_SSBO, bytes_of(sb), gens));
    CHECK(s.bind_gen == 4);
    CHECK(s.ssbo_gen[3] == 4);
    // (many buffers in one op: ubo vs ssbo choose their own generation; unchanged ranges do not bump)
    nvn_p_bind_bufs bufs{};
    bufs.ssbo = 0, bufs.stage = 4, bufs.first = 1, bufs.n = 2;
    bufs.r[0] = {0x4000, 0x40}, bufs.r[1] = {0x5000, 0x80};
    CHECK(apply(s, NOP_BIND_BUFS, bytes_of(bufs), gens));
    CHECK(s.bind_gen == 6);   // (each changed range bumps bind_gen: two ranges here)
    CHECK(gens[4] == 6);
    CHECK(s.ssbo_gen[4] == 0);
    CHECK(s.ubo[4][1].addr == 0x4000);
    CHECK(s.ubo[4][2].addr == 0x5000);
    CHECK(apply(s, NOP_BIND_BUFS, bytes_of(bufs), gens));
    CHECK(s.bind_gen == 6);
    CHECK(gens[4] == 6);
    bufs.r[1].address = 0x6000;
    CHECK(apply(s, NOP_BIND_BUFS, bytes_of(bufs), gens));
    CHECK(s.bind_gen == 7);
    CHECK(gens[4] == 7);
    bufs.ssbo = 1, bufs.stage = 4, bufs.first = 0, bufs.n = 1, bufs.r[0] = {0x7000, 0x20};
    const uint64_t g4b = gens[4];
    CHECK(g4b == 7);
    CHECK(apply(s, NOP_BIND_BUFS, bytes_of(bufs), gens));
    CHECK(s.bind_gen == 8);
    CHECK(s.ssbo_gen[4] == 8);
    CHECK(gens[4] == g4b);
    CHECK(s.ssbo[4][0].addr == 0x7000);
    CHECK(apply(s, NOP_BIND_BUFS, bytes_of(bufs), gens));
    CHECK(s.bind_gen == 8);
    CHECK(s.ssbo_gen[4] == 8);
}

TEST_CASE("handle bind operations move the stage's texture generation") {
    NvnState s{};
    uint64_t gens[8]{};
    const auto tex = handles_bytes(1, 0, 2, {0x11, 0x22});
    CHECK(apply(s, NOP_BIND_TEX, tex, gens));
    const uint64_t first = s.bind_gen;
    CHECK(first != 0);
    CHECK(s.tex_gen[1] == first);
    CHECK(s.tex_gen[0] == 0);
    CHECK(s.tex[1][0] == 0x11);
    CHECK(s.tex[1][1] == 0x22);
    CHECK(apply(s, NOP_BIND_TEX, tex, gens));
    CHECK(s.bind_gen == first);
    CHECK(s.tex_gen[1] == first);   // (same handles: no rebuild)
    CHECK(apply(s, NOP_BIND_TEX, handles_bytes(1, 0, 2, {0x11, 0x33}), gens));
    CHECK(s.bind_gen == first + 1);
    CHECK(s.tex_gen[1] == s.bind_gen);
    CHECK(s.tex_gen[0] == 0);
    CHECK(s.tex[1][1] == 0x33);
    // (samplers and images share the c2 bank and s.tex_gen)
    CHECK(apply(s, NOP_BIND_SAMP, handles_bytes(2, 1, 1, {0x44}), gens));
    CHECK(s.tex_gen[2] == s.bind_gen);
    CHECK(s.samp[2][1] == 0x44);
    CHECK(s.tex_gen[1] == first + 1);
    const uint64_t after_samp = s.bind_gen;
    CHECK(apply(s, NOP_BIND_SAMP, handles_bytes(2, 1, 1, {0x44}), gens));
    CHECK(s.bind_gen == after_samp);
    CHECK(s.tex_gen[2] == after_samp);
    CHECK(apply(s, NOP_BIND_IMG, handles_bytes(3, 0, 1, {0x55}), gens));
    CHECK(s.tex_gen[3] == s.bind_gen);
    CHECK(s.img[3][0] == 0x55);
    CHECK(s.tex_gen[2] == after_samp);
    const uint64_t after_img = s.bind_gen;
    CHECK(apply(s, NOP_BIND_IMG, handles_bytes(3, 0, 1, {0x55}), gens));
    CHECK(s.bind_gen == after_img);
    CHECK(s.tex_gen[3] == after_img);
    CHECK(apply(s, NOP_BIND_IMG, handles_bytes(3, 0, 1, {0x66}), gens));
    CHECK(s.bind_gen == after_img + 1);
    CHECK(s.tex_gen[3] == s.bind_gen);
}

TEST_CASE("pool, push-constant and program ops move bind_gen and their own generations") {
    NvnState s{};
    uint64_t gens[8]{};
    const uint64_t ubo_before = 0;
    // (SET_TEX_POOL / SET_SAMP_POOL invalidate every stage's texture generation)
    const std::vector<uint8_t> empty;
    CHECK(apply(s, NOP_SET_TEX_POOL, empty, gens));
    CHECK(s.bind_gen == 1);
    for (int i = 0; i < 8; i++) {
        CHECK(s.tex_gen[i] == 1);
        CHECK(s.ssbo_gen[i] == 0);
        CHECK(gens[i] == ubo_before);
    }
    CHECK(apply(s, NOP_SET_SAMP_POOL, empty, gens));
    CHECK(s.bind_gen == 2);
    for (int i = 0; i < 8; i++) CHECK(s.tex_gen[i] == 2);
    // (PUSH_CONST moves s.bind_gen, not the stage generations; identical data does not move it)
    std::vector<uint8_t> push(8 + 4, 0);
    const uint32_t v = 0x12345678;
    nvn_p_push_const ph{0, 4};
    std::memcpy(push.data(), &ph, sizeof ph);
    std::memcpy(push.data() + sizeof ph, &v, 4);
    CHECK(apply(s, NOP_PUSH_CONST, push, gens));
    CHECK(s.bind_gen == 3);
    CHECK(s.cs_push_n == 4);
    CHECK(std::memcmp(s.cs_push, &v, 4) == 0);
    for (int i = 0; i < 8; i++) {
        CHECK(s.tex_gen[i] == 2);
        CHECK(s.ssbo_gen[i] == 0);
        CHECK(gens[i] == 0);
    }
    CHECK(apply(s, NOP_PUSH_CONST, push, gens));
    CHECK(s.bind_gen == 3);
    const uint32_t v2 = 0x87654321;
    std::memcpy(push.data() + sizeof ph, &v2, 4);
    CHECK(apply(s, NOP_PUSH_CONST, push, gens));
    CHECK(s.bind_gen == 4);
    // (BIND_PROGRAM moves s.bind_gen only when the program differs)
    nvn_prog a{}, b{};
    a.magic = 1, a.nstage = 1, a.serial = 11;
    b = a, b.serial = 22;
    nvn_p_bind_program pa{&a, 0}, pb{&b, 0};
    CHECK(apply(s, NOP_BIND_PROGRAM, bytes_of(pa), gens));
    CHECK(s.bind_gen == 5);
    CHECK(s.has_prog);
    CHECK(s.prog.serial == 11);
    CHECK(apply(s, NOP_BIND_PROGRAM, bytes_of(pa), gens));
    CHECK(s.bind_gen == 5);
    CHECK(apply(s, NOP_BIND_PROGRAM, bytes_of(pb), gens));
    CHECK(s.bind_gen == 6);
    CHECK(s.prog.serial == 22);
    for (int i = 0; i < 8; i++) {
        CHECK(s.tex_gen[i] == 2);
        CHECK(s.ssbo_gen[i] == 0);
        CHECK(gens[i] == 0);
    }
}

TEST_CASE("binding operations move only the reuse masks that read their generation") {
    NvnState s{};
    uint64_t gens[8]{};
    // (the baseline: one texture bind on stage 1, one UBO bind on stage 1, one SSBO bind on stage 0)
    CHECK(apply(s, NOP_BIND_TEX, handles_bytes(1, 0, 1, {0xAA}), gens));
    CHECK(apply(s, NOP_BIND_UBO, bytes_of(nvn_p_bind_buf{1, 0, 0x100, 0x100}), gens));
    CHECK(apply(s, NOP_BIND_SSBO, bytes_of(nvn_p_bind_buf{0, 0, 0x200, 0x40}), gens));
    const mkwvk::desc_reuse::StageMasks tex_stage1 =
        mkwvk::desc_reuse::stage_masks(1, stage_info_texture(2));
    const mkwvk::desc_reuse::StageMasks c0_stage0 =
        mkwvk::desc_reuse::stage_masks(0, stage_info_storage(0));
    const mkwvk::desc_reuse::StageMasks c0_stage6 =
        mkwvk::desc_reuse::stage_masks(6, stage_info_storage(0, 0x880, 3));
    const mkwvk::desc_reuse::StageMasks ubo_stage1 =
        mkwvk::desc_reuse::stage_masks(1, stage_info_cbuf(3));

    auto snap = take(s, gens);
    auto reset = [&] { snap = take(s, gens); };

    // (a UBO bind on another stage: the c2 program on stage 1 still reuses; c0 stage 6's pointer table moved with bind_gen)
    CHECK(apply(s, NOP_BIND_UBO, bytes_of(nvn_p_bind_buf{2, 1, 0x300, 0x80}), gens));
    CHECK(kept(tex_stage1, snap, s, gens));
    CHECK(kept(c0_stage0, snap, s, gens));
    CHECK(kept(ubo_stage1, snap, s, gens));
    CHECK(!kept(c0_stage6, snap, s, gens));
    // (a UBO bind on stage 1: direct UBO reuse is rejected, the delta allowed; the c2 texture program is untouched)
    reset();
    CHECK(apply(s, NOP_BIND_UBO, bytes_of(nvn_p_bind_buf{1, 0, 0x400, 0x100}), gens));
    CHECK(kept(tex_stage1, snap, s, gens));
    CHECK(!kept(ubo_stage1, snap, s, gens, false));
    CHECK(kept(ubo_stage1, snap, s, gens, true));   // (the direct UBO delta: content is checked by ub_generation elsewhere)
    CHECK(kept(c0_stage0, snap, s, gens));
    CHECK(!kept(c0_stage6, snap, s, gens));
    // (an SSBO bind on stage 0: c0 stage 0 is invalidated, the stage 1 UBO and c2 programs stay reused)
    reset();
    CHECK(apply(s, NOP_BIND_SSBO, bytes_of(nvn_p_bind_buf{0, 0, 0x500, 0x80}), gens));
    CHECK(!kept(c0_stage0, snap, s, gens));
    CHECK(kept(tex_stage1, snap, s, gens));
    CHECK(kept(ubo_stage1, snap, s, gens, false));
    CHECK(!kept(c0_stage6, snap, s, gens));
    // (an SSBO bind on stage 1: stage 0's c0 and stage 1's c2/UBO programs are untouched)
    reset();
    CHECK(apply(s, NOP_BIND_SSBO, bytes_of(nvn_p_bind_buf{1, 1, 0x600, 0x80}), gens));
    CHECK(kept(c0_stage0, snap, s, gens));
    CHECK(kept(tex_stage1, snap, s, gens));
    CHECK(kept(ubo_stage1, snap, s, gens, false));
    // (a texture bind on stage 1: the c2 program on stage 1 is invalidated, c0 stage 0 stays reused)
    reset();
    CHECK(apply(s, NOP_BIND_TEX, handles_bytes(1, 0, 1, {0xBB}), gens));
    CHECK(!kept(tex_stage1, snap, s, gens));
    CHECK(kept(c0_stage0, snap, s, gens));
    CHECK(kept(ubo_stage1, snap, s, gens, false));
    // (a texture bind on stage 0: the stage 1 c2 program is untouched)
    reset();
    CHECK(apply(s, NOP_BIND_TEX, handles_bytes(0, 0, 1, {0xCC}), gens));
    CHECK(kept(tex_stage1, snap, s, gens));
    CHECK(kept(c0_stage0, snap, s, gens));
    // (a sampler and an image bind on stage 1: the c2 program reads the same texture bank)
    reset();
    CHECK(apply(s, NOP_BIND_SAMP, handles_bytes(1, 0, 1, {0xDD}), gens));
    CHECK(!kept(tex_stage1, snap, s, gens));
    CHECK(kept(c0_stage0, snap, s, gens));
    reset();
    CHECK(apply(s, NOP_BIND_IMG, handles_bytes(1, 0, 1, {0xEE}), gens));
    CHECK(!kept(tex_stage1, snap, s, gens));
    CHECK(kept(c0_stage0, snap, s, gens));
    // (SET_TEX_POOL moves every stage's texture generation: c2 stage 1 is invalidated)
    reset();
    CHECK(apply(s, NOP_SET_TEX_POOL, {}, gens));
    CHECK(!kept(tex_stage1, snap, s, gens));
    CHECK(kept(c0_stage0, snap, s, gens));
    CHECK(kept(ubo_stage1, snap, s, gens, false));
    // (a program bind moves bind_gen only: c0 stage 6 invalidated, c0 stage 0 and direct UBO stay reused)
    reset();
    nvn_prog prg{};
    prg.magic = 1, prg.nstage = 1, prg.serial = 99;
    CHECK(apply(s, NOP_BIND_PROGRAM, bytes_of(nvn_p_bind_program{&prg, 0}), gens));
    CHECK(!kept(c0_stage6, snap, s, gens));
    CHECK(kept(c0_stage0, snap, s, gens));
    CHECK(kept(ubo_stage1, snap, s, gens, false));
    CHECK(kept(tex_stage1, snap, s, gens));
    // (push constants move bind_gen only: c0 stage 6 invalidated, c0 stage 0 stays reused)
    reset();
    const uint32_t pv = 1;
    std::vector<uint8_t> pb(8 + 4, 0);
    nvn_p_push_const pch{0, 4};
    std::memcpy(pb.data(), &pch, sizeof pch);
    std::memcpy(pb.data() + sizeof pch, &pv, 4);
    CHECK(apply(s, NOP_PUSH_CONST, pb, gens));
    CHECK(!kept(c0_stage6, snap, s, gens));
    CHECK(kept(c0_stage0, snap, s, gens));
    // (BIND_BUFS moves bind_gen, so the stage 6 pointer table is invalidated too)
    reset();
    nvn_p_bind_bufs bufs{};
    bufs.ssbo = 0, bufs.stage = 2, bufs.first = 0, bufs.n = 1, bufs.r[0] = {0x900, 0x40};
    CHECK(apply(s, NOP_BIND_BUFS, bytes_of(bufs), gens));
    CHECK(!kept(c0_stage6, snap, s, gens));
    CHECK(kept(c0_stage0, snap, s, gens));
}

TEST_CASE("an unknown state op is not applied") {
    NvnState s{};
    uint64_t gens[8]{};
    const std::vector<uint8_t> empty;
    CHECK(!apply(s, 9999, empty, gens));
    CHECK(s.bind_gen == 0);
}
