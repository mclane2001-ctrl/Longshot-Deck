// Bank-based dependency masks for descriptor reuse (vk_draw.cpp desc_stages_record/desc_stages_match and
// program_ubo_delta_safe). A kept descriptor set is only valid while every binding generation its program's
// descriptors read is unchanged; what bank a descriptor's handle or table address comes from decides which
// generation that is:
//   c0          the driver's NVN storage tables, built from s.ssbo (and stage 6/7's pointer table from s.bind_gen)
//   c1          the program's own constants: static for the same program
//   c2          the driver's texture, image and sampler banks, built from s.tex / s.samp / s.img (s.tex_gen)
//   c3..c18     the stage's uniform buffers (state_ubo_gen / ub_generation)
// Handle programs read their handles or storage table addresses through the same banks, so a descriptor that
// uses one depends on every bank its program reads; a malformed, truncated or out-of-range program is
// conservatively dependent on every generation of its stage.
#pragma once

#include <cstddef>
#include <cstdint>

#include "shader_recompiler/shader_info.h"

namespace mkwvk::desc_reuse {

struct StageMasks {
    uint8_t tex = 0;           // (c2 / texel, image and sampler banks: s.tex_gen)
    uint8_t ssbo = 0;          // (c0 storage tables: s.ssbo_gen)
    uint8_t ubo = 0;           // (c3..c18 uniform buffers: state_ubo_gen / ub_generation)
    uint8_t indirect_ubo = 0;  // (a handle or storage address read from c3..c18: the UBO delta cannot rebind it)
    uint8_t bind = 0;          // (stage 6/7 c0 pointer table: s.bind_gen)
};

inline void note_stage(StageMasks& masks, int stage, bool tex, bool ssbo, bool ubo, bool indirect_ubo = false, bool bind = false) {
    if (stage < 0 || stage >= 8) return;
    const uint8_t bit = (uint8_t)(1u << stage);
    if (tex) masks.tex |= bit;
    if (ssbo) masks.ssbo |= bit;
    if (ubo) masks.ubo |= bit;
    if (indirect_ubo) masks.indirect_ubo |= bit;
    if (bind) masks.bind |= bit;
}

/// Every generation of the stage: what an unknown bank or a malformed handle program depends on.
inline void note_all(StageMasks& masks, int stage) { note_stage(masks, stage, true, true, true, true, true); }

inline void add_masks(StageMasks& to, const StageMasks& from) {
    to.tex |= from.tex;
    to.ssbo |= from.ssbo;
    to.ubo |= from.ubo;
    to.indirect_ubo |= from.indirect_ubo;
    to.bind |= from.bind;
}

/// One constant bank word's dependencies. direct: the word is a uniform buffer descriptor (its content the UBO
/// delta refreshes); otherwise it is a handle or storage table address read out of a uniform buffer.
inline void note_bank(StageMasks& masks, int stage, uint64_t bank, bool direct) {
    if (stage < 0 || stage >= 8) return;
    if (bank == 1) return;   // (c1 is the program's own constants: the same program keeps the same words)
    if (bank == 0) {
        note_stage(masks, stage, false, true, false, false, stage == 6 || stage == 7);
        return;
    }
    if (bank == 2) {
        note_stage(masks, stage, true, false, false);
        return;
    }
    if (bank >= 3 && bank < 3 + 16) {   // (c3..c18: state_cbuf_word's uniform bank range)
        note_stage(masks, stage, false, false, true, !direct);
        return;
    }
    note_all(masks, stage);   // (an unsupported bank: depend on everything rather than miss a read)
}

/// The banks a handle program reads. The program is a stack machine over u32 words (EvaluateHandleProgram):
/// every operand is checked and the stack must end with one value, or every generation of the stage is noted.
inline void note_handle_program(StageMasks& masks, int stage, const Shader::Info& info, uint32_t program) {
    if (stage < 0 || stage >= 8) return;
    if (program >= info.handle_programs.size()) {
        note_all(masks, stage);
        return;
    }
    const std::vector<uint32_t>& code = info.handle_programs[program];
    using Op = Shader::HandleOp;
    size_t depth = 0;
    bool ok = true;
    const auto pop = [&]() -> bool {
        if (depth == 0) return false;
        --depth;
        return true;
    };
    const auto push = [&]() -> bool {
        if (depth >= 64) return false;   // (EvaluateHandleProgram's stack holds 64 values)
        ++depth;
        return true;
    };
    for (size_t pc = 0; pc < code.size() && ok;) {
        const Op op = static_cast<Op>(code[pc++]);
        const auto need = [&](size_t n) -> bool {
            if (n > code.size() - pc) return false;
            return true;
        };
        switch (op) {
        case Op::Immediate:
            if (!need(1)) { ok = false; break; }
            ++pc;
            ok = push();
            break;
        case Op::Cbuf: {
            if (!need(2)) { ok = false; break; }
            const uint64_t index = code[pc];
            pc += 2;   // (index, offset)
            note_bank(masks, stage, index, false);
            ok = push();
            break;
        }
        case Op::CbufDynamic: {
            if (!need(1)) { ok = false; break; }
            const uint64_t index = code[pc++];
            note_bank(masks, stage, index, false);
            ok = pop() && push();
            break;
        }
        case Op::Storage: {
            if (!need(1)) { ok = false; break; }
            const uint32_t binding = code[pc++];
            if (binding >= info.storage_buffers_descriptors.size()) {
                ok = false;
                break;
            }
            note_bank(masks, stage, info.storage_buffers_descriptors[binding].cbuf_index, false);
            ok = pop() && push();
            break;
        }
        case Op::Add: case Op::Sub: case Op::Mul: case Op::And: case Op::Or: case Op::Xor:
        case Op::Shl: case Op::Shr: case Op::Sar:
        case Op::UMin: case Op::UMax: case Op::SMin: case Op::SMax:
        case Op::SLt: case Op::SLe: case Op::SGt: case Op::SGe:
        case Op::ULt: case Op::ULe: case Op::UGt: case Op::UGe:
        case Op::Eq: case Op::Ne: case Op::LAnd: case Op::LOr: case Op::LXor:
            ok = pop() && pop() && push();
            break;
        case Op::Neg: case Op::Not: case Op::LNot:
            ok = pop() && push();
            break;
        case Op::Select:
            ok = pop() && pop() && pop() && push();
            break;
        case Op::Tee:
            if (!need(1)) { ok = false; break; }
            ++pc;
            ok = pop() && push();   // (keeps the top value; an empty stack has nothing to keep)
            break;
        case Op::Load:
            if (!need(1)) { ok = false; break; }
            ++pc;
            ok = push();
            break;
        case Op::Index:
            ok = push();
            break;
        default:
            ok = false;
            break;
        }
    }
    if (!ok || depth != 1) note_all(masks, stage);
}

/// Every generation the stage's descriptors read. The stage's own table reads go through the same driver bank
/// paths as handle programs, so each descriptor list notes its bank (and secondary bank, when it has one).
inline StageMasks stage_masks(int stage, const Shader::Info& info) {
    StageMasks masks;
    if (stage < 0 || stage >= 8) return masks;
    if (stage == 5) {   // (compute never reuses a graphics descriptor set; keep the bit anyway)
        note_all(masks, stage);
        return masks;
    }
    for (const auto& d : info.constant_buffer_descriptors) {
        for (uint32_t k = 0; k < d.count; k++) note_bank(masks, stage, (uint64_t)d.index + k, true);
    }
    for (const auto& d : info.storage_buffers_descriptors) {
        if (!d.count) continue;
        note_bank(masks, stage, d.cbuf_index, false);
    }
    for (const auto& d : info.texture_descriptors) {
        if (!d.count) continue;
        if (d.handle_program != ~0U) {
            note_handle_program(masks, stage, info, d.handle_program);
            continue;
        }
        note_bank(masks, stage, d.cbuf_index, false);
        if (d.has_secondary) note_bank(masks, stage, d.secondary_cbuf_index, false);
    }
    for (const auto& d : info.image_descriptors) {
        if (!d.count) continue;
        if (d.handle_program != ~0U) note_handle_program(masks, stage, info, d.handle_program);
        else note_bank(masks, stage, d.cbuf_index, false);
    }
    for (const auto& d : info.texture_buffer_descriptors) {
        if (!d.count) continue;
        if (d.handle_program != ~0U) {
            note_handle_program(masks, stage, info, d.handle_program);
            continue;
        }
        note_bank(masks, stage, d.cbuf_index, false);
        if (d.has_secondary) note_bank(masks, stage, d.secondary_cbuf_index, false);
    }
    for (const auto& d : info.image_buffer_descriptors) {
        if (!d.count) continue;
        if (d.handle_program != ~0U) note_handle_program(masks, stage, info, d.handle_program);
        else note_bank(masks, stage, d.cbuf_index, false);
    }
    return masks;
}

/// Whether a kept build's generations still satisfy the masks. Stage 5 is never reused. allow_ubo_diff is the
/// direct UBO-only delta: it skips the direct uniform buffer generations, but an indirect read from a uniform
/// buffer (a handle or storage table address) or a stage 6/7 pointer-table binding still rejects it.
inline bool generations_match(const StageMasks& masks, const uint64_t* tex_before, const uint64_t* tex_now,
                              const uint64_t* ssbo_before, const uint64_t* ssbo_now, const uint64_t* ubo_before,
                              const uint64_t* ubo_now, uint64_t bind_before, uint64_t bind_now, bool allow_ubo_diff) {
    if (!tex_before || !tex_now || !ssbo_before || !ssbo_now) return false;
    if (!allow_ubo_diff && (!ubo_before || !ubo_now)) return false;
    if (allow_ubo_diff && masks.indirect_ubo) return false;
    if ((masks.tex | masks.ssbo | masks.ubo | masks.indirect_ubo | masks.bind) & (uint8_t)(1u << 5)) return false;
    for (int stage = 0; stage < 8; stage++) {
        const uint8_t bit = (uint8_t)(1u << stage);
        if ((masks.tex & bit) && tex_before[stage] != tex_now[stage]) return false;
        if ((masks.ssbo & bit) && ssbo_before[stage] != ssbo_now[stage]) return false;
        if (!allow_ubo_diff && (masks.ubo & bit) && ubo_before[stage] != ubo_now[stage]) return false;
    }
    if (masks.bind && bind_before != bind_now) return false;
    return true;
}

}   // namespace mkwvk::desc_reuse
