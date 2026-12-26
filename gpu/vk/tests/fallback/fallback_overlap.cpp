// The mesh fallback's batches (gpu/vk/fallback_overlap.h, RX_VK_FALLBACK_OVERLAP): the slices, their room and which
// draws take one; and the stride shift's wiring through the stages, the pushes and the batch's end.
#include "check.h"
#include "gpu/vk/fallback_overlap.h"
#include "std_all.h"
#include "source_text.h"

TEST_CASE("the compute fallback batches 8 draws, on Steam Deck too") {
    const std::string draw = read_repo_file("gpu/vk/vk_draw.cpp");
    CHECK(src_has(draw,
                  "!dev.mesh_shader && dev.mesh_fallback ? 8 : 0"));
}

TEST_CASE("a batched fallback draw keeps its descriptors for its graphics replay") {
    const std::string draw = read_repo_file("gpu/vk/vk_draw.cpp");
    CHECK(src_has(draw, "fallback_desc_save(kept, p, reg_gen, ub_gen, dgen, pgen);"));
    CHECK(src_has(draw, "fallback_desc_restore(fallback_descs()[replay_batch], p);"));
    CHECK(src_has(draw, "fallback_desc_kept(fallback_descs()[replay_batch], reg_gen, ub_gen, dgen, pgen)"));
    CHECK(src_has(draw, "if (batch_desc) ubo_delta = false;"));
    // (the batch's replay marks the member before draw() and clears it after)
    const size_t mark = draw.find("        fallback_replay = i;");
    const size_t call = draw.find("        draw(cmd, e.s, e.d);", mark);
    const size_t clear = draw.find("        fallback_replay = ~size_t{0};", call);
    CHECK((mark != std::string::npos && call != std::string::npos && clear != std::string::npos && mark < call && call < clear));
}

TEST_CASE("the batches' slices, their room and the draws that take one") {
    using namespace fallback_overlap;
    constexpr uint32_t kHeader = 8, kArea = 32u << 20;   // (emit_spirv.h MESH_FALLBACK_HEADER_WORDS, MESH_FALLBACK_RECORD_WORDS)
    // (the slices: a power of two, 2 to 16; none under 2)
    CHECK((slice_shift(0) == 0 && slice_shift(1) == 0));
    CHECK((slice_shift(2) == 1 && slice_shift(3) == 1 && slice_shift(4) == 2 && slice_shift(7) == 2 && slice_shift(8) == 3));
    CHECK((slice_shift(16) == 4 && slice_shift(17) == 4 && slice_shift(1000) == kMaxShift));
    for (uint32_t shift = 0; shift <= kMaxShift; shift++) {
        const uint64_t bytes = slice_bytes(kHeader, kArea, shift);
        // (each slice starts 16-byte aligned: the records' vector accesses promise it)
        CHECK(bytes % 16 == 0);
        // (2^shift slices fit the records buffer: the area and a header a slice, which vk_draw.cpp's 4096 bytes of room cover)
        CHECK((bytes << shift) <= (uint64_t)(kHeader + kArea) * 4 + 4096);
        for (uint32_t words = 1; words <= 64; words++) {
            // (a slice's records, as the stages lay them out (Soa: line l of record r at H + l * fit + r), never pass the slice:
            // the last word of the last line of the last record is within the area's words >> shift)
            const uint64_t fit = slice_fit(kArea, words, shift);
            CHECK(fit * words <= (uint64_t)(kArea >> shift));
            CHECK(kHeader * 4 + fit * words * 4 <= bytes);
        }
    }
    // (the bound: a task workgroup's threads each start at most one mesh workgroup; no task stage, the groups are mesh workgroups)
    CHECK(records_bound(true, 2, 32, 378) == 2ull * 32 * 378);
    CHECK(records_bound(false, 7, 32, 378) == 7ull * 378);
    CHECK((records_bound(true, -1, 32, 378) == 0 && records_bound(true, 3, 0, 10) == 30));
    // (Zora's River's plants: 2 task workgroups of 32 threads, 378 records a mesh workgroup at most, 24 words a record: a slice
    // of 16 holds them)
    CHECK(fits_slice(false, true, 2, 32, 378, 24, kArea, 4));
    // (an indirect draw never: its workgroups are the GPU's count)
    CHECK(!fits_slice(true, true, 2, 32, 378, 24, kArea, 1));
    // (a draw whose records may pass the slice: the floor grass's 433 tasks of 32)
    CHECK(!fits_slice(false, true, 433, 32, 378, 22, kArea, 3));
    // (at the edge: exactly a slice's records fit, one more does not)
    const uint64_t fit = slice_fit(kArea, 10, 3);
    CHECK(fits_slice(false, false, (int32_t)fit, 32, 1, 10, kArea, 3));
    CHECK(!fits_slice(false, false, (int32_t)fit + 1, 32, 1, 10, kArea, 3));
}
#include "fn_text.h"
