#include "check.h"
#include "gpu/vk/desc_reuse.h"

using namespace mkwvk::desc_reuse;

TEST_CASE("descriptor reuse checks only the resource generations that descriptor classes depend on") {
    StageMasks masks;
    note_stage(masks, 0, true, false, false);
    note_stage(masks, 1, false, true, true);

    uint64_t tex_before[8]{}, tex_now[8]{};
    uint64_t ssbo_before[8]{}, ssbo_now[8]{};
    uint64_t ubo_before[8]{}, ubo_now[8]{};
    CHECK(generations_match(masks, tex_before, tex_now, ssbo_before, ssbo_now, ubo_before, ubo_now, false));

    tex_now[1]++;
    ssbo_now[0]++;
    ubo_now[0]++;
    CHECK(generations_match(masks, tex_before, tex_now, ssbo_before, ssbo_now, ubo_before, ubo_now, false));

    ssbo_now[1]++;
    CHECK_FALSE(generations_match(masks, tex_before, tex_now, ssbo_before, ssbo_now, ubo_before, ubo_now, false));
    ssbo_now[1]--;
    ubo_now[1]++;
    CHECK_FALSE(generations_match(masks, tex_before, tex_now, ssbo_before, ssbo_now, ubo_before, ubo_now, false));
    CHECK(generations_match(masks, tex_before, tex_now, ssbo_before, ssbo_now, ubo_before, nullptr, true));

    tex_now[0]++;
    CHECK_FALSE(generations_match(masks, tex_before, tex_now, ssbo_before, ssbo_now, ubo_before, nullptr, true));
    CHECK_FALSE(generations_match(masks, tex_before, nullptr, ssbo_before, ssbo_now, ubo_before, ubo_now, false));
}
