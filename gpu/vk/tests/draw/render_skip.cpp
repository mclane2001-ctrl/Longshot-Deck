#include "check.h"
#include "gpu/vk/render_skip.h"

using namespace mkwvk::render_skip;

TEST_CASE("all square D16-only targets are shadow maps, including character maps") {
    CHECK(shadow_map_target(0, true, 256, 256));
    CHECK(shadow_map_target(0, true, 3072, 3072));
    CHECK_FALSE(shadow_map_target(0, true, 0, 0));
    CHECK_FALSE(shadow_map_target(0, false, 1080, 1080));
    CHECK_FALSE(shadow_map_target(1, true, 1024, 1024));
    CHECK_FALSE(shadow_map_target(0, true, 1920, 1080));
}

TEST_CASE("only identified shadow-mask and flow-water programs match") {
    CHECK(shadow_mask_program(0x590952439f58fc96ull));
    CHECK(shadow_mask_program(0xd8180bd8c6ecc77bull));
    CHECK(shadow_mask_program(0x1e26755d8cb22dc8ull));
    CHECK(shadow_mask_program(0x99e9ef57bd48daa9ull));
    CHECK(shadow_mask_program(0x3427a1dbefd5e02cull));
    CHECK_FALSE(shadow_mask_program(0xffbbbce750243eb1ull));
    CHECK(flow_water_program(0xffbbbce750243eb1ull));
    CHECK(flow_water_program(0xf308ffc6713fa5eaull));
    CHECK_FALSE(flow_water_program(0x590952439f58fc96ull));
}

TEST_CASE("the screen mask combine is identified by its target and blend state") {
    CHECK(shadow_mask_draw(1, true, 0xe, 4));
    CHECK_FALSE(shadow_mask_draw(0, true, 1, 4));
    CHECK_FALSE(shadow_mask_draw(1, false, 1, 4));
    CHECK_FALSE(shadow_mask_draw(1, true, 1, 4));
    CHECK_FALSE(shadow_mask_draw(1, true, 1, 0));
}
