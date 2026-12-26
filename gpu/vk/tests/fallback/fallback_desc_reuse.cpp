// (RX_VK_FALLBACK_OVERLAP) The descriptors a batched fallback draw built, kept for its graphics replay (vk_draw.cpp, cut):
// the writes copied to outlive the next draw, restored with their pointers into the restored writer, and kept only while
// every generation the build read is unchanged.
#include "std_all.h"
#include "check.h"

using VkBuffer = uint64_t;
using VkSampler = uint64_t;
using VkImageView = uint64_t;
using VkBufferView = uint64_t;
enum VkDescriptorType : int {
    VK_DESCRIPTOR_TYPE_SAMPLER = 0,
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7,
    VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER = 1,
    VK_DESCRIPTOR_TYPE_STORAGE_IMAGE = 3,
    VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER = 4,
    VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER = 5,
};
struct VkDescriptorBufferInfo {
    VkBuffer buffer = 0;
    uint64_t offset = 0, range = 0;
};
struct VkDescriptorImageInfo {
    VkSampler sampler = 0;
    VkImageView imageView = 0;
    int imageLayout = 0;
};
struct VkWriteDescriptorSet {
    const void* pNext = nullptr;
    uint32_t dstBinding = 0, dstArrayElement = 0, descriptorCount = 0;
    VkDescriptorType descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    const VkDescriptorImageInfo* pImageInfo = nullptr;
    const VkDescriptorBufferInfo* pBufferInfo = nullptr;
    const VkBufferView* pTexelBufferView = nullptr;
};
struct Texture {
    uint32_t id = 0;
};
struct Program {};
struct DescWriter {
    struct DepthSample {
        Texture* tex;
        size_t img_index;
    };
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorBufferInfo> bufs;
    std::vector<VkDescriptorImageInfo> imgs;
    std::vector<VkBufferView> views;
    std::vector<DepthSample> depth_samples;
    const Program* prog = nullptr;
    uint64_t build_id = 0;
    bool ubo_delta_safe = false;
    bool unbindable_image = false;
    void reset() {
        writes.clear(), bufs.clear(), imgs.clear(), views.clear(), depth_samples.clear();
        prog = nullptr;
        build_id = 0;
        ubo_delta_safe = false;
        unbindable_image = false;
    }
};
static DescWriter g_dw;
DescWriter& dw() { return g_dw; }
std::vector<const Texture*>& draw_sampled() {
    static std::vector<const Texture*> v;
    return v;
}
std::vector<uint64_t>& desc_fp() {
    static std::vector<uint64_t> v;
    return v;
}
bool desc_fp_on = false, desc_fp_dummy = false;
uint64_t desc_samp_seen = 0, desc_destroy_seen = 0;
uint64_t g_reg = 1, g_ub = 2, g_dgen = 3, g_pgen = 4, g_samp = 5;
uint64_t g_slot_versions[8] = {0, 0, 0, 5, 6, 0, 0, 0};   // (slots 3 and 4 as fill_writer's handle record has them)
uint64_t registrations_generation() { return g_reg; }
uint64_t ub_generation() { return g_ub; }
uint64_t texture_destroy_generation() { return g_dgen; }
uint64_t texture_pack_generation() { return g_pgen; }
uint64_t sampler_registrations_generation() { return g_samp; }
uint32_t texture_slot_version(int slot) { return (uint32_t)g_slot_versions[slot]; }
#include "cut/fallback_desc_reuse.inc"

namespace {
Texture g_tex[4];
Texture* tex(uint32_t id) { return &g_tex[id]; }
void fill_writer(const Program& p) {
    DescWriter& wr = dw();
    wr.reset();
    wr.prog = &p;
    wr.build_id = 77;
    wr.depth_samples = {{tex(1), 3}};
    wr.bufs = {{10, 16, 64}, {11, 32, 128}};
    wr.imgs = {{100, 200, 0}, {101, 201, 1}};
    wr.views = {500};
    wr.writes.clear();
    VkWriteDescriptorSet buf;
    buf.dstBinding = 2, buf.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, buf.descriptorCount = 2;
    buf.pBufferInfo = wr.bufs.data();
    VkWriteDescriptorSet img;
    img.dstBinding = 5, img.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, img.descriptorCount = 2;
    img.pImageInfo = wr.imgs.data();
    VkWriteDescriptorSet view;
    view.dstBinding = 7, view.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, view.descriptorCount = 1;
    view.pTexelBufferView = wr.views.data();
    VkWriteDescriptorSet none;
    none.dstBinding = 9, none.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    wr.writes = {buf, img, view, none};
    draw_sampled() = {tex(2), tex(3)};
    desc_fp() = {(5ull << 20) | 3u, (6ull << 20) | 4u};
    desc_fp_on = true, desc_fp_dummy = false;
    desc_samp_seen = g_samp, desc_destroy_seen = g_dgen;
}
} // namespace

TEST_CASE("a batched draw's descriptors are saved, restored into dw() and still valid only while their generations stand") {
    const Program p;
    fill_writer(p);
    FallbackDescriptors d;
    CHECK(fallback_desc_save(d, p, g_reg, g_ub, g_dgen, g_pgen));
    CHECK(d.valid);
    CHECK(d.build_id == 77);
    CHECK((d.depth_samples.size() == 1 && d.depth_samples[0].tex == tex(1) && d.depth_samples[0].img_index == 3));
    CHECK((d.sampled.size() == 2 && d.sampled[0] == tex(2) && d.sampled[1] == tex(3)));
    CHECK(d.fp.size() == 2);
    // (the snapshot points at its own copies, not at dw()'s)
    CHECK(d.writes.size() == 4);
    CHECK(d.writes[0].pBufferInfo == d.bufs.data());
    CHECK(d.writes[1].pImageInfo == d.imgs.data());
    CHECK(d.writes[2].pTexelBufferView == d.views.data());
    CHECK((d.writes[3].pBufferInfo == nullptr && d.writes[3].pImageInfo == nullptr && d.writes[3].pTexelBufferView == nullptr));
    // (dw() rebuilt for another program: the snapshot keeps its copies)
    Program other;
    fill_writer(other);
    dw().reset();
    dw().writes.push_back({});
    CHECK(d.writes[0].pBufferInfo == d.bufs.data());
    CHECK(d.writes[0].pBufferInfo->buffer == 10);

    // (restored: dw() has the writes, pointing into its own copies, and the build's handle record)
    fallback_desc_restore(d, p);
    DescWriter& wr = dw();
    CHECK(wr.prog == &p);
    CHECK(wr.build_id == 77);
    CHECK(!wr.ubo_delta_safe);
    CHECK(wr.writes.size() == 4);
    CHECK((wr.bufs.size() == 2 && wr.imgs.size() == 2 && wr.views.size() == 1));
    CHECK(wr.writes[0].pBufferInfo == wr.bufs.data());
    CHECK(wr.writes[1].pImageInfo == wr.imgs.data());
    CHECK(wr.writes[2].pTexelBufferView == wr.views.data());
    CHECK((wr.writes[0].pBufferInfo[1].buffer == 11 && wr.writes[0].pBufferInfo[1].range == 128));
    CHECK((wr.writes[1].pImageInfo[1].imageView == 201 && wr.writes[1].pImageInfo[1].imageLayout == 1));
    CHECK((wr.writes[0].dstBinding == 2 && wr.writes[1].descriptorCount == 2));
    CHECK((wr.depth_samples.size() == 1 && wr.depth_samples[0].tex == tex(1)));
    CHECK(wr.unbindable_image == false);
    CHECK((draw_sampled().size() == 2 && draw_sampled()[1] == tex(3)));
    CHECK((desc_fp().size() == 2 && desc_fp_on && !desc_fp_dummy && desc_samp_seen == g_samp && desc_destroy_seen == g_dgen));

    // (kept while all the generations the build read are unchanged)
    CHECK(fallback_desc_kept(d, g_reg, g_ub, g_dgen, g_pgen));
    g_ub++;
    CHECK(!fallback_desc_kept(d, g_reg, g_ub, g_dgen, g_pgen));
    g_ub--;
    g_dgen++;
    CHECK(!fallback_desc_kept(d, g_reg, g_ub, g_dgen, g_pgen));
    g_dgen--;
    g_pgen++;
    CHECK(!fallback_desc_kept(d, g_reg, g_ub, g_dgen, g_pgen));
    g_pgen--;
    g_samp++;
    CHECK(!fallback_desc_kept(d, g_reg, g_ub, g_dgen, g_pgen));
    g_samp--;
    g_slot_versions[3] = 6;   // (slot 3 was recorded at version 5: registered anew)
    CHECK(!fallback_desc_kept(d, g_reg, g_ub, g_dgen, g_pgen));
    g_slot_versions[3] = 5;
    g_reg++;   // (a registration elsewhere: the sampled slots' versions stand)
    CHECK(fallback_desc_kept(d, g_reg, g_ub, g_dgen, g_pgen));
    // (a build that read a handle as 0: only a registration can make it resolve)
    d.fp_dummy = true;
    CHECK(!fallback_desc_kept(d, g_reg, g_ub, g_dgen, g_pgen));
    CHECK(fallback_desc_kept(d, g_reg - 1, g_ub, g_dgen, g_pgen));
    d.fp_dummy = false;
    g_reg--;
    // (an invalid snapshot is never kept)
    d.valid = false;
    CHECK(!fallback_desc_kept(d, g_reg, g_ub, g_dgen, g_pgen));
}

TEST_CASE("a snapshot without the handle record needs the registration generation, and a pNext write is not copied") {
    const Program p;
    fill_writer(p);
    desc_fp_on = false;   // (Descriptor reuse row off when the build was made)
    FallbackDescriptors d;
    CHECK(fallback_desc_save(d, p, g_reg, g_ub, g_dgen, g_pgen));
    CHECK(!d.fp_on);
    CHECK(fallback_desc_kept(d, g_reg, g_ub, g_dgen, g_pgen));
    g_reg++;
    CHECK(!fallback_desc_kept(d, g_reg, g_ub, g_dgen, g_pgen));
    g_reg--;

    fill_writer(p);
    dw().writes[0].pNext = &g_ub;   // (a pNext is not copied: the draw builds its descriptors again)
    FallbackDescriptors bad;
    CHECK(!fallback_desc_save(bad, p, g_reg, g_ub, g_dgen, g_pgen));
    CHECK(!bad.valid);
    CHECK(!fallback_desc_kept(bad, g_reg, g_ub, g_dgen, g_pgen));

    fill_writer(p);
    Program other;
    CHECK(!fallback_desc_save(bad, other, g_reg, g_ub, g_dgen, g_pgen));   // (dw()'s build is p's, not other's)
    CHECK(!bad.valid);
}
#include "fn_text.h"
