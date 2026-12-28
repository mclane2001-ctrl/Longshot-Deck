// Real occlusion counts (RX_VK_OCC_QUERIES): vk_replay.cpp's query ring and vk_draw.cpp's OccGuard, cut, over a fake pool,
// command buffer and guest memory. A count not known for sure stays "visible" (4096): a wrong 0 hides an object in view.
// Covers the ring's numbering across queues, its harvest and resets, the slot's newest report, occlusion_copy's reads.
#include "check.h"
#include "std_all.h"
#include "src_rules.h"
#include <regex>
#ifndef _WIN32
#include <unistd.h>
#else
#include <windows.h>
#endif
#define EXPECT(x) CHECK_MESSAGE((x), #x)
typedef struct VkQueryPool_T* VkQueryPool;
typedef struct VkCommandBuffer_T* VkCommandBuffer;
typedef int VkResult;
typedef struct VkDevice_T* VkDevice;
typedef struct VkBuffer_T* VkBuffer;
typedef struct VmaAllocation_T* VmaAllocation;
#define VK_NULL_HANDLE nullptr
#define VK_SUCCESS 0
#define VK_NOT_READY 1
#define VK_QUERY_RESULT_64_BIT 1
#define VK_QUERY_RESULT_WITH_AVAILABILITY_BIT 4
#define VK_QUERY_CONTROL_PRECISE_BIT 1
#define VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS 5
#define VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU 2
void logf(const char*, ...) {}
void occ_list_log() {}
struct {
    VkDevice device = nullptr;
    bool occlusion_precise = true;
    struct { bool occ_copy = true; } policy;
} dev;
struct NvnState {
    bool render_enabled = true, raster_discard = false;
    uint64_t occ_next = 0, occ_first = 0, occ_limit = 0;
    bool occ_on = false, occ_overflow = false, occ_color = false;
    uint32_t occ_draws = 0;
    bool occ_batch = false;
    struct { uint32_t mask = 0; } chmask;   // (no colour written: the game's depth-only boxes)
};
struct DrawArgs {
    bool indirect = false, mesh = false;
    int groups[3] = {0, 1, 1};
    uint32_t first_task = 0;
    VkQueryPool occ_pool = VK_NULL_HANDLE;
    uint32_t occ_query = 0;
    uint64_t occ_number = 0;
    bool occ_join = false;
    mutable bool occ_issued = false, occ_deferred = false, occ_keep = false;
    NvnState* occ_origin = nullptr;
};
struct Q { uint64_t count = 0; bool avail = false; };
std::vector<Q> gpu(1 << 16);
std::map<uint64_t, uint64_t> guest;
uint64_t done_value = 0, rec_part_next = 0;
uint64_t completed() { return done_value; }
struct {
    void gpu_read(uint64_t a, void* d, size_t n) { uint64_t v = guest[a]; std::memcpy(d, &v, n); }
    uint64_t gpu_guest(uint64_t a) { return a; }
} host_obj, *host = &host_obj;
int guest_cpu_write(uint64_t a, const void* s, uint64_t n) { uint64_t v = 0; std::memcpy(&v, s, n); guest[a] = v; return 0; }
void memory_cpu_owned(uint64_t, uint64_t) {}
bool env_on(const char* n) { return std::getenv("LS_OCC_LOG_CHILD") && !std::strcmp(n, "RX_VK_OCC_LOG"); }
bool occ_queries_on() { return true; }
void occ_draw_counts(uint64_t out[3]);
int resets = 0, reads = 0;
std::vector<uint64_t> sent_in(1 << 16);   // (each query's submission value, 0: not taken since its reset)
void vkResetQueryPool(VkDevice, VkQueryPool, uint32_t first, uint32_t n) {
    resets++;
    for (uint32_t i = 0; i < n; i++) {
        if (sent_in[first + i] > done_value) {
            std::fprintf(stderr, "query %u reset while its submission %llu is not done (done %llu)\n", first + i,
                         (unsigned long long)sent_in[first + i], (unsigned long long)done_value);
            std::exit(1);
        }
        gpu[first + i] = {}, sent_in[first + i] = 0;
    }
}
void (*pool_read_hook)() = nullptr;
VkResult vkGetQueryPoolResults(VkDevice, VkQueryPool, uint32_t first, uint32_t n, size_t, void* data, uint64_t stride, int) {
    reads++;
    VkResult r = VK_SUCCESS;
    for (uint32_t i = 0; i < n; i++) {
        uint64_t* w = (uint64_t*)((char*)data + i * stride);
        w[1] = gpu[first + i].avail;
        if (gpu[first + i].avail) w[0] = gpu[first + i].count;
        else r = VK_NOT_READY;
    }
    if (pool_read_hook) {
        void (*const hook)() = pool_read_hook;
        pool_read_hook = nullptr;
        hook();
    }
    return r;
}
std::set<uint32_t> open_q, begun_q;
int begins = 0, ends = 0;
bool begun_twice = false;
std::map<uint32_t, uint64_t> drawn;
void vkCmdBeginQuery(VkCommandBuffer, VkQueryPool, uint32_t q, int) {
    begins++;
    if (begun_q.count(q)) begun_twice = true;
    begun_q.insert(q), open_q.insert(q), drawn[q] = 0;
}
void vkCmdEndQuery(VkCommandBuffer, VkQueryPool, uint32_t q) { ends++; open_q.erase(q); }
#define VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 1000314000
#define VK_STRUCTURE_TYPE_DEPENDENCY_INFO 1000314003
#define VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT 0x1000ull
#define VK_PIPELINE_STAGE_2_HOST_BIT 0x4000ull
#define VK_ACCESS_2_TRANSFER_WRITE_BIT 0x1000ull
#define VK_ACCESS_2_HOST_READ_BIT 0x2000ull
struct VkMemoryBarrier2 {
    int sType;
    const void* pNext = nullptr;
    uint64_t srcStageMask = 0, srcAccessMask = 0, dstStageMask = 0, dstAccessMask = 0;
};
struct VkDependencyInfo {
    int sType;
    const void* pNext = nullptr;
    int dependencyFlags = 0;
    uint32_t memoryBarrierCount = 0;
    const VkMemoryBarrier2* pMemoryBarriers = nullptr;
};
struct Copy { uint32_t first, n; };
std::vector<Copy> copies_recorded;
int copies = 0, host_barriers = 0;
void vkCmdCopyQueryPoolResults(VkCommandBuffer, VkQueryPool, uint32_t first, uint32_t n, VkBuffer, uint64_t offset, uint64_t stride,
                               int flags) {
    EXPECT(stride == 16 && offset == (uint64_t)first * 16 && first + n <= (1u << 16));
    EXPECT(flags == (VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));   // (no WAIT: a query never begun would hang it)
    copies++, copies_recorded.push_back({first, n});
}
void vkCmdPipelineBarrier2(VkCommandBuffer, const VkDependencyInfo* d) {
    EXPECT(d->memoryBarrierCount == 1 && d->pMemoryBarriers[0].dstStageMask == VK_PIPELINE_STAGE_2_HOST_BIT);
    host_barriers++;
}
std::vector<uint64_t> host_mem(2u << 16);
void gpu_copies() {
    for (const Copy& c : copies_recorded)
        for (uint32_t i = 0; i < c.n; i++) {
            if (gpu[c.first + i].avail) host_mem[2 * (c.first + i)] = gpu[c.first + i].count;
            host_mem[2 * (c.first + i) + 1] = gpu[c.first + i].avail;
        }
    copies_recorded.clear();
}
void occ_live_end();
void occ_live_close() { occ_live_end(); }
#include "cut/occ_ring.inc"
#include "cut/occ_guard.inc"
struct Program { bool fallback_task = false; } prog;
uint32_t task_batch = 0;
uint32_t fallback_task_groups(const Program&) { return task_batch; }
#define SKIP_HERE() return
enum Path { kDraws, kReturnsEarly, kVertexMissing, kReturnsBeforeGuard, kEndAfterDraw, kKeepFalse } path = kDraws;
bool batch_draws = false;   // (a draw with no after-draw guard leaves its query open for the next to join)
uint64_t samples_each = 0;
struct { int64_t batched = 0, batches = 0; } mesh_tally;   // (MeshCountDraws)
bool mesh_in_batch = false;
VkCommandBuffer replay_handoff_cmd(VkCommandBuffer c) { return c; }
void draw(VkCommandBuffer cmd, NvnState& s, const DrawArgs& d) {
    OccIssue occ_issue{s, d};
    if (!d.occ_join) occ_live_end();
    Program& p = prog;
    Program& plain = p;
    (void)s;
#include "cut/occ_batch.inc"
    if (path == kReturnsBeforeGuard) return;
    d.occ_keep = batch_draws && !d.mesh && (path == kDraws || path == kEndAfterDraw);   // (kKeepFalse: a capture or guard closes it)
    OccGuard occ(cmd, d);
    if (path == kVertexMissing) occ.drop(kOccVertexInput);
    if (path == kReturnsEarly) return;   // (a way out after the pass began: a missing sampler, a buffer not bound...)
    occ.issue();
    for (uint32_t q : open_q) drawn[q] += samples_each;   // (the draw command)
    if (path == kEndAfterDraw) occ.end();   // (a capture ends the pass after the game's draw)
}
VkCommandBuffer cmd = (VkCommandBuffer)1;
void gpu_runs() {
    for (uint32_t q : begun_q) gpu[q] = {drawn[q], true};
    begun_q.clear();
}
NvnState S;
uint64_t value = 10;   // (rec_cur_value)
void reset(NvnState& s = S) { occ_counter_reset(s, value); }
std::vector<uint32_t> draws(int n, NvnState& s = S) {
    std::vector<uint32_t> q;
    for (int i = 0; i < n; i++) {
        DrawArgs da;
        occ_take(s, da);
        if (da.occ_pool) q.push_back(da.occ_query), sent_in[da.occ_query] = value;
    }
    return q;
}
void report(uint64_t addr, uint64_t ts, NvnState& s = S) {
    const OccRun run = occ_close(s, true);
    guest[addr] = 4096, guest[addr + 8] = ts;   // (the replay's "visible", and its timestamp)
    occ_reported(run, addr, ts, false, value);
}
void ran(const std::vector<uint32_t>& q, std::vector<uint64_t> counts) {
    for (size_t i = 0; i < q.size(); i++) gpu[q[i]] = {counts[i], true};
}
uint64_t oldest_other(const NvnState& a, const NvnState& b) { return b.occ_on ? b.occ_first : UINT64_MAX; (void)a; }
void begin(NvnState& s, const NvnState& other) { occ_begin_buffer(s, value, oldest_other(s, other)); }

TEST_CASE("occlusion counts: summed once done, visible when not known for sure, one numbering, read from the copies") {
    occ_pool = (VkQueryPool)1;
    NvnState none;
    none.occ_on = false;
    begin(S, none);
    EXPECT(S.occ_limit == kOccBuffer);
    value = 10;
    reset();
    auto a = draws(3);
    EXPECT(a.size() == 3 && a[0] == 0 && a[2] == 2);
    report(0x100, 7);
    occ_collect();
    EXPECT(guest[0x100] == 4096 && occ_pending.size() == 1 && resets == 0);   // (not run: waits, nothing reset)
    ran({a[0], a[1]}, {0, 5});
    occ_collect();
    EXPECT(guest[0x100] == 4096 && occ_pending.size() == 1);   // (two of three ended: waits)
    ran({a[2]}, {0});
    occ_collect();
    EXPECT(guest[0x100] == 5 && occ_pending.empty());   // (written as soon as its queries are done...)
    EXPECT(gpu[0].avail && resets == 0 && occ_freeing.size() == 1);   // (... reset only once the submission is: not yet)
    occ_next_all = kOccPool - kOccBuffer + 1;   // (the ring's room counts them: a command buffer's worth past them is too much)
    EXPECT(!occ_room(UINT64_MAX));
    occ_next_all = S.occ_next;
    done_value = 10;
    occ_collect();
    EXPECT(!gpu[0].avail && !gpu[1].avail && resets == 1 && occ_freeing.empty());   // (the ring's queries reset once read and done)
    value = 11;
    reset();
    auto b = draws(2);
    report(0x200, 8);
    ran(b, {0, 0});
    done_value = 11;
    occ_collect();
    EXPECT(guest[0x200] == 0);
    value = 12;
    reset();
    auto c = draws(2);
    report(0x300, 9);
    gpu[c[0]] = {0, true};
    occ_collect();
    EXPECT(occ_pending.size() == 1);   // (the GPU not past it yet: waits)
    done_value = 12;
    occ_collect();
    EXPECT(guest[0x300] == 4096 && occ_pending.empty());
    value = 13;
    reset();
    auto d = draws(1);
    report(0x400, 20);
    guest[0x408] = 21;
    ran(d, {0});
    done_value = 13;
    occ_collect();
    EXPECT(guest[0x400] == 4096);
    value = 14;
    reset();
    auto e1 = draws(1);
    report(0x480, 30);
    reset();
    S.chmask.mask = 0xf;
    EXPECT(draws(1).empty() && S.occ_overflow);
    S.chmask.mask = 0;
    report(0x480, 30);
    ran(e1, {0});
    done_value = 14;
    occ_collect();
    EXPECT(guest[0x480] == 4096 && occ_pending.empty());
    reset();
    auto e2 = draws(1);
    report(0x4c0, 31);
    occ_slot_visible(0x4c0);
    EXPECT(guest[0x4c0] == 4096);
    guest[0x4c0] = 0;   // (even if something wrote the word since)
    occ_slot_visible(0x4c0);
    ran(e2, {0});
    occ_collect();
    EXPECT(guest[0x4c0] == 4096 && occ_pending.empty());
    {
        uint64_t other = 0x5010;
        while (&occ_slot(other) != &occ_slot(0x5000)) other += 0x10;
        reset();
        auto x1 = draws(1);
        report(0x5000, 33);
        reset();
        auto x2 = draws(1);
        report(other, 34);
        ran(x1, {0}), ran(x2, {0});
        occ_collect();
        EXPECT(guest[0x5000] == 4096 && guest[other] == 0 && occ_pending.empty());
    }
    value = 40;
    reset();
    auto v = draws(1);
    report(0x4e0, 32);
    EXPECT(occ_pending.back().value == 40);
    done_value = 39;   // (an earlier value done, as a present's)
    occ_collect();
    EXPECT(occ_pending.size() == 1 && guest[0x4e0] == 4096);
    done_value = 40;
    occ_collect();
    EXPECT(occ_pending.empty() && guest[0x4e0] == 4096);
    (void)v;
    value = 41;
    std::vector<std::vector<uint32_t>> runs;
    for (int i = 0; i < 40; i++) {
        reset();
        runs.push_back(draws(1 + i % 3));
        report(0x1000 + 16 * i, 100 + i);
        std::vector<uint64_t> k(runs.back().size(), 0);
        k[0] = i % 2;
        ran(runs.back(), k);
    }
    value = 42;
    reset();
    auto later = draws(1);
    report(0x800, 50);
    reset();
    auto after = draws(1);
    report(0x810, 51);
    ran(after, {0});
    reads = resets = 0;
    occ_collect();
    EXPECT(reads == 1 && resets == 0 && occ_pending.size() == 2 && occ_freeing.size() == 1);
    for (int i = 0; i < 40; i++) EXPECT(guest[0x1000 + 16 * i] == (uint64_t)(i % 2));
    EXPECT(guest[0x800] == 4096 && guest[0x810] == 4096);
    ran(later, {9});
    occ_collect();
    EXPECT(guest[0x800] == 9 && guest[0x810] == 0 && occ_pending.empty() && occ_freeing.size() == 2 && resets == 0);
    done_value = 41;   // (the first batch's submission done, the second's not: one reset, in order)
    occ_collect();
    EXPECT(resets == 1 && occ_freeing.size() == 1 && !gpu[runs[0][0]].avail && gpu[after[0]].avail);
    done_value = 42;
    occ_collect();
    EXPECT(resets == 2 && occ_freeing.empty() && !gpu[after[0]].avail);
    value = 43;
    reset();
    auto f = draws((int)kOccRun + 5);
    EXPECT(f.size() == kOccRun && S.occ_overflow);
    report(0x700, 40);
    std::vector<uint64_t> zeros(f.size(), 0);
    ran(f, zeros);
    done_value = 43;
    occ_collect();
    EXPECT(guest[0x700] == 4096 && occ_pending.empty() && !gpu[f[0]].avail);
    reset();
    auto box = draws(1);
    S.chmask.mask = 0xf;
    auto real = draws(1);
    S.chmask.mask = 0;
    EXPECT(box.size() == 1 && real.empty() && S.occ_overflow);
    EXPECT(draws(1).empty());   // (no more queries for a run already unknown)
    report(0x780, 41);
    ran(box, {0});
    occ_collect();
    EXPECT(guest[0x780] == 4096 && occ_pending.empty() && !gpu[box[0]].avail);
    value = 44;
    reset();
    auto g = draws(2);
    reset();
    EXPECT(occ_pending.empty() && occ_freeing.size() == 1 && occ_freeing.front().first == g[0] &&
           occ_freeing.front().n == 2 && occ_freeing.front().value == 44);
    ran(g, {1, 1});
    done_value = 44;
    occ_collect();
    EXPECT(occ_pending.empty() && occ_freeing.empty() && !gpu[g[0]].avail);
    occ_end_buffer(S);
    {
        NvnState A = S, B = S;
        occ_state_copied(B);
        std::set<uint32_t> in_use;
        auto take = [&](NvnState& s, int n) {
            auto q = draws(n, s);
            for (uint32_t x : q) { EXPECT(!in_use.count(x)); in_use.insert(x); }
            return q;
        };
        value = 50;
        begin(A, B);
        reset(A);
        auto qa = take(A, 3);
        report(0x2000, 60, A);
        occ_end_buffer(A);
        begin(B, A);
        reset(B);
        auto qb = take(B, 2);
        report(0x2010, 61, B);
        occ_end_buffer(B);
        EXPECT(qb[0] == qa[2] + 1);   // (B goes on from A's numbers: each queue counting for itself handed out A's again)
        begin(A, B);
        reset(A);
        auto qa2 = take(A, 2);
        occ_end_buffer(A);
        begin(B, A);
        EXPECT(B.occ_limit && B.occ_limit - B.occ_next == kOccBuffer);
        reset(B);
        auto qb2 = take(B, 2);
        report(0x2020, 62, B);
        occ_end_buffer(B);
        begin(A, B);
        EXPECT(A.occ_overflow && A.occ_first == A.occ_next);   // (split: its count would not be the game's)
        auto qa3 = take(A, 1);
        EXPECT(qa3.empty());
        report(0x2030, 63, A);
        occ_end_buffer(A);
        ran(qa, {0, 0, 0}), ran(qb, {0, 0}), ran(qa2, {0, 0}), ran(qb2, {4, 0});
        done_value = 50;
        for (int i = 0; i < 4; i++) occ_collect();   // (out of order: a gap ends a batch)
        EXPECT(occ_pending.empty());
        EXPECT(guest[0x2000] == 0 && guest[0x2010] == 0 && guest[0x2020] == 4 && guest[0x2030] == 4096);
        for (uint32_t x : in_use) EXPECT(!gpu[x].avail);   // (all freed)
        begin(A, B);
        reset(A);
        take(A, 1);
        NvnState C = A;
        occ_state_copied(C);
        EXPECT(!C.occ_on && C.occ_first == C.occ_next);
        occ_end_buffer(A);
        occ_pending.clear();
        occ_next_all = A.occ_first + kOccPool - kOccBuffer + 1;
        B.occ_on = false;
        begin(B, A);
        EXPECT(B.occ_limit == 0);   // (A's open run is the ring's tail: no room)
        A.occ_on = false;
        begin(B, A);
        EXPECT(B.occ_limit != 0);
        S = B;
        occ_end_buffer(S);
    }
    {
        occ_pending.clear();
        for (auto& q : gpu) q = {};
        S.occ_on = false, S.occ_overflow = false;
        begin(S, none);
        value = 60;
        auto one = [&](uint64_t addr, Path how, int groups = 0) {
            reset();
            DrawArgs da;
            da.groups[0] = groups;
            occ_take(S, da);
            EXPECT(da.occ_pool);
            sent_in[da.occ_query] = value;
            path = how;
            draw(cmd, S, da);
            report(addr, 70);
        };
        samples_each = 0;   // (every draw hidden: an empty query would read 0, as a hidden box does)
        one(0x3000, kDraws);
        one(0x3010, kReturnsEarly);
        one(0x3020, kVertexMissing);
        prog.fallback_task = true, task_batch = 2;
        one(0x3030, kDraws, 5);   // (5 task groups in batches of 2: three draws of the batch path)
        prog.fallback_task = false;
        EXPECT(!begun_twice && open_q.empty() && begins == ends && begins == 1);
        uint64_t nd[3];
        occ_draw_counts(nd);
        EXPECT(nd[0] == 1 && nd[1] == 1 && nd[2] == 1);
        gpu_runs();
        done_value = 60;
        occ_collect();
        EXPECT(occ_pending.empty());
        EXPECT(guest[0x3000] == 0);      // (drew, hidden)
        EXPECT(guest[0x3010] == 4096);   // (returned after the pass began: no query, not a 0)
        EXPECT(guest[0x3020] == 4096);   // (zero_buffer for a stream: its count means nothing)
        EXPECT(guest[0x3030] == 4096);   // (task batches: one query cannot be begun in each)
        samples_each = 3;
        one(0x3040, kDraws);
        gpu_runs();
        occ_collect();
        EXPECT(guest[0x3040] == 3);
        occ_end_buffer(S);
    }
    occ_pending.clear();
    S.occ_on = false;
    occ_next_all = kOccPool - 2;
    S.occ_next = 0;
    begin(S, none);
    EXPECT(S.occ_next == kOccPool - 2 && S.occ_limit);
    value = 61;
    reset();
    auto h = draws(4);
    EXPECT(h.size() == 4 && h[0] == kOccPool - 2 && h[3] == 1);
    report(0x900, 60);
    ran(h, {0, 0, 0, 2});
    done_value = 61;
    reads = resets = 0;
    occ_collect();
    EXPECT(guest[0x900] == 2 && reads == 2 && resets == 2 && !gpu[kOccPool - 1].avail && !gpu[1].avail);
    occ_end_buffer(S);
    begin(S, none);
    reset();
    const NvnState before = S;
    auto w = draws(4);
    EXPECT(w.size() == 4 && w[0] == before.occ_next % kOccPool);
    S = before;
    S.raster_discard = true;
    EXPECT(draws(2).empty() && S.occ_next == before.occ_next);
    S.raster_discard = false;
    S.occ_limit = 0;
    reset();
    EXPECT(!S.occ_on && draws(2).empty());
    occ_pending.clear();
    occ_pending.push_back({0, 0, 1000, 1, value, rec_part_next});
    occ_next_all = 1000 + kOccPool - kOccBuffer + 1;
    EXPECT(!occ_room(UINT64_MAX));
    occ_next_all = 1000 + kOccPool - kOccBuffer;
    EXPECT(occ_room(UINT64_MAX));
    occ_pending.clear();
    {
        for (auto& q : gpu) q = {};
        for (auto& v : sent_in) v = 0;
        occ_freeing.clear();
        S = NvnState{};
        occ_next_all = 0;
        occ_host = host_mem.data();
        occ_host_clear(0, kOccPool);
        begin(S, none);
        value = 70;
        reset();
        auto a = draws(3);
        report(0xA00, 80);
        EXPECT(occ_part_lo == a[0] && occ_part_hi == a[2] + 1u);   // (the queries the recording being made took)
        ran(a, {0, 2, 0});
        reads = 0;
        occ_collect();
        EXPECT(guest[0xA00] == 4096 && occ_pending.size() == 1 && reads == 0);   // (done, not copied yet: waits, no pool read)
        occ_copy_part(cmd);
        EXPECT(copies == 1 && host_barriers == 1 && occ_part_hi == 0 && occ_part_lo == UINT64_MAX);
        gpu_copies();
        occ_collect();
        EXPECT(guest[0xA00] == 2 && occ_pending.empty() && reads == 0);
        done_value = 70;
        occ_collect();   // (reset once the submission is done: their words read "not copied" again)
        EXPECT(!gpu[a[0]].avail && host_mem[2 * a[0]] == kOccUnread && host_mem[2 * a[0] + 1] == 0);
        value = 71;
        reset();
        auto b = draws(2);
        report(0xA10, 81);
        ran({b[0]}, {0});
        occ_copy_part(cmd);
        gpu_copies();
        ran({b[1]}, {0});
        occ_collect();
        EXPECT(guest[0xA10] == 4096 && occ_pending.size() == 1 && reads == 0);
        done_value = 71;
        occ_collect();
        EXPECT(guest[0xA10] == 0 && occ_pending.empty() && reads == 1);
        value = 72;
        reset();
        auto c = draws(1);
        report(0xA20, 82);
        occ_part_lo = UINT64_MAX, occ_part_hi = 0;
        ran(c, {7});
        reads = 0;
        occ_collect();
        EXPECT(guest[0xA20] == 4096 && occ_pending.size() == 1 && reads == 0);
        done_value = 72;
        occ_collect();
        EXPECT(guest[0xA20] == 7 && occ_pending.empty() && reads == 1);
        value = 73;
        reset();
        draws(1);
        report(0xA30, 83);
        occ_copy_part(cmd);
        gpu_copies();
        done_value = 73;
        occ_collect();
        EXPECT(guest[0xA30] == 4096 && occ_pending.empty());
        value = 74;
        reset();
        auto e = draws(1);
        report(0xA40, 84);
        ran(e, {0});
        host_mem[2 * e[0] + 1] = 1;
        reads = 0;
        occ_collect();
        EXPECT(guest[0xA40] == 4096 && occ_pending.size() == 1 && reads == 0);
        occ_copy_part(cmd);
        gpu_copies();
        occ_collect();
        EXPECT(guest[0xA40] == 0 && occ_pending.empty() && reads == 0);
        done_value = 74;
        occ_collect();
        occ_end_buffer(S);
        occ_next_all = kOccPool - 1;
        begin(S, none);
        value = 75;
        reset();
        auto w2 = draws(2);
        EXPECT(w2.size() == 2 && w2[0] == kOccPool - 1 && w2[1] == 0);
        report(0xA50, 85);
        copies = 0;
        occ_copy_part(cmd);
        EXPECT(copies == 2);
        ran(w2, {0, 3});
        gpu_copies();
        occ_collect();
        EXPECT(guest[0xA50] == 3 && occ_pending.empty() && reads == 0);
        done_value = 75;
        occ_collect();
        EXPECT(host_mem[2 * (kOccPool - 1)] == kOccUnread && host_mem[1] == 0);
        occ_host = nullptr;
        occ_end_buffer(S);
    }
}

TEST_CASE("occlusion collection skips reports that cannot write") {
    occ_pool = (VkQueryPool)1;
    auto fresh = [] {
        occ_pending.clear(), occ_freeing.clear();
        occ_next_all = 0, S = NvnState{}, value = 10, done_value = 0;
        occ_host = nullptr;
        resets = reads = 0;
        for (auto& q : gpu) q = {};
        for (auto& s : sent_in) s = 0;
        for (auto& e : occ_slots) e = {};
        occ_seq = 0, occ_st = {};
        guest.clear();
    };
    NvnState none;
    none.occ_on = false;
    fresh();
    value = 10;
    begin(S, none);
    {
        reset();
        auto a = draws(2);
        reset();   // (a reset with no report: its run is dead, addr 0)
        ran(a, {4, 5});
        reads = resets = 0;
        occ_collect();
        EXPECT(reads == 0 && occ_pending.empty() && occ_freeing.size() == 1 && resets == 0);
        EXPECT(occ_freeing.front().value == 10);
        done_value = 10;
        occ_collect();
        EXPECT(resets == 1 && occ_freeing.empty() && !gpu[a[0]].avail && !gpu[a[1]].avail);
    }
    fresh();
    value = 20;
    begin(S, none);
    {
        reset();
        auto a = draws(2);
        report(0x600, 50);
        occ_slot_visible(0x600);   // (reported into again: this report is superseded)
        ran(a, {0, 0});
        reads = resets = 0;
        occ_collect();
        EXPECT(reads == 0 && occ_pending.empty() && occ_freeing.size() == 1 && resets == 0);
        EXPECT(guest[0x600] == 4096);
        done_value = 20;
        occ_collect();
        EXPECT(resets == 1 && occ_freeing.empty());
    }
    fresh();
    value = 30;
    begin(S, none);
    {
        reset();
        auto a = draws(1);
        report(0x700, 60);
        guest[0x708] = 61;   // (the slot's timestamp moved on)
        ran(a, {0});
        reads = resets = 0;
        occ_collect();
        EXPECT(reads == 0 && occ_pending.empty() && occ_freeing.size() == 1 && resets == 0);
        EXPECT(guest[0x700] == 4096);
        done_value = 30;
        occ_collect();
        EXPECT(resets == 1 && occ_freeing.empty());
    }
    fresh();
    value = 40;
    begin(S, none);
    {
        reset();
        auto a = draws(1);
        report(0x800, 70);
        reset();
        auto b = draws(1);
        report(0x810, 71);
        occ_slot_visible(0x810);   // (the middle report is dead)
        reset();
        auto c = draws(1);
        report(0x820, 72);
        ran(a, {2}), ran(b, {0}), ran(c, {3});
        done_value = 0;
        reads = resets = 0;
        occ_collect();
        EXPECT(reads == 2);   // (the two live runs: one read each, the dead one skipped)
        EXPECT(guest[0x800] == 2 && guest[0x810] == 4096 && guest[0x820] == 3);   // (valid reports still written before done)
        EXPECT(occ_pending.empty() && occ_freeing.size() == 1 && resets == 0);
        done_value = 40;
        occ_collect();
        EXPECT(resets == 1 && occ_freeing.empty());
        EXPECT(!gpu[a[0]].avail && !gpu[b[0]].avail && !gpu[c[0]].avail);
    }
    fresh();
    value = 50;
    begin(S, none);
    {
        reset();
        auto a = draws(1);
        report(0x900, 80);
        guest[0x908] = 81;   // (dead at the front)
        reset();
        auto b = draws(1);
        report(0x910, 81);
        ran(a, {0}), ran(b, {4});
        done_value = 0;
        reads = resets = 0;
        occ_collect();
        EXPECT(reads == 1);
        EXPECT(guest[0x900] == 4096 && guest[0x910] == 4);   // (the live report behind it is written)
        EXPECT(occ_pending.empty() && occ_freeing.size() == 1 && resets == 0);
        done_value = 50;
        occ_collect();
        EXPECT(resets == 1 && occ_freeing.empty());
    }
}

TEST_CASE("a report that becomes stale while its results are collected is not written") {
    occ_pool = (VkQueryPool)1;
    auto fresh = [] {
        occ_pending.clear(), occ_freeing.clear();
        occ_next_all = 0, S = NvnState{}, value = 10, done_value = 0;
        occ_host = nullptr;
        resets = reads = 0;
        pool_read_hook = nullptr;
        for (auto& q : gpu) q = {};
        for (auto& s : sent_in) s = 0;
        for (auto& e : occ_slots) e = {};
        occ_seq = 0, occ_st = {};
        guest.clear();
    };
    NvnState none;
    none.occ_on = false;
    const auto run = [&](const char* what, void (*stale)()) {
        CAPTURE(what);
        fresh();
        value = 90;
        begin(S, none);
        reset();
        auto a = draws(1);
        report(0xD00, 200);
        reset();
        auto b = draws(2);
        report(0xD10, 201);
        ran(a, {3});
        ran(b, {4, 5});
        done_value = 0;
        reads = resets = 0;
        pool_read_hook = stale;
        occ_collect();
        EXPECT(pool_read_hook == nullptr);
        EXPECT(reads == 1);   // (both live reports' queries read together)
        EXPECT(guest[0xD00] == 3);   // (the first report stays live and writes)
        EXPECT(guest[0xD10] == 4096);   // (the stale report keeps its visible word)
        EXPECT(occ_pending.empty() && occ_freeing.size() == 1 && resets == 0);
        EXPECT(occ_freeing.front().first == a[0] && occ_freeing.front().n == 3 && occ_freeing.front().value == value);
        done_value = value;
        occ_collect();
        EXPECT(resets == 1 && occ_freeing.empty());
        EXPECT(!gpu[a[0]].avail && !gpu[b[0]].avail && !gpu[b[1]].avail);
    };
    run("timestamp moved", [] { guest[0xD10 + 8] = 202; });
    run("slot reported again", [] { occ_slot_visible(0xD10); });
    run("slot address evicted", [] { occ_slot(0xD10).addr = 0xE10; });
}

TEST_CASE("an occlusion run stops taking queries after a draw never begins") {
    occ_pool = (VkQueryPool)1;
    auto fresh = [] {
        occ_pending.clear(), occ_freeing.clear();
        occ_next_all = 0, S = NvnState{}, value = 10, done_value = 0;
        occ_host = nullptr;
        resets = reads = 0;
        begins = ends = 0;
        begun_twice = false, open_q.clear(), begun_q.clear(), drawn.clear();
        path = kDraws, batch_draws = false, samples_each = 0, prog.fallback_task = false, task_batch = 0;
        for (auto& q : gpu) q = {};
        for (auto& s : sent_in) s = 0;
        for (auto& e : occ_slots) e = {};
        occ_seq = 0, occ_st = {};
        guest.clear();
        uint64_t nd[3];
        occ_draw_counts(nd);
    };
    NvnState none;
    none.occ_on = false;
    fresh();
    value = 60;
    begin(S, none);
    {
        reset();
        DrawArgs d1;
        occ_take(S, d1);
        EXPECT(d1.occ_pool && d1.occ_number == 0);
        sent_in[d1.occ_query] = value;
        path = kDraws;
        draw(cmd, S, d1);
        EXPECT(!S.occ_overflow);   // (a draw that began and ended its query counts normally)
        DrawArgs d2;
        occ_take(S, d2);
        EXPECT(d2.occ_pool && d2.occ_number == 1);
        sent_in[d2.occ_query] = value;
        path = kReturnsBeforeGuard;
        draw(cmd, S, d2);   // (returns before drawing: its query never begins)
        EXPECT(S.occ_overflow);
        DrawArgs d3;
        occ_take(S, d3);
        EXPECT(!d3.occ_pool);   // (no more queries for this report)
        path = kDraws;
        report(0x3200, 90);
        gpu_runs();
        done_value = value;
        reads = resets = 0;
        occ_collect();
        EXPECT(occ_pending.empty());
        EXPECT(guest[0x3200] == 4096);   // (the unknown report stays visible)
        EXPECT(reads == 0 && resets == 1);
        EXPECT(!gpu[d1.occ_query].avail && !gpu[d2.occ_query].avail);
    }
    fresh();
    value = 70;
    begin(S, none);
    {
        reset();
        samples_each = 5;
        DrawArgs e1;
        occ_take(S, e1);
        sent_in[e1.occ_query] = value;
        draw(cmd, S, e1);
        DrawArgs e2;
        occ_take(S, e2);
        EXPECT(e2.occ_pool && e2.occ_number == e1.occ_number + 1);
        sent_in[e2.occ_query] = value;
        draw(cmd, S, e2);
        EXPECT(!S.occ_overflow);
        report(0x3210, 91);
        gpu_runs();
        done_value = value;
        occ_collect();
        EXPECT(guest[0x3210] == 10);   // (both started draws count: 5 + 5)
        EXPECT(occ_pending.empty());
    }
    fresh();
    value = 80;
    begin(S, none);
    {
        reset();
        prog.fallback_task = true, task_batch = 2;
        DrawArgs t;
        occ_take(S, t);
        EXPECT(t.occ_pool);
        sent_in[t.occ_query] = value;
        t.groups[0] = 5;
        draw(cmd, S, t);   // (the outer draw's query is dropped for its nested task batches)
        EXPECT(S.occ_overflow);
        DrawArgs t2;
        occ_take(S, t2);
        EXPECT(!t2.occ_pool);
        prog.fallback_task = false;
        path = kDraws;
        report(0x3220, 92);
        gpu_runs();
        done_value = value;
        reads = resets = 0;
        occ_collect();
        EXPECT(guest[0x3220] == 4096 && reads == 0 && resets == 1 && occ_pending.empty());
    }
    fresh();
    value = 85;
    begin(S, none);
    {
        reset();
        DrawArgs d;
        occ_take(S, d);
        EXPECT(d.occ_pool);
        d.occ_deferred = true;
        path = kReturnsBeforeGuard;
        draw(cmd, S, d);   // (a fallback batch keeps the query for its flush)
        EXPECT(!S.occ_overflow);
        d.occ_deferred = false;
        draw(cmd, S, d);   // (without the batch, its never-begun query dooms the run)
        EXPECT(S.occ_overflow);
    }
    fresh();
    value = 86;
    begin(S, none);
    {
        reset();
        DrawArgs d;
        occ_take(S, d);
        EXPECT(d.occ_pool && d.occ_origin == &S);
        NvnState O{};
        O.occ_on = true, O.occ_first = 0, O.occ_next = 1, O.occ_limit = kOccPool, O.occ_overflow = false;
        d.occ_origin = &O;
        path = kReturnsBeforeGuard;
        draw(cmd, S, d);
        EXPECT(S.occ_overflow && O.occ_overflow);   // (the nested batch's own state is marked too)
    }
}

TEST_CASE("occlusion ring room uses a cached tail") {
    occ_pool = (VkQueryPool)1;
    auto fresh = [] {
        occ_pending.clear(), occ_freeing.clear();
        occ_next_all = 0, S = NvnState{}, value = 10, done_value = 0;
        occ_host = nullptr, occ_tail_valid = false;
        resets = reads = 0;
        for (auto& q : gpu) q = {};
        for (auto& s : sent_in) s = 0;
        for (auto& e : occ_slots) e = {};
        occ_seq = 0, occ_st = {};
        guest.clear();
    };
    NvnState none;
    none.occ_on = false;
    fresh();
    value = 100;
    {
        NvnState A = S, B = S;
        begin(A, none);
        reset(A);
        auto qa = draws(3, A);
        occ_end_buffer(A);
        begin(B, A);
        reset(B);
        auto qb = draws(2, B);
        report(0xB10, 101, B);   // (first 3)
        occ_end_buffer(B);
        report(0xB00, 102, A);   // (first 0, pushed after 3: out of order)
        EXPECT(qa.size() == 3 && qb.size() == 2 && occ_pending.size() == 2);
        occ_next_all = kOccPool - kOccBuffer + 1;
        EXPECT(!occ_room(UINT64_MAX));   // (the tail is 0, not the front's 3)
        occ_pending_pop();   // (removes 3: the tail stays 0)
        EXPECT(!occ_room(UINT64_MAX));
        occ_pending_pop();   // (removes 0: the cache falls back to a fresh scan)
        EXPECT(occ_room(UINT64_MAX));
    }
    fresh();
    value = 110;
    begin(S, none);
    {
        reset();
        auto a = draws(2);
        report(0xB20, 103);
        ran(a, {1, 0});
        reset();
        auto b = draws(2);
        report(0xB30, 104);
        done_value = 0;
        occ_collect();   // (a ready, moved to freeing; b still on the GPU)
        EXPECT(occ_pending.size() == 1 && occ_freeing.size() == 1);
        EXPECT(occ_pending.front().first == 2 && occ_freeing.front().first == 0);
        occ_next_all = kOccPool - kOccBuffer + 1;
        EXPECT(!occ_room(UINT64_MAX));   // (the freeing entry's first 0 is the tail, not pending's 2)
        done_value = 110;
        reads = resets = 0;
        occ_collect();   // (a reset, b unknown and reset)
        EXPECT(guest[0xB20] == 1 && guest[0xB30] == 4096);
        EXPECT(occ_pending.empty() && occ_freeing.empty() && resets == 2);
        EXPECT(occ_room(UINT64_MAX));   // (nothing left: the cache re-scans)
    }
    fresh();
    value = 120;
    {
        occ_next_all = kOccPool - 2;
        begin(S, none);
        reset();
        auto w = draws(2);
        report(0xB50, 105);   // (first kOccPool - 2)
        EXPECT(w.size() == 2 && w[1] == kOccPool - 1);
        reset();
        auto w2 = draws(2);
        report(0xB60, 106);   // (first kOccPool: past the ring's end)
        EXPECT(w2.size() == 2 && w2[0] == 0 && occ_pending.back().first == kOccPool);
        occ_next_all = kOccPool + kOccPool - kOccBuffer;
        EXPECT(!occ_room(UINT64_MAX));   // (min is kOccPool - 2, across the wrap; not kOccPool)
        ran(w, {0, 0}), ran(w2, {0, 0});
        done_value = 120;
        reads = resets = 0;
        occ_collect();
        EXPECT(guest[0xB50] == 0 && guest[0xB60] == 0);
        EXPECT(resets == 2 && occ_pending.empty() && occ_freeing.empty());
        EXPECT(occ_room(UINT64_MAX));
    }
    fresh();
    {
        occ_next_all = 0;
        EXPECT(occ_room(UINT64_MAX));   // (cache valid, both deques empty)
        occ_pending.push_back({0, 0, 0, 1, value, rec_part_next});   // (direct change: cache validity is uncertain)
        occ_next_all = kOccPool - kOccBuffer + 1;
        EXPECT(!occ_room(UINT64_MAX));   // (the conservative scan sees first 0)
    }
}

TEST_CASE("occlusion collection skips result zeroing and statistics when logging is off") {
    occ_pool = (VkQueryPool)1;
    auto fresh = [] {
        occ_pending.clear(), occ_freeing.clear();
        occ_next_all = 0, S = NvnState{}, value = 10, done_value = 0;
        occ_host = nullptr;
        resets = reads = 0;
        for (auto& q : gpu) q = {};
        for (auto& s : sent_in) s = 0;
        for (auto& e : occ_slots) e = {};
        occ_seq = 0, occ_st = {};
        guest.clear();
    };
    NvnState none;
    none.occ_on = false;
    fresh();
    value = 130;
    begin(S, none);
    {
        reset();
        auto a = draws(2);
        report(0xB70, 108);
        reset();
        auto b = draws(2);
        report(0xB80, 109);
        ran(a, {3, 4});   // (b is still on the GPU)
        done_value = 0;
        reads = resets = 0;
        occ_st = {};
        occ_collect();
        EXPECT(reads == 1);
        EXPECT(guest[0xB70] == 7 && guest[0xB80] == 4096);
        EXPECT(occ_pending.size() == 1 && occ_freeing.size() == 1);
        EXPECT(occ_st.polls == 0 && occ_st.calls == 0 && occ_st.real == 0 && occ_st.zero == 0 && occ_st.unknown == 0 &&
               occ_st.stale == 0 && occ_st.sum == 0 && occ_st.small == 0 && occ_st.lag == 0 && occ_st.fell_back == 0 &&
               occ_st.split == 0 && occ_st.ahead == 0 && occ_st.copies == 0 && occ_st.copied == 0 && occ_st.ns == 0 &&
               occ_st.reports == 0 && occ_st.draws == 0 && occ_st.doom_color == 0 && occ_st.doom_run == 0 && occ_st.doom_limit == 0);
    }
    fresh();
    value = 140;
    begin(S, none);
    {
        occ_host = host_mem.data();
        occ_host_clear(0, kOccPool);
        reset();
        auto c = draws(2);
        report(0xB90, 110);
        ran(c, {5, 6});   // (counts ready, but no copy was taken)
        done_value = 140;   // (submission done: fall back to the pool)
        reads = resets = 0;
        occ_st = {};
        occ_collect();
        EXPECT(reads == 1 && resets == 1);
        EXPECT(guest[0xB90] == 11 && occ_pending.empty() && occ_freeing.empty());
        EXPECT(occ_st.polls == 0 && occ_st.calls == 0 && occ_st.fell_back == 0 && occ_st.real == 0 && occ_st.ns == 0 &&
               occ_st.reports == 0 && occ_st.draws == 0 && occ_st.doom_color == 0 && occ_st.doom_run == 0 && occ_st.doom_limit == 0);
        occ_host = nullptr;
    }
}

TEST_CASE("stages 5 and 6: batched queries share one scope, retire doomed runs at once") {
    auto fresh = [] {
        occ_live_end();
        occ_pending.clear(), occ_freeing.clear();
        occ_next_all = 0, S = NvnState{}, value = 10, done_value = 0;
        occ_host = nullptr, occ_tail_valid = false;
        resets = reads = 0;
        begins = ends = 0;
        begun_twice = false, open_q.clear(), begun_q.clear(), drawn.clear();
        path = kDraws, batch_draws = false, samples_each = 0, prog.fallback_task = false, task_batch = 0;
        for (auto& q : gpu) q = {};
        for (auto& s : sent_in) s = 0;
        for (auto& e : occ_slots) e = {};
        occ_seq = 0, occ_st = {};
        occ_part_lo = UINT64_MAX, occ_part_hi = 0;
        guest.clear();
    };
    NvnState none;
    none.occ_on = false;
    auto take_draw = [&](Path p = kDraws, bool mesh = false) -> DrawArgs {
        DrawArgs d;
        d.mesh = mesh;
        occ_take(S, d);
        if (d.occ_pool) sent_in[d.occ_query] = value;
        path = p;
        draw(cmd, S, d);
        path = kDraws;
        return d;
    };

    // (stage 5: consecutive draws of one run share one query; the report counts the sum of all of them)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 100;
    begin(S, none);
    reset();
    batch_draws = true, samples_each = 3;
    auto a = take_draw();
    EXPECT(a.occ_pool && a.occ_number == 0 && !a.occ_join);
    EXPECT(S.occ_batch && open_q.size() == 1 && begins == 1 && ends == 0);
    auto b = take_draw();
    EXPECT(b.occ_pool && b.occ_join && b.occ_number == a.occ_number && b.occ_query == a.occ_query);
    EXPECT(S.occ_batch && open_q.size() == 1 && begins == 1 && ends == 0 && S.occ_next == 1 && S.occ_draws == 2);
    auto c = take_draw();
    EXPECT(c.occ_join && c.occ_query == a.occ_query && S.occ_draws == 3 && S.occ_next == 1);
    report(0x11000, 300);
    EXPECT(occ_pending.size() == 1 && occ_pending.front().first == 0 && occ_pending.front().n == 1);
    EXPECT(!S.occ_batch && S.occ_draws == 0);
    EXPECT(begins == 1 && ends == 1 && open_q.empty());   // (the report ends the batch before the run closes)
    gpu_runs();
    done_value = value;
    occ_collect();
    EXPECT(guest[0x11000] == 9 && occ_pending.empty());

    // (stage 5: report ordering and query numbering continue across batches, each report summing its own query)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 101;
    begin(S, none);
    reset();
    batch_draws = true, samples_each = 3;
    auto d = take_draw();
    auto e = take_draw();
    EXPECT(d.occ_query == 0 && e.occ_query == 0 && e.occ_join && S.occ_next == 1);
    report(0x11010, 301);
    occ_live_end();
    EXPECT(occ_pending.size() == 1 && occ_pending.back().first == 0 && occ_pending.back().n == 1 && occ_pending.back().addr == 0x11010);
    reset();
    samples_each = 5;
    auto f = take_draw();
    auto g = take_draw();
    EXPECT(f.occ_pool && !f.occ_join && f.occ_query == 1 && f.occ_number == 1);
    EXPECT(g.occ_join && g.occ_query == 1 && S.occ_next == 2);
    report(0x11020, 302);
    EXPECT(occ_pending.size() == 2 && occ_pending.front().addr == 0x11010 && occ_pending.back().addr == 0x11020 &&
           occ_pending.back().first == 1 && occ_pending.back().n == 1);
    occ_live_end();
    gpu_runs();
    done_value = value;
    occ_collect();
    EXPECT(guest[0x11010] == 6 && guest[0x11020] == 10 && occ_pending.empty());

    // (stage 5 look-ahead: the ring limit stops a new query, not a draw that joins the open one; after a boundary the same
    // limit dooms the run and no more queries are allocated)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 110;
    begin(S, none);
    reset();
    batch_draws = true, samples_each = 2;
    S.occ_limit = S.occ_next + 1;
    auto ba = take_draw();
    EXPECT(ba.occ_pool && S.occ_next == S.occ_limit && S.occ_batch);
    auto bb = take_draw();
    EXPECT(bb.occ_pool && bb.occ_join && bb.occ_query == ba.occ_query && !S.occ_overflow && S.occ_next == S.occ_limit);
    occ_live_end();
    EXPECT(!S.occ_batch && open_q.empty() && begins == 1 && ends == 1);
    auto bc = take_draw();
    EXPECT(!bc.occ_pool && S.occ_overflow && S.occ_next == S.occ_limit && begins == 1 && ends == 1);
    auto be = take_draw();
    EXPECT(!be.occ_pool && S.occ_next == S.occ_limit && begins == 1);
    report(0x11030, 303);
    EXPECT(guest[0x11030] == 4096 && occ_pending.empty() && occ_freeing.size() == 1 && occ_freeing.front().first == 0 &&
           occ_freeing.front().n == 1 && occ_freeing.front().value == value);
    reads = resets = 0;
    done_value = value;
    occ_collect();
    EXPECT(reads == 0 && resets == 1 && occ_freeing.empty() && !gpu[0].avail && guest[0x11030] == 4096);

    // (stage 5: the 256-draw limit counts drawings, not the single shared query; past it the run is doomed without a query)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 115;
    begin(S, none);
    reset();
    batch_draws = true, samples_each = 1;
    for (uint32_t i = 0; i < kOccRun; i++) {
        DrawArgs d;
        occ_take(S, d);
        EXPECT(d.occ_pool && (i == 0 || (d.occ_join && d.occ_query == 0)));
        sent_in[d.occ_query] = value;
        path = kDraws;
        draw(cmd, S, d);
    }
    EXPECT(!S.occ_overflow && S.occ_draws == kOccRun && S.occ_next == 1 && S.occ_batch && begins == 1 && ends == 0);
    DrawArgs over;
    occ_take(S, over);
    EXPECT(!over.occ_pool && S.occ_overflow && S.occ_next == 1 && S.occ_draws == kOccRun);
    EXPECT(draws(1).empty());   // (no allocation after the doom)
    occ_live_end();
    EXPECT(open_q.empty() && begins == ends && ends == 1);
    report(0x11050, 305);
    EXPECT(occ_pending.empty() && occ_freeing.size() == 1 && occ_freeing.front().first == 0 && occ_freeing.front().n == 1);
    done_value = value + 1;
    occ_collect();
    EXPECT(occ_freeing.empty() && guest[0x11050] == 4096);

    // (stage 5: a mesh draw never joins the open batch query)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 120;
    begin(S, none);
    reset();
    batch_draws = true, samples_each = 2;
    auto ma = take_draw();
    EXPECT(ma.occ_pool && S.occ_batch && open_q.size() == 1);
    auto mm = take_draw(kDraws, true);
    EXPECT(mm.occ_pool && !mm.occ_join && mm.occ_query != ma.occ_query && mm.occ_number == ma.occ_number + 1 && S.occ_next == 2);
    EXPECT(!S.occ_batch && open_q.empty() && begins == 2 && ends == 2);
    report(0x11040, 304);
    occ_live_end();
    gpu_runs();
    done_value = value;
    occ_collect();
    EXPECT(guest[0x11040] == 4 && occ_pending.empty());

    // (stage 5: a joined draw that fails closes the shared query and dooms the run)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 130;
    begin(S, none);
    reset();
    batch_draws = true, samples_each = 4;
    auto fa = take_draw();
    EXPECT(fa.occ_pool && S.occ_batch);
    DrawArgs fail;
    occ_take(S, fail);
    EXPECT(fail.occ_pool && fail.occ_join && fail.occ_query == fa.occ_query);
    sent_in[fail.occ_query] = value;
    path = kReturnsEarly;
    draw(cmd, S, fail);
    path = kDraws;
    EXPECT(S.occ_overflow && !S.occ_batch && open_q.empty() && begins == 1 && ends == 1);
    EXPECT(occ_pending.empty() && occ_freeing.empty());
    report(0x11060, 306);
    EXPECT(guest[0x11060] == 4096 && occ_pending.empty() && occ_freeing.size() == 1 && occ_freeing.front().first == 0 &&
           occ_freeing.front().n == 1);
    gpu_runs();
    done_value = value;
    reads = 0;
    occ_collect();
    EXPECT(reads == 0 && occ_freeing.empty() && !gpu[0].avail && guest[0x11060] == 4096);

    // (stage 5: an explicit end after a joined draw closes the shared query even when the draw would keep it open; the next
    // draw starts a new query)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 140;
    begin(S, none);
    reset();
    batch_draws = true, samples_each = 1;
    auto ea = take_draw();
    EXPECT(ea.occ_pool && S.occ_batch && open_q.size() == 1);
    auto eb = take_draw(kEndAfterDraw);
    EXPECT(eb.occ_join && eb.occ_query == ea.occ_query && !S.occ_overflow && !S.occ_batch && open_q.empty() && begins == 1 && ends == 1);
    auto ec = take_draw();
    EXPECT(ec.occ_pool && !ec.occ_join && ec.occ_query == ea.occ_query + 1 && ec.occ_number == 1 && S.occ_next == 2 && S.occ_batch);
    report(0x11070, 307);
    EXPECT(occ_pending.size() == 1 && occ_pending.front().first == 0 && occ_pending.front().n == 2);
    occ_live_end();
    gpu_runs();
    done_value = value;
    occ_collect();
    EXPECT(guest[0x11070] == 3 && occ_pending.empty());

    // (stage 5: a successful joined draw that may not keep the query open closes it without dooming the run)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 142;
    begin(S, none);
    reset();
    batch_draws = true, samples_each = 2;
    auto ka = take_draw();
    EXPECT(ka.occ_pool && S.occ_batch && open_q.size() == 1);
    auto kb = take_draw(kKeepFalse);
    EXPECT(kb.occ_join && kb.occ_query == ka.occ_query && !S.occ_overflow && !S.occ_batch && open_q.empty() &&
           begins == 1 && ends == 1);
    auto kc = take_draw();
    EXPECT(kc.occ_pool && !kc.occ_join && kc.occ_query == ka.occ_query + 1 && kc.occ_number == 1 && S.occ_next == 2 && S.occ_batch);
    report(0x11078, 307);
    EXPECT(occ_pending.size() == 1 && occ_pending.front().first == 0 && occ_pending.front().n == 2);
    gpu_runs();
    done_value = value;
    occ_collect();
    EXPECT(guest[0x11078] == 6 && occ_pending.empty());

    // (stage 5: command-buffer, state-copy, reset and close boundaries close a live batch query and clear the batch state)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 145;
    begin(S, none);
    reset();
    batch_draws = true, samples_each = 1;
    auto boundary_a = take_draw();
    EXPECT(boundary_a.occ_pool && S.occ_batch && open_q.size() == 1 && begins == 1 && ends == 0);
    occ_end_buffer(S);
    EXPECT(!S.occ_batch && open_q.empty() && begins == 1 && ends == 1);
    begin(S, none);
    reset();
    (void)take_draw();
    EXPECT(S.occ_batch && open_q.size() == 1);
    begin(S, none);
    EXPECT(!S.occ_batch && open_q.empty() && begins == ends);
    reset();
    (void)take_draw();
    EXPECT(S.occ_batch && open_q.size() == 1);
    NvnState C = S;
    occ_state_copied(C);
    EXPECT(!S.occ_batch && !C.occ_batch && open_q.empty() && begins == ends && !C.occ_on && C.occ_first == C.occ_next &&
           C.occ_draws == 0);
    reset();
    (void)take_draw();
    EXPECT(S.occ_batch && open_q.size() == 1);
    const OccRun closed = occ_close(S, true);
    EXPECT(closed.samples && closed.n == 1 && !S.occ_batch && S.occ_draws == 0 && open_q.empty() && begins == ends);
    reset();
    (void)take_draw();
    EXPECT(S.occ_batch && open_q.size() == 1);
    reset();
    EXPECT(!S.occ_batch && S.occ_draws == 0 && open_q.empty() && begins == ends);

    // (stage 6: a reset with no report retires its queries at once, and the reset waits for their submission)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 160;
    begin(S, none);
    reset();
    auto qr = draws(2);
    reset();
    EXPECT(occ_pending.empty() && occ_freeing.size() == 1 && occ_freeing.front().first == qr[0] && occ_freeing.front().n == 2 &&
           occ_freeing.front().value == 160);
    done_value = 159;
    reads = resets = 0;
    occ_collect();
    EXPECT(occ_freeing.size() == 1 && resets == 0 && reads == 0);
    done_value = 160;
    occ_collect();
    EXPECT(occ_freeing.empty() && resets == 1 && reads == 0 && !gpu[qr[0]].avail && !gpu[qr[1]].avail);

    // (stage 6: a report with only its flag written is proven invalid and retired without pending or a pool read)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 170;
    begin(S, none);
    reset();
    auto qf = draws(1);
    const OccRun flag_run = occ_close(S, true);
    guest[0x11080] = 4096, guest[0x11088] = 400;
    occ_reported(flag_run, 0x11080, 400, true, value);
    EXPECT(occ_pending.empty() && occ_freeing.size() == 1 && occ_freeing.front().first == qf[0] && occ_freeing.front().n == 1 &&
           occ_freeing.front().value == 170);
    done_value = 170;
    reads = resets = 0;
    occ_collect();
    EXPECT(reads == 0 && resets == 1 && occ_freeing.empty() && guest[0x11080] == 4096);

    // (stage 1/6: an addr 0 pending report already queued is still classified dead before any pool read, then retired)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 190;
    begin(S, none);
    reset();
    auto qz = draws(2);
    occ_pending_push({0, 0, qz[0], 2, value, rec_part_next});
    done_value = 0;
    reads = resets = 0;
    occ_collect();
    EXPECT(reads == 0 && occ_pending.empty() && occ_freeing.size() == 1 && occ_freeing.front().first == qz[0] &&
           occ_freeing.front().n == 2 && occ_freeing.front().value == 190);
    done_value = value;
    occ_collect();
    EXPECT(reads == 0 && resets == 1 && occ_freeing.empty() && !gpu[qz[0]].avail && !gpu[qz[1]].avail);

    // (stage 6: retirement keeps the reset order by submission value, even when a later report retires earlier)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 180;
    begin(S, none);
    reset();
    auto qa = draws(1);
    report(0x11090, 401);
    ran(qa, {0});
    done_value = 0;
    reads = resets = 0;
    occ_collect();
    EXPECT(occ_pending.empty() && occ_freeing.size() == 1 && occ_freeing.front().value == 180);
    value = 175;
    reset();
    auto qb = draws(1);
    reset();
    EXPECT(occ_freeing.size() == 2 && occ_freeing.back().first == qb[0] && occ_freeing.back().n == 1 && occ_freeing.back().value == 180);
    done_value = 179;
    occ_collect();
    EXPECT(resets == 0 && occ_freeing.size() == 2);
    done_value = 180;
    occ_collect();
    EXPECT(resets == 2 && occ_freeing.empty());

    // (stage 6: a queue split retires the open run at once without a pending entry)
    fresh();
    occ_pool = (VkQueryPool)1;
    value = 150;
    NvnState A = S;
    begin(A, none);
    reset(A);
    auto sqa = draws(2, A);
    occ_end_buffer(A);
    NvnState B = A;
    occ_state_copied(B);
    begin(B, A);
    reset(B);
    auto sqb = draws(1, B);
    occ_end_buffer(B);
    reads = resets = 0;
    begin(A, none);
    EXPECT(occ_pending.empty() && occ_freeing.size() == 1 && occ_freeing.front().first == sqa[0] && occ_freeing.front().n == 2 &&
           occ_freeing.front().value == 150);
    EXPECT(A.occ_overflow && A.occ_first == A.occ_next && A.occ_next == sqb[0] + 1 && !A.occ_batch);
    done_value = 150;
    occ_collect();
    EXPECT(reads == 0 && resets == 1 && occ_freeing.empty() && !gpu[sqa[0]].avail && !gpu[sqa[1]].avail);
}

TEST_CASE("occlusion diagnostics count reports and doom reasons when logging is on") {
    if (!std::getenv("LS_OCC_LOG_CHILD")) {
#ifdef _WIN32
        char path[4096];
        const DWORD n = GetModuleFileNameA(nullptr, path, sizeof path);
        const std::string exe(path, n);
        const std::string cmd = "set LS_OCC_LOG_CHILD=1&& \"" + exe +
                                "\" --test-case=\"occlusion diagnostics count reports and doom reasons when logging is on\" > NUL 2>&1";
#else
        char path[4096];
        const ssize_t n = readlink("/proc/self/exe", path, sizeof path);
        const std::string exe(path, n > 0 ? (size_t)n : 0);
        const std::string cmd = "LS_OCC_LOG_CHILD=1 \"" + exe +
                                "\" --test-case=\"occlusion diagnostics count reports and doom reasons when logging is on\" >/dev/null 2>&1";
#endif
        EXPECT(!exe.empty());
        EXPECT(std::system(cmd.c_str()) == 0);
        return;
    }
    occ_pool = (VkQueryPool)1;
    auto fresh = [] {
        occ_pending.clear(), occ_freeing.clear();
        occ_next_all = 0, S = NvnState{}, value = 10, done_value = 0;
        occ_host = nullptr;
        resets = reads = 0;
        for (auto& q : gpu) q = {};
        for (auto& s : sent_in) s = 0;
        for (auto& e : occ_slots) e = {};
        occ_seq = 0, occ_st = {};
        guest.clear();
    };
    NvnState none;
    none.occ_on = false;
    fresh();
    EXPECT(occ_log_on());
    value = 150;
    begin(S, none);
    reset();
    auto a = draws(2);
    report(0xC00, 111);
    reset();
    S.chmask.mask = 0xF;
    auto b = draws(1);
    S.chmask.mask = 0;
    report(0xC10, 112);
    EXPECT(b.empty());
    reset();
    auto c = draws((int)kOccRun + 1);
    report(0xC20, 113);
    reset();
    S.occ_limit = S.occ_next + 1;
    auto d = draws(2);
    report(0xC30, 114);
    EXPECT(a.size() == 2 && c.size() == kOccRun && d.size() == 1);
    EXPECT(occ_st.reports == 4);
    EXPECT(occ_st.draws == 2 + 1 + (kOccRun + 1) + 2);
    EXPECT(occ_st.doom_color == 1 && occ_st.doom_run == 1 && occ_st.doom_limit == 1);
}

TEST_CASE("the wiring: every draw takes its query before it is recorded; each draw command right after its query's issue") {
    const std::string replay = read_repo_file("gpu/vk/vk_replay.cpp"), draw = read_repo_file("gpu/vk/vk_draw.cpp");
    CHECK(src_has(src_block(replay, "bool occ_copy_wanted()"), "return dev.policy.occ_copy;"));
    {
        const std::string collect = src_block(replay, "void occ_collect() {");
        CHECK(!src_has(collect, "got.assign"));
        CHECK(!src_has(collect, "std::fill"));
        CHECK(src_has(collect, "got_buf.reset(new uint64_t[need]);"));
        CHECK(src_has(collect, "const auto t0 = log_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};"));
        CHECK(src_has(collect, "const bool log_on = occ_log_on();"));
        CHECK(src_has(collect, "if (log_on) occ_st.polls++"));
        CHECK(src_has(collect, "if (!all && occ_host && o.value && done >= o.value)"));
        CHECK(src_has(collect, "if (log_on) {\n        occ_st.calls++"));
        CHECK(src_has(collect, "vk: occlusion runs: %llu reports, %llu draws"));
        CHECK(src_has(collect, "%llu colour draws"));
        CHECK(src_has(collect, "%llu 256-draw limit"));
    }
    {
        const std::string take = src_block(replay, "void occ_take(NvnState& s, DrawArgs& da");
        CHECK(src_has(take, "const bool log_on = !plan && occ_log_on();"));
        CHECK(src_has(take, "if (log_on) occ_st.draws++;"));
        CHECK(src_has(take, "occ_st.doom_color++;"));
        CHECK(src_has(take, "occ_st.doom_run++;"));
        CHECK(src_has(take, "occ_st.doom_limit++;"));
        const std::string reported = src_block(replay, "void occ_reported(const OccRun& run");
        CHECK(src_has(reported, "if (run.samples && occ_log_on()) occ_st.reports++;"));
    }
    const std::string loop = src_block(replay, "void replay(VkCommandBuffer& cmd, NvnState& s, const uint8_t* p");
    for (const char* c : {"case NOP_DRAW: {", "case NOP_DRAW_IDX: {", "case NOP_DRAW_INDIRECT: {", "case NOP_DRAW_MESH: {"}) {
        CAPTURE(c);
        const std::string body = src_block(loop, c);
        src_in_order(body, {"occ_take(s, da);", "if (s.render_enabled && !s.raster_discard) {"});
        CHECK(!src_has(body.substr(std::min(body.size(), body.find("occ_take(s, da);"))), "DrawArgs da;"));
    }
    src_in_order(src_block(loop, "case NOP_REPORT_COUNTER: {"),
                 {"occ_close(s, ", "occ_reported(occ_run, c.addr, rec[1], flag_written, rec_cur_value);"});
    CHECK(src_has(src_block(loop, "case NOP_RESET_COUNTER: {"), "occ_counter_reset(s, rec_cur_value);"));
    CHECK(!src_has(replay, "occ_value"));
    const std::string handle = src_block(replay, "const uint8_t* replay_handle(");
    src_in_order(handle, {"occ_begin_buffer(state, rec_cur_value, occ_open_oldest(&state));", "replay(cmd, state, h, turf_actor, focal_state);"});
    src_in_order(handle, {"~OccEnd() { occ_end_buffer(s); }", "replay(cmd, state, h, turf_actor, focal_state);"});
    CHECK(src_has(src_block(replay, "void bench_replay("), "occ_begin_buffer(*cur_state"));
    CHECK(src_has(src_block(replay, "void use_queue_state(uint64_t queue) {"), "occ_state_copied(it->second);"));
    src_in_order(src_block(replay, "bool run_submit("), {"if (value > q.ahead_upto) {", "occ_visible_ahead(handles, n, cb, stop, occ_list);"});
    src_in_order(src_block(replay, "void submit_job("), {"occ_visible_ahead(", "later.push_back("});
    CHECK(src_has(src_block(replay, "Recording& begin_recording(uint64_t value)"), "occ_collect();"));
    for (auto [marker, c] : {std::pair{"void split_part(VkCommandBuffer& cmd) {", "cmd"}, {"void finish_recording(uint64_t value) {", "r.cmd"}}) {
        CAPTURE(marker);
        src_in_order(src_block(replay, marker), {("full_barrier(" + std::string(c) + ", \"barrier (recording end)\");").c_str(),
                                                  ("occ_copy_part(" + std::string(c) + ");").c_str(), "submit_recording("});
    }
    CHECK(src_has(src_block(replay, "void submit_recording("), "occ_part_lo = UINT64_MAX, occ_part_hi = 0;"));
    const std::string fn = src_block(draw, "void draw(VkCommandBuffer cmd, NvnState& s, const DrawArgs& d) {");
    const size_t guard = src_at(fn, "OccGuard occ(cmd, d);");
    src_in_order(fn, {"StatsQuery stats_query(cmd, p, d);", "OccGuard occ(cmd, d);"});
    src_in_order(fn, {"StatsQuery stats_query(cmd, p, d);", "d.occ_keep = !d.mesh", "OccGuard occ(cmd, d);"});
    CHECK(src_has(fn, "d.occ_keep = !d.mesh && !capture_guard.cmd && !rt_guard.cmd && !history_guard.cmd && !after_guard.cmd && !each_guard.cmd && !stats_query.cmd;"));
    src_in_order(fn, {"OccIssue occ_issue{s, d};", "if (!d.occ_join) occ_live_end();"});
    CHECK(src_has(src_block(draw, "void occ_live_close() {"), "occ_live_end();"));
    src_in_order(src_block(replay, "void occ_begin_buffer("), {"occ_live_close();", "if (s.occ_next != occ_next_all)"});
    src_in_order(src_block(replay, "void occ_end_buffer("), {"occ_live_close();", "occ_next_all = s.occ_next;"});
    src_in_order(src_block(replay, "void occ_state_copied("), {"occ_live_close();", "s.occ_on = false"});
    src_in_order(src_block(replay, "void occ_counter_reset("), {"if (!plan) occ_live_close();", "occ_retire("});
    src_in_order(src_block(replay, "OccRun occ_close("), {"if (!plan) occ_live_close();", "s.occ_draws = 0"});
    CHECK(src_has(src_block(replay, "void plan_run(PartPlan& plan, const NvnState& s0, const uint64_t* ubo_gen0, const uint8_t* p, const uint8_t* end, bool fault) {"),
                  "occ_close(s, (uint32_t)payload<nvn_p_counter>(a, avail).type == NVN_COUNTER_TYPE_SAMPLES_PASSED, true);"));
    src_in_order(src_block(draw, "void end_pass(VkCommandBuffer cmd) {"), {"occ_live_end();", "if (!ps.open) return;"});
    src_in_order(src_block(draw, "void draw_begin_recording(int slot, VkCommandBuffer cmd, uint64_t value) {"),
                 {"occ_live_end();", "rec_cmd = cmd;"});
    src_in_order(src_block(draw, "bool mesh_batch_segment_begin() {"), {"occ_live_end();", "RecordingRes& r = *cur;"});
    size_t mesh_ends = 0;
    for (size_t at = fn.find("occ.end();   // (the capture's draws are not the game's draw)"); at != std::string::npos;
         at = fn.find("occ.end();   // (the capture's draws are not the game's draw)", at + 1))
        mesh_ends++;
    CHECK(mesh_ends == 2);
    src_in_order(src_block(draw, "static void motion_capture_after("), {"occ.end();", "motion_capture(cmd,"});
    src_in_order(fn, {"begin_pass(cmd, at);", "OccGuard occ(cmd, d);"});
    std::string before = fn.substr(0, guard);
    for (size_t at; (at = before.find("batch.occ_pool")) != std::string::npos;) before.erase(at, 14);
    CHECK(!src_has(fn, "vkCmdBeginQuery"));
    CHECK(!src_has(before, "d.occ_pool"));
    CHECK(src_has(fn, "if (!vertex_complete) occ.drop(kOccVertexInput);"));
    const std::string body = fn.substr(std::min(guard, fn.size()));
    std::vector<size_t> calls, issues;
    const std::regex call(R"(\bvkCmdDraw\w*\()");
    for (auto it = std::sregex_iterator(body.begin(), body.end(), call); it != std::sregex_iterator(); ++it) calls.push_back(it->position());
    for (size_t at = body.find("occ.issue();"); at != std::string::npos; at = body.find("occ.issue();", at + 1)) issues.push_back(at);
    CHECK(calls.size() >= 12);
    const auto no_way_out = [&](size_t from, size_t to) {
        const std::string between = body.substr(from, to - from);
        return !src_has(between, "SKIP_HERE") && !src_has(between, "return");
    };
    for (size_t at : calls) {
        const size_t issue = body.rfind("occ.issue();", at);
        CHECK(issue != std::string::npos);
        if (issue != std::string::npos) CHECK(no_way_out(issue, at));
    }
    for (size_t at : issues) {   // (and each issue reaches a draw command with no way out first)
        const auto next = std::upper_bound(calls.begin(), calls.end(), at);
        CHECK(next != calls.end());
        if (next != calls.end()) CHECK(no_way_out(at, *next));
    }
    src_in_order(src_block(fn, "if (plain.fallback_task && !d.indirect) {"), {"batch.occ_pool = VK_NULL_HANDLE", "draw(cmd, s, batch);"});
    CHECK(src_has(draw, "if (d.occ_pool) d.occ_deferred = true;"));
}
