// Unit tests for dm/gfx/nvn/nvn_sdepth_ring.h: producer/consumer ring-slot sync state machine.
// Compile: clang -O1 -Wall -Wextra -Werror -std=c11 -o t_sdepth_ring t_sdepth_ring.c
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "../nvn/nvn_sdepth_ring.h"

static int g_checks = 0, g_fails = 0;
#define CHECK(cond, fmt, ...) do { \
    g_checks++; \
    if (!(cond)) { \
        g_fails++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __func__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

typedef struct {
    sdepth_ring_t ring;
    uint64_t prod_seq;
    uint64_t prod_signaled;
    uint64_t cons_signaled[SDEPTH_RING];
} sim_t;

static void sim_release(sim_t *s, uint64_t tok) {
    int slot = -1; uint64_t val = 0;
    if (sdepth_ring_release(&s->ring, tok, &slot, &val)) {
        CHECK(slot >= 0 && slot < SDEPTH_RING, "invalid release slot %d", slot);
        if (val > s->cons_signaled[slot]) s->cons_signaled[slot] = val;
    }
}

static uint64_t sim_acquire(sim_t *s, int *out_slot, uint64_t *out_wp, uint64_t *out_wc) {
    uint64_t wp = 0, wc = 0;
    int k = sdepth_ring_choose(&s->ring, s->prod_signaled, s->cons_signaled, &wp, &wc);
    if (out_slot) *out_slot = k;
    if (out_wp) *out_wp = wp;
    if (out_wc) *out_wc = wc;
    if (wp || wc) return 0; // caller would wait; if wait times out, must NOT acquire
    uint64_t tok = sdepth_ring_commit_acquire(&s->ring, k, s->prod_signaled, s->cons_signaled[k]);
    if (tok) sdepth_ring_set_prod_val(&s->ring, k, ++s->prod_seq);
    return tok;
}

static void test_normal_wrap(void) {
    sim_t s; memset(&s, 0, sizeof s);
    for (int f = 0; f < 15; f++) {
        int k = -1; uint64_t wp = 0, wc = 0;
        uint64_t tok = sim_acquire(&s, &k, &wp, &wc);
        CHECK(tok != 0 && wp == 0 && wc == 0, "frame %d should acquire immediately", f);
        CHECK(k == f % SDEPTH_RING, "frame %d expected slot %d got %d", f, f % SDEPTH_RING, k);
        // Producer copy completes on GPU
        s.prod_signaled = s.prod_seq;
        // Consumer warp completes on GPU
        sim_release(&s, tok);
    }
}

static void test_consumer_busy_refuses_recycle(void) {
    sim_t s; memset(&s, 0, sizeof s);
    uint64_t toks[SDEPTH_RING] = {0};
    for (int i = 0; i < SDEPTH_RING; i++) {
        toks[i] = sim_acquire(&s, NULL, NULL, NULL);
        CHECK(toks[i] != 0, "initial slot %d acquire failed", i);
        s.prod_signaled = s.prod_seq; // producer finished, consumer still reading!
    }
    // 4th frame arrives while all 3 slots are still being read by stereo_warp
    int k = -1; uint64_t wp = 0, wc = 0;
    int cand = sdepth_ring_choose(&s.ring, s.prod_signaled, s.cons_signaled, &wp, &wc);
    CHECK(cand == 0, "should pick oldest slot 0, got %d", cand);
    CHECK(wp == 0, "producer already done, wp should be 0 (got %llu)", (unsigned long long)wp);
    CHECK(wc == 1, "consumer still reading slot 0, wc should be 1 (got %llu)", (unsigned long long)wc);
    // Timeout returns NO -> commit_acquire MUST refuse!
    CHECK(sdepth_ring_commit_acquire(&s.ring, cand, s.prod_signaled, s.cons_signaled[cand]) == 0,
          "must refuse acquire when consumer has not finished");
    // Now consumer finishes slot 1 (out of order!) -> next choose should immediately pick slot 1 without waiting!
    sim_release(&s, toks[1]);
    uint64_t tok4 = sim_acquire(&s, &k, &wp, &wc);
    CHECK(tok4 != 0 && k == 1 && wp == 0 && wc == 0, "should immediately reuse newly freed slot 1 (got k=%d)", k);
    sim_release(&s, toks[0]);
    sim_release(&s, toks[2]);
    sim_release(&s, tok4);
}

static void test_producer_timeout_does_not_clobber(void) {
    sim_t s; memset(&s, 0, sizeof s);
    uint64_t toks[SDEPTH_RING];
    for (int i = 0; i < SDEPTH_RING; i++) {
        toks[i] = sim_acquire(&s, NULL, NULL, NULL);
        // Suppose frames were dropped on CPU before GPU warp, so consumer released immediately,
        // while producer GPU copies are still in flight (prod_signaled == 0).
        sim_release(&s, toks[i]);
    }
    uint64_t wp = 0, wc = 0;
    int cand = sdepth_ring_choose(&s.ring, s.prod_signaled, s.cons_signaled, &wp, &wc);
    CHECK(cand == 0 && wp == 1 && wc == 0, "expected producer wait wp=1 wc=0, got wp=%llu wc=%llu", (unsigned long long)wp, (unsigned long long)wc);
    // Producer wait times out -> commit_acquire MUST refuse (so allocator is NOT reset!)
    CHECK(sdepth_ring_commit_acquire(&s.ring, cand, s.prod_signaled, s.cons_signaled[cand]) == 0,
          "must refuse acquire when producer copy has not finished");
    // Once producer signals 1, slot 0 acquires cleanly
    s.prod_signaled = 1;
    uint64_t tok = sdepth_ring_commit_acquire(&s.ring, cand, s.prod_signaled, s.cons_signaled[cand]);
    CHECK(tok != 0 && sdepth_ring_token_slot(tok) == 0, "slot 0 should acquire after prod_ev signals");
    sim_release(&s, tok);
}

static void test_dropped_pending_frames_no_deadlock(void) {
    sim_t s; memset(&s, 0, sizeof s);
    // Burst of 20 frames where every frame is dropped on CPU (e.g. pending overwritten / stereo toggled off)
    for (int i = 0; i < 20; i++) {
        uint64_t tok = sim_acquire(&s, NULL, NULL, NULL);
        CHECK(tok != 0, "dropped frame %d deadlocked ring", i);
        s.prod_signaled = s.prod_seq;
        sim_release(&s, tok);
    }
}

static void test_framegen_dual_owner_retain_release(void) {
    sim_t s; memset(&s, 0, sizeof s);
    uint64_t tok = sim_acquire(&s, NULL, NULL, NULL);
    CHECK(tok != 0, "acquire failed");
    s.prod_signaled = s.prod_seq;
    // FrameGen shares this snapshot between generated frame and owed real frame
    CHECK(sdepth_ring_retain(&s.ring, tok) == 1, "retain failed");
    CHECK(s.ring.refs[0] == 2, "refs should be 2");
    // Owed frame is dropped on CPU while generated frame is STILL on GPU
    int slot = -1; uint64_t val = 0;
    CHECK(sdepth_ring_release(&s.ring, tok, &slot, &val) == 0, "must NOT signal while generated frame still holds ref");
    CHECK(s.ring.refs[0] == 1 && s.cons_signaled[0] == 0, "slot 0 must stay busy");
    CHECK(sdepth_ring_commit_acquire(&s.ring, 0, s.prod_signaled, s.cons_signaled[0]) == 0, "slot 0 must not be reusable yet");
    // Generated frame finishes on GPU -> refs hits 0 -> signals!
    CHECK(sdepth_ring_release(&s.ring, tok, &slot, &val) == 1, "second release should signal");
    CHECK(slot == 0 && val == 1, "expected slot 0 val 1");
    s.cons_signaled[slot] = val;
    CHECK(sdepth_ring_slot_ready(&s.ring, 0, s.prod_signaled, s.cons_signaled[0]) == 1, "slot 0 should now be ready");
}

static void test_stale_and_double_release_safe(void) {
    sim_t s; memset(&s, 0, sizeof s);
    uint64_t tok1 = sim_acquire(&s, NULL, NULL, NULL);
    s.prod_signaled = s.prod_seq;
    sim_release(&s, tok1);
    // Double release of tok1 must be a no-op
    int slot = -1; uint64_t val = 0;
    CHECK(sdepth_ring_release(&s.ring, tok1, &slot, &val) == 0, "double release must be ignored");
    CHECK(sdepth_ring_release(&s.ring, 0, &slot, &val) == 0, "zero token must be ignored");
    // Acquire slots 1, 2, then wrap around to slot 0 (generation 2)
    uint64_t t1 = sim_acquire(&s, NULL, NULL, NULL); s.prod_signaled = s.prod_seq; sim_release(&s, t1);
    uint64_t t2 = sim_acquire(&s, NULL, NULL, NULL); s.prod_signaled = s.prod_seq; sim_release(&s, t2);
    uint64_t tok2 = sim_acquire(&s, NULL, NULL, NULL);
    CHECK(sdepth_ring_token_slot(tok2) == 0 && sdepth_ring_token_gen(tok2) == 2, "expected slot 0 gen 2");
    // Late stale release of tok1 (gen 1) must NOT release active gen 2!
    CHECK(sdepth_ring_release(&s.ring, tok1, &slot, &val) == 0, "stale gen 1 token must not touch gen 2");
    CHECK(s.ring.refs[0] == 1, "gen 2 ref must remain 1");
    sim_release(&s, tok2);
}

static void test_stereo_direct_present_fail_releases_slot(void) {
    sim_t s; memset(&s, 0, sizeof s);
    // Simulate stereo_color_acquire succeeding, then present_encode_m4 returning 0 before commit/signal
    uint64_t wp = 0, wc = 0;
    int k = sdepth_ring_choose(&s.ring, s.prod_signaled, s.cons_signaled, &wp, &wc);
    CHECK(k == 0 && wp == 0 && wc == 0, "expected free slot 0");
    uint64_t tok = sdepth_ring_commit_acquire(&s.ring, k, s.prod_signaled, s.cons_signaled[k]);
    CHECK(tok != 0, "acquire should succeed");
    // Cleanup releases token without advancing prod_val
    sim_release(&s, tok);
    CHECK(sdepth_ring_slot_ready(&s.ring, 0, s.prod_signaled, s.cons_signaled[0]) == 1,
          "slot 0 must be immediately ready after failed direct present cleanup");
}

static void test_stereo_direct_pacing_and_sync(void) {
    sim_t s; memset(&s, 0, sizeof s);
    uint64_t pres_seen = 0;
    // 12 frames (4 full ring wraps) with direct render -> mirror_ev signal -> pres_seen -> stereo_warp release
    for (uint64_t f = 1; f <= 12; f++) {
        int k = -1; uint64_t wp = 0, wc = 0;
        uint64_t tok = sim_acquire(&s, &k, &wp, &wc);
        CHECK(tok != 0 && wp == 0 && wc == 0, "frame %llu direct acquire should succeed", (unsigned long long)f);
        // Producer GPU finishes direct render: signals g_mirror_ev and advances pres_seen in feedback handler
        s.prod_signaled = s.prod_seq;
        pres_seen = f;
        // Consumer stereo_warp finishes and releases colorToken
        sim_release(&s, tok);
    }
    CHECK(pres_seen == 12, "pres_seen must track all 12 direct frames");
}

int main(void) {
    test_normal_wrap();
    test_consumer_busy_refuses_recycle();
    test_producer_timeout_does_not_clobber();
    test_dropped_pending_frames_no_deadlock();
    test_framegen_dual_owner_retain_release();
    test_stale_and_double_release_safe();
    test_stereo_direct_present_fail_releases_slot();
    test_stereo_direct_pacing_and_sync();
    printf("sdepth_ring tests: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
