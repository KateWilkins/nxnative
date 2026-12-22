// Consumer-to-producer ring-slot synchronization state for visionOS stereo snapshot rings
// (depth+HUD ring and presented-color ring in dm/gfx/nvn/nvn_mtl.m).
// Plain C, header-only, no Objective-C/Metal types so it can be unit-tested on any host.
//
// Invariant: each slot k has a producer shared-event value (prod_val[k]) and its own monotonically
// increasing consumer generation (cons_val[k], never reset to 0) plus an active reference count
// (refs[k]). A slot may be reused only when BOTH:
//   1. producer GPU work for its prior write completed (prod_signaled >= prod_val[k]), AND
//   2. every downstream owner finished reading or dropped the frame (refs[k] == 0 && cons_signaled[k] >= cons_val[k]).
// Every caller mutates sdepth_ring_t under its lock; blocking waits happen outside the lock and
// commit_acquire re-verifies readiness under the lock before handing out a new token.
#pragma once
#include <stdint.h>

#ifndef SDEPTH_RING
#define SDEPTH_RING 3
#endif

typedef struct {
    uint64_t prod_val[SDEPTH_RING];   // producer MTLSharedEvent value for the slot's last GPU copy
    uint64_t cons_val[SDEPTH_RING];   // monotonically increasing consumer generation per slot (0 = unused)
    uint32_t refs[SDEPTH_RING];       // active downstream owners holding this slot's token
    uint32_t next;                    // round-robin cursor
} sdepth_ring_t;

static inline uint64_t sdepth_ring_make_token(int slot, uint64_t gen) {
    if (slot < 0 || slot >= SDEPTH_RING || gen == 0) return 0;
    return (gen << 8) | (uint64_t)(slot + 1);
}

static inline int sdepth_ring_token_slot(uint64_t token) {
    uint64_t low = token & 0xFFu;
    if (low == 0 || low > (uint64_t)SDEPTH_RING) return -1;
    return (int)(low - 1u);
}

static inline uint64_t sdepth_ring_token_gen(uint64_t token) {
    return token >> 8;
}

static inline int sdepth_ring_slot_ready(const sdepth_ring_t *r, int k, uint64_t prod_signaled, uint64_t cons_signaled_k) {
    if (k < 0 || k >= SDEPTH_RING) return 0;
    if (r->refs[k] != 0) return 0;
    if (r->prod_val[k] && prod_signaled < r->prod_val[k]) return 0;
    if (r->cons_val[k] && cons_signaled_k < r->cons_val[k]) return 0;
    return 1;
}

// Picks a candidate slot to acquire. Prefers the first immediately ready slot (zero wait);
// otherwise returns the oldest slot (r->next) along with the exact producer/consumer values to wait for.
static inline int sdepth_ring_choose(const sdepth_ring_t *r, uint64_t prod_signaled,
                                     const uint64_t cons_signaled[SDEPTH_RING],
                                     uint64_t *out_wait_prod, uint64_t *out_wait_cons) {
    for (int i = 0; i < SDEPTH_RING; i++) {
        int k = (int)((r->next + (uint32_t)i) % SDEPTH_RING);
        if (sdepth_ring_slot_ready(r, k, prod_signaled, cons_signaled[k])) {
            if (out_wait_prod) *out_wait_prod = 0;
            if (out_wait_cons) *out_wait_cons = 0;
            return k;
        }
    }
    int k = (int)(r->next % SDEPTH_RING);
    if (out_wait_prod) *out_wait_prod = (r->prod_val[k] && prod_signaled < r->prod_val[k]) ? r->prod_val[k] : 0;
    if (out_wait_cons) *out_wait_cons = (r->cons_val[k] && (r->refs[k] > 0 || cons_signaled[k] < r->cons_val[k])) ? r->cons_val[k] : 0;
    return k;
}

// Commits acquisition of slot k under lock after any wait succeeded. Re-verifies readiness to prevent TOCTOU.
// Returns a non-zero release token on success, or 0 if slot k is still busy (caller must NOT reset allocator or overwrite texture).
static inline uint64_t sdepth_ring_commit_acquire(sdepth_ring_t *r, int k, uint64_t prod_signaled, uint64_t cons_signaled_k) {
    if (!sdepth_ring_slot_ready(r, k, prod_signaled, cons_signaled_k)) return 0;
    r->cons_val[k]++;
    r->refs[k] = 1;
    r->next = (uint32_t)((k + 1) % SDEPTH_RING);
    return sdepth_ring_make_token(k, r->cons_val[k]);
}

// Records the producer GPU shared-event value for slot k after committing its copy command buffer.
static inline void sdepth_ring_set_prod_val(sdepth_ring_t *r, int k, uint64_t prod_val) {
    if (k >= 0 && k < SDEPTH_RING) r->prod_val[k] = prod_val;
}

// Adds a downstream reference (e.g. FrameGen sharing a depth snapshot between generated and owed frames).
static inline int sdepth_ring_retain(sdepth_ring_t *r, uint64_t token) {
    int k = sdepth_ring_token_slot(token);
    uint64_t gen = sdepth_ring_token_gen(token);
    if (k < 0 || gen == 0 || r->cons_val[k] != gen || r->refs[k] == 0) return 0;
    r->refs[k]++;
    return 1;
}

// Releases one downstream reference. When the last reference drops (refs[k] -> 0), returns 1 and outputs
// the slot index and generation value that the caller must signal on cons_ev[k].
// Stale, zero, or already-released tokens safely return 0.
static inline int sdepth_ring_release(sdepth_ring_t *r, uint64_t token, int *out_slot, uint64_t *out_signal_val) {
    if (out_slot) *out_slot = -1;
    if (out_signal_val) *out_signal_val = 0;
    int k = sdepth_ring_token_slot(token);
    uint64_t gen = sdepth_ring_token_gen(token);
    if (k < 0 || gen == 0 || r->cons_val[k] != gen || r->refs[k] == 0) return 0;
    r->refs[k]--;
    if (r->refs[k] == 0) {
        if (out_slot) *out_slot = k;
        if (out_signal_val) *out_signal_val = gen;
        return 1;
    }
    return 0;
}
