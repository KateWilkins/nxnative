// Flat HUD (visionOS "Keep HUD in 2D"): the decision state of the pre-HUD copy, kept apart from Metal so the host compiler can test it.
// The learned HUD target's "written this frame" flag decides where pre is taken: written before the candidate pass (an earlier pass drew this
// frame's scene into it) means pre at the candidate pass begin; not written (the candidate pass composites the scene itself) means pre inside the
// pass, before its first draw after its leading scene draws. A clear of the target does not count as written: it replaces the contents with the
// clear colour but puts none of this frame's scene there. nvn_mtl.m keeps one shud_state (g_shuds) and calls these helpers; t_shud_state.c tests them.
#pragma once
#include <stdint.h>

#ifndef SHUD_LEAD_MAX
#define SHUD_LEAD_MAX 4    // leading scene draws (fullscreen, opaque, not indirect) skipped before pre is taken inside the candidate pass
#endif
#ifndef SHUD_MIN_DRAWS
#define SHUD_MIN_DRAWS 8   // a candidate pass with fewer draws is not the HUD pass
#endif

typedef struct {
    int learned;              // a HUD target was learned from an earlier frame
    uint64_t tgt_ser;         // serial of the learned target
    const void *learn_tex;    // target attached by the candidate pass, with its serial
    uint64_t learn_ser;
    int tgt_written;          // the learned target was written this frame by something other than a clear
    int cand_written;         // tgt_written when the candidate pass began (DM_STEREO_DIAG)
    int mid;                  // the candidate pass is open and pre is still to be taken inside it
    int mid_split;            // we are ending the candidate pass to take pre: its end does not judge it
    int mid_resume;           // the next pass opened on the learned target continues the candidate pass after that split
    int mid_lead;             // leading scene draws seen in the candidate pass
    uint32_t mid_lead_v;      // vertices of the last of them
    int copied;               // pre was copied this frame
    int began;                // the HUD pass was accepted this frame
    int cur_cand;             // the open pass is a HUD candidate
    int depth_seen;           // a depth pass has begun this frame
} shud_state;

// Pass-begin actions
enum { SHUD_BEGIN_SKIP = 0, SHUD_BEGIN_NOTHING, SHUD_BEGIN_RESUME, SHUD_BEGIN_MID, SHUD_BEGIN_PRE };
// Mid-pass draw actions
enum { SHUD_MID_NONE = 0, SHUD_MID_OFF, SHUD_MID_NOWRITE, SHUD_MID_LEAD, SHUD_MID_SPLIT };
// Pass-end outcomes
enum { SHUD_END_NONE = 0, SHUD_END_SPLIT, SHUD_END_ACCEPT, SHUD_END_REJECT };

// A write to serial ser (fb_snap_invalidate): a clear (is_clear) never marks the learned target written; any other write does
static inline void shud_state_invalidate(shud_state *s, uint64_t ser, int is_clear) {
    if (is_clear || !ser || ser != s->tgt_ser || !s->learned) return;
    s->tgt_written = 1;
}

// sd_finish, for each attachment of the ended pass: a colour attachment written in a pass without any draw was only cleared (load-action clear,
// or a clear triangle, which is not counted as a draw), unless a shader image store wrote it (wwhy 1)
static inline int shud_state_pass_att_is_clear(int depth, int wrote, int wwhy, int pass_had_draws) {
    return wrote && depth == 0 && wwhy != 1 && !pass_had_draws;
}
static inline void shud_state_pass_att_wrote(shud_state *s, uint64_t ser, int depth, int wrote, int wwhy, int pass_had_draws) {
    if (!wrote) return;
    shud_state_invalidate(s, ser, shud_state_pass_att_is_clear(depth, wrote, wwhy, pass_had_draws));
}

// stereo_hud_pass_begin for a colour-only pass. clear_only: a pass opened only to land clears (no draws). eligible: the candidate conditions
// other than being on the learned target (after a depth pass, no pre yet, not yet the HUD, presented size, single-sample 2D)
static inline int shud_state_pass_begin(shud_state *s, int clear_only, int on_tgt, int eligible) {
    if (clear_only) return SHUD_BEGIN_SKIP;   // never recorded, never a candidate, never consumes a pending resume
    if (!on_tgt) return SHUD_BEGIN_NOTHING;
    if (s->mid_resume) {   // continues the candidate pass ended to take pre inside it (pre already copied)
        s->mid_resume = 0;
        if (s->copied && !s->began && s->depth_seen) s->cur_cand = 1;
        return SHUD_BEGIN_RESUME;
    }
    if (!eligible) return SHUD_BEGIN_NOTHING;
    s->cand_written = s->tgt_written;
    if (!s->tgt_written) {   // first writer of the target this frame: pre inside the pass
        s->mid = 1; s->mid_lead = 0; s->mid_lead_v = 0;
        return SHUD_BEGIN_MID;
    }
    return SHUD_BEGIN_PRE;   // written earlier this frame: pre at the pass begin (the caller sets cur_cand once the copy exists)
}

// shud_mid_draw: one draw of the candidate pass while pre is still to be taken inside it. active: portal and Flat HUD on
static inline int shud_state_mid_draw(shud_state *s, int active, int same_target, uint32_t nv, int blend0, int indirect, int full, int writes) {
    if (!s->mid) return SHUD_MID_NONE;
    if (!active || s->copied) { s->mid = 0; return SHUD_MID_OFF; }
    if (!same_target) return SHUD_MID_NONE;   // a draw into another target
    if (!writes) return SHUD_MID_NOWRITE;     // draws no colour: not a scene draw and not a HUD draw
    if (s->mid_lead < SHUD_LEAD_MAX && !blend0 && !indirect && nv >= 3 && nv <= 6 && full) {
        s->mid_lead++; s->mid_lead_v = nv;
        return SHUD_MID_LEAD;
    }
    s->mid = 0;   // first draw after the leading scene draws: the target now holds this frame's scene; split here and take pre
    return SHUD_MID_SPLIT;
}

// after the split ended the pass and pre was copied: the reopened pass is the candidate when the copy exists
static inline void shud_state_mid_split_done(shud_state *s) { if (s->copied) s->mid_resume = 1; }

// stereo_hud_pass_end for the recorded pass (cur >= 0), after its draw count is known
static inline int shud_state_pass_end(shud_state *s, uint32_t draws, int load_is_load) {
    if (s->mid_split) return SHUD_END_SPLIT;   // ended by us to take pre: the continuation is judged at its end
    if (s->mid) { s->mid = 0; s->mid_resume = 0; }   // ended before a draw after its leading scene draws: nothing to compare
    if (s->cur_cand && !s->began) {
        if (draws >= SHUD_MIN_DRAWS && s->depth_seen && load_is_load) { s->began = 1; return SHUD_END_ACCEPT; }
        s->copied = 0;   // not the HUD pass (e.g. a 4-draw post pass): the next pass on the target gets the pre copy
        return SHUD_END_REJECT;
    }
    return SHUD_END_NONE;
}

// shud_trace_flush: a candidate pass that recorded no draws (a clear-only pass) does not use up a trace dump
static inline int shud_state_should_latch_trace(int tr_total) { return tr_total > 0; }

// a newly learned target takes the serial the candidate pass attached it with, when that is the same texture
static inline void shud_state_learned_target(shud_state *s, const void *lt, const void *prev_tgt) {
    if (lt != prev_tgt) s->tgt_ser = lt == s->learn_tex ? s->learn_ser : 0;
}

static inline void shud_state_frame_reset(shud_state *s) {
    s->tgt_written = 0; s->mid = 0; s->mid_split = 0; s->mid_resume = 0;
}

static inline void shud_state_release(shud_state *s) {
    s->tgt_ser = 0; s->learn_tex = 0; s->learn_ser = 0;
    shud_state_frame_reset(s);
    s->cand_written = 0; s->mid_lead = 0; s->mid_lead_v = 0;
}
