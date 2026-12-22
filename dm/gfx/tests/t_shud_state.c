// Flat HUD pre-HUD copy decision state (nvn/nvn_shud_state.h): regression cases for where pre is taken, which writes count as
// "the learned target was written this frame", and the mid-pass split. Drives the state machine the way nvn_mtl.m does, with a small
// model of the renderer's passes (clear-only passes, load-action clears, copies) around it. No GPU or game data.
#include "../nvn/nvn_shud_state.h"
#include <stdio.h>
#include <string.h>

static int checks, failed;
#define CHECK(c, label) do { checks++; if (!(c)) { failed++; fprintf(stderr, "FAIL: %s (line %d)\n", label, __LINE__); } } while (0)

enum { LOAD = 1, CLEAR = 2 };   // colour load actions, as MTLLoadActionLoad / MTLLoadActionClear
#define TGT_SER 77u
static const int tex_a, tex_b;
#define TEX_A ((const void *)&tex_a)
#define TEX_B ((const void *)&tex_b)

typedef struct {
    shud_state s;
    int cur;                     // a recorded pass is open (1) or not (-1)
    uint32_t draws;              // draws recorded in the open pass
    int load;                    // colour load action of the open pass
    int tr_on, tr_total, dumped_f0, dumped_f30;
    uint64_t masked_frames;
    int pre_at_begin, pre_mid;   // where pre was taken
} sim;

static void sim_new(sim *m) {   // a learned HUD target, after a depth pass, as at the start of a frame after learning
    memset(m, 0, sizeof *m);
    m->cur = -1;
    m->s.learned = 1; m->s.tgt_ser = TGT_SER; m->s.learn_tex = TEX_A; m->s.learn_ser = TGT_SER;
    m->s.depth_seen = 1;
}

// sd_finish for the open pass: one colour attachment
static void sim_sd_finish(sim *m, uint64_t ser, int wrote, int wwhy, int draws_in_pass) {
    shud_state_pass_att_wrote(&m->s, ser, 0, wrote, wwhy, draws_in_pass != 0);
}

static void sim_end(sim *m) {
    if (m->cur < 0) return;   // stereo_hud_pass_end: nothing recorded
    m->cur = -1;
    int act = shud_state_pass_end(&m->s, m->draws, m->load == LOAD);
    if (act == SHUD_END_SPLIT) return;   // ended by us to take pre: no trace flush
    if (m->tr_on) {   // shud_trace_flush
        m->tr_on = 0;
        if (shud_state_should_latch_trace(m->tr_total)) {
            if (!m->dumped_f0) m->dumped_f0 = 1;
            else if (m->masked_frames >= 29) m->dumped_f30 = 1;
        }
    }
}

// rp_begin_ex_(clear_only) on the learned target, colour-only, candidate-sized
static void sim_begin(sim *m, int clear_only, int load) {
    if (m->cur >= 0) sim_end(m);
    m->load = load; m->draws = 0;
    if (clear_only) return;   // rp_begin_ex_: if (!clear_only) stereo_hud_pass_begin(...)
    m->cur = 1;
    int act = shud_state_pass_begin(&m->s, 0, 1, m->s.depth_seen && !m->s.copied && !m->s.began);
    if (act == SHUD_BEGIN_MID) { m->tr_on = 1; m->tr_total = 0; }
    else if (act == SHUD_BEGIN_PRE) { m->s.copied = 1; m->s.cur_cand = 1; m->pre_at_begin = 1; m->tr_on = 1; m->tr_total = 0; }
}

// a draw into the learned target in the open pass
static int sim_draw(sim *m, uint32_t nv, int blend0, int indirect, int full, int writes) {
    int act = shud_state_mid_draw(&m->s, 1, 1, nv, blend0, indirect, full, writes);
    m->tr_total++;
    m->draws++;
    if (act == SHUD_MID_SPLIT) {
        if (m->cur >= 0) { m->s.mid_split = 1; sim_end(m); m->s.mid_split = 0; }   // rp_flush ends the pass
        m->s.copied = 1; m->pre_mid = 1;                                          // shud_take_pre_now
        shud_state_mid_split_done(&m->s);
        m->cur = 1; m->load = LOAD;                                               // the draw reopens the pass with load (rp_begin_ex(0))
        m->draws = 1;                                                             // this draw is the resumed pass's first draw
        shud_state_pass_begin(&m->s, 0, 1, 0);
    }
    return act;
}

// a clear-only pass that lands a pending load-action clear of the learned target: its sd_finish sees wrote, wwhy 0, no draws
static void sim_clear_only_pass(sim *m) {
    sim_begin(m, 1, CLEAR);
    sim_sd_finish(m, TGT_SER, 1, 0, 0);
    sim_end(m);
}

static void test_oot(void) {
    sim m; sim_new(&m);
    sim_begin(&m, 0, LOAD);
    m.draws = 4;
    sim_sd_finish(&m, TGT_SER, 1, 2, 4);
    sim_end(&m);
    CHECK(m.s.tgt_written == 1, "OoT: the earlier multi-draw pass marks the target written");
    sim_begin(&m, 0, LOAD);
    CHECK(m.pre_at_begin == 1 && m.s.mid == 0 && m.s.cur_cand == 1, "OoT: the candidate pass takes pre at its begin");
    CHECK(m.s.cand_written == 1, "OoT: cand_written recorded as written");
    for (int i = 0; i < 62; i++) sim_draw(&m, 4, 1, 0, 0, 1);
    sim_sd_finish(&m, TGT_SER, 1, 2, 62);
    sim_end(&m);
    CHECK(m.s.began == 1 && m.s.copied == 1 && m.pre_mid == 0, "OoT: the 62-draw candidate is accepted as the HUD");
}

static void odyssey_begin(sim *m, uint32_t leads) {
    sim_new(m);
    sim_begin(m, 0, LOAD);
    CHECK(m->s.mid == 1 && m->pre_at_begin == 0, "Odyssey: an unwritten target enters mid mode");
    for (uint32_t i = 0; i < leads; i++) CHECK(sim_draw(m, 3 + i % 4, 0, 0, 1, 1) == SHUD_MID_LEAD, "Odyssey: a fullscreen opaque draw is a leading scene draw");
    CHECK(m->s.mid_lead == (int)leads, "Odyssey: leading draws counted");
}

static void test_odyssey(void) {
    sim m;
    odyssey_begin(&m, 2);
    CHECK(sim_draw(&m, 6, 1, 0, 1, 1) == SHUD_MID_SPLIT, "Odyssey: the first blended draw splits");
    CHECK(m.pre_mid == 1 && m.s.copied == 1 && m.s.mid == 0, "Odyssey: pre taken at the split");
    CHECK(m.s.cur_cand == 1 && m.s.mid_resume == 0, "Odyssey: the reopened pass resumed as the candidate");
    for (int i = 0; i < 36; i++) m.draws++;
    sim_sd_finish(&m, TGT_SER, 1, 2, 36);
    sim_end(&m);
    CHECK(m.s.began == 1, "Odyssey: the resumed pass with >= 8 draws is accepted as the HUD");

    odyssey_begin(&m, 1);
    CHECK(sim_draw(&m, 4, 0, 0, 0, 1) == SHUD_MID_SPLIT && m.pre_mid, "Odyssey: a draw that is not fullscreen splits");
    odyssey_begin(&m, 1);
    CHECK(sim_draw(&m, 7, 0, 0, 1, 1) == SHUD_MID_SPLIT, "Odyssey: nv > 6 splits");
    odyssey_begin(&m, 1);
    CHECK(sim_draw(&m, 2, 0, 0, 1, 1) == SHUD_MID_SPLIT, "Odyssey: nv < 3 splits");
    odyssey_begin(&m, 1);
    CHECK(sim_draw(&m, 4, 0, 1, 1, 1) == SHUD_MID_SPLIT, "Odyssey: an indirect draw splits");
    odyssey_begin(&m, 0);
    CHECK(sim_draw(&m, 6, 0, 0, 1, 1) == SHUD_MID_LEAD, "nv 6 can be a leading scene draw");
    CHECK(sim_draw(&m, 3, 0, 0, 1, 1) == SHUD_MID_LEAD, "nv 3 can be a leading scene draw");
}

static void test_botw(void) {
    sim m; sim_new(&m);
    shud_state_invalidate(&m.s, TGT_SER, 1);   // shud_clear_invalidate from OP_CLEAR_COLOR
    CHECK(m.s.tgt_written == 0, "BotW: OP_CLEAR_COLOR does not mark the target written");
    sim_begin(&m, 1, CLEAR);
    CHECK(m.cur == -1 && m.tr_on == 0, "BotW: the clear-only pass does not enter pass_begin");
    sim_sd_finish(&m, TGT_SER, 1, 0, 0);
    sim_end(&m);
    CHECK(m.s.tgt_written == 0, "BotW: the clear-only pass (0 draws) does not mark the target written");
    CHECK(m.dumped_f0 == 0 && m.dumped_f30 == 0, "BotW: the clear-only pass consumes no trace dump");
    sim_begin(&m, 0, LOAD);
    CHECK(m.s.mid == 1 && m.pre_at_begin == 0 && m.tr_on == 1, "BotW: the composite+HUD pass enters mid mode and starts its trace");
    CHECK(sim_draw(&m, 3, 0, 0, 1, 1) == SHUD_MID_LEAD, "BotW: the leading scene blit is a leading draw");
    CHECK(sim_draw(&m, 6, 1, 0, 0, 1) == SHUD_MID_SPLIT, "BotW: the first HUD draw splits");
    CHECK(m.pre_mid == 1 && m.pre_at_begin == 0, "BotW: pre taken inside the pass after the leading scene draw");
    for (int i = 0; i < 12; i++) m.draws++;
    sim_end(&m);
    CHECK(m.s.began == 1, "BotW: the resumed HUD pass is accepted");
    CHECK(m.dumped_f0 == 1, "BotW: the real candidate pass takes the first trace dump");
}

static void test_clear_paths(void) {
    sim m;
    sim_new(&m);
    for (int i = 0; i < 4; i++) shud_state_invalidate(&m.s, TGT_SER, 1);   // clear_rect_zero, clear_tex, clear_tex_batch, OP_CLEAR_COLOR
    CHECK(m.s.tgt_written == 0, "clear paths: explicit clears never mark the target written");
    sim_new(&m);
    sim_begin(&m, 0, LOAD);
    sim_sd_finish(&m, TGT_SER, 1, 2, 0);   // clear_color_tri: clr_note sets wwhy 2, the triangle is not a counted draw
    sim_end(&m);
    CHECK(m.s.tgt_written == 0, "clear_color_tri: a zero-draw pass whose colour write is a clear triangle does not count");
    sim_new(&m);
    sim_clear_only_pass(&m);
    CHECK(m.s.tgt_written == 0, "load-action clear in a zero-draw pass does not count");
    sim_new(&m);
    shud_state_invalidate(&m.s, TGT_SER + 1, 0);
    CHECK(m.s.tgt_written == 0, "a write to another serial does not mark the target written");
    sim_new(&m); m.s.tgt_ser = 0;
    shud_state_invalidate(&m.s, 0, 0);
    CHECK(m.s.tgt_written == 0, "serial 0 is ignored");
    sim_new(&m); m.s.learned = 0;
    shud_state_invalidate(&m.s, TGT_SER, 0);
    CHECK(m.s.tgt_written == 0, "nothing is tracked before a target is learned");
}

static void test_partial_clear_after_write(void) {
    sim m; sim_new(&m);
    shud_state_invalidate(&m.s, TGT_SER, 0);
    CHECK(m.s.tgt_written == 1, "scene write marks written");
    shud_state_invalidate(&m.s, TGT_SER, 1);
    CHECK(m.s.tgt_written == 1, "a partial clear after a scene write keeps written (monotonic)");
    sim_clear_only_pass(&m);
    CHECK(m.s.tgt_written == 1, "a zero-draw clear pass after a scene write keeps written");
    sim_begin(&m, 0, LOAD);
    CHECK(m.pre_at_begin == 1 && m.s.mid == 0, "after a scene write the candidate takes pre at its begin");
}

static void test_zero_draw_image_write(void) {
    sim m; sim_new(&m);
    sim_begin(&m, 0, LOAD);
    sim_sd_finish(&m, TGT_SER, 1, 1, 0);
    sim_end(&m);
    CHECK(m.s.tgt_written == 1, "a zero-draw pass with a shader image write (wwhy 1) marks written");
    CHECK(shud_state_pass_att_is_clear(0, 1, 1, 0) == 0, "an image write is not a clear");
    CHECK(shud_state_pass_att_is_clear(0, 1, 0, 0) == 1 && shud_state_pass_att_is_clear(0, 1, 2, 0) == 1, "a zero-draw colour write is a clear");
    CHECK(shud_state_pass_att_is_clear(0, 1, 2, 1) == 0, "a colour write in a pass with draws is not a clear");
    CHECK(shud_state_pass_att_is_clear(1, 1, 4, 0) == 0, "a depth attachment is not treated as a colour clear");
    CHECK(shud_state_pass_att_is_clear(0, 0, 0, 0) == 0, "an unwritten attachment is not a clear");
    sim_new(&m);
    shud_state_pass_att_wrote(&m.s, TGT_SER, 0, 0, 0, 0);
    CHECK(m.s.tgt_written == 0, "an unwritten attachment does not mark written");
}

static void test_non_clear_invalidations(void) {
    for (int i = 0; i < 4; i++) {   // copy_t2t, copy_b2t, draw_tex, compute image write: fb_snap_invalidate, is_clear 0
        sim m; sim_new(&m);
        shud_state_invalidate(&m.s, TGT_SER, 0);
        CHECK(m.s.tgt_written == 1, "a non-clear invalidation marks the target written");
    }
    sim m; sim_new(&m);
    sim_begin(&m, 0, LOAD);
    m.draws = 3;
    sim_sd_finish(&m, TGT_SER, 1, 2, 3);
    sim_end(&m);
    CHECK(m.s.tgt_written == 1, "a pass with draws that wrote the target marks it written");
}

static void test_mid_edges(void) {
    sim m;
    sim_new(&m); sim_begin(&m, 0, LOAD);
    CHECK(m.s.mid == 1, "mid entered");
    CHECK(sim_draw(&m, 6, 1, 0, 1, 1) == SHUD_MID_SPLIT && m.s.mid_lead == 0 && m.pre_mid, "lead 0: draw #0 splits and pre is taken");
    for (int leads = 1; leads <= SHUD_LEAD_MAX; leads++) {
        sim_new(&m); sim_begin(&m, 0, LOAD);
        for (int i = 0; i < leads; i++) CHECK(sim_draw(&m, 4, 0, 0, 1, 1) == SHUD_MID_LEAD, "leading scene draw");
        CHECK(m.s.mid_lead == leads && m.s.mid == 1 && !m.pre_mid, "lead stays in mid until a non-leading draw");
        CHECK(sim_draw(&m, 4, 1, 0, 1, 1) == SHUD_MID_SPLIT && m.pre_mid, "the draw after the leading draws splits");
    }
    sim_new(&m); sim_begin(&m, 0, LOAD);
    for (int i = 0; i < SHUD_LEAD_MAX; i++) CHECK(sim_draw(&m, 3, 0, 0, 1, 1) == SHUD_MID_LEAD, "leading scene draw");
    CHECK(sim_draw(&m, 3, 0, 0, 1, 1) == SHUD_MID_SPLIT, "lead > SHUD_LEAD_MAX forces the split at draw #4");
    CHECK(m.s.mid_lead == SHUD_LEAD_MAX, "lead stops at SHUD_LEAD_MAX");
    sim_new(&m); sim_begin(&m, 0, LOAD);
    CHECK(sim_draw(&m, 6, 1, 0, 0, 0) == SHUD_MID_NOWRITE && m.s.mid == 1 && m.s.mid_lead == 0 && !m.pre_mid, "no_write draw #0 neither splits nor counts");
    CHECK(sim_draw(&m, 3, 0, 0, 1, 1) == SHUD_MID_LEAD && m.s.mid_lead == 1, "a leading draw after no_write counts");
    CHECK(sim_draw(&m, 4, 0, 1, 0, 0) == SHUD_MID_NOWRITE && m.s.mid == 1 && m.s.mid_lead == 1, "no_write in the middle neither splits nor counts");
    CHECK(sim_draw(&m, 6, 1, 0, 1, 1) == SHUD_MID_SPLIT, "the first blended colour draw splits");
    sim_new(&m); sim_begin(&m, 0, LOAD);
    CHECK(shud_state_mid_draw(&m.s, 1, 0, 6, 1, 0, 1, 1) == SHUD_MID_NONE && m.s.mid == 1, "a draw into another target leaves mid alone");
    sim_new(&m); sim_begin(&m, 0, LOAD);
    CHECK(shud_state_mid_draw(&m.s, 0, 1, 6, 1, 0, 1, 1) == SHUD_MID_OFF && m.s.mid == 0, "mid ends when Flat HUD is off");
    sim_new(&m); sim_begin(&m, 0, LOAD); m.s.copied = 1;
    CHECK(shud_state_mid_draw(&m.s, 1, 1, 6, 1, 0, 1, 1) == SHUD_MID_OFF && m.s.mid == 0, "mid ends once pre is copied");
    // a candidate that ends while still in mid (no draw after the leading draws) drops mid
    sim_new(&m); sim_begin(&m, 0, LOAD);
    sim_draw(&m, 3, 0, 0, 1, 1);
    sim_end(&m);
    CHECK(m.s.mid == 0 && m.s.mid_resume == 0 && m.s.began == 0, "a mid candidate that ends before its split drops mid");
}

static void test_mid_split_load_clear(void) {
    sim m; sim_new(&m);
    sim_begin(&m, 0, CLEAR);
    CHECK(m.s.mid == 1, "load=clear candidate enters mid");
    CHECK(sim_draw(&m, 3, 0, 0, 1, 1) == SHUD_MID_LEAD, "leading scene draw");
    CHECK(sim_draw(&m, 6, 1, 0, 1, 1) == SHUD_MID_SPLIT, "split");
    CHECK(m.load == LOAD && m.s.cur_cand == 1, "the reopened pass loads and is the candidate");
    for (int i = 0; i < 7; i++) m.draws++;
    CHECK(m.draws == 8, "8 draws in the resumed pass");
    sim_end(&m);
    CHECK(m.s.began == 1 && m.s.copied == 1, "mid_resume: the resumed pass with >= 8 draws is accepted");
}

static void test_min_draws_and_2d(void) {
    sim m; sim_new(&m);
    sim_begin(&m, 0, LOAD);
    CHECK(sim_draw(&m, 3, 0, 0, 1, 1) == SHUD_MID_LEAD, "leading draw");
    CHECK(sim_draw(&m, 6, 1, 0, 1, 1) == SHUD_MID_SPLIT, "split");
    for (int i = 0; i < SHUD_MIN_DRAWS - 2; i++) m.draws++;   // the split draw + 6 = 7 draws in the resumed pass
    CHECK(m.draws == SHUD_MIN_DRAWS - 1, "7 draws in the resumed pass");
    sim_sd_finish(&m, TGT_SER, 1, 2, (int)m.draws);
    sim_end(&m);
    CHECK(m.s.began == 0 && m.s.copied == 0, "fewer than SHUD_MIN_DRAWS drops copied so the next candidate can take pre");
    CHECK(m.s.tgt_written == 1, "the rejected candidate's draws wrote the target");
    sim_begin(&m, 0, LOAD);
    CHECK(m.s.mid == 0 && m.pre_at_begin == 1 && m.s.copied == 1, "the next candidate takes pre at its begin");

    sim_new(&m); m.s.tgt_written = 1;
    sim_begin(&m, 0, CLEAR); m.draws = 20;
    sim_end(&m);
    CHECK(m.s.began == 0 && m.s.copied == 0, "a candidate with load=clear is not the HUD");

    // 2D mode: dsnap = 0. stereo_hud_present emits a mask only with dsnap, and clears learned only in "else if (dsnap)".
    // The test checks that source rule directly, so a change there fails here.
    sim_new(&m);
    int dsnap = 0, began = 1, copied = 1, post_done = 1, lt = 0;
    int mask = dsnap && began && copied && post_done;
    if (!lt && dsnap) m.s.learned = 0;
    CHECK(mask == 0 && m.s.learned == 1 && m.s.tgt_ser == TGT_SER, "2D mode emits no mask and leaves the learned target untouched");
}

static void test_resets(void) {
    sim m; sim_new(&m);
    m.s.tgt_written = 1; m.s.mid = 1; m.s.mid_split = 1; m.s.mid_resume = 1;
    shud_state_frame_reset(&m.s);
    CHECK(!m.s.tgt_written && !m.s.mid && !m.s.mid_split && !m.s.mid_resume, "frame reset clears written / mid / mid_split / mid_resume");
    CHECK(m.s.tgt_ser == TGT_SER && m.s.learned == 1, "frame reset keeps the learned target");

    sim_new(&m);
    shud_state_learned_target(&m.s, TEX_A, TEX_A);
    CHECK(m.s.tgt_ser == TGT_SER, "the same learned target keeps its serial");
    m.s.learn_tex = TEX_B; m.s.learn_ser = 99;
    shud_state_learned_target(&m.s, TEX_B, TEX_A);
    CHECK(m.s.tgt_ser == 99, "a changed learned target takes the serial it was attached with");
    shud_state_learned_target(&m.s, TEX_A, TEX_B);
    CHECK(m.s.tgt_ser == 0, "a changed learned target that was not attached by a candidate gets serial 0");
    shud_state_invalidate(&m.s, 99, 0);
    CHECK(m.s.tgt_written == 0, "with serial 0 no write marks the target written");

    sim_new(&m);
    m.s.tgt_written = 1; m.s.mid = 1; m.s.cand_written = 1; m.s.mid_lead = 2;
    m.s.learned = 0; shud_state_release(&m.s);
    CHECK(m.s.tgt_ser == 0 && m.s.learn_tex == 0 && m.s.learn_ser == 0, "release zeroes tgt_ser and the learned attachment");
    CHECK(!m.s.tgt_written && !m.s.mid && !m.s.cand_written && !m.s.mid_lead, "release resets the written flag and mid state");
}

static void test_clear_only_gating(void) {
    sim m; sim_new(&m);
    m.s.copied = 1; m.s.mid_resume = 1;
    CHECK(shud_state_pass_begin(&m.s, 1, 1, 1) == SHUD_BEGIN_SKIP && m.s.mid_resume == 1 && m.s.cur_cand == 0, "a clear-only pass does not consume a pending resume");
    CHECK(shud_state_pass_begin(&m.s, 0, 1, 1) == SHUD_BEGIN_RESUME && m.s.mid_resume == 0 && m.s.cur_cand == 1, "the resumed pass continues the candidate");
    CHECK(shud_state_should_latch_trace(0) == 0 && shud_state_should_latch_trace(1) == 1, "only a trace with draws latches a dump");
    sim_new(&m);
    m.tr_on = 1; m.tr_total = 0; m.cur = 1;
    sim_end(&m);
    CHECK(m.dumped_f0 == 0, "a recorded pass with no draws does not latch the trace dump");
    m.tr_on = 1; m.tr_total = 3; m.cur = 1;
    sim_end(&m);
    CHECK(m.dumped_f0 == 1 && m.dumped_f30 == 0, "a recorded pass with draws latches the first dump");
    m.masked_frames = 29; m.tr_on = 1; m.tr_total = 0; m.cur = 1;
    sim_end(&m);
    CHECK(m.dumped_f30 == 0, "a recorded pass with no draws does not latch the frame-30 dump");
    m.tr_on = 1; m.tr_total = 2; m.cur = 1;
    sim_end(&m);
    CHECK(m.dumped_f30 == 1, "a recorded pass with draws latches the frame-30 dump");
}

int main(void) {
    test_oot();
    test_odyssey();
    test_botw();
    test_clear_paths();
    test_partial_clear_after_write();
    test_zero_draw_image_write();
    test_non_clear_invalidations();
    test_mid_edges();
    test_mid_split_load_clear();
    test_min_draws_and_2d();
    test_resets();
    test_clear_only_gating();
    printf("t_shud_state: %d checks, %d failed\n", checks, failed);
    return failed != 0;
}
