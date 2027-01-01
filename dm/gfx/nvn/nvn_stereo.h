// Layer 4 peer (visionOS only): 3D portal stereo, depth snapshots, Keep HUD in 2D and DM_STEREO_DIAG.
// Included by nvn_mtl.m (replay), nvn_present.m and the replay .inc files. Empty off visionOS.
#pragma once
#include <TargetConditionals.h>

#if TARGET_OS_VISION
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdatomic.h>
#include <stdint.h>
#include "present_mirror.h"
#include "nvn_shud_state.h"

// Downward hooks into replay (nvn_mtl.m) and its deferred recorder (nvn_rec.h is included by nvn_mtl.m only,
// so the recorder operations are performed there, never here). Registered at startup by nvn_mtl.m.
typedef struct {
    void (*cb_end)(id cb, id<MTLResidencySet> also);
    int (*rec_on)(void);
    int (*rb_started)(void);
    void (*rec_note_wait)(_Atomic uint64_t *slot, uint64_t target);
    // Records the deferred stereo depth snapshot on the encode thread's queue: publish if on the submit thread, then
    // RO_Q_BLOCK waiting for ext_ev (external depth only, before the copy), RO_COMMIT_REAL, RO_SIGNAL of done_ev, RO_NOTE of cmt.
    // Returns 1 when the external wait was recorded.
    int (*snapshot_commit)(id<MTL4CommandBuffer> cb, MTL4CommitOptions *o, id<MTLSharedEvent> ext_ev, uint64_t ext_ev_val,
                           id<MTLSharedEvent> done_ev, uint64_t v, _Atomic uint64_t *cmt);
    void (*replay_copy)(id<MTLTexture> src, id<MTLTexture> dst);   // shud_copy: texture copy on g_cb between passes
    uint64_t (*rt_color_serial)(const void *root);                // serial of the colour target in R.rt whose replay texture has this root, 0 if none
    int (*depth_dontcare)(void);                                  // sdg_depth_dontcare over replay's sd_att / g_sd / g_nsd
    NSUInteger (*mip_extent)(NSUInteger size, NSUInteger level);
    int (*enc_open)(void);                                        // g_enc != nil
    uint64_t (*stat_draw)(void);
    uint64_t (*stat_pass)(void);
    void (*pass_view)(const void **dsrc, unsigned long *dw, unsigned long *dh, uint32_t *dfmt, int *layered, int *hd);
} nvn_stereo_hooks;
void nvn_stereo_set_runtime_hooks(const nvn_stereo_hooks *hooks);

// Called from replay (nvn_mtl.m, nvn_compute_copy.inc)
void stereo_diag_pass_begin(MTL4RenderPassDescriptor *pd);
void stereo_diag_pass_end(void);
void stereo_diag_draw(int dt, unsigned df, int dw);
void stereo_hud_pass_begin(MTL4RenderPassDescriptor *pd, int pre_depth);
void stereo_hud_pass_end(void);

// Replay-side Flat HUD (shud_trace_draw, shud_draw_is_full, shud_mid_draw, shud_depth_edge stay in replay: they read R, S and end passes)
int stereo_portal_on(void);
int stereo_hud_flat_on(void);
void shud_take_pre_now(void);
void shud_diag_mode(int mode, const char *why);
extern shud_state g_shuds;
extern id<MTLTexture> g_shud_target_tex;
#define SHUD_TRACE_MAX 24
typedef struct {
    uint32_t idx, nv, inst;
    int32_t prim;
    uint8_t kind, blend, wmask, discard, dt, dw, full, has_vp, has_sc;
    double vp[4];
    int sc[4];
    const char *act, *why;
} shud_tr_rec;
extern shud_tr_rec g_shud_tr[SHUD_TRACE_MAX];
extern int g_shud_tr_on, g_shud_tr_n, g_shud_tr_total, g_shud_tr_pre_draw;
extern const char *g_shud_tr_pre_kind;
#define g_shud_tgt_written g_shuds.tgt_written
#define g_shud_cand_written g_shuds.cand_written
#define g_shud_tgt_ser g_shuds.tgt_ser
#define g_shud_learn_tex g_shuds.learn_tex
#define g_shud_learn_ser g_shuds.learn_ser
#define g_shud_mid g_shuds.mid
#define g_shud_mid_split g_shuds.mid_split
#define g_shud_mid_resume g_shuds.mid_resume
#define g_shud_mid_lead g_shuds.mid_lead
#define g_shud_mid_lead_v g_shuds.mid_lead_v
#define g_shud_copied g_shuds.copied
#define g_shud_began g_shuds.began
#define g_shud_cur_cand g_shuds.cur_cand
#define g_shud_depth_seen g_shuds.depth_seen
#define g_shud_learned g_shuds.learned

// Called from nvn_present.m
id<MTLSharedEvent> stereo_mirror_event(void);
dm_present_stereo_fn stereo_present_fn(void);
id<MTLTexture> stereo_color_acquire(NSUInteger w, NSUInteger h, MTLPixelFormat pf, MTLTextureUsage usage, int *out_slot, uint64_t *out_tok);
id<MTLTexture> stereo_color_copy_on_cb(id<MTL4CommandBuffer> cb, id<MTLTexture> dr_tex, int *out_slot, uint64_t *out_tok);
void stereo_color_release_ring(void);
int stereo_color_ring_allocated(void);
void stereo_mirror_publish(id<MTL4CommandQueue> q, id<MTLTexture> scolor, int scolor_slot, uint64_t *mirror_v);
void sdepth_retain_token(uint64_t token);
void sdepth_tok_cleanup(uint64_t *tok);
void scolor_tok_cleanup(uint64_t *tok);
void tr_toggle_present_commit(MTL4CommitOptions *o);
void stereo_diag_present(id<MTLTexture> src, const int crop[4], id<MTLSharedEvent> ext_ev, uint64_t ext_ev_val, int ext_frame,
                         id<MTLTexture> *out_depth, uint64_t *out_ev, uint64_t *out_tok, int *out_rev, id<MTLTexture> *out_hud);
id<MTLSharedEvent> stereo_depth_event(void);
void mtl_stereo_ext_frame_seal(void);
void dm_stereo_release_depth(uint64_t token);

#endif
