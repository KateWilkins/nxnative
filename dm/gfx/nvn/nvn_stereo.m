// Layer 4 peer (visionOS only): 3D portal stereo colour and depth rings, the generic scene depth picker, the pre-wipe
// depth capture (SEARLY), Keep HUD in 2D (flat HUD) and the DM_STEREO_DIAG diagnostics. Moved out of nvn_mtl.m when upstream
// split it into modules. Empty on macOS and iOS.
// Depends on Layer 0 (nvn_device.h) and the texture format helper of Layer 2 (nvn_tex_mtl.h). Replay state and the deferred
// recorder (nvn_rec.h, included by nvn_mtl.m only) are reached through nvn_stereo_hooks, registered by nvn_mtl.m at startup.
#import "nvn_stereo.h"
#include "nvn_sdepth_ring.h"
#include "nvn_tex_mtl.h"   // mtl_pf_bytes

#if TARGET_OS_VISION
#import <QuartzCore/QuartzCore.h>
#include "../../host/dm.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MLOG(...) dm_log("[dm] [nvn-mtl] " __VA_ARGS__)

nvn_stereo_hooks g_stereo_hooks;
void nvn_stereo_set_runtime_hooks(const nvn_stereo_hooks *hooks) { if (hooks) g_stereo_hooks = *hooks; else memset(&g_stereo_hooks, 0, sizeof g_stereo_hooks); }

// Replay-owned state and recorder operations, read or run through the hooks (NULL until nvn_mtl.m registers them: answer as "off")
static int rec_on(void) { return g_stereo_hooks.rec_on ? g_stereo_hooks.rec_on() : 0; }
static int stereo_rb_started_(void) { return g_stereo_hooks.rb_started ? g_stereo_hooks.rb_started() : 0; }
#define g_rb_started stereo_rb_started_()
static void stereo_note_wait(_Atomic uint64_t *slot, uint64_t target) { if (g_stereo_hooks.rec_note_wait) g_stereo_hooks.rec_note_wait(slot, target); }
static void cb_end(id cb, id<MTLResidencySet> also) { if (g_stereo_hooks.cb_end) g_stereo_hooks.cb_end(cb, also); }
static void stereo_replay_copy(id<MTLTexture> src, id<MTLTexture> dst) { if (g_stereo_hooks.replay_copy) g_stereo_hooks.replay_copy(src, dst); }
static uint64_t stereo_rt_color_serial(const void *root) { return g_stereo_hooks.rt_color_serial ? g_stereo_hooks.rt_color_serial(root) : 0; }
static int stereo_replay_depth_dontcare(void) { return g_stereo_hooks.depth_dontcare ? g_stereo_hooks.depth_dontcare() : -1; }
static NSUInteger stereo_mip_extent_(NSUInteger size, NSUInteger level) { return g_stereo_hooks.mip_extent ? g_stereo_hooks.mip_extent(size, level) : (level < sizeof(size) * 8 ? MAX(size >> level, 1) : 1); }
#define mip_extent stereo_mip_extent_
static int stereo_replay_enc_(void) { return g_stereo_hooks.enc_open && g_stereo_hooks.enc_open(); }   // g_enc != nil in replay; only tested for truth
#define g_enc stereo_replay_enc_()
#define g_stat_draw (g_stereo_hooks.stat_draw ? g_stereo_hooks.stat_draw() : 0)
#define g_stat_pass (g_stereo_hooks.stat_pass ? g_stereo_hooks.stat_pass() : 0)
typedef struct { const void *dsrc; unsigned long dw, dh; uint32_t dfmt; int layered, hd; } stereo_pass_view;
static stereo_pass_view stereo_pass_(void) { stereo_pass_view v = {0}; if (g_stereo_hooks.pass_view) g_stereo_hooks.pass_view(&v.dsrc, &v.dw, &v.dh, &v.dfmt, &v.layered, &v.hd); return v; }
#define g_pass stereo_pass_()

static int stereo_snapshot_commit(id<MTL4CommandBuffer> cb, MTL4CommitOptions *o, id<MTLSharedEvent> ext_ev, uint64_t ext_ev_val, id<MTLSharedEvent> done_ev, uint64_t v, _Atomic uint64_t *cmt) {
    return g_stereo_hooks.snapshot_commit ? g_stereo_hooks.snapshot_commit(cb, o, ext_ev, ext_ev_val, done_ev, v, cmt) : 0;
}
#if TARGET_OS_VISION
static id<MTLSharedEvent> g_mirror_ev;   // present_now signals it after each present while the stereo/curved colour ring is active (present_mirror.h)
static uint64_t g_mirror_seq;            // present thread only
#endif
static uint64_t g_tr_handed_wait, g_tr_handed_n;
// 3D portal depth tracker, generic scene depth picker, race-free snapshot ring, and Phase 1 diagnostic (DM_STEREO_DIAG=1).
// Active only when 3D Portal is enabled (Settings toggle or DM_STEREO=1) or DM_STEREO_DIAG=1 is set; otherwise each hook costs one cached/atomic check.
static dm_present_stereo_fn g_present_stereo;
static _Atomic int g_stereo_on;
void dm_present_stereo_set(dm_present_stereo_fn fn) { g_present_stereo = fn; }
void dm_stereo_set(int on) { atomic_store_explicit(&g_stereo_on, on ? 1 : 0, memory_order_release); }
static _Atomic int g_stereo_hud_on = 0;   // Settings "Flat HUD", default off
void dm_stereo_hud_set(int on) { atomic_store_explicit(&g_stereo_hud_on, on ? 1 : 0, memory_order_release); }
int stereo_hud_flat_on(void) { return atomic_load_explicit(&g_stereo_hud_on, memory_order_acquire); }
#define SDG_MAX 64
#define SDEPTH_RING 3
typedef struct {
    uint64_t pass; const void *depth; void *depth_ref; unsigned long w, h, samples, layers, level, slice; uint32_t dfmt; int layered, memless;
    int load, store_known, dontcare; double clear; uint64_t draws0; uint32_t draws; uint16_t cmp; int dt_off, dw_seen; int nc; uint32_t cfmt[8];
    int later_uses, later_clears; uint64_t later_first;
    uint32_t dw_draws;   // DM_STEREO_DIAG trace: depth-writing draws of an external pass
} sdg_pass;
static sdg_pass g_sdg[SDG_MAX]; static int g_sdg_n, g_sdg_drop, g_sdg_cur = -1;
static os_unfair_lock g_sdg_mu = OS_UNFAIR_LOCK_INIT;
static uint64_t g_sdg_ext_pass;
static void sdg_vc_reset(void);
static uint64_t g_sdg_presents, g_sdg_passes, g_sdg_last_log; static int g_sdg_logs, g_sdg_prev_n;
// External (Vulkan) depth passes, indexed like g_sdg. While stereo tracking is on: render area and the union of viewport intersect scissor of depth-writing draws.
// DM_STEREO_DIAG=1 only: colour attachment sizes and the distinct viewports and scissors.
#define SDG_GEOM_MAX 8
typedef struct { float x, y, w, h, z0, z1; uint32_t draws; } sdg_vp;
typedef struct { int32_t x, y; uint32_t w, h; uint32_t draws; } sdg_sc;
typedef struct {
    int known, ncolors; int32_t ax, ay; uint32_t aw, ah;
    const void *ctex[8]; unsigned long cw[8], ch[8]; uint32_t cfmt[8];
    sdg_vp vp[SDG_GEOM_MAX]; int nvp, vp_more; uint32_t vp_draws;
    sdg_sc sc[SDG_GEOM_MAX]; int nsc, sc_more;
    int ub; float ux0, uy0, ux1, uy1;
    int region_state; double rx0, ry0, rx1, ry1;   // stereo fallback region: 0 none, 1 recorded, 2 fully clipped, 3 unknown
} sdg_geom;
static sdg_geom g_sdg_geo[SDG_MAX];
// DM_STEREO_DIAG=1 only: the frame's blits, copies and resolves (Vulkan), to see how the presented picture is produced
#define SDG_COPY_MAX 32
typedef struct {
    const char *op; const void *src, *dst; int src_swap, dst_swap; unsigned long sw, sh, dw, dh; uint32_t sfmt, dfmt;
    int sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1;
} sdg_copy;
static sdg_copy g_sdg_cp[SDG_COPY_MAX]; static int g_sdg_cpn, g_sdg_cpdrop;
// DM_STEREO_DIAG=1 only: the frame's color-only passes (no depth attachment, at least one color attachment), for finding where the 2D HUD is drawn
#define SDG_CPASS_MAX 32
typedef struct { uint64_t pass; const void *color0; unsigned long w, h; uint32_t cfmt0; int nc, load; uint64_t draws0; uint32_t draws; } sdg_cpass;
static sdg_cpass g_sdg_c[SDG_CPASS_MAX]; static int g_sdg_cn, g_sdg_cdrop, g_sdg_ccur = -1;
static id<MTLTexture> g_sdepth_tex[SDEPTH_RING], g_sdepth_old[SDEPTH_RING], g_sdepth_ext_pin[SDEPTH_RING];
static uint64_t g_sdepth_ext_wait_val;
static id<MTL4CommandAllocator> g_sdepth_alloc[SDEPTH_RING];
static id<MTL4CommandBuffer> g_sdepth_cb[SDEPTH_RING];
static id<MTLSharedEvent> g_sdepth_ev;
static id<MTLSharedEvent> g_sdepth_cons_ev[SDEPTH_RING];
static sdepth_ring_t g_sdepth_ring;
static os_unfair_lock g_sdepth_ring_mu = OS_UNFAIR_LOCK_INIT;
static uint64_t g_sdepth_seq;
static _Atomic uint64_t g_sdepth_cmt;   // the last stereo depth snapshot the encode thread has committed (its g_sdepth_seq value)
static id<MTLTexture> g_scolor_tex[SDEPTH_RING], g_scolor_old[SDEPTH_RING];
static id<MTLSharedEvent> g_scolor_cons_ev[SDEPTH_RING];
static sdepth_ring_t g_scolor_ring;
static os_unfair_lock g_scolor_ring_mu = OS_UNFAIR_LOCK_INIT;
static int stereo_diag_on(void) {
    static int v = -1;
    if (v < 0) { const char *e = getenv("DM_STEREO_DIAG"); v = e && !strcmp(e, "1");
        if (v) MLOG("[stereo-diag] DM_STEREO_DIAG=1: logs immediately on each 2D->3D depth transition, every 60 presents while depth passes are active (180 while flat), 40 samples at most"); }
    return v;
}
int stereo_portal_on(void) {
    static int env_v = -1;
    if (env_v < 0) { const char *e = getenv("DM_STEREO"); env_v = e && !strcmp(e, "1"); }
    return env_v || atomic_load_explicit(&g_stereo_on, memory_order_acquire);
}
static inline int stereo_track_on(void) { return stereo_portal_on() || stereo_diag_on(); }
static const char *sdg_fmt(uint32_t f) {
    switch ((MTLPixelFormat)f) {
        case MTLPixelFormatDepth16Unorm: return "Depth16Unorm";
        case MTLPixelFormatDepth32Float: return "Depth32Float";
        case MTLPixelFormatDepth32Float_Stencil8: return "Depth32Float_Stencil8";
        case MTLPixelFormatX32_Stencil8: return "X32_Stencil8";
        case MTLPixelFormatStencil8: return "Stencil8";
        case MTLPixelFormatRGBA8Unorm: return "RGBA8Unorm";
        case MTLPixelFormatRGBA8Unorm_sRGB: return "RGBA8Unorm_sRGB";
        case MTLPixelFormatBGRA8Unorm: return "BGRA8Unorm";
        case MTLPixelFormatBGRA8Unorm_sRGB: return "BGRA8Unorm_sRGB";
        case MTLPixelFormatRGB10A2Unorm: return "RGB10A2Unorm";
        case MTLPixelFormatRG11B10Float: return "RG11B10Float";
        case MTLPixelFormatRGBA16Float: return "RGBA16Float";
        case MTLPixelFormatR8Unorm: return "R8Unorm";
        case MTLPixelFormatRG8Unorm: return "RG8Unorm";
        case MTLPixelFormatR16Float: return "R16Float";
        case MTLPixelFormatRG16Float: return "RG16Float";
        case MTLPixelFormatR32Float: return "R32Float";
        case MTLPixelFormatRG32Float: return "RG32Float";
        case MTLPixelFormatR32Uint: return "R32Uint";
        case MTLPixelFormatInvalid: return "none";
        default: return NULL;
    }
}
static const char *sdg_fmt_s(uint32_t f, char *b, size_t n) { const char *s = sdg_fmt(f); if (!s) { snprintf(b, n, "fmt%u", f); s = b; } return s; }
static const char *sdg_load(int l) { return l == MTLLoadActionClear ? "clear" : l == MTLLoadActionLoad ? "load" : "dontcare"; }
static void sdg_reset_table(void) {
    for (int i = 0; i < g_sdg_n; i++) { if (g_sdg[i].depth_ref) { CFRelease(g_sdg[i].depth_ref); g_sdg[i].depth_ref = NULL; } }
    g_sdg_prev_n = g_sdg_n; g_sdg_n = 0; g_sdg_drop = 0; g_sdg_cur = -1; g_sdg_passes = 0;
    g_sdg_cn = 0; g_sdg_cdrop = 0; g_sdg_ccur = -1;
    g_sdg_cpn = 0; g_sdg_cpdrop = 0;
    memset(g_sdg_geo, 0, sizeof g_sdg_geo);   // geometry belongs to the frame's recorded passes only
    if (stereo_diag_on()) sdg_vc_reset();
}
// A color-only pass begins (DM_STEREO_DIAG=1): record its first color attachment, as its base texture so it can be compared with the presented one
static void sdg_cpass_begin(MTL4RenderPassDescriptor *pd) {
    id<MTLTexture> c0 = nil; int nc = 0;
    for (int i = 0; i < 8; i++) if (pd.colorAttachments[i].texture) { if (!c0) c0 = pd.colorAttachments[i].texture; nc++; }
    if (!c0) return;
    if (g_sdg_cn >= SDG_CPASS_MAX) {   // full: drop the oldest, so the passes nearest present (the HUD candidates) are kept
        memmove(&g_sdg_c[0], &g_sdg_c[1], sizeof g_sdg_c[0] * (SDG_CPASS_MAX - 1)); g_sdg_cn = SDG_CPASS_MAX - 1; g_sdg_cdrop++;
    }
    sdg_cpass *c = &g_sdg_c[g_sdg_cn]; memset(c, 0, sizeof *c);
    id<MTLTexture> root = c0; NSUInteger lv = pd.colorAttachments[0].texture == c0 ? pd.colorAttachments[0].level : 0;
    while (root.parentTexture) { lv += root.parentRelativeLevel; root = root.parentTexture; }
    c->pass = g_stat_pass; c->color0 = (__bridge const void *)root; c->w = mip_extent(root.width, lv); c->h = mip_extent(root.height, lv);
    c->cfmt0 = (uint32_t)c0.pixelFormat; c->nc = nc; c->load = (int)(pd.colorAttachments[0].texture == c0 ? pd.colorAttachments[0].loadAction : MTLLoadActionDontCare);
    c->draws0 = g_stat_draw;
    g_sdg_ccur = g_sdg_cn++;
}
// rp_begin_ex_, once the pass's encoder exists: a pass with a depth attachment is added; every recorded depth texture this pass attaches again counts as reused
void stereo_diag_pass_begin(MTL4RenderPassDescriptor *pd) {
    g_sdg_cur = -1; g_sdg_ccur = -1;
    if (!stereo_track_on() || !g_enc) return;
    g_sdg_passes++;
    id<MTLTexture> dt = pd.depthAttachment.texture;
    if ((!dt || !g_pass.dsrc) && stereo_diag_on()) sdg_cpass_begin(pd);
    if (!dt || !g_pass.dsrc) return;
    const void *root = g_pass.dsrc;
    for (int i = 0; i < g_sdg_n; i++) if (g_sdg[i].depth == root) {
        g_sdg[i].later_uses++; if (!g_sdg[i].later_first) g_sdg[i].later_first = g_stat_pass;
        if (pd.depthAttachment.loadAction == MTLLoadActionClear) g_sdg[i].later_clears++;
    }
    if (g_sdg_n >= SDG_MAX) { g_sdg_drop++; return; }
    sdg_pass *p = &g_sdg[g_sdg_n]; memset(p, 0, sizeof *p);
    id<MTLTexture> r = (__bridge id<MTLTexture>)(void *)root;
    p->pass = g_stat_pass; p->depth = root; p->depth_ref = (void *)CFBridgingRetain(r); p->w = (unsigned long)g_pass.dw; p->h = (unsigned long)g_pass.dh;
    p->samples = (unsigned long)dt.sampleCount; p->layers = (unsigned long)r.arrayLength; p->level = (unsigned long)pd.depthAttachment.level; p->slice = (unsigned long)pd.depthAttachment.slice;
    p->dfmt = g_pass.dfmt; p->layered = g_pass.layered || pd.renderTargetArrayLength > 1;
    p->memless = dt.storageMode == MTLStorageModeMemoryless;
    p->load = (int)pd.depthAttachment.loadAction; p->clear = pd.depthAttachment.clearDepth;
    p->draws0 = g_stat_draw;
    for (int i = 0; i < 8; i++) if (pd.colorAttachments[i].texture) { p->cfmt[p->nc++] = (uint32_t)pd.colorAttachments[i].texture.pixelFormat; }
    g_sdg_cur = g_sdg_n++;
}
// draw_body, where the draw's depth-stencil state is bound: the depth compare functions (Metal numbering, bit k = MTLCompareFunction k; a disabled depth test compares ALWAYS) and depth writes
void stereo_diag_draw(int dt, unsigned df, int dw) {   // dt, df, dw: the draw's depth test enable, NVN depth function, depth write enable (S.ds)
    if (g_sdg_cur < 0 || !stereo_track_on()) return;
    sdg_pass *p = &g_sdg[g_sdg_cur];
    if (!g_pass.hd) return;
    if (dt) { unsigned f = df; if (f >= 1 && f <= 8) p->cmp |= (uint16_t)(1u << (f - 1)); } else { p->cmp |= (uint16_t)(1u << MTLCompareFunctionAlways); p->dt_off = 1; }
    if (dw) p->dw_seen = 1;
}
// The depth store action sd_finish is about to set (same decision, read before it runs)
static int sdg_depth_dontcare(void) {   // the depth store action sd_finish is about to set (same decision, read before it runs); computed by replay, which owns sd_att / g_sd / g_nsd
    return stereo_replay_depth_dontcare();
}
// rp_end_at, before sd_finish ends the pass
void stereo_diag_pass_end(void) {
    int ccur = g_sdg_ccur; g_sdg_ccur = -1;
    if (ccur >= 0) g_sdg_c[ccur].draws = (uint32_t)(g_stat_draw - g_sdg_c[ccur].draws0);
    int cur = g_sdg_cur; g_sdg_cur = -1;
    if (cur < 0 || !stereo_track_on()) return;
    sdg_pass *p = &g_sdg[cur];
    p->draws = (uint32_t)(g_stat_draw - p->draws0);
    int dc = sdg_depth_dontcare(); p->store_known = 1; p->dontcare = dc == 1 || p->memless;
}
int mtl_stereo_tracking(void) { return stereo_track_on(); }
void mtl_stereo_ext_pass_begin(void *depth_tex, unsigned long level, unsigned long slice, unsigned long layers,
                               int load_action, double clear_depth, int dontcare,
                               int ncolors, const uint32_t *color_fmts) {
    if (!stereo_track_on() || !depth_tex) return;
    id<MTLTexture> dt = (__bridge id<MTLTexture>)depth_tex;
    id<MTLTexture> root = dt; NSUInteger lv = (NSUInteger)level;
    while (root.parentTexture) { lv += root.parentRelativeLevel; root = root.parentTexture; }
    const void *rp = (__bridge const void *)root;
    os_unfair_lock_lock(&g_sdg_mu);
    g_sdg_cur = -1; g_sdg_passes++;
    uint64_t pno = ++g_sdg_ext_pass;
    for (int i = 0; i < g_sdg_n; i++) if (g_sdg[i].depth == rp) {
        g_sdg[i].later_uses++; if (!g_sdg[i].later_first) g_sdg[i].later_first = pno;
        if (load_action == MTLLoadActionClear) g_sdg[i].later_clears++;
    }
    if (g_sdg_n >= SDG_MAX) { g_sdg_drop++; os_unfair_lock_unlock(&g_sdg_mu); return; }
    sdg_pass *p = &g_sdg[g_sdg_n]; memset(p, 0, sizeof *p);
    p->pass = pno; p->depth = rp; p->depth_ref = (void *)CFBridgingRetain(root);
    p->w = mip_extent(root.width, lv); p->h = mip_extent(root.height, lv);
    p->samples = (unsigned long)dt.sampleCount; p->layers = (unsigned long)root.arrayLength;
    p->level = (unsigned long)lv; p->slice = slice; p->dfmt = (uint32_t)dt.pixelFormat;
    p->layered = layers > 1; p->memless = dt.storageMode == MTLStorageModeMemoryless;
    p->load = load_action; p->clear = clear_depth;
    p->store_known = 1; p->dontcare = (dontcare != 0) || p->memless;
    int nc = ncolors > 8 ? 8 : (ncolors < 0 ? 0 : ncolors);
    for (int i = 0; i < nc; i++) p->cfmt[i] = color_fmts ? color_fmts[i] : 0;
    p->nc = nc;
    g_sdg_cur = g_sdg_n++;
    os_unfair_lock_unlock(&g_sdg_mu);
}
void mtl_stereo_ext_draw(int depth_test, unsigned mtl_cmp_fn, int depth_write) {
    if (!stereo_track_on()) return;
    os_unfair_lock_lock(&g_sdg_mu);
    if (g_sdg_cur >= 0) {
        sdg_pass *p = &g_sdg[g_sdg_cur];
        p->draws++;
        if (depth_test) { if (mtl_cmp_fn < 8) p->cmp |= (uint16_t)(1u << mtl_cmp_fn); }
        else { p->cmp |= (uint16_t)(1u << MTLCompareFunctionAlways); p->dt_off = 1; }
        if (depth_write) { p->dw_seen = 1; p->dw_draws++; }
    }
    os_unfair_lock_unlock(&g_sdg_mu);
}
void mtl_stereo_ext_pass_end(void) {
    os_unfair_lock_lock(&g_sdg_mu);
    g_sdg_cur = -1;
    os_unfair_lock_unlock(&g_sdg_mu);
}
void mtl_stereo_ext_depth_clear(void *depth_tex, unsigned long level, unsigned long slice, double clear_depth) {
    if (!stereo_track_on() || !depth_tex) return;
    id<MTLTexture> dt = (__bridge id<MTLTexture>)depth_tex;
    id<MTLTexture> root = dt; NSUInteger lv = (NSUInteger)level;
    while (root.parentTexture) { lv += root.parentRelativeLevel; root = root.parentTexture; }
    const void *rp = (__bridge const void *)root;
    os_unfair_lock_lock(&g_sdg_mu);
    uint64_t pno = ++g_sdg_ext_pass;
    for (int i = 0; i < g_sdg_n; i++) if (g_sdg[i].depth == rp) {
        g_sdg[i].later_uses++; if (!g_sdg[i].later_first) g_sdg[i].later_first = pno;
        g_sdg[i].later_clears++;
    }
    if (g_sdg_n < SDG_MAX) {
        sdg_pass *p = &g_sdg[g_sdg_n]; memset(p, 0, sizeof *p); g_sdg_n++;
        p->pass = pno; p->depth = rp; p->depth_ref = (void *)CFBridgingRetain(root);
        p->w = mip_extent(root.width, lv); p->h = mip_extent(root.height, lv);
        p->samples = (unsigned long)dt.sampleCount; p->layers = (unsigned long)root.arrayLength;
        p->level = (unsigned long)lv; p->slice = slice; p->dfmt = (uint32_t)dt.pixelFormat;
        p->memless = dt.storageMode == MTLStorageModeMemoryless;
        p->load = MTLLoadActionClear; p->clear = clear_depth; p->store_known = 1; p->dontcare = p->memless;
    } else { g_sdg_drop++; }
    os_unfair_lock_unlock(&g_sdg_mu);
}
// ---------- DM_STEREO_DIAG=1 viewport/scissor/copy diagnostic for external (Vulkan) producers ----------
int mtl_stereo_diag_enabled(void) { return stereo_diag_on(); }
static const void *sdg_root_ptr(void *tex) {
    if (!tex) return NULL;
    id<MTLTexture> r = (__bridge id<MTLTexture>)tex;
    while (r.parentTexture) r = r.parentTexture;
    return (__bridge const void *)r;
}
void mtl_stereo_ext_pass_area(int32_t x, int32_t y, uint32_t w, uint32_t h, int ncolors, void *const *color_tex,
                              const unsigned long *color_w, const unsigned long *color_h, const uint32_t *color_fmts) {
    if (!stereo_track_on()) return;
    os_unfair_lock_lock(&g_sdg_mu);
    if (g_sdg_cur >= 0) {
        sdg_geom *g = &g_sdg_geo[g_sdg_cur]; memset(g, 0, sizeof *g);
        g->known = 1; g->ax = x; g->ay = y; g->aw = w; g->ah = h;
        int nc = !stereo_diag_on() ? 0 : (ncolors > 8 ? 8 : (ncolors < 0 ? 0 : ncolors));
        for (int i = 0; i < nc; i++) {
            g->ctex[i] = color_tex ? sdg_root_ptr(color_tex[i]) : NULL;
            g->cw[i] = color_w ? color_w[i] : 0; g->ch[i] = color_h ? color_h[i] : 0; g->cfmt[i] = color_fmts ? color_fmts[i] : 0;
        }
        g->ncolors = nc;
    }
    os_unfair_lock_unlock(&g_sdg_mu);
}
void mtl_stereo_ext_pass_region(int state, double x0, double y0, double x1, double y1) {
    if (!stereo_track_on()) return;
    os_unfair_lock_lock(&g_sdg_mu);
    if (g_sdg_cur >= 0 && g_sdg_geo[g_sdg_cur].known) {
        sdg_geom *g = &g_sdg_geo[g_sdg_cur];
        if (state == 1) {
            if (!isfinite(x0) || !isfinite(y0) || !isfinite(x1) || !isfinite(y1) || x1 <= x0 || y1 <= y0) g->region_state = 3;
            else if (g->region_state == 1) {
                g->rx0 = fmin(g->rx0, floor(x0)); g->ry0 = fmin(g->ry0, floor(y0));
                g->rx1 = fmax(g->rx1, ceil(x1)); g->ry1 = fmax(g->ry1, ceil(y1));
            } else if (g->region_state != 3) {
                g->region_state = 1; g->rx0 = floor(x0); g->ry0 = floor(y0); g->rx1 = ceil(x1); g->ry1 = ceil(y1);
            }
        } else if (state == 2) { if (!g->region_state) g->region_state = 2; }
        else g->region_state = 3;
    }
    os_unfair_lock_unlock(&g_sdg_mu);
}
void mtl_stereo_ext_draw_geom(const float *vp, uint32_t nvp, const int32_t *sc, uint32_t nsc) {
    if (!stereo_diag_on()) return;
    os_unfair_lock_lock(&g_sdg_mu);
    if (g_sdg_cur >= 0 && g_sdg_geo[g_sdg_cur].known) {
        sdg_geom *g = &g_sdg_geo[g_sdg_cur];
        g->vp_draws++;
        for (uint32_t k = 0; vp && k < nvp; k++) {
            const float *v = vp + 6 * k;
            int j = 0;
            for (; j < g->nvp; j++) if (g->vp[j].x == v[0] && g->vp[j].y == v[1] && g->vp[j].w == v[2] && g->vp[j].h == v[3] && g->vp[j].z0 == v[4] && g->vp[j].z1 == v[5]) break;
            if (j == g->nvp) {
                if (g->nvp >= SDG_GEOM_MAX) { g->vp_more++; continue; }
                g->vp[j] = (sdg_vp){v[0], v[1], v[2], v[3], v[4], v[5], 0}; g->nvp++;
            }
            g->vp[j].draws++;
            float x0 = fminf(v[0], v[0] + v[2]), x1 = fmaxf(v[0], v[0] + v[2]);
            float y0 = fminf(v[1], v[1] + v[3]), y1 = fmaxf(v[1], v[1] + v[3]);   // a negative height (y flip) spans y+h .. y
            if (!g->ub) { g->ub = 1; g->ux0 = x0; g->uy0 = y0; g->ux1 = x1; g->uy1 = y1; }
            else { g->ux0 = fminf(g->ux0, x0); g->uy0 = fminf(g->uy0, y0); g->ux1 = fmaxf(g->ux1, x1); g->uy1 = fmaxf(g->uy1, y1); }
        }
        for (uint32_t k = 0; sc && k < nsc; k++) {
            const int32_t *r = sc + 4 * k;
            int j = 0;
            for (; j < g->nsc; j++) if (g->sc[j].x == r[0] && g->sc[j].y == r[1] && g->sc[j].w == (uint32_t)r[2] && g->sc[j].h == (uint32_t)r[3]) break;
            if (j == g->nsc) {
                if (g->nsc >= SDG_GEOM_MAX) { g->sc_more++; continue; }
                g->sc[j] = (sdg_sc){r[0], r[1], (uint32_t)r[2], (uint32_t)r[3], 0}; g->nsc++;
            }
            g->sc[j].draws++;
        }
    }
    os_unfair_lock_unlock(&g_sdg_mu);
}
void mtl_stereo_ext_copy(const char *op, void *src, int src_swap, unsigned long sw, unsigned long sh, uint32_t sfmt,
                         void *dst, int dst_swap, unsigned long dw, unsigned long dh, uint32_t dfmt,
                         int sx0, int sy0, int sx1, int sy1, int dx0, int dy0, int dx1, int dy1) {
    if (!stereo_diag_on()) return;
    os_unfair_lock_lock(&g_sdg_mu);
    if (g_sdg_cpn >= SDG_COPY_MAX) g_sdg_cpdrop++;
    else {
        sdg_copy *c = &g_sdg_cp[g_sdg_cpn++];
        *c = (sdg_copy){op, sdg_root_ptr(src), sdg_root_ptr(dst), src_swap, dst_swap, sw, sh, dw, dh, sfmt, dfmt, sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1};
    }
    os_unfair_lock_unlock(&g_sdg_mu);
}
// logged right after a depth pass line, only for sampled frames
static void sdg_log_geom(int i) {
    const sdg_geom *g = &g_sdg_geo[i];
    if (!g->known) return;
    char cb[32], buf[1400]; size_t o = 0;
    o += (size_t)snprintf(buf + o, sizeof buf - o, "renderArea %d,%d %ux%u; colors=%d[", g->ax, g->ay, g->aw, g->ah, g->ncolors);
    for (int k = 0; k < g->ncolors; k++)
        o += (size_t)snprintf(buf + o, o < sizeof buf ? sizeof buf - o : 0, "%stex=%p %lux%lu %s", k ? ", " : "", g->ctex[k], g->cw[k], g->ch[k], sdg_fmt_s(g->cfmt[k], cb, sizeof cb));
    MLOG("[stereo-diag]     geom: %s]", buf);
    o = 0; buf[0] = 0;
    for (int k = 0; k < g->nvp; k++) {
        const sdg_vp *v = &g->vp[k];
        o += (size_t)snprintf(buf + o, o < sizeof buf ? sizeof buf - o : 0, "%s(%g,%g %gx%g z %g..%g draws=%u%s)", k ? " " : "", v->x, v->y, v->w, v->h, v->z0, v->z1, v->draws,
                              v->h < 0 ? " y-flip" : "");
    }
    MLOG("[stereo-diag]     depth-writing draws=%u viewports=%d%s: %s", g->vp_draws, g->nvp, g->vp_more ? " (more distinct, not kept)" : "", g->nvp ? buf : "none");
    o = 0; buf[0] = 0;
    for (int k = 0; k < g->nsc; k++) {
        const sdg_sc *r = &g->sc[k];
        o += (size_t)snprintf(buf + o, o < sizeof buf ? sizeof buf - o : 0, "%s(%d,%d %ux%u draws=%u)", k ? " " : "", r->x, r->y, r->w, r->h, r->draws);
    }
    MLOG("[stereo-diag]     depth-writing scissors=%d%s: %s", g->nsc, g->sc_more ? " (more distinct, not kept)" : "", g->nsc ? buf : "none");
    if (g->ub) MLOG("[stereo-diag]     viewport union: %g,%g .. %g,%g (%gx%g)", g->ux0, g->uy0, g->ux1, g->uy1, g->ux1 - g->ux0, g->uy1 - g->uy0);
}
static void sdg_log_copies(id<MTLTexture> src) {
    id<MTLTexture> sroot = src; while (sroot && sroot.parentTexture) sroot = sroot.parentTexture;
    char fb[32], db[32];
    MLOG("[stereo-diag]   blits/copies/resolves this frame: %d%s", g_sdg_cpn, g_sdg_cpdrop ? " (table full, later ones not recorded)" : "");
    for (int i = 0; i < g_sdg_cpn; i++) {
        const sdg_copy *c = &g_sdg_cp[i];
        const char *tag = "";
        if (c->dst_swap && sroot && c->dst == (__bridge const void *)sroot) tag = " [dst == PRESENTED]";
        else if (c->dst_swap) tag = " [dst swapchain]";
        else if (c->src_swap) tag = " [src swapchain]";
        MLOG("[stereo-diag]     %s: src=%p%s %lux%lu %s (%d,%d)-(%d,%d) -> dst=%p%s %lux%lu %s (%d,%d)-(%d,%d)%s", c->op,
             c->src, c->src_swap ? " swap" : "", c->sw, c->sh, sdg_fmt_s(c->sfmt, fb, sizeof fb), c->sx0, c->sy0, c->sx1, c->sy1,
             c->dst, c->dst_swap ? " swap" : "", c->dw, c->dh, sdg_fmt_s(c->dfmt, db, sizeof db), c->dx0, c->dy0, c->dx1, c->dy1, tag);
    }
}
#include <stdarg.h>
// ---------- DM_STEREO_DIAG=1 Vulkan colour-only pass diagnostic ----------
#define SDG_VC_MAX 16
#define SDG_VC_DETAILS 4
typedef struct { mtl_sdg_tex t; uint32_t draws; } sdg_vc_sample;
typedef struct { uint32_t draw; int scene; mtl_sdg_detail d; } sdg_vc_detail;
typedef struct {
    uint32_t seq; uint64_t after_depth; int has_depth, swap;
    int32_t ax, ay; uint32_t aw, ah;
    int ncolors; mtl_sdg_tex colors[8];
    uint32_t draws;
    sdg_vp vp[SDG_GEOM_MAX]; int nvp, vp_more;
    sdg_sc sc[SDG_GEOM_MAX]; int nsc, sc_more;
    sdg_vc_sample samples[MTL_SDG_SAMPLES]; int nsamples, samples_more;
    sdg_vc_detail details[SDG_VC_DETAILS]; int ndetails, details_more;
    int scene_draw;
} sdg_vc;
static sdg_vc g_sdg_vc[SDG_VC_MAX], g_sdg_vc_cur;
static int g_sdg_vc_n, g_sdg_vc_drop, g_sdg_vc_total, g_sdg_vc_open;

static int sdg_vc_is_scene(void *tex) {
    if (!stereo_diag_on()) return 0;
    if (!tex) return 0;
    for (int i = 0; i < g_sdg_n; i++) if (g_sdg_geo[i].known)
        for (int k = 0; k < g_sdg_geo[i].ncolors; k++) if (g_sdg_geo[i].ctex[k] == tex) return 1;
    return 0;
}
static int sdg_vc_priority(const sdg_vc *p) {
    if (!stereo_diag_on()) return 0;
    int scene = 0;
    for (int k = 0; k < p->nsamples; k++) if (sdg_vc_is_scene(p->samples[k].t.tex)) scene = 1;
    if (p->swap) return scene ? 4 : 3;
    if (scene) return 2;
    return p->draws ? 1 : 0;
}
// Called with g_sdg_mu held. When full, a pass into the swapchain or one sampling the scene colour replaces a less important pass.
static void sdg_vc_commit(void) {
    if (!stereo_diag_on() || !g_sdg_vc_open) return;
    g_sdg_vc_open = 0;
    g_sdg_vc_cur.seq = (uint32_t)++g_sdg_vc_total;
    if (g_sdg_vc_n < SDG_VC_MAX) { g_sdg_vc[g_sdg_vc_n++] = g_sdg_vc_cur; return; }
    g_sdg_vc_drop++;
    int low = 0, lowp = sdg_vc_priority(&g_sdg_vc[0]);
    for (int i = 1; i < SDG_VC_MAX; i++) { int pr = sdg_vc_priority(&g_sdg_vc[i]); if (pr < lowp) { low = i; lowp = pr; } }
    if (sdg_vc_priority(&g_sdg_vc_cur) > lowp) {
        memmove(&g_sdg_vc[low], &g_sdg_vc[low + 1], sizeof g_sdg_vc[0] * (size_t)(SDG_VC_MAX - low - 1));
        g_sdg_vc[SDG_VC_MAX - 1] = g_sdg_vc_cur;
    }
}
static void sdg_vc_reset(void) {
    if (!stereo_diag_on()) return;
    g_sdg_vc_n = g_sdg_vc_drop = g_sdg_vc_total = 0;
    g_sdg_vc_open = 0;
}
void mtl_stereo_ext_cpass_begin(int32_t x, int32_t y, uint32_t w, uint32_t h, int has_depth, int ncolors, const mtl_sdg_tex *colors) {
    if (!stereo_diag_on()) return;
    os_unfair_lock_lock(&g_sdg_mu);
    sdg_vc_commit();
    if (colors && ncolors > 0) {
        memset(&g_sdg_vc_cur, 0, sizeof g_sdg_vc_cur);
        g_sdg_vc_cur.ax = x; g_sdg_vc_cur.ay = y; g_sdg_vc_cur.aw = w; g_sdg_vc_cur.ah = h; g_sdg_vc_cur.has_depth = has_depth;
        g_sdg_vc_cur.after_depth = g_sdg_ext_pass;
        g_sdg_vc_cur.ncolors = ncolors > 8 ? 8 : ncolors;
        for (int i = 0; i < g_sdg_vc_cur.ncolors; i++) {
            g_sdg_vc_cur.colors[i] = colors[i];
            g_sdg_vc_cur.colors[i].tex = (void *)sdg_root_ptr(colors[i].tex);
            if (colors[i].swap) g_sdg_vc_cur.swap = 1;
        }
        g_sdg_vc_open = 1;
    }
    os_unfair_lock_unlock(&g_sdg_mu);
}
void mtl_stereo_ext_cpass_end(void) {
    if (!stereo_diag_on()) return;
    os_unfair_lock_lock(&g_sdg_mu);
    sdg_vc_commit();
    os_unfair_lock_unlock(&g_sdg_mu);
}
static void sdg_vc_add_samples(const mtl_sdg_tex *samples, uint32_t nsamples, int samples_more) {
    if (!stereo_diag_on() || !g_sdg_vc_open) return;
    sdg_vc *p = &g_sdg_vc_cur;
    if (samples_more) p->samples_more = 1;
    for (uint32_t k = 0; samples && k < nsamples; k++) {
        mtl_sdg_tex t = samples[k]; t.tex = (void *)sdg_root_ptr(t.tex);
        if (!t.tex) continue;
        int scene = sdg_vc_is_scene(t.tex);
        if (scene) p->scene_draw = 1;
        int j = 0;
        for (; j < p->nsamples; j++) if (p->samples[j].t.tex == t.tex) break;
        if (j == p->nsamples) {
            if (p->nsamples >= MTL_SDG_SAMPLES) {
                p->samples_more = 1;
                if (!scene) continue;
                int r = MTL_SDG_SAMPLES - 1;
                for (; r >= 0; r--) if (!sdg_vc_is_scene(p->samples[r].t.tex)) break;
                if (r < 0) continue;
                j = r;
            } else p->nsamples++;
            p->samples[j] = (sdg_vc_sample){t, 0};
        }
        p->samples[j].draws++;
    }
}
int mtl_stereo_ext_cpass_samples(const mtl_sdg_tex *samples, uint32_t nsamples, int samples_more) {
    if (!stereo_diag_on()) return 0;
    int ret = 0;
    os_unfair_lock_lock(&g_sdg_mu);
    sdg_vc_add_samples(samples, nsamples, samples_more);
    if (g_sdg_vc_open) ret = 1 | (g_sdg_vc_cur.swap ? 2 : 0) | (g_sdg_vc_cur.scene_draw ? 4 : 0);
    os_unfair_lock_unlock(&g_sdg_mu);
    return ret;
}
int mtl_stereo_ext_cpass_draw(int depth_write, const float *vp, uint32_t nvp, const int32_t *sc, uint32_t nsc,
                              const mtl_sdg_tex *samples, uint32_t nsamples, int samples_more) {
    if (!stereo_diag_on()) return 0;
    int ret = 0;
    os_unfair_lock_lock(&g_sdg_mu);
    if (g_sdg_vc_open) {
        sdg_vc *p = &g_sdg_vc_cur;
        if (p->has_depth && depth_write) { g_sdg_vc_open = 0; }   // a depth-writing pass is described by the existing depth pass log
        else {
            p->draws++; p->scene_draw = 0;
            for (uint32_t k = 0; vp && k < nvp; k++) {
                const float *v = vp + 6 * k; int j = 0;
                for (; j < p->nvp; j++) if (p->vp[j].x == v[0] && p->vp[j].y == v[1] && p->vp[j].w == v[2] && p->vp[j].h == v[3] && p->vp[j].z0 == v[4] && p->vp[j].z1 == v[5]) break;
                if (j == p->nvp) {
                    if (p->nvp >= SDG_GEOM_MAX) { p->vp_more++; continue; }
                    p->vp[j] = (sdg_vp){v[0], v[1], v[2], v[3], v[4], v[5], 0}; p->nvp++;
                }
                p->vp[j].draws++;
            }
            for (uint32_t k = 0; sc && k < nsc; k++) {
                const int32_t *r = sc + 4 * k; int j = 0;
                for (; j < p->nsc; j++) if (p->sc[j].x == r[0] && p->sc[j].y == r[1] && p->sc[j].w == (uint32_t)r[2] && p->sc[j].h == (uint32_t)r[3]) break;
                if (j == p->nsc) {
                    if (p->nsc >= SDG_GEOM_MAX) { p->sc_more++; continue; }
                    p->sc[j] = (sdg_sc){r[0], r[1], (uint32_t)r[2], (uint32_t)r[3], 0}; p->nsc++;
                }
                p->sc[j].draws++;
            }
            sdg_vc_add_samples(samples, samples ? nsamples : 0, samples_more);
            ret = 1 | (p->swap ? 2 : 0) | (p->scene_draw ? 4 : 0);
        }
    }
    os_unfair_lock_unlock(&g_sdg_mu);
    return ret;
}
// detail == NULL asks whether the current draw's details should be gathered; otherwise stores them.
static int sdg_vc_detail_slot(const sdg_vc *p) {
    if (!stereo_diag_on()) return -1;
    if (!p->swap && !p->scene_draw) return -1;
    if (p->ndetails < SDG_VC_DETAILS) return p->ndetails;
    if (p->scene_draw) for (int i = SDG_VC_DETAILS - 1; i >= 0; i--) if (!p->details[i].scene) return i;
    return -1;
}
int mtl_stereo_ext_cpass_detail(const mtl_sdg_detail *detail) {
    if (!stereo_diag_on()) return 0;
    int ret = 0;
    os_unfair_lock_lock(&g_sdg_mu);
    if (g_sdg_vc_open && g_sdg_vc_cur.draws) {
        sdg_vc *p = &g_sdg_vc_cur;
        int slot = sdg_vc_detail_slot(p);
        if (slot >= 0) {
            ret = 1;
            if (detail) {
                if (slot == p->ndetails) p->ndetails++; else p->details_more++;
                p->details[slot].draw = p->draws; p->details[slot].scene = p->scene_draw;
                p->details[slot].d = *detail;
            }
        } else if (!detail && (p->swap || p->scene_draw)) p->details_more++;
    }
    os_unfair_lock_unlock(&g_sdg_mu);
    return ret;
}
static void sdg_vc_add(char *b, size_t n, size_t *o, const char *fmt, ...) __attribute__((format(printf, 4, 5)));
static void sdg_vc_add(char *b, size_t n, size_t *o, const char *fmt, ...) {
    if (!stereo_diag_on()) return;
    if (*o >= n) return;
    va_list ap; va_start(ap, fmt);
    int k = vsnprintf(b + *o, n - *o, fmt, ap);
    va_end(ap);
    if (k > 0) *o = (size_t)k >= n - *o ? n - 1 : *o + (size_t)k;
}
static void sdg_vc_log_pass(const sdg_vc *p, uint32_t seq, const void *presented) {
    if (!stereo_diag_on()) return;
    char cb[32], buf[1600]; size_t o = 0; buf[0] = 0;
    for (int k = 0; k < p->ncolors; k++) {
        const mtl_sdg_tex *t = &p->colors[k];
        const char *tag = !t->swap ? "" : presented && t->tex == presented ? " [dst == PRESENTED]" : " [swap]";
        sdg_vc_add(buf, sizeof buf, &o, "%stex=%p %lux%lu %s%s", k ? ", " : "", t->tex, t->w, t->h, sdg_fmt_s(t->fmt, cb, sizeof cb), tag);
        if (t->level) sdg_vc_add(buf, sizeof buf, &o, " level=%lu", t->level);
    }
    MLOG("[stereo-diag]     cpass %u: renderArea %d,%d %ux%u; colors=[%s]; depth=%s; after depth pass %llu; draws=%u",
         seq, p->ax, p->ay, p->aw, p->ah, buf, p->has_depth ? "attached, no depth writes" : "none", (unsigned long long)p->after_depth, p->draws);
    o = 0; buf[0] = 0;
    for (int k = 0; k < p->nvp; k++) {
        const sdg_vp *v = &p->vp[k];
        sdg_vc_add(buf, sizeof buf, &o, "%s(%g,%g %gx%g z %g..%g draws=%u%s)", k ? " " : "", v->x, v->y, v->w, v->h, v->z0, v->z1, v->draws, v->h < 0 ? " y-flip" : "");
    }
    MLOG("[stereo-diag]       cpass %u: viewports=%d%s: %s", seq, p->nvp, p->vp_more ? " (more distinct, not kept)" : "", p->nvp ? buf : "none");
    o = 0; buf[0] = 0;
    for (int k = 0; k < p->nsc; k++) {
        const sdg_sc *r = &p->sc[k];
        sdg_vc_add(buf, sizeof buf, &o, "%s(%d,%d %ux%u draws=%u)", k ? " " : "", r->x, r->y, r->w, r->h, r->draws);
    }
    MLOG("[stereo-diag]       cpass %u: scissors=%d%s: %s", seq, p->nsc, p->sc_more ? " (more distinct, not kept)" : "", p->nsc ? buf : "none");
    o = 0; buf[0] = 0;
    for (int k = 0; k < p->nsamples; k++) {
        const sdg_vc_sample *s = &p->samples[k];
        sdg_vc_add(buf, sizeof buf, &o, "%stex=%p %lux%lu %s%s", k ? ", " : "", s->t.tex, s->t.w, s->t.h, sdg_fmt_s(s->t.fmt, cb, sizeof cb),
                   sdg_vc_is_scene(s->t.tex) ? " [scene color]" : "");
        if (s->t.swap) sdg_vc_add(buf, sizeof buf, &o, " [swap]");
        sdg_vc_add(buf, sizeof buf, &o, " draws=%u", s->draws);
    }
    MLOG("[stereo-diag]       cpass %u: samples=[%s]%s", seq, buf, p->samples_more ? " (more distinct, not kept)" : "");
    int order[SDG_VC_DETAILS];
    for (int i = 0; i < p->ndetails; i++) {
        int j = i;
        while (j > 0 && p->details[order[j - 1]].draw > p->details[i].draw) { order[j] = order[j - 1]; j--; }
        order[j] = i;
    }
    for (int q = 0; q < p->ndetails; q++) {
        const sdg_vc_detail *dd = &p->details[order[q]]; const mtl_sdg_detail *d = &dd->d;
        MLOG("[stereo-diag]       cpass %u: verts: draw=%u %s count=%u instances=%u first=%u vs=%s fs=%s vertex buffers=%d%s",
             seq, dd->draw, d->kind == 1 ? "indexed" : d->kind == 2 ? "indirect" : "non-indexed", d->count, d->inst, d->first,
             d->vs[0] ? d->vs : "-", d->fs[0] ? d->fs : "-", d->nvb, d->vb_more ? " (more, not kept)" : "");
        for (int b = 0; b < d->nvb; b++) {
            const mtl_sdg_vb *vb = &d->vb[b];
            o = 0; buf[0] = 0;
            for (int v = 0; v < vb->n && v < 6; v++) {
                sdg_vc_add(buf, sizeof buf, &o, "%sv%d=(", v ? " " : "", v);
                for (int f = 0; f < vb->nfloat[v] && f < 8; f++) sdg_vc_add(buf, sizeof buf, &o, "%s%g", f ? "," : "", vb->f[v][f]);
                sdg_vc_add(buf, sizeof buf, &o, ")");
            }
            MLOG("[stereo-diag]       cpass %u: verts: draw=%u binding=%u stride=%llu %s%s%s", seq, dd->draw, vb->binding,
                 (unsigned long long)vb->stride, buf, vb->note && buf[0] ? " " : "", vb->note ? vb->note : "");
        }
        for (int k = 0; k < d->npush; k++) {
            const mtl_sdg_const *c = &d->push[k]; o = 0; buf[0] = 0;
            for (uint32_t f = 0; f < c->n && f < 16; f++) sdg_vc_add(buf, sizeof buf, &o, "%s%g", f ? "," : "", c->f[f]);
            MLOG("[stereo-diag]       cpass %u: push: draw=%u stage=%d [%s]", seq, dd->draw, c->stage, buf);
        }
        for (int k = 0; k < d->nuni; k++) {
            const mtl_sdg_const *c = &d->uni[k]; o = 0; buf[0] = 0;
            for (uint32_t f = 0; f < c->n && f < 16; f++) sdg_vc_add(buf, sizeof buf, &o, "%s%g", f ? "," : "", c->f[f]);
            MLOG("[stereo-diag]       cpass %u: uniform: draw=%u stage=%d set=%d binding=%d [%s]", seq, dd->draw, c->stage, c->set, c->binding, buf);
        }
        if (d->uni_more) MLOG("[stereo-diag]       cpass %u: uniform: draw=%u (more, not kept)", seq, dd->draw);
    }
    if (p->details_more) MLOG("[stereo-diag]       cpass %u: more draw details (more, not kept)", seq);
}
static void sdg_vc_log(id<MTLTexture> src) {
    if (!stereo_diag_on()) return;
    // Keep the existing logging call under the same lock; include a pass that is still open at present without closing its recording.
    int was_open = g_sdg_vc_open;
    if (was_open) sdg_vc_commit();
    MLOG("[stereo-diag]   color-only passes: %d", g_sdg_vc_n);
    if (g_sdg_vc_drop) MLOG("[stereo-diag]   color-only passes: %d not recorded out of %d (more, not kept)", g_sdg_vc_drop, g_sdg_vc_total);
    id<MTLTexture> sroot = src; while (sroot && sroot.parentTexture) sroot = sroot.parentTexture;
    for (int i = 0; i < g_sdg_vc_n; i++) sdg_vc_log_pass(&g_sdg_vc[i], g_sdg_vc[i].seq, (__bridge const void *)sroot);
    if (was_open) MLOG("[stereo-diag]   color-only passes: one pass was still open at present");
}
// ---------- end Vulkan colour-only pass diagnostic ----------
int mtl_stereo_ext_take_depth_wait(void **out_ev, uint64_t *out_val) {
    if (out_ev) *out_ev = NULL;
    if (out_val) *out_val = 0;
    os_unfair_lock_lock(&g_sdepth_ring_mu);
    uint64_t v = g_sdepth_ext_wait_val;
    id<MTLSharedEvent> ev = v ? g_sdepth_ev : nil;
    if (ev && v) g_sdepth_ext_wait_val = 0;
    if (ev && v && stereo_diag_on()) { g_tr_handed_wait = v; g_tr_handed_n++; }
    os_unfair_lock_unlock(&g_sdepth_ring_mu);
    if (!ev || !v) return 0;
    if (out_ev) *out_ev = (__bridge void *)ev;
    if (out_val) *out_val = v;
    return 1;
}
static void sdg_cmp_s(uint16_t m, char *b, size_t n) {
    static const char *const nm[8] = {"never", "less", "equal", "lequal", "greater", "notequal", "gequal", "always"};
    size_t o = 0; b[0] = 0;
    for (int k = 0; k < 8; k++) if (m >> k & 1) o += (size_t)snprintf(b + o, o < n ? n - o : 0, "%s%s", o ? "|" : "", nm[k]);
    if (!o) snprintf(b, n, "-");
}
static int stereo_depth_fmt_ok(uint32_t f) {
    return f == MTLPixelFormatDepth32Float || f == MTLPixelFormatDepth16Unorm || f == MTLPixelFormatDepth32Float_Stencil8;
}
// Generic scene depth picker: scores unique depth textures drawn this frame that match the presented aspect ratio within ~12%,
// preferring color-attached depth-writing passes, largest pixel area, then most depth-writing draws.
typedef struct { int fallback; unsigned long x, y, w, h; } stereo_region;   // fallback: copy exactly this region of the depth texture
// DM_STEREO_DIAG=1 trace (defined at the end of this visionOS section)
static void tr_toggle_released(void);
static void tr_snapshot_encode(id<MTL4CommandBuffer> cb, id<MTLTexture> dst, int rev, uint64_t seq);
static void tr_snappath(int deferred, uint64_t ext_ev_val, int waited, unsigned long cx, unsigned long cy, unsigned long cw, unsigned long ch, const stereo_region *region, uint64_t seq);
static void tr_present_begin(id<MTLTexture> dsrc, const stereo_region *region, int rev, const int crop[4], id<MTLTexture> src, int portal);
static void tr_present_end(id<MTLTexture> dsrc, const stereo_region *region, const int crop[4], id<MTLTexture> src);
static MTL4CommitOptions *tr_toggle_snap_options(void);
void tr_toggle_present_commit(MTL4CommitOptions *o);
static int g_tr_snap_rev;

// Fallback for an external depth texture whose full size does not match the presented aspect: union, over every depth-writing pass of that texture,
// of the recorded viewport/scissor region clamped to the pass's render area and the texture. Native NVN passes record none, so they are never accepted here.
static int stereo_fallback_region(int i, stereo_region *out) {
    const void *cand = g_sdg[i].depth;
    double x0 = 0, y0 = 0, x1 = 0, y1 = 0; int have = 0;
    for (int j = i; j < g_sdg_n; j++) {
        const sdg_pass *p = &g_sdg[j];
        if (p->depth != cand || !p->dw_seen || p->draws == 0) continue;
        const sdg_geom *g = &g_sdg_geo[j];
        if (!g->known || g->region_state == 0 || g->region_state == 3) return 0;   // incomplete geometry: do not guess a region
        if (g->region_state == 2) continue;
        double ax0 = fmax(0.0, (double)g->ax), ay0 = fmax(0.0, (double)g->ay);
        double ax1 = fmin((double)g_sdg[i].w, (double)g->ax + (double)g->aw);
        double ay1 = fmin((double)g_sdg[i].h, (double)g->ay + (double)g->ah);
        double a = floor(fmax(g->rx0, ax0)), b = floor(fmax(g->ry0, ay0));
        double c = ceil(fmin(g->rx1, ax1)), d = ceil(fmin(g->ry1, ay1));
        if (c <= a || d <= b) continue;
        if (!have) { have = 1; x0 = a; y0 = b; x1 = c; y1 = d; }
        else { x0 = fmin(x0, a); y0 = fmin(y0, b); x1 = fmax(x1, c); y1 = fmax(y1, d); }
    }
    if (!have) return 0;
    *out = (stereo_region){1, (unsigned long)x0, (unsigned long)y0, (unsigned long)(x1 - x0), (unsigned long)(y1 - y0)};
    return out->w >= 256 && out->h >= 144;
}

static id<MTLTexture> stereo_pick_depth(id<MTLTexture> src, const int crop[4], int *out_rev_z, stereo_region *out_rect) {
    if (out_rev_z) *out_rev_z = 0;
    if (out_rect) *out_rect = (stereo_region){0};
    if (!src || g_sdg_n <= 0) return nil;
    unsigned long pw = (crop && crop[2] > 0) ? (unsigned long)crop[2] : (unsigned long)src.width;
    unsigned long ph = (crop && crop[3] > 0) ? (unsigned long)crop[3] : (unsigned long)src.height;
    if (pw < 64 || ph < 64) return nil;
    double pres_aspect = (double)pw / (double)ph;
    int best_idx = -1, best_color = -1, best_rev = 0, best_tier = 0;
    stereo_region best_rect = {0};
    uint64_t best_area = 0, best_draws = 0;
    for (int i = 0; i < g_sdg_n; i++) {
        const void *cand = g_sdg[i].depth;
        int seen = 0;
        for (int j = 0; j < i; j++) if (g_sdg[j].depth == cand) { seen = 1; break; }
        if (seen) continue;
        sdg_pass *p0 = &g_sdg[i];
        if (p0->memless || p0->samples != 1 || p0->layered || p0->layers != 1 || p0->level != 0 || p0->slice != 0) continue;
        if (!stereo_depth_fmt_ok(p0->dfmt) || p0->w < 256 || p0->h < 144) continue;
        double cand_aspect = (double)p0->w / (double)p0->h;
        double rel = cand_aspect / pres_aspect - 1.0;
        int tier = 0;
        stereo_region rect = {0};
        if (rel < -0.12 || rel > 0.12) {
            // tier 1, strictly below every full-texture match: the region the depth-writing draws actually cover
            if (!stereo_fallback_region(i, &rect)) continue;
            double rrel = ((double)rect.w / (double)rect.h) / pres_aspect - 1.0;
            if (rrel < -0.12 || rrel > 0.12) continue;
            tier = 1;
        }
        uint64_t dw_draws = 0; int has_color = 0, last_dw = -1, has_clear = 0; double last_clear = 1.0; uint16_t dw_cmp = 0;
        for (int j = i; j < g_sdg_n; j++) {
            if (g_sdg[j].depth != cand) continue;
            if (g_sdg[j].dw_seen && g_sdg[j].draws > 0) {
                dw_draws += g_sdg[j].draws;
                if (g_sdg[j].nc > 0) has_color = 1;
                last_dw = j;
                dw_cmp |= g_sdg[j].cmp;
            }
        }
        if (last_dw < 0 || dw_draws == 0) continue;
        if (g_sdg[last_dw].later_clears > 0) continue;
        for (int j = i; j <= last_dw; j++) {
            if (g_sdg[j].depth == cand && g_sdg[j].load == MTLLoadActionClear) { has_clear = 1; last_clear = g_sdg[j].clear; }
        }
        int rev = 0;
        if (has_clear) {
            rev = last_clear < 0.5 ? 1 : 0;
        } else {
            uint16_t gt = (uint16_t)((1u << MTLCompareFunctionGreater) | (1u << MTLCompareFunctionGreaterEqual));
            uint16_t lt = (uint16_t)((1u << MTLCompareFunctionLess) | (1u << MTLCompareFunctionLessEqual));
            rev = ((dw_cmp & gt) && !(dw_cmp & lt)) ? 1 : 0;
        }
        uint64_t area = (uint64_t)p0->w * (uint64_t)p0->h;
        int better_in_tier = has_color > best_color || (has_color == best_color && (area > best_area || (area == best_area && dw_draws > best_draws)));
        if (best_idx < 0 || tier < best_tier || (tier == best_tier && better_in_tier)) {
            best_idx = i; best_color = has_color; best_area = area; best_draws = dw_draws; best_rev = rev;
            best_tier = tier; best_rect = rect;
        }
    }
    if (stereo_diag_on()) {
        static const void *prev_tex; static unsigned long prev_w, prev_h; static uint32_t prev_fmt; static int prev_rev = -1;
        static stereo_region prev_rect;
        const void *cur_tex = best_idx >= 0 ? g_sdg[best_idx].depth : NULL;
        unsigned long cw = best_idx >= 0 ? g_sdg[best_idx].w : 0, ch = best_idx >= 0 ? g_sdg[best_idx].h : 0;
        uint32_t cf = best_idx >= 0 ? g_sdg[best_idx].dfmt : 0;
        int cr = best_idx >= 0 ? best_rev : -1;
        stereo_region rct = best_idx >= 0 ? best_rect : (stereo_region){0};
        if (cur_tex != prev_tex || cw != prev_w || ch != prev_h || cf != prev_fmt || cr != prev_rev ||
            rct.fallback != prev_rect.fallback || rct.x != prev_rect.x || rct.y != prev_rect.y || rct.w != prev_rect.w || rct.h != prev_rect.h) {
            prev_tex = cur_tex; prev_w = cw; prev_h = ch; prev_fmt = cf; prev_rev = cr; prev_rect = rct;
            char fb[32];
            if (best_idx >= 0 && rct.fallback) MLOG("[stereo-picker] picked depth tex=%p %lux%lu %s %s (draws=%llu color=%d) region %lu,%lu %lux%lu (viewport fallback)", cur_tex, cw, ch, sdg_fmt_s(cf, fb, sizeof fb), best_rev ? "reversed-Z" : "forward-Z", (unsigned long long)best_draws, best_color, rct.x, rct.y, rct.w, rct.h);
            else if (best_idx >= 0) MLOG("[stereo-picker] picked depth tex=%p %lux%lu %s %s (draws=%llu color=%d)", cur_tex, cw, ch, sdg_fmt_s(cf, fb, sizeof fb), best_rev ? "reversed-Z" : "forward-Z", (unsigned long long)best_draws, best_color);
            else MLOG("[stereo-picker] no qualifying scene depth this frame (2D flat)");
        }
    }
    if (best_idx < 0 || !g_sdg[best_idx].depth_ref) return nil;
    if (out_rev_z) *out_rev_z = best_rev;
    if (out_rect) *out_rect = best_rect;
    return (__bridge id<MTLTexture>)g_sdg[best_idx].depth_ref;
}
void dm_stereo_release_depth(uint64_t token) {
    if (!token) return;
    int slot = -1; uint64_t val = 0; id<MTLSharedEvent> ev = nil;
    os_unfair_lock_lock(&g_sdepth_ring_mu);
    if (sdepth_ring_release(&g_sdepth_ring, token, &slot, &val) && slot >= 0) ev = g_sdepth_cons_ev[slot];
    os_unfair_lock_unlock(&g_sdepth_ring_mu);
    if (ev && val) ev.signaledValue = val;
}
void sdepth_retain_token(uint64_t token) {
    if (!token) return;
    os_unfair_lock_lock(&g_sdepth_ring_mu);
    sdepth_ring_retain(&g_sdepth_ring, token);
    os_unfair_lock_unlock(&g_sdepth_ring_mu);
}
void dm_stereo_release_color(uint64_t token) {
    if (!token) return;
    int slot = -1; uint64_t val = 0; id<MTLSharedEvent> ev = nil;
    os_unfair_lock_lock(&g_scolor_ring_mu);
    if (sdepth_ring_release(&g_scolor_ring, token, &slot, &val) && slot >= 0) ev = g_scolor_cons_ev[slot];
    os_unfair_lock_unlock(&g_scolor_ring_mu);
    if (ev && val) ev.signaledValue = val;
}
void sdepth_tok_cleanup(uint64_t *tok) { if (*tok) { dm_stereo_release_depth(*tok); *tok = 0; } }
void scolor_tok_cleanup(uint64_t *tok) { if (*tok) { dm_stereo_release_color(*tok); *tok = 0; } }
static void stereo_depth_release_ring(void) {
    tr_toggle_released();   // DM_STEREO_DIAG trace
    NSMutableArray<id<MTLAllocation>> *rem = nil;
    for (int k = 0; k < SDEPTH_RING; k++) {
        if (g_sdepth_tex[k]) { if (!rem) rem = [NSMutableArray array]; [rem addObject:g_sdepth_tex[k]]; g_sdepth_tex[k] = nil; }
        if (g_sdepth_old[k]) { if (!rem) rem = [NSMutableArray array]; [rem addObject:g_sdepth_old[k]]; g_sdepth_old[k] = nil; }
        if (g_sdepth_ext_pin[k]) {
            id<MTLTexture> p = g_sdepth_ext_pin[k]; g_sdepth_ext_pin[k] = nil;
            if (!rem) rem = [NSMutableArray array];
            if (![rem containsObject:p]) [rem addObject:p];
        }
    }
    os_unfair_lock_lock(&g_sdepth_ring_mu);
    g_sdepth_ext_wait_val = 0;
    os_unfair_lock_unlock(&g_sdepth_ring_mu);
    if (rem) snap_res_remove_many(rem);
}
void stereo_color_release_ring(void) {
    NSMutableArray<id<MTLAllocation>> *rem = nil;
    for (int k = 0; k < SDEPTH_RING; k++) {
        if (g_scolor_tex[k]) { if (!rem) rem = [NSMutableArray array]; [rem addObject:g_scolor_tex[k]]; g_scolor_tex[k] = nil; }
        if (g_scolor_old[k]) { if (!rem) rem = [NSMutableArray array]; [rem addObject:g_scolor_old[k]]; g_scolor_old[k] = nil; }
    }
    if (rem) snap_res_remove_many(rem);
}
// Acquires a synced stereo color ring slot (producer g_mirror_ev + consumer g_scolor_cons_ev[k]) sized (w, h, pf)
// with at least the requested Metal texture usage. Used both for direct present rendering (skipping the hidden flat
// CAMetalLayer drawable and redundant blit copy) and for the fallback copy from the drawable when the stereo consumer takes the presented drawable.
id<MTLTexture> stereo_color_acquire(NSUInteger w, NSUInteger h, MTLPixelFormat pf, MTLTextureUsage usage, int *out_slot, uint64_t *out_tok) {
    if (out_slot) *out_slot = -1;
    if (out_tok) *out_tok = 0;
    if (!w || !h || !g_dev) return nil;
    for (int i = 0; i < SDEPTH_RING; i++) {
        if (!g_scolor_cons_ev[i]) g_scolor_cons_ev[i] = [g_dev newSharedEvent];
        if (!g_scolor_cons_ev[i]) return nil;
    }
    uint64_t wait_prod = 0, wait_cons = 0;
    os_unfair_lock_lock(&g_scolor_ring_mu);
    uint64_t prod_sig = g_mirror_ev ? g_mirror_ev.signaledValue : 0;
    uint64_t cons_sig[SDEPTH_RING];
    for (int i = 0; i < SDEPTH_RING; i++) cons_sig[i] = g_scolor_cons_ev[i].signaledValue;
    int k = sdepth_ring_choose(&g_scolor_ring, prod_sig, cons_sig, &wait_prod, &wait_cons);
    os_unfair_lock_unlock(&g_scolor_ring_mu);
    if (wait_prod && g_mirror_ev && ![g_mirror_ev waitUntilSignaledValue:wait_prod timeoutMS:2]) {
        static uint64_t cprod_to;
        if (++cprod_to <= 5 || !(cprod_to % 120)) MLOG("[stereo-color] slot %d producer busy (timeout #%llu), skipping stereo color", k, (unsigned long long)cprod_to);
        return nil;
    }
    if (wait_cons && ![g_scolor_cons_ev[k] waitUntilSignaledValue:wait_cons timeoutMS:2]) {
        static uint64_t ccons_to;
        if (++ccons_to <= 5 || !(ccons_to % 120)) MLOG("[stereo-color] slot %d consumer busy (timeout #%llu), skipping stereo color", k, (unsigned long long)ccons_to);
        return nil;
    }
    os_unfair_lock_lock(&g_scolor_ring_mu);
    uint64_t tok = sdepth_ring_commit_acquire(&g_scolor_ring, k, g_mirror_ev ? g_mirror_ev.signaledValue : 0, g_scolor_cons_ev[k].signaledValue);
    os_unfair_lock_unlock(&g_scolor_ring_mu);
    if (!tok) return nil;
    id<MTLTexture> dst = g_scolor_tex[k];
    if (!dst || dst.width != w || dst.height != h || dst.pixelFormat != pf || (dst.usage & usage) != usage) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = usage;
        id<MTLTexture> nt = [g_dev newTextureWithDescriptor:td];
        if (!nt) { dm_stereo_release_color(tok); return nil; }
        if (g_scolor_old[k]) snap_res_remove_many(@[g_scolor_old[k]]);
        g_scolor_old[k] = dst;
        dst = nt;
        snap_res_add(dst);
        g_scolor_tex[k] = dst;
    }
    if (out_slot) *out_slot = k;
    if (out_tok) *out_tok = tok;
    return dst;
}
// Copies the presented drawable texture into a synced stereo color ring slot on the present command buffer (before [dr present])
// so VisionStereoMirror never reads a presented CAMetalDrawable after Metal can recycle it.
id<MTLTexture> stereo_color_copy_on_cb(id<MTL4CommandBuffer> cb, id<MTLTexture> dr_tex, int *out_slot, uint64_t *out_tok) {
    if (out_slot) *out_slot = -1;
    if (out_tok) *out_tok = 0;
    if (!cb || !dr_tex) return nil;
    int k = -1; uint64_t tok = 0;
    id<MTLTexture> dst = stereo_color_acquire(dr_tex.width, dr_tex.height, dr_tex.pixelFormat, MTLTextureUsageShaderRead, &k, &tok);
    if (!dst) return nil;
    id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
    if (!ce) { dm_stereo_release_color(tok); return nil; }
    [ce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit visibilityOptions:resource_vis()];
    [ce copyFromTexture:dr_tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(dr_tex.width, dr_tex.height, 1) toTexture:dst destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [ce barrierAfterStages:MTLStageBlit beforeQueueStages:MTLStageAll visibilityOptions:resource_vis()];
    [ce endEncoding];
    if (out_slot) *out_slot = k;
    if (out_tok) *out_tok = tok;
    return dst;
}
static id<MTLTexture> stereo_hud_present(id<MTLTexture> src, const int crop[4], id<MTLTexture> dsnap, int k, id<MTL4CommandBuffer> cb);
static void shud_release(void); static void shud_frame_reset(void);
static int shud_allocated(void);
static void shud_pp_check_later(id<MTLBuffer> bp, id<MTLBuffer> bq, uint64_t v);   // DM_STEREO_DIAG one-shot pre/post check
static void shud_pp_encode(id<MTL4CommandBuffer> cb);
static id<MTLBuffer> g_shud_pp_pre, g_shud_pp_post; static NSUInteger g_shud_pp_row; static int g_shud_pp_done;
// When vi::SetLayerCrop crops a full-size swapchain (e.g. handheld 1280x720 inside 1920x1080) and the depth buffer has the same full size,
// copy only the matching crop sub-rect so depth UVs align 1:1 with the cropped stereo colour texture.
static void stereo_depth_copy_rect(unsigned long dsrc_w, unsigned long dsrc_h, unsigned long src_w, unsigned long src_h, const int crop[4],
                                   const stereo_region *region,
                                   unsigned long *out_x, unsigned long *out_y, unsigned long *out_w, unsigned long *out_h) {
    *out_x = 0; *out_y = 0; *out_w = dsrc_w; *out_h = dsrc_h;
    if (region && region->fallback) {   // picked by the viewport fallback: exactly the rendered region, offset included
        *out_x = region->x; *out_y = region->y; *out_w = region->w; *out_h = region->h;
        return;
    }
    if (crop && crop[0] >= 0 && crop[1] >= 0 && crop[2] > 0 && crop[3] > 0 && src_w > 0 && src_h > 0 &&
        dsrc_w == src_w && dsrc_h == src_h &&
        (unsigned long)(crop[0] + crop[2]) <= dsrc_w && (unsigned long)(crop[1] + crop[3]) <= dsrc_h) {
        *out_x = (unsigned long)crop[0]; *out_y = (unsigned long)crop[1];
        *out_w = (unsigned long)crop[2]; *out_h = (unsigned long)crop[3];
    }
}
static int g_searly_log_deferred, g_searly_log_waited;   // last snapshot branch and whether the external wait was encoded (DM_STEREO_DIAG)
static void searly_diag_second(int ext_frame);
// Snapshots the winning depth texture on g_q4 before the next frame's render passes overwrite it, signaling g_sdepth_ev.
// Waits for BOTH producer copy completion (g_sdepth_ev) and consumer stereo_warp completion (g_sdepth_cons_ev[k]) before reusing slot k.
static id<MTLTexture> stereo_depth_snapshot(id<MTLTexture> dsrc, uint64_t *out_ev, uint64_t *out_tok, id<MTLTexture> src, const int crop[4], const stereo_region *region, id<MTLSharedEvent> ext_ev, uint64_t ext_ev_val, id<MTLTexture> *out_hud) {
    if (out_ev) *out_ev = 0;
    if (out_tok) *out_tok = 0;
    if (!dsrc || !g_q4 || !g_dev) return nil;
    if (!g_sdepth_ev) g_sdepth_ev = [g_dev newSharedEvent];
    if (!g_sdepth_ev) return nil;
    for (int i = 0; i < SDEPTH_RING; i++) {
        if (!g_sdepth_cons_ev[i]) g_sdepth_cons_ev[i] = [g_dev newSharedEvent];
        if (!g_sdepth_cons_ev[i]) return nil;
    }
    uint64_t wait_prod = 0, wait_cons = 0;
    os_unfair_lock_lock(&g_sdepth_ring_mu);
    uint64_t prod_sig = g_sdepth_ev.signaledValue;
    uint64_t cons_sig[SDEPTH_RING];
    for (int i = 0; i < SDEPTH_RING; i++) cons_sig[i] = g_sdepth_cons_ev[i].signaledValue;
    int k = sdepth_ring_choose(&g_sdepth_ring, prod_sig, cons_sig, &wait_prod, &wait_cons);
    os_unfair_lock_unlock(&g_sdepth_ring_mu);
    if (wait_prod) {
        if (rec_on() && g_rb_started) stereo_note_wait(&g_sdepth_cmt, wait_prod);    // deferred: the slot's previous snapshot must be committed before its allocator is reset
        if (![g_sdepth_ev waitUntilSignaledValue:wait_prod timeoutMS:50]) {
            static uint64_t dprod_to;
            if (++dprod_to <= 5 || !(dprod_to % 120)) MLOG("[stereo-depth] slot %d producer busy (timeout #%llu), skipping snapshot", k, (unsigned long long)dprod_to);
            return nil;
        }
    }
    if (wait_cons) {
        if (![g_sdepth_cons_ev[k] waitUntilSignaledValue:wait_cons timeoutMS:50]) {
            static uint64_t dcons_to;
            if (++dcons_to <= 5 || !(dcons_to % 120)) MLOG("[stereo-depth] slot %d consumer busy (timeout #%llu), skipping snapshot", k, (unsigned long long)dcons_to);
            return nil;
        }
    }
    os_unfair_lock_lock(&g_sdepth_ring_mu);
    uint64_t tok = sdepth_ring_commit_acquire(&g_sdepth_ring, k, g_sdepth_ev.signaledValue, g_sdepth_cons_ev[k].signaledValue);
    os_unfair_lock_unlock(&g_sdepth_ring_mu);
    if (!tok) return nil;
    if (!g_sdepth_alloc[k]) {
        NSError *ae = nil; MTL4CommandAllocatorDescriptor *ad = [MTL4CommandAllocatorDescriptor new];
        ad.label = [NSString stringWithFormat:@"nvn-mtl stereo depth allocator %d", k];
        g_sdepth_alloc[k] = [g_dev newCommandAllocatorWithDescriptor:ad error:&ae];
        g_sdepth_cb[k] = [g_dev newCommandBuffer];
        if (!g_sdepth_alloc[k] || !g_sdepth_cb[k]) { dm_stereo_release_depth(tok); return nil; }
    }
    unsigned long cx = 0, cy = 0, cw = 0, ch = 0;
    stereo_depth_copy_rect((unsigned long)dsrc.width, (unsigned long)dsrc.height, src ? (unsigned long)src.width : 0, src ? (unsigned long)src.height : 0, crop, region, &cx, &cy, &cw, &ch);
    if (ext_ev_val) {
        id<MTLTexture> old_pin = g_sdepth_ext_pin[k];
        if (old_pin != dsrc) {
            int already_res = 0;
            for (int j = 0; j < SDEPTH_RING; j++) if (g_sdepth_ext_pin[j] == dsrc) { already_res = 1; break; }
            if (!already_res) snap_res_add(dsrc);
            g_sdepth_ext_pin[k] = dsrc;
            if (old_pin) {
                int still_used = 0;
                for (int j = 0; j < SDEPTH_RING; j++) if (g_sdepth_ext_pin[j] == old_pin) { still_used = 1; break; }
                if (!still_used) snap_res_remove_many(@[old_pin]);
            }
        }
    }
    id<MTLTexture> dst = g_sdepth_tex[k];
    if (!dst || dst.width != cw || dst.height != ch || dst.pixelFormat != dsrc.pixelFormat) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:dsrc.pixelFormat width:cw height:ch mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> nt = [g_dev newTextureWithDescriptor:td];
        if (!nt) { dm_stereo_release_depth(tok); return nil; }
        if (g_sdepth_old[k]) snap_res_remove_many(@[g_sdepth_old[k]]);
        g_sdepth_old[k] = dst;
        dst = nt;
        snap_res_add(dst);
        g_sdepth_tex[k] = dst;
    }
    [g_sdepth_alloc[k] reset];
    id<MTL4CommandBuffer> cb = g_sdepth_cb[k];
    [cb beginCommandBufferWithAllocator:g_sdepth_alloc[k]];
    id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit visibilityOptions:resource_vis()];
    [ce copyFromTexture:dsrc sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(cx, cy, 0) sourceSize:MTLSizeMake(cw, ch, 1) toTexture:dst destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [ce barrierAfterStages:MTLStageBlit beforeQueueStages:MTLStageAll visibilityOptions:resource_vis()];
    [ce endEncoding];
    if (out_hud) *out_hud = stereo_hud_present(src, crop, dst, k, cb);   // flat HUD mask into this slot, same command buffer and event
    tr_snapshot_encode(cb, dst, g_tr_snap_rev, g_sdepth_seq + 1);   // DM_STEREO_DIAG trace: readback encoded only on sampled frames
    cb_end(cb, nil);
    uint64_t v = ++g_sdepth_seq;
    id<MTLBuffer> pp_pre = g_shud_pp_pre, pp_post = g_shud_pp_post;   // DM_STEREO_DIAG: the one-shot pre/post readback encoded on this command buffer, nil otherwise
    g_shud_pp_pre = nil; g_shud_pp_post = nil;
    int tr_deferred = rec_on() && g_rb_started;
    int ext_waited = 0;
    if (tr_deferred) {   // a block of the encode thread's queue, behind the frame's recorded passes and HUD pre/post copies (as snap_take); recorded by replay (nvn_stereo_hooks.snapshot_commit)
        MTL4CommitOptions *tr_o = tr_toggle_snap_options();   // DM_STEREO_DIAG trace: feedback only while watching after a 3D->2D switch
        ext_waited = stereo_snapshot_commit(cb, tr_o, ext_ev, ext_ev_val, g_sdepth_ev, v, &g_sdepth_cmt);
    } else {
        os_unfair_lock_lock(&g_res_commit_mu);
        if (ext_ev_val && ext_ev) [g_q4 waitForEvent:ext_ev value:ext_ev_val];
        MTL4CommitOptions *tr_o = tr_toggle_snap_options();   // DM_STEREO_DIAG trace
        if (tr_o) [g_q4 commit:&cb count:1 options:tr_o]; else [g_q4 commit:&cb count:1];
        [g_q4 signalEvent:g_sdepth_ev value:v];
        os_unfair_lock_unlock(&g_res_commit_mu);
        atomic_store(&g_sdepth_cmt, v);
    }
    if (pp_pre && pp_post) shud_pp_check_later(pp_pre, pp_post, v);
    os_unfair_lock_lock(&g_sdepth_ring_mu);
    sdepth_ring_set_prod_val(&g_sdepth_ring, k, v);
    if (ext_ev_val) g_sdepth_ext_wait_val = v;
    os_unfair_lock_unlock(&g_sdepth_ring_mu);
    g_searly_log_deferred = tr_deferred; g_searly_log_waited = ext_waited || (!tr_deferred && ext_ev_val && ext_ev);
    tr_snappath(tr_deferred, ext_ev_val, ext_waited || (!tr_deferred && ext_ev_val && ext_ev), cx, cy, cw, ch, region, v);   // DM_STEREO_DIAG trace
    if (out_ev) *out_ev = v;
    if (out_tok) *out_tok = tok;
    return dst;
}
// ---------- DM_STEREO_DIAG=1 trace (diagnostic only, visionOS only): snapshot depth statistics, per-pass 5x5 depth probes,
// full-screen depth-writing draws with cmp=always, the snapshot copy path, and g_q4 commit errors after a 3D->2D switch ----------
// Nothing here changes what is drawn or copied: every entry point returns at once unless DM_STEREO_DIAG=1, and the GPU work is read-only copies
// into diagnostic buffers.
// Vulkan: the per-pass 5x5 depth probe is encoded at the final end_rp of a pass. When render-pass joining merges a held pass into the
// next one (join_rp in hle_vk.m), that pass's encoder does not end there, so it gets no probe of its own: with DM_STEREO_DIAG=1 the
// probe logs then show fewer passes than the game began, and a probe appears only where the joined encoder ends.
#define TR_ROW 256            // bytes per copied texel row in a diagnostic buffer (blit row alignment)
#define TR_PROBES 96          // initial capacity of the per-pass probe list (it grows; sampled probes are not dropped at this size)
#define TR_SPLIT_PROBES 8     // probes at existing mid-pass splits, per pass
#define TR_FULL 64            // full-screen depth-write candidates kept per frame
#define TR_TOGGLE_PRESENTS 120
typedef struct tr_batch tr_batch;
typedef struct tr_probe {
    uint64_t frame, pass; const void *depth; uint32_t draws, dw_draws;
    int rect_kind; double x0, y0, x1, y1;   // rect_kind: 1 recorded region, 2 render area, 0 none
    unsigned long tx0, ty0, tx1, ty1, tw, th; uint32_t fmt;
    void *buf_ref, *keep_ref; _Atomic int done; int err;   // CFBridgingRetain'ed MTLBuffer and depth texture
    int split, load, extra; double clear;
    unsigned long ex, ey, ew, eh;   // second grid over the previously picked region
    int summary_grid;               // 0 original grid, 1 second grid
    int snapshot_match;
    tr_batch *batch;
    struct tr_probe *next;
} tr_probe;
struct tr_batch {
    uint64_t sample, frame;
    tr_probe **pr; int n;
    unsigned long rx, ry, rw, rh;
    tr_batch *next;
};
typedef struct {
    uint64_t pass; uint32_t draw; const void *depth; double x0, y0, x1, y1;
    int nv, nf; float v[6 * 8]; char note[64];
    char *detail;
} tr_full;
static os_unfair_lock g_tr_mu = OS_UNFAIR_LOCK_INIT;
static uint64_t g_tr_frame = 1;
static tr_probe **g_tr_pr; static int g_tr_prn, g_tr_prcap, g_tr_prdrop;   // heap records: a completion handler may still write one after its frame was handed on
static tr_batch *g_tr_pending;
static const void *g_tr_prev_depth;   // identity only; compared, never dereferenced
static unsigned long g_tr_prev_x, g_tr_prev_y, g_tr_prev_w, g_tr_prev_h;
static tr_full g_tr_fd[TR_FULL]; static int g_tr_fdn, g_tr_fddrop;
static uint64_t g_tr_active, g_tr_last_sample; static int g_tr_samples;
static int g_tr_sample_pending; static uint64_t g_tr_sample_id;
static char g_tr_class[320];
static _Atomic int g_tr_toggle_left;
static _Atomic uint64_t g_tr_toggle_id, g_tr_tg_present, g_tr_tg_snap, g_tr_tg_err;
static _Atomic int g_tr_toggle_reported;

static float tr_portal_depth(float rawD, int reversedZ) {
    // Same formula as portal_depth in dm/ios/Sources/Vision/EngineBridge.swift
    float z_ndc = reversedZ ? (1.0f - rawD) : rawD; z_ndc = z_ndc < 0.0f ? 0.0f : z_ndc > 1.0f ? 1.0f : z_ndc;   // saturate
    float den = 1.0f - z_ndc * 0.999f; den = den > 0.001f ? den : 0.001f;                                          // max(., 0.001)
    float z_view = 1.0f / den;
    float r = (z_view - 1.0f) / (z_view + 14.0f);
    return r < 0.0f ? 0.0f : r > 1.0f ? 1.0f : r;                                                                  // clamp(., 0, 1)
}
static int tr_cmp_float(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return x < y ? -1 : x > y ? 1 : 0; }
static float tr_pct(const float *s, size_t n, double p) { if (!n) return 0; double i = p * (double)(n - 1); size_t lo = (size_t)i; size_t hi = lo + 1 < n ? lo + 1 : lo; return (float)(s[lo] + (s[hi] - s[lo]) * (i - (double)lo)); }
static float tr_decode(const uint8_t *p, MTLPixelFormat f) {
    if (f == MTLPixelFormatDepth16Unorm) { uint16_t u; memcpy(&u, p, 2); return (float)u / 65535.0f; }
    float v; memcpy(&v, p, 4); return v;
}
static MTLBlitOption tr_blit_opt(MTLPixelFormat f) { return f == MTLPixelFormatDepth32Float_Stencil8 ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone; }

// 5x5 cell centres of the rectangle [x0,x1) x [y0,y1), clamped to the texture
static void tr_grid(double x0, double y0, double x1, double y1, unsigned long tw, unsigned long th, unsigned long *xs, unsigned long *ys) {
    for (int j = 0; j < 5; j++) for (int i = 0; i < 5; i++) {
        double x = x0 + (x1 - x0) * (2 * i + 1) / 10.0, y = y0 + (y1 - y0) * (2 * j + 1) / 10.0;
        long xi = (long)floor(x), yi = (long)floor(y);
        if (xi < 0) xi = 0;
        if (yi < 0) yi = 0;
        if (tw && xi >= (long)tw) xi = (long)tw - 1;
        if (th && yi >= (long)th) yi = (long)th - 1;
        xs[j * 5 + i] = (unsigned long)xi; ys[j * 5 + i] = (unsigned long)yi;
    }
}

static void tr_probe_free(tr_probe *p) {
    if (!p) return;
    if (p->buf_ref) CFRelease(p->buf_ref);
    if (p->keep_ref) CFRelease(p->keep_ref);
    free(p);
}
static void tr_probe_completed(tr_probe *p, int err);

// end_rp (hle_vk.m): final end of an external depth pass, or an existing split in the middle of one, before its region is flushed.
// Copies 5x5 grids of depth texels on the Vulkan command buffer.
static void tr_encode_pass_probe(void *cbp, void *depth_tex, int rect_kind, double x0, double y0, double x1, double y1, int split) {
    if (!stereo_diag_on() || !cbp || !depth_tex) return;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cbp;
    os_unfair_lock_lock(&g_sdg_mu);
    int cur = g_sdg_cur;
    uint64_t pass = cur >= 0 ? g_sdg[cur].pass : 0;
    uint32_t draws = cur >= 0 ? g_sdg[cur].draws : 0;
    uint32_t dwd = cur >= 0 ? g_sdg[cur].dw_draws : 0;
    const void *root = cur >= 0 ? g_sdg[cur].depth : NULL;
    int load = cur >= 0 ? g_sdg[cur].load : -1;
    double clear = cur >= 0 ? g_sdg[cur].clear : 0;
    os_unfair_lock_unlock(&g_sdg_mu);
    if (cur < 0) return;
    id<MTLTexture> dt = (__bridge id<MTLTexture>)depth_tex;
    id<MTLTexture> tex = root ? (__bridge id<MTLTexture>)(void *)root : dt;
    if (tex.sampleCount != 1 || tex.textureType != MTLTextureType2D || tex.storageMode == MTLStorageModeMemoryless) return;

    const void *idtex = (__bridge const void *)tex;
    os_unfair_lock_lock(&g_tr_mu);
    int extra = g_tr_prev_depth == idtex && g_tr_prev_w && g_tr_prev_h;
    unsigned long ex = g_tr_prev_x, ey = g_tr_prev_y, ew = g_tr_prev_w, eh = g_tr_prev_h;
    int limited = 0;
    if (split) {
        int n = 0, duplicate = 0;
        for (int i = 0; i < g_tr_prn; i++) if (g_tr_pr[i]->split && g_tr_pr[i]->pass == pass) {
            n++;
            if (g_tr_pr[i]->dw_draws == dwd) duplicate = 1;
        }
        // only where an existing split follows a depth write, on the previously picked texture
        if (!dwd || duplicate || n >= TR_SPLIT_PROBES || (g_tr_prev_depth && !extra)) limited = 1;
    }
    os_unfair_lock_unlock(&g_tr_mu);
    if (limited) return;

    if (rect_kind != 1) {   // no recorded region: the pass's render area, else the whole texture
        if (rect_kind == 4) { rect_kind = 2; } else { rect_kind = 3; x0 = 0; y0 = 0; x1 = (double)tex.width; y1 = (double)tex.height; }
    }
    if (extra && (ex + ew > tex.width || ey + eh > tex.height)) extra = 0;
    id<MTLBuffer> buf = [g_dev newBufferWithLength:TR_ROW * (extra ? 50 : 25) options:MTLResourceStorageModeShared];
    if (!buf) { os_unfair_lock_lock(&g_tr_mu); g_tr_prdrop++; os_unfair_lock_unlock(&g_tr_mu); return; }
    tr_probe *p = calloc(1, sizeof *p);
    if (!p) { os_unfair_lock_lock(&g_tr_mu); g_tr_prdrop++; os_unfair_lock_unlock(&g_tr_mu); return; }
    unsigned long xs[25], ys[25];
    tr_grid(x0, y0, x1, y1, tex.width, tex.height, xs, ys);
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    if (!be) { free(p); os_unfair_lock_lock(&g_tr_mu); g_tr_prdrop++; os_unfair_lock_unlock(&g_tr_mu); return; }
    for (int grid = 0; grid < (extra ? 2 : 1); grid++) {
        if (grid) tr_grid((double)ex, (double)ey, (double)(ex + ew), (double)(ey + eh), tex.width, tex.height, xs, ys);
        for (int k = 0; k < 25; k++)
            [be copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(xs[k], ys[k], 0) sourceSize:MTLSizeMake(1, 1, 1)
                       toBuffer:buf destinationOffset:(NSUInteger)(grid * 25 + k) * TR_ROW destinationBytesPerRow:TR_ROW destinationBytesPerImage:TR_ROW options:tr_blit_opt(tex.pixelFormat)];
    }
    [be endEncoding];
    os_unfair_lock_lock(&g_tr_mu);
    if (g_tr_prn >= g_tr_prcap) {
        int cap = g_tr_prcap ? g_tr_prcap * 2 : TR_PROBES;
        tr_probe **grown = realloc(g_tr_pr, sizeof(tr_probe *) * (size_t)cap);
        if (!grown) { g_tr_prdrop++; os_unfair_lock_unlock(&g_tr_mu); free(p); return; }
        g_tr_pr = grown; g_tr_prcap = cap;
    }
    g_tr_pr[g_tr_prn++] = p;
    p->frame = g_tr_frame; p->pass = pass; p->depth = idtex; p->draws = draws; p->dw_draws = dwd;
    p->rect_kind = rect_kind; p->x0 = x0; p->y0 = y0; p->x1 = x1; p->y1 = y1; p->tw = tex.width; p->th = tex.height; p->fmt = (uint32_t)tex.pixelFormat;
    p->split = split; p->load = load; p->clear = clear;
    p->extra = extra; p->ex = ex; p->ey = ey; p->ew = ew; p->eh = eh;
    p->buf_ref = (void *)CFBridgingRetain(buf); p->keep_ref = (void *)CFBridgingRetain(tex);
    os_unfair_lock_unlock(&g_tr_mu);
    tr_probe *slot = p;
    [cb addCompletedHandler:^(id<MTLCommandBuffer> c) { tr_probe_completed(slot, c.status == MTLCommandBufferStatusError || c.error != nil); }];
}
void mtl_stereo_diag_pass_probe(void *cbp, void *depth_tex, int rect_kind, double x0, double y0, double x1, double y1) {
    if (!stereo_diag_on()) return;
    tr_encode_pass_probe(cbp, depth_tex, rect_kind, x0, y0, x1, y1, 0);
}
void mtl_stereo_diag_split_probe(void *cbp, void *depth_tex, int rect_kind, double x0, double y0, double x1, double y1) {
    if (!stereo_diag_on()) return;
    tr_encode_pass_probe(cbp, depth_tex, rect_kind, x0, y0, x1, y1, 1);
}

// a depth-writing draw with compare ALWAYS in an external depth pass (hle_vk.m): its viewport/scissor coverage and, when small and host-visible, its vertices
void mtl_stereo_diag_fulldepth_draw(double x0, double y0, double x1, double y1, int nv, int nf, const float *verts, const char *note) {
    if (!stereo_diag_on()) return;
    os_unfair_lock_lock(&g_sdg_mu);
    int cur = g_sdg_cur;
    uint64_t pass = cur >= 0 ? g_sdg[cur].pass : 0;
    uint32_t draw = cur >= 0 ? g_sdg[cur].draws : 0;
    const void *root = cur >= 0 ? g_sdg[cur].depth : NULL;
    os_unfair_lock_unlock(&g_sdg_mu);
    if (cur < 0) return;
    os_unfair_lock_lock(&g_tr_mu);
    if (g_tr_fdn >= TR_FULL) g_tr_fddrop++;
    else {
        tr_full *f = &g_tr_fd[g_tr_fdn++];
        memset(f, 0, sizeof *f);
        f->pass = pass; f->draw = draw; f->depth = root; f->x0 = x0; f->y0 = y0; f->x1 = x1; f->y1 = y1;
        f->nv = nv > 6 ? 6 : nv < 0 ? 0 : nv; f->nf = nf > 8 ? 8 : nf < 0 ? 0 : nf;
        if (verts) for (int i = 0; i < f->nv * f->nf; i++) f->v[i] = verts[i];
        snprintf(f->note, sizeof f->note, "%s", note ? note : "");
    }
    os_unfair_lock_unlock(&g_tr_mu);
}

void mtl_stereo_diag_fulldepth_detail(const char *detail) {
    if (!stereo_diag_on() || !detail) return;
    os_unfair_lock_lock(&g_sdg_mu);
    int cur = g_sdg_cur;
    uint64_t pass = cur >= 0 ? g_sdg[cur].pass : 0;
    uint32_t draw = cur >= 0 ? g_sdg[cur].draws : 0;
    os_unfair_lock_unlock(&g_sdg_mu);
    if (cur < 0) return;
    char *copy = strdup(detail);
    if (!copy) return;
    os_unfair_lock_lock(&g_tr_mu);
    tr_full *f = g_tr_fdn ? &g_tr_fd[g_tr_fdn - 1] : NULL;
    if (f && f->pass == pass && f->draw == draw && !f->detail) { f->detail = copy; copy = NULL; }
    os_unfair_lock_unlock(&g_tr_mu);
    free(copy);
}

static void tr_log_values(const char *what, uint64_t sample, uint64_t pass, uint32_t draws, uint32_t dwd, const char *rect, id<MTLBuffer> buf, MTLPixelFormat fmt, const unsigned long *xs, const unsigned long *ys) {
    char line[1024]; size_t o = 0; const uint8_t *b = buf.contents;
    for (int k = 0; k < 25 && b; k++) o += (size_t)snprintf(line + o, o < sizeof line ? sizeof line - o : 0, "%s%.5f", k ? " " : "", tr_decode(b + k * TR_ROW, fmt));
    char xy[512]; size_t q = 0;
    for (int k = 0; k < 25; k++) q += (size_t)snprintf(xy + q, q < sizeof xy ? sizeof xy - q : 0, "%s%lu,%lu", k ? " " : "", xs[k], ys[k]);
    MLOG("[stereo-trace] probe sample=%llu %s pass=%llu draws=%u depth_writing_draws=%u %s texels=[%s] depth=[%s]", (unsigned long long)sample, what,
         (unsigned long long)pass, draws, dwd, rect, xy, b ? line : "unreadable");
}

// stats over n depth values
static void tr_stats_line(uint64_t sample, const char *which, float *v, size_t n, int reversed, int portal) {
    if (!n) { MLOG("[stereo-trace] stats sample=%llu %s: no values", (unsigned long long)sample, which); return; }
    float *w = malloc(n * sizeof(float));
    if (!w) return;
    uint64_t z0 = 0, z1 = 0; uint8_t seen[256] = {0}; int distinct = 0; uint64_t hist[16] = {0};
    for (size_t i = 0; i < n; i++) {
        float x = portal ? tr_portal_depth(v[i], reversed) : v[i];
        w[i] = x;
        if (!portal) { if (v[i] == 0.0f) z0++; if (v[i] == 1.0f) z1++; }
        float c = x < 0 ? 0 : x > 1 ? 1 : x;
        int b16 = (int)(c * 16.0f); if (b16 > 15) b16 = 15; hist[b16]++;
        int bq = (int)(c * 256.0f); if (bq > 255) bq = 255;
        if (!seen[bq]) { seen[bq] = 1; distinct++; }
    }
    qsort(w, n, sizeof(float), tr_cmp_float);
    if (!portal)
        MLOG("[stereo-trace] stats sample=%llu %s n=%zu min=%.6f p5=%.6f p25=%.6f p50=%.6f p75=%.6f p95=%.6f max=%.6f exactly0=%.2f%% exactly1=%.2f%% distinct256=%d",
             (unsigned long long)sample, which, n, w[0], tr_pct(w, n, 0.05), tr_pct(w, n, 0.25), tr_pct(w, n, 0.50), tr_pct(w, n, 0.75), tr_pct(w, n, 0.95), w[n - 1],
             100.0 * (double)z0 / (double)n, 100.0 * (double)z1 / (double)n, distinct);
    else
        MLOG("[stereo-trace] stats sample=%llu %s n=%zu min=%.6f p5=%.6f p25=%.6f p50=%.6f p75=%.6f p95=%.6f max=%.6f distinct256=%d (portal_depth of raw, reversedZ=%d)",
             (unsigned long long)sample, which, n, w[0], tr_pct(w, n, 0.05), tr_pct(w, n, 0.25), tr_pct(w, n, 0.50), tr_pct(w, n, 0.75), tr_pct(w, n, 0.95), w[n - 1], distinct, reversed);
    char hb[512]; size_t o = 0;
    for (int k = 0; k < 16; k++) o += (size_t)snprintf(hb + o, o < sizeof hb ? sizeof hb - o : 0, "%s%.2f", k ? " " : "", 100.0 * (double)hist[k] / (double)n);
    MLOG("[stereo-trace] stats sample=%llu %s hist16_pct=[%s]", (unsigned long long)sample, which, hb);
    free(w);
}

// called with g_sdg_mu held, before the frame table is reset: decide whether this present is sampled and describe the frame
static void tr_present_begin(id<MTLTexture> dsrc, const stereo_region *region, int rev, const int crop[4], id<MTLTexture> src, int portal) {
    g_tr_sample_pending = 0;
    if (!stereo_diag_on()) return;
    if (portal && dsrc) {
        uint64_t a = ++g_tr_active;
        if (a == 1 || a - g_tr_last_sample >= 60) {
            g_tr_last_sample = a; g_tr_sample_pending = 1; g_tr_sample_id = (uint64_t)++g_tr_samples;
        }
    }
    if (!g_tr_sample_pending) return;
    const void *cand = dsrc ? (__bridge const void *)dsrc : NULL;
    int passes = 0, dwp = 0; uint32_t draws = 0, dwd = 0; char ids[256]; size_t o = 0; ids[0] = 0;
    for (int i = 0; i < g_sdg_n; i++) if (g_sdg[i].depth == cand) {
        passes++; draws += g_sdg[i].draws; dwd += g_sdg[i].dw_draws; if (g_sdg[i].dw_seen) dwp++;
        o += (size_t)snprintf(ids + o, o < sizeof ids ? sizeof ids - o : 0, "%s%llu:%u/%u%s", o ? "," : "", (unsigned long long)g_sdg[i].pass, g_sdg[i].draws, g_sdg[i].dw_draws, g_sdg[i].dw_seen ? "" : "(nodw)");
    }
    unsigned long rx = 0, ry = 0, rw = dsrc ? dsrc.width : 0, rh = dsrc ? dsrc.height : 0;
    if (dsrc) stereo_depth_copy_rect(dsrc.width, dsrc.height, src ? src.width : 0, src ? src.height : 0, crop, region, &rx, &ry, &rw, &rh);
    snprintf(g_tr_class, sizeof g_tr_class, "class: picked depth passes=%d depth_writing=%d draws=%u depth_writing_draws=%u [%s] region=%lu,%lu %lux%lu%s %s; frame depth passes=%d",
             passes, dwp, draws, dwd, ids, rx, ry, rw, rh, region && region->fallback ? " (viewport fallback)" : "", rev ? "reversed-Z" : "forward-Z", g_sdg_n);
}

// snapshot command buffer, after the depth copy: read back the snapshot (stats) and its 5x5 grid, both into shared buffers
static void tr_snapshot_encode(id<MTL4CommandBuffer> cb, id<MTLTexture> dst, int rev, uint64_t seq) {
    if (!stereo_diag_on() || !g_tr_sample_pending || !cb || !dst) return;
    NSUInteger w = dst.width, h = dst.height;
    size_t bpp = dst.pixelFormat == MTLPixelFormatDepth16Unorm ? 2 : 4;
    NSUInteger row = (w * bpp + 255) & ~(NSUInteger)255;
    id<MTLBuffer> full = [g_dev newBufferWithLength:row * h options:MTLResourceStorageModeShared];
    id<MTLBuffer> grid = [g_dev newBufferWithLength:TR_ROW * 25 options:MTLResourceStorageModeShared];
    if (!full || !grid) { MLOG("[stereo-trace] stats sample=%llu: no readback buffer", (unsigned long long)g_tr_sample_id); return; }
    __unsafe_unretained id<MTLAllocation> bufs[] = {full, grid}; snap_res_add_many(bufs, 2);
    unsigned long xs[25], ys[25];
    tr_grid(0, 0, (double)w, (double)h, w, h, xs, ys);
    id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
    if (!ce) return;
    [ce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit visibilityOptions:resource_vis()];
    MTLBlitOption opt = tr_blit_opt(dst.pixelFormat);
    [ce copyFromTexture:dst sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1) toBuffer:full destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:row * h options:opt];
    for (int k = 0; k < 25; k++)
        [ce copyFromTexture:dst sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(xs[k], ys[k], 0) sourceSize:MTLSizeMake(1, 1, 1) toBuffer:grid destinationOffset:(NSUInteger)k * TR_ROW destinationBytesPerRow:TR_ROW destinationBytesPerImage:TR_ROW options:opt];
    [ce barrierAfterStages:MTLStageBlit beforeQueueStages:MTLStageAll visibilityOptions:resource_vis()];
    [ce endEncoding];
    uint64_t sample = g_tr_sample_id;
    char *cls = strdup(g_tr_class);
    MTLPixelFormat fmt = dst.pixelFormat;
    static MTLSharedEventListener *listener; if (!listener) listener = [MTLSharedEventListener new];
    [g_sdepth_ev notifyListener:listener atValue:seq block:^(id<MTLSharedEvent> ev, uint64_t value) {
        (void)ev; (void)value;
        @autoreleasepool {
            float *v = malloc(sizeof(float) * w * h);
            if (v && full.contents) {
                const uint8_t *b = full.contents;
                for (NSUInteger y = 0; y < h; y++) for (NSUInteger x = 0; x < w; x++) v[y * w + x] = tr_decode(b + y * row + x * bpp, fmt);
                char fb[32];
                MLOG("[stereo-trace] stats sample=%llu snapshot %lux%lu %s seq=%llu %s", (unsigned long long)sample, (unsigned long)w, (unsigned long)h, sdg_fmt_s((uint32_t)fmt, fb, sizeof fb), (unsigned long long)seq, cls ? cls : "");
                tr_stats_line(sample, "raw", v, (size_t)(w * h), rev, 0);
                tr_stats_line(sample, "portal", v, (size_t)(w * h), rev, 1);
            }
            free(v);
            char rect[96]; snprintf(rect, sizeof rect, "snapshot grid over 0,0 %lux%lu", (unsigned long)w, (unsigned long)h);
            unsigned long gx[25], gy[25];
            tr_grid(0, 0, (double)w, (double)h, w, h, gx, gy);
            tr_log_values("at-snapshot", sample, 0, 0, 0, rect, grid, fmt, gx, gy);
            snap_res_remove_many(@[full, grid]);
            free(cls);
        }
    }];
}

typedef struct { float min, max; int n, distinct256, unique, nonfinite; } tr_summary;
// distinct256 uses the same quantisation as tr_stats_line; unique counts exactly different finite values in the grid
static tr_summary tr_grid_summary(const uint8_t *b, MTLPixelFormat fmt) {
    tr_summary r = {0};
    if (!b) return r;
    uint8_t seen[256] = {0}; float v[25];
    for (int k = 0; k < 25; k++) {
        float x = tr_decode(b + k * TR_ROW, fmt);
        if (!isfinite(x)) { r.nonfinite++; continue; }
        if (!r.n || x < r.min) r.min = x;
        if (!r.n || x > r.max) r.max = x;
        int j = 0; while (j < r.n && v[j] != x) j++;
        if (j == r.n) r.unique++;
        v[r.n++] = x;
        float c = x < 0 ? 0 : x > 1 ? 1 : x;
        int q = (int)(c * 256.0f); if (q > 255) q = 255;
        if (!seen[q]) { seen[q] = 1; r.distinct256++; }
    }
    return r;
}

// owns b: logs every probe in recording order once all of its command buffers have completed, summarises, and frees it
static void tr_batch_log(tr_batch *b) {
    int have_good = 0, have_flat = 0, errors = 0, passes = 0;
    uint64_t good_pass = 0, flat_pass = 0;
    tr_summary good = {0}, flat = {0};
    for (int i = 0; i < b->n; i++) {
        tr_probe *p = b->pr[i];
        const char *what = p->split ? "after-split" : "after-pass";
        if (!p->split) passes++;
        if (p->err) {
            errors++;
            MLOG("[stereo-trace] probe sample=%llu %s pass=%llu: command buffer error", (unsigned long long)b->sample, what, (unsigned long long)p->pass);
            continue;
        }
        id<MTLBuffer> buf = (__bridge id<MTLBuffer>)p->buf_ref;
        unsigned long xs[25], ys[25];
        tr_grid(p->x0, p->y0, p->x1, p->y1, p->tw, p->th, xs, ys);
        char rect[160];
        snprintf(rect, sizeof rect, "grid_rect=%.0f,%.0f %.0fx%.0f (%s) tex=%lux%lu", p->x0, p->y0, p->x1 - p->x0, p->y1 - p->y0,
                 p->rect_kind == 1 ? "pass region" : p->rect_kind == 2 ? "render area" : "whole texture", p->tw, p->th);
        tr_log_values(what, b->sample, p->pass, p->draws, p->dw_draws, rect, buf, (MTLPixelFormat)p->fmt, xs, ys);
        const uint8_t *data = buf.contents;
        double sx0 = p->x0, sy0 = p->y0, sx1 = p->x1, sy1 = p->y1;
        if (p->summary_grid && data) {
            data += 25 * TR_ROW;
            sx0 = (double)p->ex; sy0 = (double)p->ey; sx1 = (double)(p->ex + p->ew); sy1 = (double)(p->ey + p->eh);
        } else if (p->summary_grid) data = NULL;
        tr_summary st = tr_grid_summary(data, (MTLPixelFormat)p->fmt);
        MLOG("[stereo-trace] pass-depth sample=%llu %s pass=%llu draws=%u depth_writing_draws=%u load=%s clear=%.6f grid=%.0f,%.0f %.0fx%.0f matches_snapshot_region=%s n=%d min=%.6f max=%.6f distinct256=%d unique=%d nonfinite=%d spread=%s",
             (unsigned long long)b->sample, what, (unsigned long long)p->pass, p->draws, p->dw_draws,
             p->load >= 0 ? sdg_load(p->load) : "none", p->clear, sx0, sy0, sx1 - sx0, sy1 - sy0,
             p->snapshot_match ? "yes" : "no", st.n, st.min, st.max, st.distinct256, st.unique, st.nonfinite,
             st.distinct256 >= 2 ? "yes" : "no");
        if (!p->split) {
            if (st.distinct256 >= 2) { have_good = 1; good_pass = p->pass; good = st; have_flat = 0; }
            else if (have_good && !have_flat) { have_flat = 1; flat_pass = p->pass; flat = st; }
        }
    }
    if (have_good) {
        char next[160];
        if (have_flat) snprintf(next, sizeof next, "first_flat_after=%llu next_min=%.6f next_max=%.6f next_distinct256=%d",
                                (unsigned long long)flat_pass, flat.min, flat.max, flat.distinct256);
        else snprintf(next, sizeof next, "first_flat_after=none (depth still spread at the final probed pass)");
        MLOG("[stereo-trace] depth-boundary sample=%llu last_spread_pass=%llu min=%.6f max=%.6f distinct256=%d %s passes=%d errors=%d region=%lu,%lu %lux%lu",
             (unsigned long long)b->sample, (unsigned long long)good_pass, good.min, good.max, good.distinct256, next, passes, errors, b->rx, b->ry, b->rw, b->rh);
    } else {
        MLOG("[stereo-trace] depth-boundary sample=%llu last_spread_pass=none passes=%d errors=%d region=%lu,%lu %lux%lu",
             (unsigned long long)b->sample, passes, errors, b->rx, b->ry, b->rw, b->rh);
    }
    for (int i = 0; i < b->n; i++) tr_probe_free(b->pr[i]);
    free(b->pr); free(b);
}

// g_tr_mu held: detach completed batches for logging outside the lock
static tr_batch *tr_take_ready_locked(void) {
    tr_batch *ready = NULL, **tail = &ready;
    for (tr_batch **it = &g_tr_pending; *it; ) {
        tr_batch *b = *it; int done = 1;
        for (int i = 0; i < b->n; i++) if (!atomic_load(&b->pr[i]->done)) { done = 0; break; }
        if (done) { *it = b->next; b->next = NULL; *tail = b; tail = &b->next; }
        else it = &b->next;
    }
    return ready;
}
static void tr_log_ready(tr_batch *b) {
    while (b) { tr_batch *next = b->next; tr_batch_log(b); b = next; }
}

static tr_probe *g_tr_retire;
static void tr_probe_completed(tr_probe *p, int err) {
    os_unfair_lock_lock(&g_tr_mu);
    p->err = err; atomic_store(&p->done, 1);
    tr_batch *ready = stereo_diag_on() ? tr_take_ready_locked() : NULL;
    os_unfair_lock_unlock(&g_tr_mu);
    if (ready) { @autoreleasepool { tr_log_ready(ready); } }
}
// unsampled or other-texture probes: freed now if done, otherwise kept until a later present
static void tr_retire_locked(tr_probe *p) {
    if (p) { p->next = g_tr_retire; g_tr_retire = p; }
    for (tr_probe **it = &g_tr_retire; *it; ) {
        tr_probe *q = *it;
        if (atomic_load(&q->done)) { *it = q->next; tr_probe_free(q); }
        else it = &q->next;
    }
}

// present, after the snapshot: log the per-pass probes and full-screen depth writes of this frame when it is sampled, then start the next frame
static void tr_present_end(id<MTLTexture> dsrc, const stereo_region *region, const int crop[4], id<MTLTexture> src) {
    if (!stereo_diag_on()) return;
    int sampled = g_tr_sample_pending;
    uint64_t sample = g_tr_sample_id;
    const void *cand = dsrc ? (__bridge const void *)dsrc : NULL;
    unsigned long rx = 0, ry = 0, rw = dsrc ? dsrc.width : 0, rh = dsrc ? dsrc.height : 0;
    if (dsrc) stereo_depth_copy_rect(dsrc.width, dsrc.height, src ? src.width : 0, src ? src.height : 0, crop, region, &rx, &ry, &rw, &rh);
    os_unfair_lock_lock(&g_tr_mu);
    uint64_t frame = g_tr_frame;
    int prn = g_tr_prn, fdn = g_tr_fdn, prdrop = g_tr_prdrop, fddrop = g_tr_fddrop;
    tr_probe **pr = prn ? malloc(sizeof(tr_probe *) * (size_t)prn) : NULL;
    tr_full *fd = fdn ? malloc(sizeof(tr_full) * (size_t)fdn) : NULL;
    if (pr) memcpy(pr, g_tr_pr, sizeof(tr_probe *) * (size_t)prn);
    if (fd) memcpy(fd, g_tr_fd, sizeof(tr_full) * (size_t)fdn);
    for (int i = 0; i < prn; i++) g_tr_pr[i] = NULL;
    g_tr_prn = 0; g_tr_prdrop = 0; g_tr_fdn = 0; g_tr_fddrop = 0;
    g_tr_frame++;
    os_unfair_lock_unlock(&g_tr_mu);
    (void)frame;
    if (sampled) {
        MLOG("[stereo-trace] frame sample=%llu probes=%d%s fullscreen_candidates=%d%s %s", (unsigned long long)sample, prn, prdrop ? " (some dropped)" : "", fdn, fddrop ? " (some dropped)" : "", g_tr_class);
        if (prn && pr) {
            tr_batch *batch = calloc(1, sizeof *batch);
            if (batch) {
                batch->pr = malloc(sizeof(tr_probe *) * (size_t)prn);
                if (!batch->pr) { free(batch); batch = NULL; }
            }
            if (batch) {
                batch->sample = sample; batch->frame = frame;
                batch->rx = rx; batch->ry = ry; batch->rw = rw; batch->rh = rh;
                os_unfair_lock_lock(&g_tr_mu);
                for (int i = 0; i < prn; i++) {
                    tr_probe *p = pr[i];
                    if (cand && p->depth != cand) continue;
                    int original = p->x0 == (double)rx && p->y0 == (double)ry && p->x1 == (double)(rx + rw) && p->y1 == (double)(ry + rh);
                    int second = p->extra && p->ex == rx && p->ey == ry && p->ew == rw && p->eh == rh;
                    p->summary_grid = !original && second;
                    p->snapshot_match = original || second;
                    p->batch = batch;
                    batch->pr[batch->n++] = p;
                    pr[i] = NULL;
                }
                batch->next = g_tr_pending; g_tr_pending = batch;
                tr_batch *ready = tr_take_ready_locked();
                os_unfair_lock_unlock(&g_tr_mu);
                tr_log_ready(ready);
            }
        }
        double rarea = (double)rw * (double)rh;
        int shown = 0;
        for (int i = 0; i < fdn && fd; i++) {
            tr_full *f = &fd[i];
            if (cand && f->depth != cand) continue;
            double ix0 = fmax(f->x0, (double)rx), iy0 = fmax(f->y0, (double)ry), ix1 = fmin(f->x1, (double)(rx + rw)), iy1 = fmin(f->y1, (double)(ry + rh));
            double cov = (ix1 > ix0 && iy1 > iy0 && rarea > 0) ? (ix1 - ix0) * (iy1 - iy0) / rarea : 0;
            if (cov < 0.95) continue;
            shown++;
            char vs[1024]; size_t o = 0; vs[0] = 0;
            for (int k = 0; k < f->nv; k++) {
                o += (size_t)snprintf(vs + o, o < sizeof vs ? sizeof vs - o : 0, "%sv%d(", k ? " " : "", k);
                for (int c = 0; c < f->nf; c++) o += (size_t)snprintf(vs + o, o < sizeof vs ? sizeof vs - o : 0, "%s%.4f", c ? "," : "", f->v[k * f->nf + c]);
                o += (size_t)snprintf(vs + o, o < sizeof vs ? sizeof vs - o : 0, ")");
            }
            MLOG("[stereo-trace] fulldepth sample=%llu pass=%llu draw=%u cmp=always depth_write=yes vp_scissor=%.0f,%.0f %.0fx%.0f covers=%.1f%% of region %lu,%lu %lux%lu vertices: %s%s",
                 (unsigned long long)sample, (unsigned long long)f->pass, f->draw, f->x0, f->y0, f->x1 - f->x0, f->y1 - f->y0, cov * 100.0, rx, ry, rw, rh,
                 f->nv ? vs : "none ", f->note);
            if (f->detail) {
                const char *d = f->detail;
                while (*d) {
                    const char *e = strchr(d, '\n');
                    int len = e ? (int)(e - d) : (int)strlen(d);
                    MLOG("[stereo-trace] fulldepth-detail sample=%llu pass=%llu draw=%u %.*s", (unsigned long long)sample,
                         (unsigned long long)f->pass, f->draw, len, d);
                    if (!e) break;
                    d = e + 1;
                }
            } else MLOG("[stereo-trace] fulldepth-detail sample=%llu pass=%llu draw=%u unavailable", (unsigned long long)sample,
                        (unsigned long long)f->pass, f->draw);
        }
        if (!shown) MLOG("[stereo-trace] fulldepth sample=%llu none: no depth-writing cmp=always draw covered >=95%% of the region (%d candidates on this depth's frame)", (unsigned long long)sample, fdn);
    }
    // records whose GPU work is done are freed now; unfinished unsampled ones are freed by a later present
    os_unfair_lock_lock(&g_tr_mu);
    if (dsrc) { g_tr_prev_depth = cand; g_tr_prev_x = rx; g_tr_prev_y = ry; g_tr_prev_w = rw; g_tr_prev_h = rh; }
    tr_retire_locked(NULL);
    for (int i = 0; i < prn && pr; i++) if (pr[i]) tr_retire_locked(pr[i]);
    tr_batch *ready = tr_take_ready_locked();
    os_unfair_lock_unlock(&g_tr_mu);
    tr_log_ready(ready);
    for (int i = 0; i < fdn && fd; i++) free(fd[i].detail);
    free(pr); free(fd);
}

// snapshot path, once per sampled snapshot
static void tr_snappath(int deferred, uint64_t ext_ev_val, int waited, unsigned long cx, unsigned long cy, unsigned long cw, unsigned long ch, const stereo_region *region, uint64_t seq) {
    if (!stereo_diag_on() || !g_tr_sample_pending) return;
    uint64_t handed, hn;
    os_unfair_lock_lock(&g_sdepth_ring_mu); handed = g_tr_handed_wait; hn = g_tr_handed_n; os_unfair_lock_unlock(&g_sdepth_ring_mu);
    MLOG("[stereo-trace] snappath sample=%llu seq=%llu branch=%s rec_on=%d g_rb_started=%d ext_ev_val=%llu ext_wait_encoded=%s region=%lu,%lu %lux%lu%s last_depth_wait_handed_to_vkQueueSubmit=%llu (handed %llu times)",
         (unsigned long long)g_tr_sample_id, (unsigned long long)seq, deferred ? "deferred" : "immediate", rec_on(), g_rb_started, (unsigned long long)ext_ev_val,
         waited ? "yes" : "no", cx, cy, cw, ch, region && region->fallback ? " (viewport fallback)" : "", (unsigned long long)handed, (unsigned long long)hn);
}

// 3D->2D: stereo_depth_release_ring ran
static void tr_toggle_released(void) {
    if (!stereo_diag_on()) return;
    uint64_t id = atomic_fetch_add(&g_tr_toggle_id, 1) + 1;
    atomic_store(&g_tr_tg_present, 0); atomic_store(&g_tr_tg_snap, 0); atomic_store(&g_tr_tg_err, 0); atomic_store(&g_tr_toggle_reported, 0);
    atomic_store(&g_tr_toggle_left, TR_TOGGLE_PRESENTS);
    MLOG("[stereo-trace] toggle #%llu: stereo depth ring released (3D off at present); watching the next %d presents' g_q4 present and snapshot commits", (unsigned long long)id, TR_TOGGLE_PRESENTS);
}
static void tr_toggle_feedback(const char *which, NSError *err) {
    if (err) {
        atomic_fetch_add(&g_tr_tg_err, 1);
        MLOG("[stereo-trace] toggle #%llu %s commit error: %s (code %ld, %s)", (unsigned long long)atomic_load(&g_tr_toggle_id), which, err.localizedDescription.UTF8String, (long)err.code, err.domain.UTF8String);
    }
    if (!strcmp(which, "present")) atomic_fetch_add(&g_tr_tg_present, 1); else atomic_fetch_add(&g_tr_tg_snap, 1);
}
static int tr_toggle_watch(void) { return stereo_diag_on() && atomic_load(&g_tr_toggle_left) > 0; }
static MTL4CommitOptions *tr_toggle_snap_options(void) {
    if (!tr_toggle_watch()) return nil;
    MTL4CommitOptions *o = [MTL4CommitOptions new];
    [o addFeedbackHandler:^(id<MTL4CommitFeedback> f) { tr_toggle_feedback("snapshot", f.error); }];
    return o;
}
// present_now, once per present commit encoded
void tr_toggle_present_commit(MTL4CommitOptions *o) {
    if (!stereo_diag_on()) return;
    int left = atomic_load(&g_tr_toggle_left);
    if (left <= 0) return;
    [o addFeedbackHandler:^(id<MTL4CommitFeedback> f) { tr_toggle_feedback("present", f.error); }];
    left = atomic_fetch_sub(&g_tr_toggle_left, 1) - 1;
    if (left <= 0 && !atomic_exchange(&g_tr_toggle_reported, 1)) {
        uint64_t id = atomic_load(&g_tr_toggle_id);
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2 * NSEC_PER_SEC)), dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
            if (atomic_load(&g_tr_toggle_id) != id) return;
            MLOG("[stereo-trace] toggle #%llu summary after %d presents: present commits completed=%llu snapshot commits completed=%llu errors=%llu%s",
                 (unsigned long long)id, TR_TOGGLE_PRESENTS, (unsigned long long)atomic_load(&g_tr_tg_present), (unsigned long long)atomic_load(&g_tr_tg_snap),
                 (unsigned long long)atomic_load(&g_tr_tg_err), atomic_load(&g_tr_tg_err) ? "" : " (OK)");
        });
    }
}
// ---------- end DM_STEREO_DIAG=1 trace ----------


// ---------- Pre-wipe depth capture (external Vulkan depth, visionOS, only while 3D Portal is on) ----------
// Galaxy (diag7) clears its EFB depth late in the frame by drawing a full-screen quad: depth test on, compare ALWAYS, depth write on,
// colour writes disabled. The present-time snapshot then holds only that cleared plane. Rule, from draw state only:
//   a depth-writing draw whose compare is ALWAYS, whose pipeline writes no colour, whose viewport intersect scissor covers at least 95%
//   of the scene region drawn so far on that depth texture, and which follows at least one earlier depth-writing draw on that texture
//   since the previous wipe (or frame start) that was not itself such a full-coverage ALWAYS draw.
// The frame-start clear quad writes colour (mask 0xf) and comes before any scene draw, so it is not a wipe.
// Capture (at the wipe, not after every pass): mtl_stereo_ext_note_draw runs in pre_draw before the draw is encoded and returns 1 when
// this draw is a wipe whose snapshot should be kept. hle_vk.m then ends the open encoder exactly as its existing mid-pass split does
// (end_rp(s, 0): every attachment stored), calls mtl_stereo_ext_wipe_copy to blit the depth into this frame's slot on the same command
// buffer, and marks the pass cut, so the wipe draw itself resumes the pass through resume_rp (all attachments loaded, state rebound).
// Nothing drawn before the wipe is lost, including draws earlier in the wipe's own pass.
// Which wipe: the wipe that follows the largest number of scene depth writes since the previous wipe (ties: the later wipe). A z-only
// clear quad between an off-screen (RTT) pass and the main scene is followed by fewer scene writes than the late wipe after the main
// scene, so the main scene is kept. No wipe: present snapshots as before.
// Frames: vkQueuePresentKHR seals the frame being recorded (mtl_stereo_ext_frame_seal) into a small FIFO; the present thread takes the
// oldest sealed frame. A frame N+1 submitted before frame N's present_enqueue therefore writes its own state, never N's.
// Galaxy 1 headset session, 31 Dec 2026 (DM_STEREO_DIAG, 712 one-second prewipe summaries, 43034 frames): depth textures per frame
// 1..1 of SEARLY_TEX 4, overflow frames 0; sealed FIFO max 1 of SEARLY_SEALED 4; ring held max 1 and busy max 2 of SEARLY_RING 3;
// slot_busy_fallbacks, seal_overflow and tex_overflow all 0. Each limit kept.
#define SEARLY_RING 3
#define SEARLY_TEX 4
#define SEARLY_SEALED 4
typedef struct { const void *depth; uint32_t scene_dw; int have; double x0, y0, x1, y1;
                 uint64_t pass; uint32_t pass_draws; int d1_seen, d1_dw, d1_cmp; double d1_cover; } searly_tex;
typedef struct {
    searly_tex t[SEARLY_TEX]; int tn;
    int slot;                       // ring slot this frame copied into, -1 none
    int frozen;                     // slot holds a pre-wipe copy
    const void *depth;              // root depth texture of the kept copy
    uint64_t pass;                  // pass of the wipe that produced the kept copy
    uint32_t wipe_draw;             // 1-based draw index of that wipe within its pass
    uint32_t best_scene;            // scene depth writes since the previous wipe, for the kept wipe
    unsigned long rx, ry, rw, rh, tw, th;   // region copied (texture pixels) and the source texture size
    int d1_dw, d1_cmp; double d1_cover;    // draw 1 of the kept wipe's pass
    uint32_t tex_overflow;          // depth-texture draws skipped in this frame because tn == SEARLY_TEX
    uint64_t id;                    // seal sequence number
} searly_frame;
static searly_frame g_searly_open = {.slot = -1};
static searly_frame g_searly_sealed[SEARLY_SEALED]; static int g_searly_sn, g_searly_sh;
static uint64_t g_searly_seal_seq;
static id<MTLTexture> g_searly_slot[SEARLY_RING];
static uint64_t g_searly_busy_until[SEARLY_RING];   // g_sdepth_ev value of the present copy that reads this slot; slot reusable once signalled
static int g_searly_slot_held[SEARLY_RING];         // slot belongs to the open frame or a sealed frame not yet presented
static os_unfair_lock g_searly_mu = OS_UNFAIR_LOCK_INIT;
static int g_searly_used_slot = -1;                 // slot handed to the snapshot this present, marked busy once its event value is known
static uint64_t g_searly_busy_fallbacks;            // wipes whose capture found every slot busy (present then uses the post-wipe depth)
static uint64_t g_searly_overflow;                  // seals dropped because the sealed FIFO was full
static uint64_t g_searly_tex_overflow;              // frames that exceeded SEARLY_TEX depth textures
static uint64_t g_searly_tex_overflow_last_log;     // protected by g_searly_mu
// last present's outcome, for the once-per-second DM_STEREO_DIAG line
static int g_searly_log_taken, g_searly_log_sealed; static uint64_t g_searly_log_id, g_searly_log_pass; static uint32_t g_searly_log_draw;
static unsigned long g_searly_log_rect[6]; static int g_searly_log_d1_dw, g_searly_log_d1_cmp; static double g_searly_log_d1_cover;
// DM_STEREO_DIAG=1 per-second window accumulators (protected by g_searly_mu; untouched when diagnostics are off)
static uint32_t g_searly_d_frames, g_searly_d_tn_min, g_searly_d_tn_max, g_searly_d_ovf_frames;
static int g_searly_d_sealed_max, g_searly_d_held_max, g_searly_d_busy_max;
static uint32_t g_searly_d_cov_n, g_searly_d_cov_lt95, g_searly_d_cov_ge95;
static double g_searly_d_cov_min, g_searly_d_cov_max, g_searly_d_cov_lt95_max, g_searly_d_cov_ge95_min;

static void searly_diag_note_occupancy_locked(void) {
    if (!stereo_diag_on()) return;
    if (g_searly_sn > g_searly_d_sealed_max) g_searly_d_sealed_max = g_searly_sn;
    uint64_t done = g_sdepth_ev ? g_sdepth_ev.signaledValue : 0;
    int held = 0, busy = 0;
    for (int k = 0; k < SEARLY_RING; k++) {
        if (g_searly_slot_held[k]) { held++; busy++; }
        else if (g_searly_busy_until[k] && done < g_searly_busy_until[k]) busy++;
    }
    if (held > g_searly_d_held_max) g_searly_d_held_max = held;
    if (busy > g_searly_d_busy_max) g_searly_d_busy_max = busy;
}

// Pure detection rule (unit-tested).
static int stereo_wipe_draw(int depth_write, unsigned cmp, int colour_off, int have_rect, double cover, uint32_t scene_dw) {
    if (!depth_write || cmp != (unsigned)MTLCompareFunctionAlways || !colour_off || !have_rect) return 0;
    // Galaxy 1, 31 Dec 2026: all 29226 wipe candidates logged had coverage 1.000 (none below 0.95), so 0.95 is kept.
    if (!(cover >= 0.95)) return 0;
    return scene_dw > 0;
}
static int stereo_fullcov_always(int depth_write, unsigned cmp, int have_rect, double cover) {
    return depth_write && cmp == (unsigned)MTLCompareFunctionAlways && have_rect && cover >= 0.95;
}

// Pure choice rule (unit-tested): keep this wipe's capture if it follows at least as many scene depth writes as the kept one.
static int searly_wipe_replaces(int frozen, uint32_t scene_since_prev_wipe, uint32_t best_scene) {
    return !frozen || scene_since_prev_wipe >= best_scene;
}

// Pure ring rule (unit-tested): first slot neither held by an unpresented frame nor read by a snapshot copy still in flight.
static int searly_ring_choose(const int *held, const uint64_t *busy_until, uint64_t done, int n) {
    for (int k = 0; k < n; k++) {
        if (held[k]) continue;
        if (busy_until[k] && done < busy_until[k]) continue;
        return k;
    }
    return -1;
}

static const void *searly_root(void *depth_tex) {
    if (!depth_tex) return NULL;
    id<MTLTexture> r = (__bridge id<MTLTexture>)depth_tex;
    while (r.parentTexture) r = r.parentTexture;
    return (__bridge const void *)r;
}

static uint64_t searly_cur_pass_locked_sdg(void) {
    uint64_t pass = 0;
    os_unfair_lock_lock(&g_sdg_mu);
    if (g_sdg_cur >= 0) pass = g_sdg[g_sdg_cur].pass;
    os_unfair_lock_unlock(&g_sdg_mu);
    return pass;
}

// Returns 1 when this draw is a wipe and the caller should split the pass and copy the depth before encoding it.
int mtl_stereo_ext_note_draw(void *depth_tex, int depth_write, unsigned mtl_cmp_fn, int colour_off,
                             int have_rect, double x0, double y0, double x1, double y1,
                             int pass_region_state, double px0, double py0, double px1, double py1,
                             double ax, double ay, double aw, double ah) {
    if (!stereo_track_on() || !depth_tex) return 0;
    const void *root = searly_root(depth_tex);
    uint64_t pass = searly_cur_pass_locked_sdg();
    os_unfair_lock_lock(&g_searly_mu);
    searly_frame *f = &g_searly_open;
    int i = 0;
    for (; i < f->tn; i++) if (f->t[i].depth == root) break;
    if (i == f->tn) {
        if (f->tn >= SEARLY_TEX) {
            // f->tex_overflow counts every skipped draw for diagnostics; the global count and warning are once per frame.
            if (f->tex_overflow++ == 0) {
                g_searly_tex_overflow++;
                uint64_t now = now_ns();
                // Rare abnormal fallback: keep on without DM_STEREO_DIAG (at most once per 5 s) so a frame exceeding SEARLY_TEX is not silent.
                if (!g_searly_tex_overflow_last_log || now - g_searly_tex_overflow_last_log >= 5000000000ULL) {
                    g_searly_tex_overflow_last_log = now;
                    MLOG("[stereo-picker] pre-wipe depth texture table full (%d per frame, %llu frames so far): extra depth textures are not tracked for wipes",
                         SEARLY_TEX, (unsigned long long)g_searly_tex_overflow);
                }
            }
            os_unfair_lock_unlock(&g_searly_mu);
            return 0;
        }
        memset(&f->t[i], 0, sizeof f->t[i]); f->t[i].depth = root; f->tn++;
    }
    searly_tex *t = &f->t[i];
    if (t->pass != pass || !t->pass_draws) { t->pass = pass; t->pass_draws = 0; t->d1_seen = 0; }
    t->pass_draws++;
    // scene region: union of earlier passes' recorded regions and this pass's region so far; else the render area
    double sx0 = 0, sy0 = 0, sx1 = 0, sy1 = 0; int have = 0;
    if (t->have) { have = 1; sx0 = t->x0; sy0 = t->y0; sx1 = t->x1; sy1 = t->y1; }
    if (pass_region_state == 1) {
        if (!have) { have = 1; sx0 = px0; sy0 = py0; sx1 = px1; sy1 = py1; }
        else { sx0 = fmin(sx0, px0); sy0 = fmin(sy0, py0); sx1 = fmax(sx1, px1); sy1 = fmax(sy1, py1); }
    }
    if (!have && aw > 0 && ah > 0) { have = 1; sx0 = ax; sy0 = ay; sx1 = ax + aw; sy1 = ay + ah; }
    double cover = 0;
    if (have && have_rect && sx1 > sx0 && sy1 > sy0) {
        double ix0 = fmax(x0, sx0), iy0 = fmax(y0, sy0), ix1 = fmin(x1, sx1), iy1 = fmin(y1, sy1);
        if (ix1 > ix0 && iy1 > iy0) cover = ((ix1 - ix0) * (iy1 - iy0)) / ((sx1 - sx0) * (sy1 - sy0));
    }
    if (!t->d1_seen) { t->d1_seen = 1; t->d1_dw = depth_write; t->d1_cmp = (int)mtl_cmp_fn; t->d1_cover = cover; }
    if (!depth_write) { os_unfair_lock_unlock(&g_searly_mu); return 0; }
    if (stereo_diag_on() && mtl_cmp_fn == (unsigned)MTLCompareFunctionAlways && colour_off && have_rect && t->scene_dw > 0) {
        if (!g_searly_d_cov_n || cover < g_searly_d_cov_min) g_searly_d_cov_min = cover;
        if (!g_searly_d_cov_n || cover > g_searly_d_cov_max) g_searly_d_cov_max = cover;
        g_searly_d_cov_n++;
        if (cover >= 0.95) {
            if (!g_searly_d_cov_ge95 || cover < g_searly_d_cov_ge95_min) g_searly_d_cov_ge95_min = cover;
            g_searly_d_cov_ge95++;
        } else {
            if (!g_searly_d_cov_lt95 || cover > g_searly_d_cov_lt95_max) g_searly_d_cov_lt95_max = cover;
            g_searly_d_cov_lt95++;
        }
    }
    int wipe = stereo_wipe_draw(depth_write, mtl_cmp_fn, colour_off, have_rect, cover, t->scene_dw);
    uint32_t since = t->scene_dw;
    if (!stereo_fullcov_always(depth_write, mtl_cmp_fn, have_rect, cover)) t->scene_dw++;
    int capture = 0;
    if (wipe) {
        t->scene_dw = 0;   // the next wipe on this texture counts scene depth writes from here
        if (stereo_portal_on() && searly_wipe_replaces(f->frozen, since, f->best_scene)) {
            if (f->slot < 0) {
                uint64_t done = g_sdepth_ev ? g_sdepth_ev.signaledValue : 0;
                int k = searly_ring_choose(g_searly_slot_held, g_searly_busy_until, done, SEARLY_RING);
                if (k < 0) {
                    g_searly_busy_fallbacks++;
                    // Rare abnormal fallback: keep on without DM_STEREO_DIAG (rate-limited) so ring exhaustion is visible.
                    if (g_searly_busy_fallbacks <= 5 || !(g_searly_busy_fallbacks % 120))
                        MLOG("[stereo-picker] pre-wipe slot ring busy (%llu so far): this wipe is not captured, present uses the depth at present",
                             (unsigned long long)g_searly_busy_fallbacks);
                } else { f->slot = k; g_searly_slot_held[k] = 1; searly_diag_note_occupancy_locked(); }
            }
            if (f->slot >= 0) {
                capture = 1;
                f->best_scene = since; f->pass = pass; f->wipe_draw = t->pass_draws;
                f->d1_dw = t->d1_dw; f->d1_cmp = t->d1_cmp; f->d1_cover = t->d1_cover;
                // region to copy: the scene region known so far, clamped to the texture; the whole texture when unknown
                id<MTLTexture> tex = (__bridge id<MTLTexture>)root;
                double cx0 = 0, cy0 = 0, cx1 = (double)tex.width, cy1 = (double)tex.height;
                if (have) { cx0 = fmax(0, floor(sx0)); cy0 = fmax(0, floor(sy0)); cx1 = fmin((double)tex.width, ceil(sx1)); cy1 = fmin((double)tex.height, ceil(sy1)); }
                if (cx1 <= cx0 || cy1 <= cy0) { cx0 = 0; cy0 = 0; cx1 = (double)tex.width; cy1 = (double)tex.height; }
                f->rx = (unsigned long)cx0; f->ry = (unsigned long)cy0; f->rw = (unsigned long)(cx1 - cx0); f->rh = (unsigned long)(cy1 - cy0);
            }
        }
    } else if (depth_write && pass_region_state == 1) {
        // this pass's region so far joins the texture's scene region (pass ends also report it, see mtl_stereo_ext_pass_copy)
        if (!t->have) { t->have = 1; t->x0 = px0; t->y0 = py0; t->x1 = px1; t->y1 = py1; }
    }
    os_unfair_lock_unlock(&g_searly_mu);
    return capture;
}

// After an external depth pass ends: record its region for the wipe coverage test. No copy happens here any more.
void mtl_stereo_ext_pass_copy(void *cbp, void *depth_tex) {
    (void)cbp;
    if (!stereo_track_on() || !depth_tex) return;
    const void *root = searly_root(depth_tex);
    double gx0 = 0, gy0 = 0, gx1 = 0, gy1 = 0; int ghave = 0;
    os_unfair_lock_lock(&g_sdg_mu);
    {
        int cur = g_sdg_cur;
        if (cur >= 0) {
            const sdg_geom *g = &g_sdg_geo[cur];
            if (g->known && g->region_state == 1) { ghave = 1; gx0 = g->rx0; gy0 = g->ry0; gx1 = g->rx1; gy1 = g->ry1; }
        }
    }
    os_unfair_lock_unlock(&g_sdg_mu);
    if (!ghave) return;
    os_unfair_lock_lock(&g_searly_mu);
    searly_frame *f = &g_searly_open;
    for (int i = 0; i < f->tn; i++) if (f->t[i].depth == root) {
        searly_tex *t = &f->t[i];
        if (!t->have) { t->have = 1; t->x0 = gx0; t->y0 = gy0; t->x1 = gx1; t->y1 = gy1; }
        else { t->x0 = fmin(t->x0, gx0); t->y0 = fmin(t->y0, gy0); t->x1 = fmax(t->x1, gx1); t->y1 = fmax(t->y1, gy1); }
    }
    os_unfair_lock_unlock(&g_searly_mu);
}

// Right after mtl_stereo_ext_note_draw returned 1 and the pass's encoder was ended (stored) by the mid-pass split: copy the depth as it
// is now, before the wipe draw, into this frame's slot. Same command buffer, so Metal orders it after the stored pass and before the
// resumed pass. One copy per kept wipe. The whole texture is copied: at the wipe the present-time copy rectangle is not known yet, and a
// full-texture (non-fallback) pick reads the whole depth, so a region-only copy could leave stale pixels from an earlier frame's use of
// the slot. The scene region is recorded for the diagnostic log.
void mtl_stereo_ext_wipe_copy(void *cbp, void *depth_tex) {
    if (!stereo_portal_on() || !cbp || !depth_tex || !g_dev) return;
    id<MTLTexture> dt = (__bridge id<MTLTexture>)depth_tex;
    id<MTLTexture> tex = dt; while (tex.parentTexture) tex = tex.parentTexture;
    if (tex.sampleCount != 1 || tex.textureType != MTLTextureType2D || tex.storageMode == MTLStorageModeMemoryless) return;
    const void *root = (__bridge const void *)tex;
    os_unfair_lock_lock(&g_searly_mu);
    searly_frame *f = &g_searly_open;
    if (f->slot < 0) { os_unfair_lock_unlock(&g_searly_mu); return; }
    int k = f->slot;
    id<MTLTexture> dst = g_searly_slot[k];
    if (!dst || dst.width != tex.width || dst.height != tex.height || dst.pixelFormat != tex.pixelFormat) {
        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:tex.pixelFormat width:tex.width height:tex.height mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> nt = [g_dev newTextureWithDescriptor:td];
        if (!nt) { os_unfair_lock_unlock(&g_searly_mu); return; }
        if (dst) snap_res_remove_many(@[dst]);
        snap_res_add(nt);
        g_searly_slot[k] = nt; dst = nt;
    }
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cbp;
    id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
    if (be) {
        [be copyFromTexture:tex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(tex.width, tex.height, 1)
                  toTexture:dst destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [be endEncoding];
        f->frozen = 1; f->depth = root; f->tw = tex.width; f->th = tex.height;
        if (stereo_diag_on()) MLOG("[stereo-picker] depth wipe draw %u of pass %llu: depth copied before it, scene region %lu,%lu %lux%lu",
                                   f->wipe_draw, (unsigned long long)f->pass, f->rx, f->ry, f->rw, f->rh);
    }
    os_unfair_lock_unlock(&g_searly_mu);
}

// vkQueuePresentKHR (Vulkan thread), after the present is queued: seal the frame being recorded.
void mtl_stereo_ext_frame_seal(void) {
    if (!stereo_track_on()) return;
    os_unfair_lock_lock(&g_searly_mu);
    if (stereo_diag_on()) {
        uint32_t tn = (uint32_t)g_searly_open.tn;
        if (!g_searly_d_frames || tn < g_searly_d_tn_min) g_searly_d_tn_min = tn;
        if (!g_searly_d_frames || tn > g_searly_d_tn_max) g_searly_d_tn_max = tn;
        g_searly_d_frames++;
        if (g_searly_open.tex_overflow) g_searly_d_ovf_frames++;
    }
    g_searly_open.id = ++g_searly_seal_seq;
    if (g_searly_sn < SEARLY_SEALED) {
        g_searly_sealed[(g_searly_sh + g_searly_sn) % SEARLY_SEALED] = g_searly_open;
        g_searly_sn++;
    } else {
        g_searly_overflow++;
        if (g_searly_open.slot >= 0) g_searly_slot_held[g_searly_open.slot] = 0;
        // Rare abnormal fallback: keep on without DM_STEREO_DIAG (rate-limited) so sealed FIFO overflow is visible.
        if (g_searly_overflow <= 5 || !(g_searly_overflow % 120))
            MLOG("[stereo-picker] pre-wipe sealed frame queue full (%llu so far): this frame uses the depth at present", (unsigned long long)g_searly_overflow);
    }
    searly_diag_note_occupancy_locked();
    memset(&g_searly_open, 0, sizeof g_searly_open); g_searly_open.slot = -1;
    os_unfair_lock_unlock(&g_searly_mu);
}

// present thread, external frame: the frozen pre-wipe copy of the oldest sealed frame if it belongs to the picked depth, else nil.
static id<MTLTexture> searly_take(id<MTLTexture> dsrc, uint64_t *out_pass) {
    id<MTLTexture> t = nil;
    os_unfair_lock_lock(&g_searly_mu);
    g_searly_log_taken = 0; g_searly_log_sealed = g_searly_sn;
    if (g_searly_sn > 0) {
        searly_frame *f = &g_searly_sealed[g_searly_sh];
        g_searly_log_id = f->id; g_searly_log_pass = f->pass; g_searly_log_draw = f->wipe_draw;
        g_searly_log_rect[0] = f->rx; g_searly_log_rect[1] = f->ry; g_searly_log_rect[2] = f->rw; g_searly_log_rect[3] = f->rh;
        g_searly_log_d1_dw = f->d1_dw; g_searly_log_d1_cmp = f->d1_cmp; g_searly_log_d1_cover = f->d1_cover;
        if (f->frozen && f->slot >= 0 && dsrc && f->depth == (__bridge const void *)dsrc && g_searly_slot[f->slot] &&
            g_searly_slot[f->slot].width == dsrc.width && g_searly_slot[f->slot].height == dsrc.height &&
            g_searly_slot[f->slot].pixelFormat == dsrc.pixelFormat) {
            t = g_searly_slot[f->slot];
            g_searly_used_slot = f->slot;
            g_searly_log_taken = 1;
            if (out_pass) *out_pass = f->pass;
        }
    }
    os_unfair_lock_unlock(&g_searly_mu);
    return t;
}

// present thread, after the snapshot: retire the oldest sealed external frame. A slot read by the snapshot stays busy until that copy's event value.
static void searly_frame_done(uint64_t snap_ev) {
    os_unfair_lock_lock(&g_searly_mu);
    if (g_searly_sn > 0) {
        searly_frame *f = &g_searly_sealed[g_searly_sh];
        if (f->slot >= 0) {
            g_searly_slot_held[f->slot] = 0;
            g_searly_busy_until[f->slot] = (g_searly_used_slot == f->slot && snap_ev) ? snap_ev : 0;
        }
        g_searly_sh = (g_searly_sh + 1) % SEARLY_SEALED; g_searly_sn--;
    }
    g_searly_used_slot = -1;
    os_unfair_lock_unlock(&g_searly_mu);
}
// DM_STEREO_DIAG=1: once per second, the pre-wipe capture and snapshot path of the last present.
static void searly_diag_second(int ext_frame) {
    if (!stereo_diag_on() || !ext_frame) return;
    static double last;
    double now = CACurrentMediaTime();
    if (last && now - last < 1.0) return;
    last = now;
    os_unfair_lock_lock(&g_searly_mu);
    MLOG("[stereo-trace] prewipe frame=%llu sealed_waiting=%d slot_used=%d wipe_pass=%llu wipe_draw=%u draw1 dwrite=%d cmp=%d cover=%.2f scene_region=%lu,%lu %lux%lu snapshot=%s ext_wait=%d slot_busy_fallbacks=%llu seal_overflow=%llu tex_overflow=%llu",
         (unsigned long long)g_searly_log_id, g_searly_log_sealed, g_searly_log_taken, (unsigned long long)g_searly_log_pass, g_searly_log_draw,
         g_searly_log_d1_dw, g_searly_log_d1_cmp, g_searly_log_d1_cover,
         g_searly_log_rect[0], g_searly_log_rect[1], g_searly_log_rect[2], g_searly_log_rect[3],
         g_searly_log_deferred ? "deferred" : "immediate", g_searly_log_waited,
         (unsigned long long)g_searly_busy_fallbacks, (unsigned long long)g_searly_overflow, (unsigned long long)g_searly_tex_overflow);
    MLOG("[stereo-diag] prewipe-stats (1s): frames=%u depth_tex=%u..%u/%d ovf_frames=%u sealed_max=%d/%d ring_held_max=%d/%d ring_busy_max=%d/%d wipe_cov_n=%u lt95=%u(max=%.3f) ge95=%u(min=%.3f) range=%.3f..%.3f",
         g_searly_d_frames, g_searly_d_frames ? g_searly_d_tn_min : 0u, g_searly_d_frames ? g_searly_d_tn_max : 0u, SEARLY_TEX, g_searly_d_ovf_frames,
         g_searly_d_sealed_max, SEARLY_SEALED, g_searly_d_held_max, SEARLY_RING, g_searly_d_busy_max, SEARLY_RING,
         g_searly_d_cov_n, g_searly_d_cov_lt95, g_searly_d_cov_lt95 ? g_searly_d_cov_lt95_max : 0.0,
         g_searly_d_cov_ge95, g_searly_d_cov_ge95 ? g_searly_d_cov_ge95_min : 0.0,
         g_searly_d_cov_n ? g_searly_d_cov_min : 0.0, g_searly_d_cov_n ? g_searly_d_cov_max : 0.0);
    g_searly_d_frames = g_searly_d_tn_min = g_searly_d_tn_max = g_searly_d_ovf_frames = 0;
    g_searly_d_sealed_max = g_searly_d_held_max = g_searly_d_busy_max = 0;
    g_searly_d_cov_n = g_searly_d_cov_lt95 = g_searly_d_cov_ge95 = 0;
    g_searly_d_cov_min = g_searly_d_cov_max = g_searly_d_cov_lt95_max = g_searly_d_cov_ge95_min = 0.0;
    os_unfair_lock_unlock(&g_searly_mu);
}
// ---------- end pre-wipe depth capture ----------

// present_enqueue: the frame's passes are recorded; log diagnostic block if enabled, pick & snapshot depth if 3D Portal is on, then reset the frame's table
void stereo_diag_present(id<MTLTexture> src, const int crop[4], id<MTLSharedEvent> ext_ev, uint64_t ext_ev_val, int ext_frame, id<MTLTexture> *out_depth, uint64_t *out_depth_ev, uint64_t *out_depth_tok, int *out_rev_z, id<MTLTexture> *out_hud) {
    if (out_depth) *out_depth = nil;
    if (out_depth_ev) *out_depth_ev = 0;
    if (out_depth_tok) *out_depth_tok = 0;
    if (out_rev_z) *out_rev_z = 0;
    if (out_hud) *out_hud = nil;
    int portal = stereo_portal_on();
    if (!portal && (g_sdepth_tex[0] || g_sdepth_tex[1] || g_sdepth_tex[2] || g_sdepth_ext_pin[0] || g_sdepth_ext_pin[1] || g_sdepth_ext_pin[2])) stereo_depth_release_ring();
    if (!portal && shud_allocated()) { shud_release(); shud_frame_reset(); }
    if (!portal && !stereo_diag_on()) { os_unfair_lock_lock(&g_sdg_mu); if (g_sdg_n) sdg_reset_table(); os_unfair_lock_unlock(&g_sdg_mu); if (ext_frame) searly_frame_done(0); return; }
    os_unfair_lock_lock(&g_sdg_mu);
    if (stereo_diag_on()) {
        uint64_t n = ++g_sdg_presents;
        int hit = 0;
        if (g_sdg_logs < 40) {
            if (g_sdg_n > 0) hit = (g_sdg_prev_n == 0) || !g_sdg_last_log || (n - g_sdg_last_log) >= 60;
            else hit = (n == 30) || (g_sdg_last_log && (n - g_sdg_last_log) >= 180);
        }
        if (hit) {
            g_sdg_logs++; g_sdg_last_log = n;
            char fb[32], cb[32];
            if (src) MLOG("[stereo-diag] present #%llu (frame %llu) sample %d/40: presented %lux%lu %s crop %s%d,%d %dx%d; %llu render passes this frame, %d with depth%s",
                          (unsigned long long)n, (unsigned long long)atomic_load(&g_cur_frame), g_sdg_logs, (unsigned long)src.width, (unsigned long)src.height,
                          sdg_fmt_s((uint32_t)src.pixelFormat, fb, sizeof fb), crop && (crop[2] || crop[3]) ? "" : "none ", crop ? crop[0] : 0, crop ? crop[1] : 0, crop ? crop[2] : 0, crop ? crop[3] : 0,
                          (unsigned long long)g_sdg_passes, g_sdg_n, g_sdg_drop ? " (table full, more not recorded)" : "");
            for (int i = 0; i < g_sdg_n; i++) {
                sdg_pass *p = &g_sdg[i]; char cmp[96], cols[256]; size_t o = 0; cols[0] = 0;
                sdg_cmp_s(p->cmp, cmp, sizeof cmp);
                for (int k = 0; k < p->nc; k++) o += (size_t)snprintf(cols + o, o < sizeof cols ? sizeof cols - o : 0, "%s%s", k ? "," : "", sdg_fmt_s(p->cfmt[k], cb, sizeof cb));
                MLOG("[stereo-diag]   depth pass %llu: tex=%p %lux%lu %s samples=%lu arrayLength=%lu%s level=%lu slice=%lu load=%s clearDepth=%g store=%s draws=%u depthCompare=%s%s depthWrite=%s colors=%d[%s]%s later same depth: %d passes, %d of them cleared it",
                     (unsigned long long)p->pass, p->depth, p->w, p->h, sdg_fmt_s(p->dfmt, fb, sizeof fb), p->samples, p->layers, p->layered ? " layered" : "", p->level, p->slice,
                     sdg_load(p->load), p->clear, !p->store_known ? "open at present" : p->dontcare ? "dontcare" : "store", p->draws, cmp, p->dt_off ? " (some draws depth test off)" : "", p->dw_seen ? "yes" : "no",
                     p->nc, cols, p->memless ? " memoryless" : "", p->later_uses, p->later_clears);
                if (p->later_first) MLOG("[stereo-diag]     ^ first later pass on this depth texture: pass %llu", (unsigned long long)p->later_first);
                sdg_log_geom(i);
            }
            sdg_log_copies(src);
            if (g_sdg_n > 0) {   // HUD check: the color-only passes after the frame's last depth pass, up to present
                uint64_t last_depth = 0; int npost = 0;
                for (int i = 0; i < g_sdg_n; i++) if (g_sdg[i].pass > last_depth) last_depth = g_sdg[i].pass;
                if (g_sdg_ccur >= 0) g_sdg_c[g_sdg_ccur].draws = (uint32_t)(g_stat_draw - g_sdg_c[g_sdg_ccur].draws0);   // still open at present
                id<MTLTexture> sroot = src; while (sroot && sroot.parentTexture) sroot = sroot.parentTexture;
                for (int i = 0; i < g_sdg_cn; i++) if (g_sdg_c[i].pass > last_depth) npost++;
                MLOG("[stereo-diag]   color-only passes after the last depth pass (pass %llu): %d of %d recorded this frame%s", (unsigned long long)last_depth, npost, g_sdg_cn,
                     g_sdg_cdrop ? " (color table full, earlier ones dropped)" : "");
                for (int i = 0; i < g_sdg_cn; i++) {
                    sdg_cpass *c = &g_sdg_c[i]; if (c->pass <= last_depth) continue;
                    MLOG("[stereo-diag]     color pass %llu: tex=%p %lux%lu %s load=%s draws=%u colors=%d%s", (unsigned long long)c->pass, c->color0, c->w, c->h,
                         sdg_fmt_s(c->cfmt0, fb, sizeof fb), sdg_load(c->load), c->draws, c->nc, src && c->color0 == (__bridge const void *)sroot ? " [== PRESENTED]" : "");
                }
            }
            sdg_vc_log(src);
        }
    }
    int rev_z = 0;
    stereo_region region = {0};
    id<MTLTexture> dsrc = stereo_pick_depth(src, crop, &rev_z, &region);
    tr_present_begin(dsrc, &region, rev_z, crop, src, portal);   // DM_STEREO_DIAG trace
    g_tr_snap_rev = rev_z;
    sdg_reset_table();
    os_unfair_lock_unlock(&g_sdg_mu);
    uint64_t early_ev = 0;
    if (portal && dsrc) {
        uint64_t dev = 0, dtok = 0;
        uint64_t early_pass = 0;
        id<MTLTexture> early = ext_frame ? searly_take(dsrc, &early_pass) : nil;
        id<MTLTexture> snap = stereo_depth_snapshot(early ? early : dsrc, &dev, &dtok, src, crop, &region, ext_ev, ext_ev_val, out_hud);
        if (early && snap) {
            early_ev = dev;
            static int logged_early = 0;
            if (!logged_early || stereo_diag_on()) { logged_early = 1; MLOG("[stereo-picker] pre-wipe snapshot after pass %llu", (unsigned long long)early_pass); }
        } else if (early) {
            os_unfair_lock_lock(&g_searly_mu); g_searly_used_slot = -1; os_unfair_lock_unlock(&g_searly_mu);
        }
        if (snap && out_depth) { *out_depth = snap; if (out_depth_ev) *out_depth_ev = dev; if (out_depth_tok) *out_depth_tok = dtok; if (out_rev_z) *out_rev_z = rev_z; }
        else if (dtok) dm_stereo_release_depth(dtok);
        tr_present_end(dsrc, &region, crop, src);   // DM_STEREO_DIAG trace
        if (!snap && portal) { (void)stereo_hud_present(src, crop, nil, 0, nil); }   // flat HUD: learn from this frame even without a snapshot
    } else if (portal) {
        (void)stereo_hud_present(src, crop, nil, 0, nil);   // flat HUD: 2D frame, nothing to mask; keeps the learned HUD pass and presented size
        tr_present_end(dsrc, &region, crop, src);   // DM_STEREO_DIAG trace
    } else {
        tr_present_end(dsrc, &region, crop, src);   // DM_STEREO_DIAG trace
    }
    if (ext_frame) searly_frame_done(early_ev);
    searly_diag_second(ext_frame);   // DM_STEREO_DIAG trace
}

// ---------- Flat 2D HUD in the 3D portal (visionOS, only while 3D Portal is on) ----------
// Generic; learned from the previous frame, because a pass's draw count is known only once the pass has ended.
// At present the frame's colour-only passes (kept in g_shud_c, the latest SHUD_CPASS_MAX) after the last depth pass are scanned: the HUD pass is the
// first one that loads its target (load=load), has the presented size and at least SHUD_MIN_DRAWS draws, and whose target is the presented texture or
// reaches it through later colour-only passes of 1-4 draws that read it (directly or through such passes). Learned: the HUD target and the cut = how
// many colour-only passes on that target came before the HUD pass in the frame.
// OoT (diag3 log): target 2560x1440 RG11B10Float, 61-65 draws, cut 0 or 1 (a 4-draw pass sometimes comes first); then a 2-draw pass on the target,
// then a 1-draw pass into the presented 2560x1440 RGBA8Unorm_sRGB.
// A colour-only pass reads what the colour-only pass before it wrote when it begins within SHUD_GAP passes of that pass's end.
// Next frame: before each colour-only pass on the learned target after a depth pass (until one is the HUD) the target is copied to g_shud_pre (the scene before the HUD, if that pass is the HUD
// pass; on visionOS, a candidate pass that is the first writer of its target this frame takes pre inside the pass instead, see below);
// when a pass that reads the target begins after the HUD began, the target holds the scene with the HUD and is copied to g_shud_post, before
// anything can reuse it. At present the R8 mask (pixels the HUD changed) is computed from the two copies into the frame's ring slot, on the depth
// snapshot's command buffer and event. If the learned pass was not a HUD pass this frame, no mask is passed (the HUD is warped as before) for it.
// Memory while 3D is on, 2560x1440: pre copy 14.75 MB + post copy 14.75 MB + 3 ring masks 11.06 MB = 40.6 MB; 0 when 3D is off.
#define SHUD_MIN_DRAWS 8
#define SHUD_GAP 4
#define SHUD_CPASS_MAX 48
#define SHUD_CHAIN_MAX 8
typedef struct { uint64_t pass; const void *tex; const void *src; unsigned long w, h; int load, nth, chain; uint64_t draws0; uint32_t draws; } shud_cp;
static shud_cp g_shud_c[SHUD_CPASS_MAX]; static int g_shud_cn, g_shud_cur = -1;
static const void *g_shud_prev_tex; static uint64_t g_shud_prev_end; static int g_shud_prev_chain;
static uint64_t g_shud_last_depth;
static const void *g_shud_tgt; static int g_shud_cut;
static unsigned long g_shud_pw, g_shud_ph;
static const void *g_shud_cnt_tex[24]; static int g_shud_cnt[24], g_shud_cnt_n;   // colour-only passes per target this frame
static int g_shud_post_done;
static uint64_t g_shud_hud_pass; static uint32_t g_shud_hud_draws;
id<MTLTexture> g_shud_target_tex, g_shud_pre, g_shud_post, g_shud_ring[SDEPTH_RING];
static id<MTLComputePipelineState> g_shud_pso; static id<MTL4ArgumentTable> g_shud_at; static int g_shud_pso_failed;
static uint64_t g_shud_frames, g_shud_masked_frames;
static id<MTLTexture> g_shud_last_mask; static int g_shud_held;   // last mask passed, and whether the previous frame held it
static int g_shud_last_logged = -1;

static const void *shud_root(id<MTLTexture> t, NSUInteger level, unsigned long *w, unsigned long *h) {
    if (!t) return NULL;
    id<MTLTexture> root = t; NSUInteger lv = level;
    while (root.parentTexture) { lv += root.parentRelativeLevel; root = root.parentTexture; }
    if (w) *w = mip_extent(root.width, lv);
    if (h) *h = mip_extent(root.height, lv);
    return (__bridge const void *)root;
}
static id<MTLTexture> shud_make(MTLPixelFormat f, unsigned long w, unsigned long h, MTLTextureUsage u) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; td.usage = u;
    id<MTLTexture> t = [g_dev newTextureWithDescriptor:td];
    if (t) snap_res_add(t);
    return t;
}
static id<MTLTexture> shud_fit(id<MTLTexture> slot, id<MTLTexture> like, MTLTextureUsage u) {
    if (slot && slot.width == like.width && slot.height == like.height && slot.pixelFormat == like.pixelFormat) return slot;
    if (slot) snap_res_remove_many(@[slot]);
    return shud_make(like.pixelFormat, like.width, like.height, u);
}
#if TARGET_OS_VISION
shud_state g_shuds;             // flat HUD decision state (nvn_shud_state.h): written flag, learned serials, mid-pass split, candidate flags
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
#endif
static int shud_allocated(void) { return g_shud_pre || g_shud_post || g_shud_ring[0] || g_shud_ring[1] || g_shud_ring[2] || g_shuds.learned; }
static void shud_release(void) {
    NSMutableArray<id<MTLAllocation>> *rem = [NSMutableArray array];
    if (g_shud_pre) [rem addObject:g_shud_pre];
    if (g_shud_post) [rem addObject:g_shud_post];
    for (int k = 0; k < SDEPTH_RING; k++) { if (g_shud_ring[k]) [rem addObject:g_shud_ring[k]]; g_shud_ring[k] = nil; }
    g_shud_pre = nil; g_shud_post = nil; g_shud_target_tex = nil;
    if (rem.count) snap_res_remove_many(rem);
    g_shud_tgt = NULL; g_shud_learned = 0; g_shud_cn = 0; g_shud_prev_tex = NULL; g_shud_last_logged = -1;
#if TARGET_OS_VISION
    g_shuds.learned = 0; shud_state_release(&g_shuds);   // the learned target's serial and the candidate's attached target go with it
#endif
    g_shud_last_mask = nil; g_shud_held = 0;
    if (g_shud_frames && stereo_diag_on()) MLOG("[stereo-diag] hud: released (%llu frames tracked, %llu with a mask)", (unsigned long long)g_shud_frames, (unsigned long long)g_shud_masked_frames);
    g_shud_frames = g_shud_masked_frames = 0;
}
static int shud_pipeline(void) {
    if (g_shud_pso && g_shud_at) return 1;
    if (g_shud_pso_failed || !g_dev) return 0;
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void stereo_hud_mask(texture2d<float, access::read> pre [[texture(0)]], texture2d<float, access::read> post [[texture(1)]],\n"
        "                            texture2d<float, access::write> mask [[texture(2)]], uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x >= mask.get_width() || gid.y >= mask.get_height()) return;\n"
        "    uint2 p0(gid.x * pre.get_width() / mask.get_width(), gid.y * pre.get_height() / mask.get_height());\n"
        "    uint2 p1(gid.x * post.get_width() / mask.get_width(), gid.y * post.get_height() / mask.get_height());\n"
        "    float4 a = pre.read(p0), b = post.read(p1);\n"
        "    float3 d = abs(a.rgb - b.rgb);\n"
        "    float m = max(d.r, max(d.g, d.b));\n"
        "    float scale = max(1.0, max(max(abs(a.r), abs(b.r)), max(max(abs(a.g), abs(b.g)), max(abs(a.b), abs(b.b)))));\n"
        "    float msk = smoothstep(0.004 * scale, 0.02 * scale, m);\n"
        "    // Transparent darkening scrim (e.g. the dark oval behind Odyssey's Throw Cap tip): post is pre dimmed by one neutral\n"
        "    // factor and still clearly transparent, so it is 3D scene, not flat HUD. Opaque black outlines/shadows (ratio < 0.25),\n"
        "    // brightening text/icons and coloured HUD graphics keep their mask.\n"
        "    float maxA = max(a.r, max(a.g, a.b));\n"
        "    float maxB = max(b.r, max(b.g, b.b));\n"
        "    if (maxA > 0.02 && b.r <= a.r + 0.005 && b.g <= a.g + 0.005 && b.b <= a.b + 0.005) {\n"
        "        float ratio = maxB / maxA;\n"
        "        float3 dev = abs(b.rgb - a.rgb * ratio);\n"
        "        if (ratio >= 0.25 && ratio <= 0.99 && max(dev.r, max(dev.g, dev.b)) < 0.03 * scale) msk = 0.0;\n"
        "    }\n"
        "    mask.write(float4(msk), gid);\n"
        "}\n";
    NSError *e = nil;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:nil error:&e];
    id<MTLFunction> fn = lib ? [lib newFunctionWithName:@"stereo_hud_mask"] : nil;
    g_shud_pso = fn ? [g_dev newComputePipelineStateWithFunction:fn error:&e] : nil;
    MTL4ArgumentTableDescriptor *ad = [MTL4ArgumentTableDescriptor new]; ad.maxTextureBindCount = 3;
    if (g_shud_pso) g_shud_at = [g_dev newArgumentTableWithDescriptor:ad error:&e];   // used only on the snapshot command buffer, never recorded
    if (!g_shud_pso || !g_shud_at) { g_shud_pso = nil; g_shud_at = nil; g_shud_pso_failed = 1; MLOG("[stereo-hud] mask pipeline failed: %s", e ? e.localizedDescription.UTF8String : "?"); return 0; }
    return 1;
}
static void shud_copy(id<MTLTexture> src, id<MTLTexture> dst) {   // texture copy on g_cb between passes (recorded like the game's own copies), encoded by replay (nvn_stereo_hooks.replay_copy)
    stereo_replay_copy(src, dst);
}
static void shud_take_post(void) {
    if (g_shud_post_done || !g_shud_began || !g_shud_copied || !g_shud_target_tex) return;
    g_shud_post = shud_fit(g_shud_post, g_shud_target_tex, MTLTextureUsageShaderRead);
    if (!g_shud_post) return;
    shud_copy(g_shud_target_tex, g_shud_post);
    g_shud_post_done = 1;
}
#if TARGET_OS_VISION
// Flat HUD, learned pass that is the first writer of its target this frame (Odyssey, diag1 log: the 1600x900 RGB10A2Unorm target 0x148e3e080 has one
// colour-only pass per frame, 36-45 draws, and no depth pass has an RGB10A2 colour attachment): at the pass's begin the target still holds the previous
// frame, because the pass composites this frame's scene itself before drawing the HUD. pre taken at the pass begin is then the previous frame, and
// pre vs post is a frame-to-frame motion diff. Decided afresh every frame (g_shud_tgt_written is reset in shud_frame_reset):
// - the learned target was already written this frame before the candidate pass (OoT: a 4-draw pass on the target comes before the HUD pass): pre at the
//   pass begin, exactly as before;
// - not written yet: pre is taken inside the pass, before its first draw that is not one of the leading scene draws. A leading scene draw (upscale,
//   tonemap, bloom) is one of the first SHUD_LEAD_MAX draws, at most 6 vertices (a fullscreen triangle or quad), covering the whole target, writing colour 0, without blending and not indirect.
//   The pass is ended before that draw (rp_flush, as the same-pass feedback snapshots do), the target is copied, and the draw reopens the pass with load.
static int g_shud_mid_mode = -1;       // DM_STEREO_DIAG: 0 pre at pass begin, 1 pre inside the pass, 2 no pre (nothing taken before the pass ended)
void shud_diag_mode(int mode, const char *why) {
    if (!stereo_diag_on() || mode == g_shud_mid_mode) return;
    g_shud_mid_mode = mode;
    MLOG("[stereo-diag] hud pre: %s (learned target %p %s this frame before the candidate pass; leading scene draws %d, last %u vertices; frame %llu)", why, g_shud_tgt,
         g_shud_cand_written ? "written" : "not written", g_shud_mid_lead, g_shud_mid_lead_v, (unsigned long long)atomic_load(&g_cur_frame));
}
void shud_take_pre_now(void) {
    id<MTLTexture> t = g_shud_target_tex;
    if (!t) return;
    g_shud_pre = shud_fit(g_shud_pre, t, MTLTextureUsageShaderRead);
    if (g_shud_pre) { shud_copy(t, g_shud_pre); g_shud_copied = 1; }
}
// DM_STEREO_DIAG=1 only: per-draw trace of the candidate pass (first 24 draws) on masked frames 1 and 30 (zero overhead when DM_STEREO_DIAG is off)
// SHUD_TRACE_MAX and shud_tr_rec: nvn_stereo.h (shared with the replay-side Flat HUD trace)
shud_tr_rec g_shud_tr[SHUD_TRACE_MAX];
int g_shud_tr_on, g_shud_tr_n, g_shud_tr_total, g_shud_tr_pre_draw;
const char *g_shud_tr_pre_kind;
static uint64_t g_shud_tr_pass;
static int g_shud_tr_dumped_f0, g_shud_tr_dumped_f30;
static void shud_trace_begin(uint64_t pass, int mid_mode) {
    if (!stereo_diag_on()) return;
    int want = !g_shud_tr_dumped_f0 || (!g_shud_tr_dumped_f30 && g_shud_masked_frames >= 29);
    if (!want) return;
    g_shud_tr_on = 1; g_shud_tr_n = 0; g_shud_tr_total = 0; g_shud_tr_pass = pass;
    g_shud_tr_pre_draw = mid_mode ? -1 : 0;
    g_shud_tr_pre_kind = mid_mode ? "none (pass ended first)" : "pass-begin";
}
static void shud_trace_flush(void) {
    if (!g_shud_tr_on) return;
    g_shud_tr_on = 0;
    if (shud_state_should_latch_trace(g_shud_tr_total)) {   // a candidate pass without draws does not use up a dump
        if (!g_shud_tr_dumped_f0) g_shud_tr_dumped_f0 = 1;
        else if (g_shud_masked_frames >= 29) g_shud_tr_dumped_f30 = 1;
    }
    char fb[32];
    id<MTLTexture> t = g_shud_target_tex;
    MLOG("[stereo-diag] hud cand trace (frame %llu, masked_so_far %llu, pass %llu, target %p %lux%lu %s, cand_written=%d, pre=%s%s%d, logged %d/%d draws):",
         (unsigned long long)atomic_load(&g_cur_frame), (unsigned long long)g_shud_masked_frames, (unsigned long long)g_shud_tr_pass,
         g_shud_tgt, t ? (unsigned long)t.width : 0, t ? (unsigned long)t.height : 0, t ? sdg_fmt_s((uint32_t)t.pixelFormat, fb, sizeof fb) : "-",
         g_shud_cand_written, g_shud_tr_pre_kind ? g_shud_tr_pre_kind : "-", g_shud_tr_pre_draw >= 0 ? " before draw #" : " ", g_shud_tr_pre_draw,
         g_shud_tr_n, g_shud_tr_total);
    static const char *const kname[6] = {"arr", "idx", "arr_ind", "idx_ind", "arr_mdi", "idx_mdi"};
    for (int i = 0; i < g_shud_tr_n; i++) {
        const shud_tr_rec *r = &g_shud_tr[i];
        char vpb[64], scb[64];
        if (r->has_vp) snprintf(vpb, sizeof vpb, "%.0f,%.0f %.0fx%.0f", r->vp[0], r->vp[1], r->vp[2], r->vp[3]); else snprintf(vpb, sizeof vpb, "none");
        if (r->has_sc) snprintf(scb, sizeof scb, "%d,%d %dx%d", r->sc[0], r->sc[1], r->sc[2], r->sc[3]); else snprintf(scb, sizeof scb, "none");
        MLOG("[stereo-diag]   draw #%02u: %s prim=%d nv=%u inst=%u blend0=%u wmask=0x%x disc=%u dt=%u dw=%u full=%u vp=[%s] sc=[%s] [%s%s%s]",
             r->idx, kname[r->kind < 6 ? r->kind : 0], r->prim, r->nv, r->inst, r->blend, r->wmask, r->discard, r->dt, r->dw, r->full, vpb, scb,
             r->act ? r->act : "-", r->why ? ":" : "", r->why ? r->why : "");
    }
}
#endif
// rp_begin_ex_, before the pass opens (no encoder open)
// pre_depth: the pass's depth was pre-attached for a later [C, D] segment (DM_NVN_RT_SUB_DEPTH) while the game's own targets are colour-only,
// so the pass begins as a colour-only pass of the game
void stereo_hud_pass_begin(MTL4RenderPassDescriptor *pd, int pre_depth) {
    g_shud_cur = -1; g_shud_cur_cand = 0;
    if (!stereo_portal_on() || !stereo_hud_flat_on() || !pd) return;
    id<MTLTexture> dt = pre_depth ? nil : pd.depthAttachment.texture;
    if (dt && g_pass.dsrc) {
        g_shud_depth_seen = 1; g_shud_last_depth = g_stat_pass + 1;
        // A HUD candidate found before this depth pass is not after the frame's last depth pass: drop it, later passes may be the HUD
        if (g_shud_began || g_shud_copied) { g_shud_began = 0; g_shud_copied = 0; g_shud_post_done = 0; g_shud_hud_pass = 0; g_shud_hud_draws = 0; }
        return;
    }
    id<MTLTexture> c0 = pd.colorAttachments[0].texture;
    for (int i = 0; !c0 && i < 8; i++) if (pd.colorAttachments[i].texture) c0 = pd.colorAttachments[i].texture;
    if (!c0) return;
    unsigned long w = 0, h = 0;
    const void *root = shud_root(c0, pd.colorAttachments[0].texture == c0 ? pd.colorAttachments[0].level : 0, &w, &h);
    uint64_t pass = g_stat_pass + 1;
    int linked = g_shud_prev_tex && pass <= g_shud_prev_end + SHUD_GAP;
    const void *src = linked ? g_shud_prev_tex : NULL;
    int nth = 0, ci = 0;
    for (; ci < g_shud_cnt_n; ci++) if (g_shud_cnt_tex[ci] == root) break;
    if (ci == g_shud_cnt_n && ci < 24) { g_shud_cnt_tex[ci] = root; g_shud_cnt[ci] = 0; g_shud_cnt_n++; }
    if (ci < 24) nth = ++g_shud_cnt[ci];
    int on_tgt = g_shud_learned && root == g_shud_tgt;
#if TARGET_OS_VISION
    if (on_tgt && !g_shud_tgt_ser) { uint64_t rt_ser = stereo_rt_color_serial(root); if (rt_ser) g_shud_tgt_ser = rt_ser; }
#endif
    int chain = 0;
    if (on_tgt) {
        // No cut: copy before every colour-only pass on the learned target after a depth pass until one of them is the HUD (a pass that is
        // not the HUD drops the copy again at its end). The cut counted colour-only passes on the target from the start of the frame, also
        // before the last depth pass, so it changed between frames and the next frame then copied too late (1-frame mask dropouts).
        int eligible = g_shud_depth_seen && !g_shud_copied && !g_shud_began && g_shud_pw && w == g_shud_pw && h == g_shud_ph && c0.sampleCount == 1 && c0.textureType == MTLTextureType2D;
#if TARGET_OS_VISION
        // resume of a split candidate, pre inside the pass when the target was not written yet this frame, or pre at the pass begin (nvn_shud_state.h)
        int act = shud_state_pass_begin(&g_shuds, 0, 1, eligible);
        if (act == SHUD_BEGIN_MID) {   // first writer of the target this frame: pre inside the pass, before the draws after its leading scene draws
            g_shud_target_tex = (__bridge id<MTLTexture>)(void *)root;
            shud_trace_begin(pass, 1);
        }
        if (act == SHUD_BEGIN_PRE)
#endif
        if (eligible) {
            id<MTLTexture> t = (__bridge id<MTLTexture>)(void *)root;
            {
            g_shud_pre = shud_fit(g_shud_pre, t, MTLTextureUsageShaderRead);
            if (g_shud_pre) { shud_copy(t, g_shud_pre); g_shud_copied = 1; g_shud_target_tex = t; g_shud_cur_cand = 1;
#if TARGET_OS_VISION
                shud_diag_mode(0, "taken at the candidate pass begin");
                shud_trace_begin(pass, 0);
#endif
            }
            }
        }
        if (g_shud_began && g_shud_post_done) g_shud_post_done = 0;   // drawn again: take the target again when it is next read
        chain = g_shud_began ? 1 : 0;
    } else if (g_shud_began && linked && (src == g_shud_tgt || (g_shud_prev_chain && g_shud_prev_chain < SHUD_CHAIN_MAX))) {
        shud_take_post();
        chain = src == g_shud_tgt ? 1 : g_shud_prev_chain + 1;
    }
    if (g_shud_cn == SHUD_CPASS_MAX) { memmove(&g_shud_c[0], &g_shud_c[1], sizeof g_shud_c[0] * (SHUD_CPASS_MAX - 1)); g_shud_cn--; }
    shud_cp *c = &g_shud_c[g_shud_cn];
    c->pass = pass; c->tex = root; c->src = src; c->w = w; c->h = h; c->nth = nth; c->chain = chain;
    c->load = (int)(pd.colorAttachments[0].texture == c0 ? pd.colorAttachments[0].loadAction : MTLLoadActionDontCare);
#if TARGET_OS_VISION
    if (g_shud_cur_cand || g_shud_mid) { uint64_t rt_ser = stereo_rt_color_serial(root); if (rt_ser) { g_shud_learn_tex = root; g_shud_learn_ser = rt_ser; } }
#endif
    c->draws0 = g_stat_draw; c->draws = 0;
    g_shud_cur = g_shud_cn++;
    g_shud_prev_chain = chain;
}
// rp_end_at, before the pass ends
void stereo_hud_pass_end(void) {
    int cur = g_shud_cur; g_shud_cur = -1;
    if (cur < 0) return;
    shud_cp *c = &g_shud_c[cur];
    c->draws = (uint32_t)(g_stat_draw - c->draws0);
    g_shud_prev_tex = c->tex; g_shud_prev_end = c->pass;
    if (c->chain && c->draws > 4) { c->chain = 0; g_shud_prev_chain = 0; }   // a reader of the HUD target is a 1-4 draw pass
#if TARGET_OS_VISION
    int mid_was = g_shud_mid;
    int end_act = shud_state_pass_end(&g_shuds, c->draws, c->load == MTLLoadActionLoad);
    if (end_act == SHUD_END_SPLIT) return;   // ended by us to take pre: the continuation is judged at its end
    if (mid_was && !g_shud_copied) shud_diag_mode(2, "not taken: the candidate pass ended first");   // ended before a draw after its leading scene draws: nothing to compare
    if (g_shud_tr_on) shud_trace_flush();
    if (end_act == SHUD_END_ACCEPT) { g_shud_hud_pass = c->pass; g_shud_hud_draws = c->draws; }
#else
    if (g_shud_cur_cand && !g_shud_began) {
        if (c->draws >= SHUD_MIN_DRAWS && g_shud_depth_seen && c->load == MTLLoadActionLoad) {
            g_shud_began = 1; g_shud_hud_pass = c->pass; g_shud_hud_draws = c->draws;
        } else {
            g_shud_copied = 0;   // not the HUD pass (e.g. a 4-draw post pass): the next pass on the target gets the pre copy
        }
    }
#endif
}
static void shud_frame_reset(void) {
    g_shud_cn = 0; g_shud_cur = -1; g_shud_cur_cand = 0; g_shud_cnt_n = 0;
    g_shud_prev_tex = NULL; g_shud_prev_chain = 0; g_shud_last_depth = 0; g_shud_depth_seen = 0;
    g_shud_copied = g_shud_began = g_shud_post_done = 0; g_shud_hud_pass = 0; g_shud_hud_draws = 0;
#if TARGET_OS_VISION
    shud_state_frame_reset(&g_shuds); g_shud_tr_on = 0;
#endif
}
// present_enqueue, after the depth snapshot chose ring slot k: returns this frame's mask (ring slot k) or nil
static id<MTLTexture> stereo_hud_present(id<MTLTexture> src, const int crop[4], id<MTLTexture> dsnap, int k, id<MTL4CommandBuffer> cb) {
    unsigned long pw = (crop && crop[2] > 0) ? (unsigned long)crop[2] : (src ? (unsigned long)src.width : 0);
    unsigned long ph = (crop && crop[3] > 0) ? (unsigned long)crop[3] : (src ? (unsigned long)src.height : 0);
    id<MTLTexture> out = nil;
    if (g_shud_cur >= 0) { stereo_hud_pass_end(); }   // a pass still open at present
    if (!stereo_hud_flat_on()) {   // Flat HUD off: no copies, no mask, and the HUD textures go (as when 3D Portal turns off)
        if (shud_allocated() || g_shud_last_mask) shud_release();
        shud_frame_reset();
        return nil;
    }
    g_shud_frames++;
    unsigned long sw = pw, sh = ph;
    id<MTLTexture> sroot = src; while (sroot && sroot.parentTexture) sroot = sroot.parentTexture;
    const void *pres = (__bridge const void *)sroot;
    // learn from this frame
    const void *lt = NULL; int lcut = 0; uint64_t lpass = 0; uint32_t ldraws = 0;
    if (dsnap && g_shud_last_depth) {
        for (int i = 0; i < g_shud_cn && !lt; i++) {
            shud_cp *c = &g_shud_c[i];
            if (c->pass <= g_shud_last_depth || c->load != MTLLoadActionLoad || c->draws < SHUD_MIN_DRAWS || c->w != sw || c->h != sh) continue;
            int reaches = c->tex == pres;
            const void *chain[SHUD_CHAIN_MAX]; int nchain = 0;
            if (!reaches) chain[nchain++] = c->tex;
            for (int j = i + 1; j < g_shud_cn && !reaches; j++) {
                shud_cp *d = &g_shud_c[j];
                if (!d->src || d->draws == 0 || d->draws > 4) continue;
                int from = 0;
                for (int q = 0; q < nchain; q++) if (chain[q] == d->src) from = 1;
                if (!from) continue;
                if (d->tex == pres) { reaches = 1; break; }
                int known = 0; for (int q = 0; q < nchain; q++) if (chain[q] == d->tex) known = 1;
                if (!known && nchain < SHUD_CHAIN_MAX) chain[nchain++] = d->tex;
            }
            if (reaches) { lt = c->tex; lcut = c->nth - 1; lpass = c->pass; ldraws = c->draws; }
        }
    }
    // this frame's mask
    int have = 0, held = 0;
    if (dsnap && g_shud_began && g_shud_hud_pass <= g_shud_last_depth) { g_shud_began = 0; g_shud_copied = 0; }   // the candidate came before the last depth pass
    if (dsnap && g_shud_began && g_shud_copied && g_shud_target_tex) {
        if (!g_shud_post_done && (__bridge const void *)g_shud_target_tex == pres) shud_take_post();   // HUD drawn straight onto the presented texture
        if (g_shud_post_done && cb && shud_pipeline()) {
            if (!g_shud_ring[k] || g_shud_ring[k].width != g_shud_target_tex.width || g_shud_ring[k].height != g_shud_target_tex.height) {
                if (g_shud_ring[k]) snap_res_remove_many(@[g_shud_ring[k]]);
                g_shud_ring[k] = shud_make(MTLPixelFormatR8Unorm, g_shud_target_tex.width, g_shud_target_tex.height, MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite);
            }
            if (g_shud_ring[k]) {
                [g_shud_at setTexture:g_shud_pre.gpuResourceID atIndex:0];
                [g_shud_at setTexture:g_shud_post.gpuResourceID atIndex:1];
                [g_shud_at setTexture:g_shud_ring[k].gpuResourceID atIndex:2];
                id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageDispatch visibilityOptions:resource_vis()];
                [ce setArgumentTable:g_shud_at];
                [ce setComputePipelineState:g_shud_pso];
                [ce dispatchThreads:MTLSizeMake(g_shud_ring[k].width, g_shud_ring[k].height, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [ce barrierAfterStages:MTLStageDispatch beforeQueueStages:MTLStageAll visibilityOptions:resource_vis()];
                [ce endEncoding];
                out = g_shud_ring[k]; have = 1; g_shud_masked_frames++;
                if (stereo_diag_on() && !g_shud_pp_done && g_shud_masked_frames == 30) shud_pp_encode(cb);   // DM_STEREO_DIAG: one-shot pre/post readback
            }
        }
    }
    // One 3D frame without a mask right after a masked frame keeps the previous mask, so the HUD does not jump to 3D and back for one frame.
    // Not when this frame learned no HUD pass (the HUD is gone), and never for two frames in a row.
    if (have) { g_shud_last_mask = out; g_shud_held = 0; }
    else if (dsnap && lt && g_shud_last_mask && !g_shud_held) { out = g_shud_last_mask; held = 1; g_shud_held = 1; }
    else if (!dsnap || !lt) { g_shud_last_mask = nil; g_shud_held = 0; }   // a second missed frame in a row keeps g_shud_held, so the old mask is not held again
    if (stereo_diag_on()) {
        int state = have ? 2 : held ? 3 : (g_shud_began ? 1 : 0);
        if (state != g_shud_last_logged || (have && g_shud_masked_frames % 300 == 1)) {
            g_shud_last_logged = state;
            MLOG("[stereo-diag] hud: %s (learned target %p cut %d; this frame HUD pass %llu draws %u, pre copy %s, post copy %s; %llu of %llu frames masked)",
                 have ? "mask passed, HUD kept flat" : held ? "no mask this frame, previous mask held" : g_shud_began ? "HUD pass found but no post-HUD copy, no mask" : "no HUD pass, no mask",
                 g_shud_tgt, g_shud_cut, (unsigned long long)g_shud_hud_pass, g_shud_hud_draws, g_shud_copied ? "yes" : "no", g_shud_post_done ? "yes" : "no",
                 (unsigned long long)g_shud_masked_frames, (unsigned long long)g_shud_frames);
        }
    }
    // next frame's prediction
    if (lt) {
#if TARGET_OS_VISION
        shud_state_learned_target(&g_shuds, lt, g_shud_tgt);
#endif
        g_shud_tgt = lt; g_shud_cut = lcut < 0 ? 0 : lcut; g_shud_learned = 1; }
    else if (dsnap) g_shud_learned = 0;
    (void)lpass; (void)ldraws;
    g_shud_pw = pw; g_shud_ph = ph;
    shud_frame_reset();
    return out;
}

// DM_STEREO_DIAG=1: one-shot check of the flat HUD pre/post copies on the 30th masked frame (as EngineBridge's hud_mask.png dump).
// Both copies are read back into shared buffers on the stereo snapshot's command buffer, right after the mask kernel reads them, and compared
// once g_sdepth_ev reaches that snapshot's value. Nothing is encoded or allocated when DM_STEREO_DIAG is off.
static id<MTLBuffer> g_shud_pp_pre, g_shud_pp_post;
static NSUInteger g_shud_pp_row;
static int g_shud_pp_done;
static float shud_pp_ufloat(uint32_t bits, int mb) {   // unsigned float: 5 exponent bits, mb mantissa bits
    uint32_t e = bits >> mb, m = bits & ((1u << mb) - 1);
    if (e == 0) return ldexpf((float)m, 1 - 15 - mb);
    if (e == 31) return m ? NAN : INFINITY;
    return ldexpf(1.0f + (float)m / (float)(1u << mb), (int)e - 15);
}
static void shud_pp_encode(id<MTL4CommandBuffer> cb) {
    g_shud_pp_done = 1;
    id<MTLTexture> pre = g_shud_pre, post = g_shud_post;
    if (!cb || !pre || !post || pre.pixelFormat != post.pixelFormat || pre.width != post.width || pre.height != post.height) {
        MLOG("[stereo-diag] hud pre/post check: skipped, pre %p %lux%lu format %lu, post %p %lux%lu format %lu",
             pre, pre ? (unsigned long)pre.width : 0, pre ? (unsigned long)pre.height : 0, pre ? (unsigned long)pre.pixelFormat : 0,
             post, post ? (unsigned long)post.width : 0, post ? (unsigned long)post.height : 0, post ? (unsigned long)post.pixelFormat : 0);
        return;
    }
    size_t bpp = mtl_pf_bytes(pre.pixelFormat);
    if (!bpp || pre.sampleCount != 1 || pre.textureType != MTLTextureType2D) {
        MLOG("[stereo-diag] hud pre/post check: skipped, unsupported format %lu / samples %lu / type %lu", (unsigned long)pre.pixelFormat, (unsigned long)pre.sampleCount, (unsigned long)pre.textureType);
        return;
    }
    NSUInteger row = (pre.width * bpp + 255) & ~(NSUInteger)255, len = row * pre.height;
    id<MTLBuffer> bp = [g_dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    id<MTLBuffer> bq = [g_dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (!bp || !bq) { MLOG("[stereo-diag] hud pre/post check: skipped, no readback buffer of %lu bytes", (unsigned long)len); return; }
    id<MTLAllocation> bufs[] = {bp, bq}; snap_res_add_many(bufs, 2);   // Metal 4: resident before the snapshot command buffer runs
    id<MTL4ComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce barrierAfterQueueStages:MTLStageAll beforeStages:MTLStageBlit visibilityOptions:resource_vis()];
    [ce copyFromTexture:pre sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(pre.width, pre.height, 1) toBuffer:bp destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:len];
    [ce copyFromTexture:post sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(post.width, post.height, 1) toBuffer:bq destinationOffset:0 destinationBytesPerRow:row destinationBytesPerImage:len];
    [ce barrierAfterStages:MTLStageBlit beforeQueueStages:MTLStageAll visibilityOptions:resource_vis()];
    [ce endEncoding];
    g_shud_pp_pre = bp; g_shud_pp_post = bq; g_shud_pp_row = row;
}
static void shud_pp_check_later(id<MTLBuffer> bp, id<MTLBuffer> bq, uint64_t v) {
    id<MTLTexture> pre = g_shud_pre, post = g_shud_post;   // kept until the readback has run
    NSUInteger row = g_shud_pp_row;
    static MTLSharedEventListener *listener; if (!listener) listener = [MTLSharedEventListener new];
    [g_sdepth_ev notifyListener:listener atValue:v block:^(id<MTLSharedEvent> ev, uint64_t value) {
        (void)ev; (void)value;
        @autoreleasepool {
            NSUInteger w = pre.width, h = pre.height; size_t bpp = mtl_pf_bytes(pre.pixelFormat);
            MTLPixelFormat pf = pre.pixelFormat;
            int rgb11 = pf == MTLPixelFormatRG11B10Float;
            int rgba8 = pf == MTLPixelFormatRGBA8Unorm || pf == MTLPixelFormatRGBA8Unorm_sRGB || pf == MTLPixelFormatBGRA8Unorm || pf == MTLPixelFormatBGRA8Unorm_sRGB;
            const uint8_t *a = bp.contents, *b = bq.contents;
            uint64_t nz_pre = 0, nz_post = 0, diff = 0; double maxd = 0; int have_max = 0;
            for (NSUInteger y = 0; y < h; y++) for (NSUInteger x = 0; x < w; x++) {
                const uint8_t *pa = a + y * row + x * bpp, *pb = b + y * row + x * bpp;
                int za = 1, zb = 1; for (size_t i = 0; i < bpp; i++) { if (pa[i]) za = 0; if (pb[i]) zb = 0; }
                nz_pre += !za; nz_post += !zb;
                if (!memcmp(pa, pb, bpp)) continue;
                diff++;
                if (bpp == 4 && (rgb11 || rgba8)) {
                    uint32_t ua, ub; memcpy(&ua, pa, 4); memcpy(&ub, pb, 4);
                    for (int c = 0; c < (rgb11 ? 3 : 4); c++) {
                        double d;
                        if (rgb11) {
                            int mb = c == 2 ? 5 : 6, sh = c == 0 ? 0 : c == 1 ? 6 : 17; uint32_t mask = (1u << (5 + mb)) - 1;
                            d = fabs((double)shud_pp_ufloat((ua >> sh) & mask, mb) - (double)shud_pp_ufloat((ub >> sh) & mask, mb));
                        } else d = fabs((double)((ua >> (8 * c)) & 255) - (double)((ub >> (8 * c)) & 255));
                        if (d > maxd || isnan(d)) { maxd = d; }
                    }
                    have_max = 1;
                }
            }
            char fb[32], md[64];
            if (have_max) snprintf(md, sizeof md, ", max channel diff %.5g%s", maxd, rgb11 ? " (linear)" : " (0-255)"); else md[0] = 0;
            MLOG("[stereo-diag] hud pre/post check (masked frame 30, snapshot event %llu): pre %lux%lu %s, post %lux%lu %s; non-zero pixels pre %llu, post %llu of %llu; pixels where pre != post: %llu%s",
                 (unsigned long long)v, (unsigned long)w, (unsigned long)h, sdg_fmt_s((uint32_t)pf, fb, sizeof fb),
                 (unsigned long)post.width, (unsigned long)post.height, sdg_fmt_s((uint32_t)post.pixelFormat, fb, sizeof fb),
                 (unsigned long long)nz_pre, (unsigned long long)nz_post, (unsigned long long)(w * h), (unsigned long long)diff, md);
            snap_res_remove_many(@[bp, bq]);   // the readback has run: the temporary buffers go
        }
    }];
}

// Accessors for nvn_present.m, which never touches this module's statics directly
dm_present_stereo_fn stereo_present_fn(void) { return g_present_stereo; }
int stereo_color_ring_allocated(void) { return g_scolor_tex[0] || g_scolor_tex[1] || g_scolor_tex[2]; }
id<MTLSharedEvent> stereo_depth_event(void) { return g_sdepth_ev; }
id<MTLSharedEvent> stereo_mirror_event(void) { return g_mirror_ev; }
// After the present's commit: signal the mirror event, then publish its value as the colour slot's producer value (present_now order)
void stereo_mirror_publish(id<MTL4CommandQueue> q, id<MTLTexture> scolor, int scolor_slot, uint64_t *mirror_v) {
    *mirror_v = 0;
    if (scolor) {
        if (!g_mirror_ev) g_mirror_ev = [g_dev newSharedEvent];
        if (g_mirror_ev) { *mirror_v = ++g_mirror_seq; [q signalEvent:g_mirror_ev value:*mirror_v]; }
    }
    if (scolor && scolor_slot >= 0 && *mirror_v) {
        os_unfair_lock_lock(&g_scolor_ring_mu);
        sdepth_ring_set_prod_val(&g_scolor_ring, scolor_slot, *mirror_v);
        os_unfair_lock_unlock(&g_scolor_ring_mu);
    }
}
#endif
