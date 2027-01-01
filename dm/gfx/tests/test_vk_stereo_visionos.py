"""VisionOS Stereo 3D depth tracking & snapshot alignment for Vulkan (dm/gfx/vk/hle_vk.m + dm/gfx/nvn/nvn_mtl.m).

Verifies:
1. stereo_depth_copy_rect aligns cropped swapchains (e.g. handheld 1280x720 inside 1920x1080) with full-size depth textures
   while preserving full-texture copies when depth is already at the cropped size or when no crop is active.
2. External Vulkan depth tracking (mtl_stereo_ext_pass_begin / draw / pass_end / depth_clear) feeds stereo_pick_depth cleanly:
   - forward-Z and reversed-Z detection from clear depth and from Metal compare functions (0..7),
   - pass-split draw accumulation (EFB copy mid-pass without ending the logical pass),
   - rejection of depth buffers cleared after rendering (vkCmdClearDepthStencilImage),
   - preference for aspect-matching color+depth scene passes over shadow maps.
3. Platform isolation: mtl_stereo_ext_* declarations in nvn_mtl.h are active on xros/xrsimulator and absent on macosx/iphoneos,
   and all Vulkan stereo hooks in hle_vk.m are guarded by #if TARGET_OS_VISION.
4. DM_STEREO_DIAG viewport/scissor/render-area/copy diagnostic: records distinct lists only while the flag is on, caps distinct
   viewports and scissors at 8 per pass, logs the y-flip of negative-height viewports, and is visionOS only.
"""
from pathlib import Path
import os
import re
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
# The visionOS stereo, depth-snapshot and Flat HUD code moved out of nvn_mtl.m when upstream split the renderer:
# the stereo block is nvn_stereo.m, the present hand-off is nvn_present.m, and replay-side call sites are in nvn_mtl.m
# and its .inc files. The scans and extractions below read all of them as one text, each file kept whole so its
# TARGET_OS_VISION guards still apply.
NVN_STEREO_SOURCES = tuple(REPO / 'dm/gfx/nvn' / n for n in (
    'nvn_mtl.m', 'nvn_stereo.m', 'nvn_present.m',
    'nvn_compute_copy.inc', 'nvn_pass_lookahead.inc', 'nvn_alias_upscale.inc', 'nvn_upload.inc'))


class _JoinedSources:
    name = 'nvn_mtl.m+nvn_stereo.m+nvn_present.m'

    def read_text(self) -> str:
        return ''.join(p.read_text() + chr(10) for p in NVN_STEREO_SOURCES)


NVN_MTL_M = _JoinedSources()
NVN_MTL_H = REPO / 'dm/gfx/nvn/nvn_mtl.h'
HLE_VK_M = REPO / 'dm/gfx/vk/hle_vk.m'


def extract_fn(text: str, signature_prefix: str) -> str:
    start = text.index('\n' + signature_prefix) + 1
    end = text.index('\n}\n', start) + 3
    return text[start:end]


HARNESS = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <os/lock.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

@interface FakeTex : NSObject
@property (nonatomic) NSUInteger width;
@property (nonatomic) NSUInteger height;
@property (nonatomic) NSUInteger sampleCount;
@property (nonatomic) NSUInteger arrayLength;
@property (nonatomic) MTLPixelFormat pixelFormat;
@property (nonatomic) MTLStorageMode storageMode;
@property (nonatomic, strong) FakeTex *parentTexture;
@property (nonatomic) NSUInteger parentRelativeLevel;
@end
@implementation FakeTex
@end

static unsigned long mip_extent(NSUInteger base, NSUInteger lv) {
    unsigned long v = (unsigned long)base >> lv;
    return v ? v : 1;
}
static int g_fake_track = 1;
static int stereo_track_on(void) { return g_fake_track; }
static int stereo_diag_on(void) { return 0; }
static const char *sdg_fmt_s(uint32_t f, char *b, size_t n) { snprintf(b, n, "%u", f); return b; }
#define MLOG(...) ((void)0)

#define SDG_MAX 64
typedef struct {
    uint64_t pass; const void *depth; void *depth_ref; unsigned long w, h, samples, layers, level, slice; uint32_t dfmt; int layered, memless;
    int load, store_known, dontcare; double clear; uint64_t draws0; uint32_t draws; uint16_t cmp; int dt_off, dw_seen; int nc; uint32_t cfmt[8];
    int later_uses, later_clears; uint64_t later_first;
    uint32_t dw_draws;
} sdg_pass;
static sdg_pass g_sdg[SDG_MAX]; static int g_sdg_n, g_sdg_drop, g_sdg_cur = -1;
static os_unfair_lock g_sdg_mu = OS_UNFAIR_LOCK_INIT;
static uint64_t g_sdg_ext_pass;
static uint64_t g_sdg_passes;
static int g_sdg_prev_n, g_sdg_cn, g_sdg_cdrop, g_sdg_ccur = -1;

static void sdg_reset_table(void) {
    for (int i = 0; i < g_sdg_n; i++) { if (g_sdg[i].depth_ref) { CFRelease(g_sdg[i].depth_ref); g_sdg[i].depth_ref = NULL; } }
    g_sdg_prev_n = g_sdg_n; g_sdg_n = 0; g_sdg_drop = 0; g_sdg_cur = -1; g_sdg_passes = 0;
    g_sdg_cn = 0; g_sdg_cdrop = 0; g_sdg_ccur = -1;
}

@SDG_GEOM_TYPES@
@STEREO_REGION_TYPE@
@STEREO_DEPTH_FMT_OK@
@STEREO_DEPTH_COPY_RECT@
@MTL_STEREO_EXT_PASS_BEGIN@
@MTL_STEREO_EXT_DRAW@
@MTL_STEREO_EXT_PASS_END@
@MTL_STEREO_EXT_DEPTH_CLEAR@
@STEREO_FALLBACK_REGION@
@STEREO_PICK_DEPTH@

static FakeTex *mk_tex(NSUInteger w, NSUInteger h, MTLPixelFormat pf) {
    FakeTex *t = [FakeTex new];
    t.width = w; t.height = h; t.sampleCount = 1; t.arrayLength = 1;
    t.pixelFormat = pf; t.storageMode = MTLStorageModePrivate;
    return t;
}

int main(void) { @autoreleasepool {
    // 1. Crop rect tests
    {
        unsigned long x, y, w, h;
        int crop720[4] = {0, 0, 1280, 720};
        stereo_depth_copy_rect(1920, 1080, 1920, 1080, crop720, NULL, &x, &y, &w, &h);
        printf("crop-full-depth %lu,%lu,%lu,%lu\n", x, y, w, h);

        stereo_depth_copy_rect(1280, 720, 1920, 1080, crop720, NULL, &x, &y, &w, &h);
        printf("crop-already-720 %lu,%lu,%lu,%lu\n", x, y, w, h);

        int cropOff[4] = {160, 90, 1280, 720};
        stereo_depth_copy_rect(1920, 1080, 1920, 1080, cropOff, NULL, &x, &y, &w, &h);
        printf("crop-offset %lu,%lu,%lu,%lu\n", x, y, w, h);

        stereo_depth_copy_rect(1920, 1080, 1920, 1080, NULL, NULL, &x, &y, &w, &h);
        printf("crop-null %lu,%lu,%lu,%lu\n", x, y, w, h);

        int cropOob[4] = {1000, 0, 1280, 720};
        stereo_depth_copy_rect(1920, 1080, 1920, 1080, cropOob, NULL, &x, &y, &w, &h);
        printf("crop-oob %lu,%lu,%lu,%lu\n", x, y, w, h);
    }

    // 2. Forward-Z scene pass + shadow map + EFB-copy split draw accumulation
    {
        FakeTex *src = mk_tex(1920, 1080, MTLPixelFormatBGRA8Unorm);
        FakeTex *shadow = mk_tex(1024, 1024, MTLPixelFormatDepth32Float);
        FakeTex *scene = mk_tex(1920, 1080, MTLPixelFormatDepth32Float);
        uint32_t cfmt = (uint32_t)MTLPixelFormatBGRA8Unorm;
        int crop720[4] = {0, 0, 1280, 720};

        // Shadow pass (1:1 aspect, no color)
        mtl_stereo_ext_pass_begin((__bridge void *)shadow, 0, 0, 1, MTLLoadActionClear, 1.0, 0, 0, NULL);
        for (int i = 0; i < 50; i++) mtl_stereo_ext_draw(1, MTLCompareFunctionLess, 1);
        mtl_stereo_ext_pass_end();

        // Scene pass (16:9, forward-Z, split mid-pass for EFB copy -> no pass_end in between)
        mtl_stereo_ext_pass_begin((__bridge void *)scene, 0, 0, 1, MTLLoadActionClear, 1.0, 0, 1, &cfmt);
        for (int i = 0; i < 10; i++) mtl_stereo_ext_draw(1, MTLCompareFunctionLessEqual, 1);
        // simulated EFB copy split + resume (draws keep accumulating on same pass)
        for (int i = 0; i < 15; i++) mtl_stereo_ext_draw(1, MTLCompareFunctionLessEqual, 1);
        mtl_stereo_ext_pass_end();

        int rev = -1;
        id<MTLTexture> picked = stereo_pick_depth((id<MTLTexture>)src, crop720, &rev, NULL);
        printf("pick-fwd-scene same=%d rev=%d draws=%u\n", picked == (id<MTLTexture>)scene, rev, g_sdg[1].draws);
        sdg_reset_table();
    }

    // 3. Reversed-Z inferred from compare op when LOAD_OP_LOAD (no clear)
    {
        FakeTex *src = mk_tex(1280, 720, MTLPixelFormatBGRA8Unorm);
        FakeTex *scene = mk_tex(1280, 720, MTLPixelFormatDepth32Float_Stencil8);
        uint32_t cfmt = (uint32_t)MTLPixelFormatBGRA8Unorm;
        mtl_stereo_ext_pass_begin((__bridge void *)scene, 0, 0, 1, MTLLoadActionLoad, 1.0, 0, 1, &cfmt);
        mtl_stereo_ext_draw(1, MTLCompareFunctionGreaterEqual, 1);
        mtl_stereo_ext_pass_end();

        int rev = -1;
        id<MTLTexture> picked = stereo_pick_depth((id<MTLTexture>)src, NULL, &rev, NULL);
        printf("pick-rev-cmp same=%d rev=%d\n", picked == (id<MTLTexture>)scene, rev);
        sdg_reset_table();
    }

    // 4. Depth cleared AFTER scene pass via vkCmdClearDepthStencilImage -> must be rejected
    {
        FakeTex *src = mk_tex(1280, 720, MTLPixelFormatBGRA8Unorm);
        FakeTex *scene = mk_tex(1280, 720, MTLPixelFormatDepth32Float);
        uint32_t cfmt = (uint32_t)MTLPixelFormatBGRA8Unorm;
        mtl_stereo_ext_pass_begin((__bridge void *)scene, 0, 0, 1, MTLLoadActionClear, 1.0, 0, 1, &cfmt);
        mtl_stereo_ext_draw(1, MTLCompareFunctionLess, 1);
        mtl_stereo_ext_pass_end();
        mtl_stereo_ext_depth_clear((__bridge void *)scene, 0, 0, 1.0);

        int rev = -1;
        id<MTLTexture> picked = stereo_pick_depth((id<MTLTexture>)src, NULL, &rev, NULL);
        printf("pick-after-clear nil=%d\n", picked == nil);
        sdg_reset_table();
    }

    // 5. Depth cleared BEFORE scene pass via vkCmdClearDepthStencilImage (clearDepth=0.0) + LOAD_OP_LOAD -> reversed-Z preserved
    {
        FakeTex *src = mk_tex(1280, 720, MTLPixelFormatBGRA8Unorm);
        FakeTex *scene = mk_tex(1280, 720, MTLPixelFormatDepth32Float);
        uint32_t cfmt = (uint32_t)MTLPixelFormatBGRA8Unorm;
        mtl_stereo_ext_depth_clear((__bridge void *)scene, 0, 0, 0.0);
        mtl_stereo_ext_pass_begin((__bridge void *)scene, 0, 0, 1, MTLLoadActionLoad, 1.0, 0, 1, &cfmt);
        mtl_stereo_ext_draw(1, MTLCompareFunctionAlways, 1);
        mtl_stereo_ext_pass_end();

        int rev = -1;
        id<MTLTexture> picked = stereo_pick_depth((id<MTLTexture>)src, NULL, &rev, NULL);
        printf("pick-pre-clear same=%d rev=%d\n", picked == (id<MTLTexture>)scene, rev);
        sdg_reset_table();
    }
} return 0; }
'''


class VkStereoVisionOSTests(unittest.TestCase):
    def test_copy_rect_and_external_depth_picker(self):
        text = NVN_MTL_M.read_text()
        src = (
            HARNESS
            .replace('@SDG_GEOM_TYPES@', extract_block(text, '#define SDG_GEOM_MAX 8', 'static sdg_geom g_sdg_geo[SDG_MAX];'))
            .replace('@STEREO_REGION_TYPE@', next(l for l in text.splitlines() if l.startswith('typedef struct { int fallback;')) )
            .replace('@STEREO_FALLBACK_REGION@', extract_fn(text, 'static int stereo_fallback_region('))
            .replace('@STEREO_DEPTH_FMT_OK@', extract_fn(text, 'static int stereo_depth_fmt_ok('))
            .replace('@STEREO_DEPTH_COPY_RECT@', extract_fn(text, 'static void stereo_depth_copy_rect('))
            .replace('@MTL_STEREO_EXT_PASS_BEGIN@', extract_fn(text, 'void mtl_stereo_ext_pass_begin('))
            .replace('@MTL_STEREO_EXT_DRAW@', extract_fn(text, 'void mtl_stereo_ext_draw('))
            .replace('@MTL_STEREO_EXT_PASS_END@', extract_fn(text, 'void mtl_stereo_ext_pass_end('))
            .replace('@MTL_STEREO_EXT_DEPTH_CLEAR@', extract_fn(text, 'void mtl_stereo_ext_depth_clear('))
            .replace('@STEREO_PICK_DEPTH@', extract_fn(text, 'static id<MTLTexture> stereo_pick_depth('))
        )
        with tempfile.TemporaryDirectory() as td:
            m_path = Path(td) / 'harness.m'
            bin_path = Path(td) / 'harness'
            m_path.write_text(src)
            cc = subprocess.run(
                ['xcrun', 'clang', '-fobjc-arc', '-framework', 'Foundation', '-framework', 'Metal',
                 str(m_path), '-o', str(bin_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cc.returncode, 0, f'clang failed:\n{cc.stderr}')
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
            got = dict(line.split(' ', 1) for line in run.stdout.strip().splitlines())
            self.assertEqual(got['crop-full-depth'], '0,0,1280,720')
            self.assertEqual(got['crop-already-720'], '0,0,1280,720')
            self.assertEqual(got['crop-offset'], '160,90,1280,720')
            self.assertEqual(got['crop-null'], '0,0,1920,1080')
            self.assertEqual(got['crop-oob'], '0,0,1920,1080')
            self.assertEqual(got['pick-fwd-scene'], 'same=1 rev=0 draws=25')
            self.assertEqual(got['pick-rev-cmp'], 'same=1 rev=1')
            self.assertEqual(got['pick-after-clear'], 'nil=1')
            self.assertEqual(got['pick-pre-clear'], 'same=1 rev=1')

    def test_nvn_mtl_h_guards_vulkan_stereo_to_visionos_only(self):
        for sdk, arch, expect_present in [
            ('xros', 'arm64', True),
            ('xrsimulator', 'arm64', True),
            ('macosx', 'arm64', False),
            ('iphoneos', 'arm64', False),
        ]:
            pp = subprocess.run(
                ['xcrun', '-sdk', sdk, 'clang', '-arch', arch, '-E', '-x', 'objective-c', str(NVN_MTL_H)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(pp.returncode, 0, f'preprocess {sdk} failed:\n{pp.stderr}')
            for sym in ('mtl_stereo_tracking', 'mtl_stereo_ext_pass_begin', 'mtl_stereo_ext_draw',
                        'mtl_stereo_ext_pass_end', 'mtl_stereo_ext_depth_clear', 'mtl_stereo_ext_take_depth_wait'):
                if expect_present:
                    self.assertIn(sym, pp.stdout, f'{sym} missing on {sdk}')
                else:
                    self.assertNotIn(sym, pp.stdout, f'{sym} leaked onto {sdk}')

    def test_hle_vk_depth_usage_and_visionos_guards(self):
        vk = HLE_VK_M.read_text()
        self.assertIn('MTLTextureUsage u = MTLTextureUsageShaderRead;', vk)
        # Every mtl_stereo_* reference in hle_vk.m must sit inside a #if TARGET_OS_VISION block
        depth = 0
        vision_stack = []
        for lineno, line in enumerate(vk.splitlines(), 1):
            s = line.strip()
            if s.startswith('#if'):
                depth += 1
                vision_stack.append('TARGET_OS_VISION' in s)
            elif s.startswith('#else') or s.startswith('#elif'):
                if vision_stack:
                    vision_stack[-1] = False
            elif s.startswith('#endif'):
                if vision_stack:
                    vision_stack.pop()
                depth = max(0, depth - 1)
            elif 'mtl_stereo_' in s:
                self.assertTrue(any(vision_stack), f'hle_vk.m:{lineno} uses mtl_stereo_* outside #if TARGET_OS_VISION: {s}')


GEOM_HARNESS = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <os/lock.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

@interface FakeTex : NSObject
@property (nonatomic, strong) FakeTex *parentTexture;
@property (nonatomic) NSUInteger parentRelativeLevel;
@end
@implementation FakeTex
@end

static int g_fake_diag = 0;
static int stereo_diag_on(void) { return g_fake_diag; }
static int stereo_track_on(void) { return g_fake_diag; }
static const char *sdg_fmt_s(uint32_t f, char *b, size_t n) { snprintf(b, n, "fmt%u", f); return b; }
static char g_log[65536];
#define MLOG(...) do { size_t l_ = strlen(g_log); snprintf(g_log + l_, sizeof g_log - l_, __VA_ARGS__); snprintf(g_log + strlen(g_log), sizeof g_log - strlen(g_log), "\n"); } while (0)

#define SDG_MAX 64
static int g_sdg_cur = -1;
static os_unfair_lock g_sdg_mu = OS_UNFAIR_LOCK_INIT;

@SDG_GEOM_TYPES@

@DIAG_ENABLED@
@PASS_AREA@
@DRAW_GEOM@
@COPY@
@LOG_GEOM@
@LOG_COPIES@

int main(void) { @autoreleasepool {
    FakeTex *scene = [FakeTex new], *swap = [FakeTex new];
    void *ct[1] = { (__bridge void *)scene };
    unsigned long cw[1] = { 1920 }, ch[1] = { 1584 }; uint32_t cf[1] = { 70 };
    float vp_a[6] = { 0, 0, 1280, 720, 0, 1 };
    float vp_flip[6] = { 0, 720, 1280, -720, 0, 1 };
    int32_t sc_a[4] = { 0, 0, 1280, 720 };

    // flag off: nothing recorded
    g_sdg_cur = 0;
    mtl_stereo_ext_pass_area(0, 0, 1920, 1584, 1, ct, cw, ch, cf);
    mtl_stereo_ext_draw_geom(vp_a, 1, sc_a, 1);
    mtl_stereo_ext_copy("blit", (__bridge void *)scene, 0, 1920, 1584, 70, (__bridge void *)swap, 1, 1920, 1080, 70, 0, 0, 1280, 720, 0, 0, 1920, 1080);
    printf("off enabled=%d known=%d vp=%d sc=%d copies=%d\n", mtl_stereo_diag_enabled(), g_sdg_geo[0].known, g_sdg_geo[0].nvp, g_sdg_geo[0].nsc, g_sdg_cpn);

    // flag on
    g_fake_diag = 1;
    mtl_stereo_ext_pass_area(0, 0, 1920, 1584, 1, ct, cw, ch, cf);
    for (int i = 0; i < 5; i++) mtl_stereo_ext_draw_geom(vp_a, 1, sc_a, 1);
    mtl_stereo_ext_draw_geom(vp_flip, 1, sc_a, 1);
    for (int i = 0; i < 12; i++) { float v[6] = { (float)i, 0, 100, 100, 0, 1 }; int32_t s[4] = { i, 0, 50, 50 }; mtl_stereo_ext_draw_geom(v, 1, s, 1); }
    mtl_stereo_ext_copy("blit", (__bridge void *)scene, 0, 1920, 1584, 70, (__bridge void *)swap, 1, 1920, 1080, 70, 0, 0, 1280, 720, 0, 0, 1920, 1080);
    sdg_log_geom(0);
    sdg_log_copies(nil);
    printf("on enabled=%d nvp=%d vp_more=%d vp_draws=%u nsc=%d sc_more=%d copies=%d\n", mtl_stereo_diag_enabled(), g_sdg_geo[0].nvp, g_sdg_geo[0].vp_more,
           g_sdg_geo[0].vp_draws, g_sdg_geo[0].nsc, g_sdg_geo[0].sc_more, g_sdg_cpn);
    printf("union %g,%g..%g,%g\n", g_sdg_geo[0].ux0, g_sdg_geo[0].uy0, g_sdg_geo[0].ux1, g_sdg_geo[0].uy1);
    printf("counts first_vp=%u flip_vp=%u first_sc=%u\n", g_sdg_geo[0].vp[0].draws, g_sdg_geo[0].vp[1].draws, g_sdg_geo[0].sc[0].draws);
    fputs("---log---\n", stdout);
    fputs(g_log, stdout);
} return 0; }
'''


def extract_block(text: str, start_marker: str, end_marker: str) -> str:
    start = text.index(start_marker)
    end = text.index(end_marker, start) + len(end_marker)
    return text[start:end]


class VkStereoDiagGeomTests(unittest.TestCase):
    # DM_STEREO_DIAG viewport/scissor/copy diagnostic: gated by the flag, visionOS only, wired at the Vulkan hooks.

    def test_geom_capture_is_gated_and_aggregates(self):
        text = NVN_MTL_M.read_text()
        types = extract_block(text, '#define SDG_GEOM_MAX 8', 'static sdg_copy g_sdg_cp[SDG_COPY_MAX]; static int g_sdg_cpn, g_sdg_cpdrop;')
        src = (
            GEOM_HARNESS
            .replace('@SDG_GEOM_TYPES@', types)
            .replace('@DIAG_ENABLED@', extract_fn(text, 'int mtl_stereo_diag_enabled('))   # one-line function: extract_fn also brings the sdg_root_ptr that follows it
            .replace('@PASS_AREA@', extract_fn(text, 'void mtl_stereo_ext_pass_area('))
            .replace('@DRAW_GEOM@', extract_fn(text, 'void mtl_stereo_ext_draw_geom('))
            .replace('@COPY@', extract_fn(text, 'void mtl_stereo_ext_copy('))
            .replace('@LOG_GEOM@', extract_fn(text, 'static void sdg_log_geom('))
            .replace('@LOG_COPIES@', extract_fn(text, 'static void sdg_log_copies('))
        )
        with tempfile.TemporaryDirectory() as td:
            m_path = Path(td) / 'geom.m'
            bin_path = Path(td) / 'geom'
            m_path.write_text(src)
            cc = subprocess.run(
                ['xcrun', 'clang', '-fobjc-arc', '-framework', 'Foundation', '-framework', 'Metal',
                 str(m_path), '-o', str(bin_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cc.returncode, 0, f'clang failed:\n{cc.stderr}')
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
            out = run.stdout
            lines = dict(line.split(' ', 1) for line in out.split('---log---')[0].strip().splitlines())
            self.assertEqual(lines['off'], 'enabled=0 known=0 vp=0 sc=0 copies=0')
            self.assertEqual(lines['on'], 'enabled=1 nvp=8 vp_more=6 vp_draws=18 nsc=8 sc_more=5 copies=1')
            # union covers the flipped viewport (y 0..720) and the 12 small viewports (x up to 11+100)
            self.assertEqual(lines['union'], '0,0..1280,720')
            self.assertEqual(lines['counts'], 'first_vp=5 flip_vp=1 first_sc=6')
            log = out.split('---log---')[1]
            self.assertIn('geom: renderArea 0,0 1920x1584; colors=1[tex=', log)
            self.assertIn('1920x1584 fmt70]', log)
            self.assertIn('(0,0 1280x720 z 0..1 draws=5)', log)
            self.assertIn('(0,720 1280x-720 z 0..1 draws=1 y-flip)', log)
            self.assertIn('depth-writing draws=18 viewports=8 (more distinct, not kept)', log)
            self.assertIn('(0,0 1280x720 draws=6)', log)
            self.assertIn('viewport union: 0,0 .. 1280,720 (1280x720)', log)
            self.assertIn('blits/copies/resolves this frame: 1', log)
            self.assertIn('blit: src=', log)
            self.assertIn('(0,0)-(1280,720) -> dst=', log)
            self.assertIn('[dst swapchain]', log)

    def test_diag_geom_declarations_are_visionos_only(self):
        for sdk, arch, expect_present in [
            ('xros', 'arm64', True),
            ('xrsimulator', 'arm64', True),
            ('macosx', 'arm64', False),
            ('iphoneos', 'arm64', False),
        ]:
            pp = subprocess.run(
                ['xcrun', '-sdk', sdk, 'clang', '-arch', arch, '-E', '-x', 'objective-c', str(NVN_MTL_H)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(pp.returncode, 0, f'preprocess {sdk} failed:\n{pp.stderr}')
            for sym in ('mtl_stereo_diag_enabled', 'mtl_stereo_ext_pass_area', 'mtl_stereo_ext_draw_geom', 'mtl_stereo_ext_copy'):
                if expect_present:
                    self.assertIn(sym, pp.stdout, f'{sym} missing on {sdk}')
                else:
                    self.assertNotIn(sym, pp.stdout, f'{sym} leaked onto {sdk}')

    def test_geom_functions_check_diag_flag_first(self):
        # Compiled behavioural test: extract and run the real geometry & diag gate functions from nvn_mtl.m.
        m = NVN_MTL_M.read_text()
        fn_diag_en = [l for l in m.splitlines() if l.startswith('int mtl_stereo_diag_enabled(')][0] + '\n'
        fn_area = extract_fn(m, 'void mtl_stereo_ext_pass_area(')
        fn_reg = extract_fn(m, 'void mtl_stereo_ext_pass_region(')
        fn_draw = extract_fn(m, 'void mtl_stereo_ext_draw_geom(')
        fn_copy = extract_fn(m, 'void mtl_stereo_ext_copy(')
        harness = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <os/lock.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static int g_portal = 0, g_diag = 0;
static int stereo_portal_on(void) { return g_portal; }
static int stereo_diag_on(void) { return g_diag; }
static inline int stereo_track_on(void) { return stereo_portal_on() || stereo_diag_on(); }

#define SDG_MAX 16
#define SDG_GEOM_MAX 8
#define SDG_COPY_MAX 32
typedef struct { uint32_t draws; } sdg_pass;
typedef struct { float x, y, w, h, z0, z1; uint32_t draws; } sdg_vp;
typedef struct { int32_t x, y; uint32_t w, h; uint32_t draws; } sdg_sc;
typedef struct {
    int known, ncolors; int32_t ax, ay; uint32_t aw, ah;
    const void *ctex[8]; unsigned long cw[8], ch[8]; uint32_t cfmt[8];
    sdg_vp vp[SDG_GEOM_MAX]; int nvp, vp_more; uint32_t vp_draws;
    sdg_sc sc[SDG_GEOM_MAX]; int nsc, sc_more;
    int ub; float ux0, uy0, ux1, uy1;
    int region_state; double rx0, ry0, rx1, ry1;
} sdg_geom;
typedef struct {
    const char *op; const void *src, *dst; int src_swap, dst_swap; unsigned long sw, sh, dw, dh; uint32_t sfmt, dfmt;
    int sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1;
} sdg_copy;
static sdg_pass g_sdg[SDG_MAX];
static sdg_geom g_sdg_geo[SDG_MAX];
static sdg_copy g_sdg_cp[SDG_COPY_MAX];
static int g_sdg_cur = 0, g_sdg_cpn = 0, g_sdg_cpdrop = 0;
static os_unfair_lock g_sdg_mu = OS_UNFAIR_LOCK_INIT;
static const void *sdg_root_ptr(void *p) { return p; }
""" + fn_diag_en + fn_area + fn_reg + fn_draw + fn_copy + r"""
int main(void) { @autoreleasepool {
    float vp[6] = {0, 0, 1280, 720, 0, 1};
    int32_t sc[4] = {0, 0, 1280, 720};
    void *fake = (void *)0x1234;
    g_portal = 0; g_diag = 0;
    mtl_stereo_ext_pass_area(0, 0, 1280, 720, 0, NULL, NULL, NULL, NULL);
    mtl_stereo_ext_pass_region(1, 0, 0, 1280, 720);
    mtl_stereo_ext_draw_geom(vp, 1, sc, 1);
    mtl_stereo_ext_copy("blit", fake, 0, 1280, 720, 70, fake, 1, 1280, 720, 70, 0, 0, 1280, 720, 0, 0, 1280, 720);
    printf("off diag=%d known=%d rstate=%d vp=%u copy=%d\n",
           mtl_stereo_diag_enabled(), g_sdg_geo[0].known, g_sdg_geo[0].region_state, g_sdg_geo[0].vp_draws, g_sdg_cpn);

    g_portal = 1; g_diag = 0;
    mtl_stereo_ext_pass_area(0, 0, 1280, 720, 0, NULL, NULL, NULL, NULL);
    mtl_stereo_ext_pass_region(1, 10, 20, 640, 360);
    mtl_stereo_ext_draw_geom(vp, 1, sc, 1);
    mtl_stereo_ext_copy("blit", fake, 0, 1280, 720, 70, fake, 1, 1280, 720, 70, 0, 0, 1280, 720, 0, 0, 1280, 720);
    printf("portal diag=%d known=%d rstate=%d vp=%u copy=%d\n",
           mtl_stereo_diag_enabled(), g_sdg_geo[0].known, g_sdg_geo[0].region_state, g_sdg_geo[0].vp_draws, g_sdg_cpn);

    memset(&g_sdg_geo[0], 0, sizeof g_sdg_geo[0]);
    g_portal = 0; g_diag = 1;
    mtl_stereo_ext_pass_area(0, 0, 1280, 720, 0, NULL, NULL, NULL, NULL);
    mtl_stereo_ext_pass_region(1, 10, 20, 640, 360);
    mtl_stereo_ext_draw_geom(vp, 1, sc, 1);
    mtl_stereo_ext_copy("blit", fake, 0, 1280, 720, 70, fake, 1, 1280, 720, 70, 0, 0, 1280, 720, 0, 0, 1280, 720);
    printf("diag diag=%d known=%d rstate=%d vp=%u copy=%d\n",
           mtl_stereo_diag_enabled(), g_sdg_geo[0].known, g_sdg_geo[0].region_state, g_sdg_geo[0].vp_draws, g_sdg_cpn);
    return 0;
} }
"""
        with tempfile.TemporaryDirectory() as td:
            out = VkStereoReviewFixTests()._clang(td, 'geom_gate', harness)
        got = dict(line.split(' ', 1) for line in out.strip().splitlines())
        self.assertEqual(got['off'], 'diag=0 known=0 rstate=0 vp=0 copy=0')
        self.assertEqual(got['portal'], 'diag=0 known=1 rstate=1 vp=0 copy=0')
        self.assertEqual(got['diag'], 'diag=1 known=1 rstate=1 vp=1 copy=1')

    def test_vulkan_geom_hooks_are_gated_and_visionos_only(self):
        vk = HLE_VK_M.read_text()
        fn_root = extract_fn(vk, 'static const void *vk_stereo_root(')
        fn_area = extract_fn(vk, 'static void vk_stereo_pass_area(')
        fn_accum = extract_fn(vk, 'static void vk_stereo_region_accum(')
        fn_dgeom = extract_fn(vk, 'static void vk_stereo_draw_geom(')
        fn_copy = extract_fn(vk, 'static void vk_stereo_copy(')
        fn_sub = extract_fn(vk, 'static void vk_stereo_diag_submit(')
        harness = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#undef TARGET_OS_VISION
#define TARGET_OS_VISION 1
typedef struct { int32_t x, y; } VkOffset2D;
typedef struct { uint32_t width, height; } VkExtent2D;
typedef struct { VkOffset2D offset; VkExtent2D extent; } VkRect2D;
typedef struct { float x, y, width, height, minDepth, maxDepth; } VkViewport;
enum { MAX_VIEWPORTS = 8, EDS_VP_COUNT = 1u << 3, EDS_SC_COUNT = 1u << 4, VK_WIPE_VIS_RESERVE = 4 };
static inline uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
static inline uint32_t max_viewports(void) { return MAX_VIEWPORTS; }
static uint64_t g_clock_ns = 1000000000ULL;
static uint64_t now_ns(void) { return g_clock_ns; }
static uint64_t g_vk_wipe_cap_skips = 0;
static int g_logs = 0;
#define LOG(...) do { g_logs++; } while (0)
static int g_track = 0, g_diag = 0;
static int mtl_stereo_tracking(void) { return g_track; }
static int mtl_stereo_diag_enabled(void) { return g_diag; }
static int g_area_calls = 0, g_dgeom_calls = 0, g_copy_calls = 0;
static void mtl_stereo_ext_pass_area(int32_t x, int32_t y, uint32_t w, uint32_t h, int nc, void *const *t, const unsigned long *cw, const unsigned long *ch, const uint32_t *cf) { (void)x;(void)y;(void)w;(void)h;(void)nc;(void)t;(void)cw;(void)ch;(void)cf; g_area_calls++; }
static void mtl_stereo_ext_draw_geom(const float *vp, uint32_t nv, const int32_t *sc, uint32_t ns) { (void)vp;(void)nv;(void)sc;(void)ns; g_dgeom_calls++; }
static void mtl_stereo_ext_copy(const char *k, void *s, int ss, unsigned long sw, unsigned long sh, uint32_t sf, void *d, int ds, unsigned long dw, unsigned long dh, uint32_t df, int sx0, int sy0, int sx1, int sy1, int dx0, int dy0, int dx1, int dy1) { (void)k;(void)s;(void)ss;(void)sw;(void)sh;(void)sf;(void)d;(void)ds;(void)dw;(void)dh;(void)df;(void)sx0;(void)sy0;(void)sx1;(void)sy1;(void)dx0;(void)dy0;(void)dx1;(void)dy1; g_copy_calls++; }
@interface FakeAtt : NSObject
@property (strong) id<MTLTexture> texture;
@property NSUInteger level;
@end
@implementation FakeAtt @end
@interface FakeRPD : NSObject
@property (strong) NSArray<FakeAtt *> *colorAttachments;
@property (strong) FakeAtt *depthAttachment;
@end
@implementation FakeRPD
- (instancetype)init {
    self = [super init];
    NSMutableArray *a = [NSMutableArray arrayWithCapacity:8];
    for (int i = 0; i < 8; i++) [a addObject:[FakeAtt new]];
    _colorAttachments = a; _depthAttachment = [FakeAtt new];
    return self;
}
@end
#define MTLRenderPassDescriptor FakeRPD
typedef struct VkImage_T { __unsafe_unretained id<MTLTexture> tex; int swap; uint32_t w, h; } *VkImage;
typedef struct VkPipeline_T { uint32_t eds, nviewport, nscissor; const MTLViewport *vp; const VkRect2D *sc; } *VkPipeline;
typedef struct { uint32_t nvis, cap, wipe_splits, wipe_limit, vis_base; __unsafe_unretained id vis; } subq_t;
struct vk_stereo_region { int active, cached, seen, valid, invalid; uint32_t nv, ns; double x0, y0, x1, y1; double vp[MAX_VIEWPORTS][4]; VkRect2D sc[MAX_VIEWPORTS]; };
typedef struct {
    __unsafe_unretained FakeRPD *rpd;
    VkRect2D rp_area; uint32_t rt_w, rt_h;
    uint32_t vp_n, sc_n, have_vp, have_sc;
    VkViewport vp[MAX_VIEWPORTS]; VkRect2D sc[MAX_VIEWPORTS];
    struct vk_stereo_region sreg;
} rs_t;
""" + fn_root + fn_area + fn_accum + fn_dgeom + fn_copy + fn_sub + r"""
int main(void) { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:1280 height:720 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> dt = [dev newTextureWithDescriptor:td];
    FakeRPD *rpd = [FakeRPD new]; rpd.depthAttachment.texture = dt;
    rs_t s = {0}; s.rpd = rpd; s.rp_area = (VkRect2D){{0,0},{1280,720}}; s.rt_w = 1280; s.rt_h = 720;
    MTLViewport mvp = {0,0,1280,720,0,1}; VkRect2D msc = {{0,0},{1280,720}};
    struct VkPipeline_T p = {0}; p.nviewport = 1; p.nscissor = 1; p.vp = &mvp; p.sc = &msc;
    struct VkImage_T im = {.tex = dt, .swap = 0, .w = 1280, .h = 720};
    subq_t q = {.nvis = 5, .cap = 8, .wipe_splits = 2, .wipe_limit = 4, .vis_base = 4, .vis = dt};

    g_track = 0; g_diag = 0;
    vk_stereo_pass_area(&s, rpd);
    vk_stereo_draw_geom(&s, &p, 1);
    vk_stereo_copy("blit", &im, &im, 0,0,1280,720, 0,0,1280,720);
    vk_stereo_diag_submit(&q);
    g_clock_ns += 1500000000ULL;
    vk_stereo_diag_submit(&q);
    printf("off area=%d dgeom=%d copy=%d logs=%d sreg=%d\n", g_area_calls, g_dgeom_calls, g_copy_calls, g_logs, s.sreg.active);

    g_track = 1; g_diag = 0;
    vk_stereo_pass_area(&s, rpd);
    vk_stereo_draw_geom(&s, &p, 1);
    vk_stereo_copy("blit", &im, &im, 0,0,1280,720, 0,0,1280,720);
    vk_stereo_diag_submit(&q);
    printf("track area=%d dgeom=%d copy=%d logs=%d sreg=%d valid=%d\n", g_area_calls, g_dgeom_calls, g_copy_calls, g_logs, s.sreg.active, s.sreg.valid);

    g_track = 1; g_diag = 1;
    vk_stereo_draw_geom(&s, &p, 0);
    int dgeom_after_nodw = g_dgeom_calls;
    vk_stereo_draw_geom(&s, &p, 1);
    vk_stereo_copy("blit", &im, &im, 0,0,1280,720, 0,0,1280,720);
    vk_stereo_diag_submit(&q);
    g_clock_ns += 1500000000ULL;
    vk_stereo_diag_submit(&q);
    printf("diag nodw=%d dgeom=%d copy=%d logs=%d\n", dgeom_after_nodw, g_dgeom_calls, g_copy_calls, g_logs);
    return 0;
} }
"""
        with tempfile.TemporaryDirectory() as td:
            out = VkStereoReviewFixTests()._clang(td, 'vk_geom_gate', harness)
        got = dict(line.split(' ', 1) for line in out.strip().splitlines())
        self.assertEqual(got['off'], 'area=0 dgeom=0 copy=0 logs=0 sreg=0')
        self.assertEqual(got['track'], 'area=1 dgeom=0 copy=0 logs=0 sreg=1 valid=1')
        self.assertEqual(got['diag'], 'nodw=0 dgeom=1 copy=1 logs=1')
        # Platform-guard check: every helper and call sits inside #if TARGET_OS_VISION
        vision_stack = []
        for lineno, line in enumerate(vk.splitlines(), 1):
            s = line.strip()
            if s.startswith('#if'):
                vision_stack.append('TARGET_OS_VISION' in s)
            elif s.startswith('#else') or s.startswith('#elif'):
                if vision_stack:
                    vision_stack[-1] = False
            elif s.startswith('#endif'):
                if vision_stack:
                    vision_stack.pop()
            elif 'vk_stereo_' in s or 'mtl_stereo_diag_enabled' in s:
                self.assertTrue(any(vision_stack), f'hle_vk.m:{lineno} uses stereo diag outside #if TARGET_OS_VISION: {s}')



CPASS_HARNESS = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <os/lock.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

@interface FakeTex : NSObject
@property (nonatomic, strong) FakeTex *parentTexture;
@end
@implementation FakeTex
@end

static int g_fake_diag = 0;
static int stereo_diag_on(void) { return g_fake_diag; }
static const char *sdg_fmt_s(uint32_t f, char *b, size_t n) { snprintf(b, n, "fmt%u", f); return b; }
static char g_log[131072];
#define MLOG(...) do { size_t l_ = strlen(g_log); snprintf(g_log + l_, sizeof g_log - l_, __VA_ARGS__); snprintf(g_log + strlen(g_log), sizeof g_log - strlen(g_log), "\n"); } while (0)

#define SDG_MAX 64
static int g_sdg_cur = -1;
static int g_sdg_n = 1;
static uint64_t g_sdg_ext_pass = 3;
static os_unfair_lock g_sdg_mu = OS_UNFAIR_LOCK_INIT;
@TYPES@
int mtl_stereo_diag_enabled(void) { return stereo_diag_on(); }
static const void *sdg_root_ptr(void *tex) {
    if (!tex) return NULL;
    id<MTLTexture> r = (__bridge id<MTLTexture>)tex;
    while (r.parentTexture) r = r.parentTexture;
    return (__bridge const void *)r;
}
@CPASS@

static mtl_sdg_tex tx(FakeTex *t, unsigned long w, unsigned long h, int swap) {
    return (mtl_sdg_tex){(__bridge void *)t, w, h, 70, swap, 0};
}

int main(void) { @autoreleasepool {
    FakeTex *scene = [FakeTex new], *view = [FakeTex new], *swap = [FakeTex new], *other = [FakeTex new], *depth = [FakeTex new];
    view.parentTexture = scene;
    g_sdg_geo[0].known = 1; g_sdg_geo[0].ncolors = 1; g_sdg_geo[0].ctex[0] = (__bridge const void *)scene;
    mtl_sdg_tex sc = tx(scene, 1920, 1584, 0), sv = tx(view, 1920, 1584, 0);
    mtl_sdg_tex sw = tx(swap, 1920, 1080, 1), ot = tx(other, 640, 480, 0), dp = tx(depth, 1920, 1584, 0);
    float vp[6] = {0, 0, 1280, 720, 0, 1}, flip[6] = {0, 720, 1280, -720, 0, 1};
    int32_t sci[4] = {0, 0, 1280, 720};
    static mtl_sdg_detail det;
    det.count = 3; det.inst = 1; det.nvb = 1; det.vb[0].stride = 16; det.vb[0].n = 1; det.vb[0].nfloat[0] = 4;
    det.vb[0].f[0][0] = -1; det.vb[0].f[0][1] = 1;
    det.npush = 1; det.push[0].n = 2; det.push[0].f[0] = 0.5f; det.push[0].f[1] = 0.25f;

    mtl_stereo_ext_cpass_begin(0, 0, 1280, 720, 0, 1, &sw);
    int off_draw = mtl_stereo_ext_cpass_draw(0, vp, 1, sci, 1, &sv, 1, 0);
    int off_samples = mtl_stereo_ext_cpass_samples(&sv, 1, 0);
    int off_detail = mtl_stereo_ext_cpass_detail(&det);
    mtl_stereo_ext_cpass_end();
    sdg_vc_log((id<MTLTexture>)swap);
    printf("off open=%d kept=%d draw=%d samples=%d detail=%d log=%zu\n", g_sdg_vc_open, g_sdg_vc_n, off_draw, off_samples, off_detail, strlen(g_log));

    g_fake_diag = 1;
    // A pass that writes depth is left to the existing depth-pass diagnostics.
    mtl_stereo_ext_cpass_begin(0, 0, 1280, 1056, 1, 1, &sc);
    mtl_stereo_ext_cpass_draw(0, vp, 1, sci, 1, NULL, 0, 0);
    mtl_stereo_ext_cpass_draw(1, vp, 1, sci, 1, NULL, 0, 0);
    mtl_stereo_ext_cpass_end();
    printf("depth-writing kept=%d\n", g_sdg_vc_n);

    // A pass with a depth attachment but no depth writes is recorded.
    mtl_stereo_ext_cpass_begin(0, 0, 1280, 1056, 1, 1, &ot);
    mtl_stereo_ext_cpass_draw(0, flip, 1, sci, 1, &dp, 1, 0);
    mtl_stereo_ext_cpass_end();

    // The presentation pass samples a view of the scene colour.
    mtl_stereo_ext_cpass_begin(0, 0, 1280, 720, 0, 1, &sw);
    mtl_stereo_ext_cpass_draw(0, vp, 1, sci, 1, NULL, 0, 0);
    int state = mtl_stereo_ext_cpass_samples(&sv, 1, 0);
    mtl_stereo_ext_cpass_draw(0, vp, 1, sci, 1, &sc, 1, 0);
    printf("state=%d\n", state);
    for (int i = 0; i < 6; i++) if (mtl_stereo_ext_cpass_detail(NULL)) mtl_stereo_ext_cpass_detail(&det);
    printf("details=%d more=%d\n", g_sdg_vc_cur.ndetails, g_sdg_vc_cur.details_more);
    mtl_stereo_ext_cpass_end();
    sdg_vc_log((id<MTLTexture>)swap);
    printf("ids scene=%p swap=%p\n", (__bridge void *)scene, (__bridge void *)swap);
    fputs("---log1---\n", stdout); fputs(g_log, stdout); fputs("---end1---\n", stdout);
    g_log[0] = 0;
    sdg_vc_reset();

    // Sample cap: 12 distinct textures, with the scene colour arriving last, still flag the scene colour.
    mtl_stereo_ext_cpass_begin(0, 0, 1280, 720, 0, 1, &sw);
    mtl_stereo_ext_cpass_draw(0, vp, 1, sci, 1, NULL, 0, 0);
    NSMutableArray *keep = [NSMutableArray array];
    for (int i = 0; i < 12; i++) {
        FakeTex *t = [FakeTex new]; [keep addObject:t]; mtl_sdg_tex x = tx(t, 16, 16, 0);
        float v[6] = {(float)i, 0, 10, 10, 0, 1}; int32_t s[4] = {i, 0, 10, 10};
        mtl_stereo_ext_cpass_samples(&x, 1, 0);
        if (i) mtl_stereo_ext_cpass_draw(0, v, 1, s, 1, NULL, 0, 0);
    }
    mtl_stereo_ext_cpass_samples(&sv, 1, 0);
    int found = 0;
    for (int i = 0; i < g_sdg_vc_cur.nsamples; i++) if (g_sdg_vc_cur.samples[i].t.tex == (__bridge void *)scene) found = 1;
    printf("samples n=%d more=%d scene=%d vp=%d sc=%d\n", g_sdg_vc_cur.nsamples, g_sdg_vc_cur.samples_more, found, g_sdg_vc_cur.nvp, g_sdg_vc_cur.nsc);
    mtl_stereo_ext_cpass_end();
    printf("reset-before kept=%d\n", g_sdg_vc_n);
    sdg_vc_reset();
    printf("reset kept=%d total=%d open=%d\n", g_sdg_vc_n, g_sdg_vc_total, g_sdg_vc_open);

    // Pass cap: 20 ordinary passes, then the presentation pass, which is retained.
    for (int i = 0; i < 20; i++) {
        mtl_stereo_ext_cpass_begin(0, 0, 640, 480, 0, 1, &ot);
        mtl_stereo_ext_cpass_draw(0, vp, 1, sci, 1, &ot, 1, 0);
        mtl_stereo_ext_cpass_end();
    }
    mtl_stereo_ext_cpass_begin(0, 0, 1280, 720, 0, 1, &sw);
    mtl_stereo_ext_cpass_draw(0, vp, 1, sci, 1, &sv, 1, 0);
    mtl_stereo_ext_cpass_end();
    mtl_sdg_tex sw2 = sw; sw2.swap = 0;
    printf("passes kept=%d dropped=%d total=%d last-swap=%d\n", g_sdg_vc_n, g_sdg_vc_drop, g_sdg_vc_total, g_sdg_vc[g_sdg_vc_n - 1].swap);
    sdg_vc_log((id<MTLTexture>)other);   // another image is presented: this swapchain image is only [swap]
    fputs("---log2---\n", stdout); fputs(g_log, stdout); fputs("---end2---\n", stdout);
} return 0; }
'''


class VkStereoDiagColorPassTests(unittest.TestCase):
    # DM_STEREO_DIAG Vulkan colour-only pass diagnostic.

    def test_color_pass_capture_caps_and_scene_match(self):
        text = NVN_MTL_M.read_text()
        header = NVN_MTL_H.read_text()
        types = extract_block(header, '#define MTL_SDG_SAMPLES 8', 'void mtl_stereo_ext_cpass_begin(').rsplit('void mtl_stereo_ext_cpass_begin(', 1)[0]
        types += extract_block(text, '#define SDG_GEOM_MAX 8', 'static sdg_copy g_sdg_cp[SDG_COPY_MAX]; static int g_sdg_cpn, g_sdg_cpdrop;')
        end = '// ---------- end Vulkan colour-only pass diagnostic ----------'
        code = extract_block(text, '// ---------- DM_STEREO_DIAG=1 Vulkan colour-only pass diagnostic ----------', end)
        src = CPASS_HARNESS.replace('@TYPES@', types).replace('@CPASS@', code)
        with tempfile.TemporaryDirectory() as td:
            m_path = Path(td) / 'cpass.m'
            bin_path = Path(td) / 'cpass'
            m_path.write_text(src)
            cc = subprocess.run(
                ['xcrun', 'clang', '-fobjc-arc', '-Wall', '-Werror', '-Wno-unused-variable', '-framework', 'Foundation', '-framework', 'Metal',
                 str(m_path), '-o', str(bin_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cc.returncode, 0, f'clang failed:\n{cc.stderr}')
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
        out = run.stdout
        self.assertIn('off open=0 kept=0 draw=0 samples=0 detail=0 log=0', out)
        self.assertIn('depth-writing kept=0', out)
        self.assertIn('state=7', out)
        self.assertIn('details=4 more=2', out)
        self.assertIn('samples n=8 more=1 scene=1 vp=8 sc=8', out)
        self.assertIn('reset kept=0 total=0 open=0', out)
        self.assertIn('passes kept=16 dropped=5 total=21 last-swap=1', out)
        ids = re.search(r'ids scene=(\S+) swap=(\S+)', out)
        log1 = out.split('---log1---')[1].split('---end1---')[0]
        log2 = out.split('---log2---')[1].split('---end2---')[0]
        self.assertIn('[stereo-diag]   color-only passes: 2', log1)
        self.assertIn('cpass 2: renderArea 0,0 1280x720; colors=[tex=' + ids.group(2) + ' 1920x1080 fmt70 [dst == PRESENTED]]', log1)
        self.assertIn('depth=attached, no depth writes', log1)
        self.assertIn('(0,720 1280x-720 z 0..1 draws=1 y-flip)', log1)
        self.assertIn('samples=[tex=' + ids.group(1) + ' 1920x1584 fmt70 [scene color] draws=2]', log1)
        self.assertEqual(log1.count('[scene color]'), 1)   # the depth texture sampled by the first pass is not the scene colour
        self.assertIn('verts: draw=2 non-indexed count=3 instances=1 first=0', log1)
        self.assertIn('v0=(-1,1,0,0)', log1)
        self.assertIn('push: draw=2 stage=0 [0.5,0.25]', log1)
        self.assertIn('color-only passes: 16', log2)
        self.assertIn('(more, not kept)', log2)
        self.assertEqual(len(re.findall(r'\[stereo-diag\]     cpass \d+: renderArea', log2)), 16)
        self.assertIn('1920x1080 fmt70 [swap]', log2)
        self.assertNotIn('[dst == PRESENTED]', log2)

    @staticmethod
    def vision_lines(text):
        stack, result = [], {}
        for lineno, line in enumerate(text.splitlines(), 1):
            s = line.strip()
            if s.startswith('#if'):
                stack.append('TARGET_OS_VISION' in s)
            elif s.startswith('#else') or s.startswith('#elif'):
                if stack:
                    stack[-1] = False
            elif s.startswith('#endif'):
                if stack:
                    stack.pop()
            else:
                result[lineno] = any(stack)
        return result

    def test_color_pass_hooks_are_gated_visionos_only_and_wired(self):
        vk = HLE_VK_M.read_text()
        mt = NVN_MTL_M.read_text()
        hd = NVN_MTL_H.read_text()
        for name, text in (('hle_vk.m', vk),) + tuple((p.name, p.read_text()) for p in NVN_STEREO_SOURCES + (REPO / 'dm/gfx/nvn/nvn_stereo.h',)) + (('nvn_mtl.h', hd),):
            guard = self.vision_lines(text)
            if name == 'nvn_stereo.m':
                self.assertRegex(text, r'cpass|sdg_vc_|g_sdg_vc|sdg_cp_')
            for lineno, line in enumerate(text.splitlines(), 1):
                if re.search(r'cpass|sdg_vc_|g_sdg_vc|sdg_cp_', line) and lineno in guard:
                    self.assertTrue(guard[lineno], f'{name}:{lineno} uses colour-pass diagnostics outside visionOS: {line}')

        mtl_sigs = (
            'void mtl_stereo_ext_cpass_begin(', 'void mtl_stereo_ext_cpass_end(', 'int mtl_stereo_ext_cpass_draw(',
            'int mtl_stereo_ext_cpass_samples(', 'int mtl_stereo_ext_cpass_detail(', 'static void sdg_vc_reset(', 'static void sdg_vc_log(',
        )
        vk_sigs = (
            'static void vk_stereo_cpass_begin(', 'static void vk_stereo_cpass_draw(', 'static void vk_stereo_cpass_detail(',
            'static uint32_t vk_stereo_cpass_read(', 'static const shinfo *vk_stereo_cpass_shader(',
        )
        for text, sigs, flag in ((mt, mtl_sigs, 'stereo_diag_on()'), (vk, vk_sigs, 'mtl_stereo_diag_enabled()')):
            for sig in sigs:
                body = extract_fn(text.replace(sig + 'void);', ''), sig) if sig == 'static void sdg_vc_reset(' else extract_fn(text, sig)
                stmts = body[body.index(') {') + 3:]
                first = [l.strip() for l in stmts.splitlines() if l.strip()][0]
                self.assertTrue(first.startswith('if (!' + flag), f'{sig} is not gated first by the diagnostic flag: {first}')

        for fn in ('static void begin_rp(', 'static void begin_rend('):
            body = extract_fn(vk, fn)
            self.assertIn('vk_stereo_cpass_begin(s, d, sw);', body)
            self.assertLess(body.index('vk_stereo_pass_area(s, d);'), body.index('vk_stereo_cpass_begin(s, d, sw);'))
            self.assertIn('->swap', body)
        end = extract_fn(vk, 'static void end_rp(')
        self.assertLess(end.index('if (!final || !d) return;'), end.index('mtl_stereo_ext_cpass_end();'))
        pre = extract_fn(vk, 'static int pre_draw(')
        self.assertEqual(pre.count('vk_stereo_cpass_draw(s, p);'), 2)   # ordinary draws and tessellation/geometry draws
        self.assertLess(pre.index('vk_stereo_draw_geom(s, p, dwrite);'), pre.rindex('vk_stereo_cpass_draw(s, p);'))
        draw = extract_fn(vk, 'static void vk_stereo_cpass_draw(')
        self.assertIn('shader_set(s->set, p, r->set)', draw)
        self.assertIn('VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER', draw)
        self.assertIn('VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE', draw)
        self.assertIn("r->kind != 'T'", draw)

        replay = extract_fn(vk, 'static void replay_ops(')
        for case, call in (
            ('case C_DRAW: {', 'vk_stereo_cpass_detail(s, 0, x->count, x->inst, x->first, 0);'),
            ('case C_DRAWI: {', 'vk_stereo_cpass_detail(s, 1, x->count, x->inst, x->first, x->voff);'),
            ('case C_DRAWIND: {', 'vk_stereo_cpass_detail(s, 2, x->count, 0, 0, 0);'),
        ):
            part = replay[replay.index(case):]
            part = part[:part.index('\n            case ', len(case))]
            self.assertIn(call, part)
            self.assertLess(part.index('pre_draw(s)'), part.index(call))

        self.assertIn('sdg_vc_reset();', extract_fn(mt, 'static void sdg_reset_table('))
        present = extract_fn(mt, 'void stereo_diag_present(')
        self.assertLess(present.index('if (hit) {'), present.index('sdg_vc_log(src);'))
        self.assertLess(present.index('sdg_log_copies(src);'), present.index('sdg_vc_log(src);'))
        self.assertLess(present.index('sdg_vc_log(src);'), present.rindex('sdg_reset_table();'))

        for sdk, arch, expect_present in [
            ('xros', 'arm64', True), ('xrsimulator', 'arm64', True),
            ('macosx', 'arm64', False), ('iphoneos', 'arm64', False),
        ]:
            pp = subprocess.run(['xcrun', '-sdk', sdk, 'clang', '-arch', arch, '-E', '-x', 'objective-c', str(NVN_MTL_H)],
                                capture_output=True, text=True, check=False)
            self.assertEqual(pp.returncode, 0, f'preprocess {sdk} failed:\n{pp.stderr}')
            for sym in ('mtl_stereo_ext_cpass_begin', 'mtl_stereo_ext_cpass_draw', 'mtl_sdg_detail'):
                if expect_present:
                    self.assertIn(sym, pp.stdout, f'{sym} missing on {sdk}')
                else:
                    self.assertNotIn(sym, pp.stdout, f'{sym} leaked onto {sdk}')


REGION_HARNESS = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <os/lock.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #c); exit(1); } } while (0)

@interface RegionTex : NSObject
@property (nonatomic) NSUInteger width, height, sampleCount, arrayLength, parentRelativeLevel;
@property (nonatomic) MTLPixelFormat pixelFormat;
@property (nonatomic) MTLStorageMode storageMode;
@property (nonatomic, strong) RegionTex *parentTexture;
@end
@implementation RegionTex
@end

@interface RegionAtt : NSObject
@property (nonatomic, strong) id texture;
@property (nonatomic) NSUInteger level, slice;
@property (nonatomic) MTLLoadAction loadAction;
@end
@implementation RegionAtt
@end

@interface RegionColors : NSObject
@property (nonatomic, strong) NSArray<RegionAtt *> *items;
@end
@implementation RegionColors
- (RegionAtt *)objectAtIndexedSubscript:(NSUInteger)i { return self.items[i]; }
@end

@interface RegionPass : NSObject
@property (nonatomic, strong) RegionAtt *depthAttachment;
@property (nonatomic, strong) RegionColors *colorAttachments;
@end
@implementation RegionPass
@end

static unsigned long mip_extent(NSUInteger base, NSUInteger lv) { unsigned long v = (unsigned long)base >> lv; return v ? v : 1; }
static int g_track = 1, g_diag = 0, g_locks = 0;
static int stereo_diag_on(void) { return g_diag; }
static int stereo_track_on(void) { return g_track || g_diag; }
int mtl_stereo_tracking(void) { return stereo_track_on(); }
int mtl_stereo_diag_enabled(void) { return stereo_diag_on(); }
static const char *sdg_fmt_s(uint32_t f, char *b, size_t n) { snprintf(b, n, "%u", f); return b; }
static char g_log[32768];
static void test_log(const char *fmt, ...) {
    size_t l = strlen(g_log);
    va_list ap; va_start(ap, fmt); vsnprintf(g_log + l, sizeof g_log - l - 1, fmt, ap); va_end(ap);
    l = strlen(g_log); g_log[l] = '\n'; g_log[l + 1] = 0;
}
#define MLOG(...) test_log(__VA_ARGS__)
static void test_lock(os_unfair_lock_t l) { g_locks++; os_unfair_lock_lock(l); }
#define os_unfair_lock_lock test_lock

#define SDG_MAX 64
@SDG_PASS@
static sdg_pass g_sdg[SDG_MAX]; static int g_sdg_n, g_sdg_drop, g_sdg_cur = -1;
static os_unfair_lock g_sdg_mu = OS_UNFAIR_LOCK_INIT;
static uint64_t g_sdg_ext_pass, g_sdg_passes;
static int g_sdg_prev_n, g_sdg_cn, g_sdg_cdrop, g_sdg_ccur = -1, g_sdg_cpn, g_sdg_cpdrop;
static void sdg_vc_reset(void) {}
@SDG_GEOM_TYPES@
@METAL_FUNCS@

// Minimal Vulkan and replay state for the extracted Vulkan recording functions.
typedef struct { int32_t x, y; } VkOffset2D;
typedef struct { uint32_t width, height; } VkExtent2D;
typedef struct { VkOffset2D offset; VkExtent2D extent; } VkRect2D;
typedef struct { float x, y, width, height, minDepth, maxDepth; } VkViewport;
enum { MAX_VIEWPORTS = 16, EDS_VP_COUNT = 1u << 3, EDS_SC_COUNT = 1u << 4 };
static uint32_t max_viewports(void) { return MAX_VIEWPORTS; }
static uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
struct Pipeline {
    uint32_t nviewport, eds;
    MTLViewport *vp; VkRect2D *sc;
};
typedef struct Pipeline *VkPipeline;
typedef struct {
    RegionPass *rpd;
    uint32_t rt_w, rt_h;
    VkViewport vp[MAX_VIEWPORTS]; VkRect2D sc[MAX_VIEWPORTS];
    uint32_t have_vp, have_sc, vp_n, sc_n;
    VkRect2D rp_area;
@VK_REGION_FIELD@
} rs_t;
#define MTLRenderPassDescriptor RegionPass
@VK_FUNCS@
#undef MTLRenderPassDescriptor

@SNAPSHOT_PART@

static RegionTex *tex(NSUInteger w, NSUInteger h, MTLPixelFormat f) {
    RegionTex *t = [RegionTex new]; t.width = w; t.height = h; t.sampleCount = 1; t.arrayLength = 1;
    t.pixelFormat = f; t.storageMode = MTLStorageModePrivate; return t;
}
static rs_t S;
static void begin_area(RegionTex *d, int color, VkRect2D area) {
    RegionPass *rp = [RegionPass new];
    rp.depthAttachment = [RegionAtt new]; rp.depthAttachment.texture = d;
    rp.colorAttachments = [RegionColors new];
    NSMutableArray *a = [NSMutableArray array];
    for (int i = 0; i < 8; i++) {
        RegionAtt *c = [RegionAtt new];
        if (i == 0 && color) c.texture = tex(d.width, d.height, MTLPixelFormatRGBA8Unorm);
        [a addObject:c];
    }
    rp.colorAttachments.items = a;
    S.rpd = rp;
    S.have_vp = S.have_sc = S.vp_n = S.sc_n = 0;
    memset(&S.sreg, 0, sizeof S.sreg); S.rt_w = (uint32_t)d.width; S.rt_h = (uint32_t)d.height; S.rp_area = area;
    uint32_t cf = MTLPixelFormatRGBA8Unorm;
    mtl_stereo_ext_pass_begin((__bridge void *)d, 0, 0, 1, MTLLoadActionLoad, 1.0, 0, color ? 1 : 0, color ? &cf : NULL);
    vk_stereo_pass_area(&S, (id)rp);
}
static VkRect2D rect(int x, int y, uint32_t w, uint32_t h) { return (VkRect2D){{x, y}, {w, h}}; }
static void begin(RegionTex *d, int color) { begin_area(d, color, rect(0, 0, (uint32_t)d.width, (uint32_t)d.height)); }
static void multi(const float *vp, const int *sc, uint32_t n, int dwrite) {
    struct Pipeline p = {0}; p.nviewport = n;
    for (uint32_t i = 0; i < n; i++) {
        S.vp[i] = (VkViewport){vp[4*i], vp[4*i+1], vp[4*i+2], vp[4*i+3], 0, 1};
        S.sc[i] = rect(sc[4*i], sc[4*i+1], (uint32_t)sc[4*i+2], (uint32_t)sc[4*i+3]);
        S.have_vp |= 1u << i; S.have_sc |= 1u << i;
    }
    mtl_stereo_ext_draw(1, MTLCompareFunctionLess, dwrite);
    vk_stereo_draw_geom(&S, &p, dwrite);
}
static void draw(float x, float y, float w, float h, int sx, int sy, int sw, int sh) {
    float v[4] = {x, y, w, h}; int c[4] = {sx, sy, sw, sh}; multi(v, c, 1, 1);
}
static void draw1(float x, float y, int w, int h) { draw(x, y, w, h, (int)x, (int)y, w, h); }
static void end(void) { vk_stereo_region_flush(&S); mtl_stereo_ext_pass_end(); }
static RegionTex *presented;
static int crop[4] = {0, 0, 1280, 720};
static stereo_region picked_rect;
static id<MTLTexture> pick(void) { return stereo_pick_depth((id<MTLTexture>)presented, crop, NULL, &picked_rect); }
static void expect(RegionTex *want, unsigned long x, unsigned long y, unsigned long w, unsigned long h, int fallback) {
    id<MTLTexture> got = pick();
    if (!want) {
        if (got) fprintf(stderr, "unexpected pick, region %d: %lu,%lu %lux%lu\n", picked_rect.fallback, picked_rect.x, picked_rect.y, picked_rect.w, picked_rect.h);
        CHECK(!got); CHECK(!picked_rect.fallback); return;
    }
    CHECK(got == (id<MTLTexture>)want);
    unsigned long cx, cy, cw, ch;
    stereo_depth_copy_rect(want.width, want.height, presented.width, presented.height, crop, &picked_rect, &cx, &cy, &cw, &ch);
    if (cx != x || cy != y || cw != w || ch != h || picked_rect.fallback != fallback)
        fprintf(stderr, "got %lu,%lu %lux%lu fallback=%d; want %lu,%lu %lux%lu fallback=%d\n", cx, cy, cw, ch, picked_rect.fallback, x, y, w, h, fallback);
    CHECK(cx == x && cy == y && cw == w && ch == h);
    CHECK(picked_rect.fallback == fallback);
}
static void test_snapshot(RegionTex *d) {
    run_snapshot((id<MTLTexture>)d, (id<MTLTexture>)presented, crop, &picked_rect);
}
static void scene(RegionTex *d, float x, float y, int w, int h) { begin(d, 1); draw1(x, y, w, h); end(); }

int main(int argc, const char **argv) { @autoreleasepool {
    int tc = argc > 1 ? atoi(argv[1]) : 0;
    presented = tex(1920, 1080, MTLPixelFormatRGBA8Unorm);
    RegionTex *d = tex(1920, 1584, MTLPixelFormatDepth32Float_Stencil8);
    switch (tc) {
    case 1: {   // Galaxy: several depth-writing passes, then passes that write no depth
        VkRect2D area = rect(0, 0, 1280, 1056);
        for (int pass = 0; pass < 3; pass++) {
            begin_area(d, 1, area);
            int before = g_pushes;
            for (int i = 0; i < 20; i++) draw1(0, 0, 1280, 720);
            CHECK(g_pushes == before);
            end();
            CHECK(g_pushes == before + 1);
            begin_area(d, 1, area);
            float v[4] = {0, 0, 1920, 1584}; int c[4] = {0, 0, 1920, 1584};
            multi(v, c, 1, 0);
            end();
        }
        expect(d, 0, 0, 1280, 720, 1);
        g_diag = 1;
        expect(d, 0, 0, 1280, 720, 1);
        CHECK(strstr(g_log, "[stereo-picker] picked depth") != NULL);
        CHECK(strstr(g_log, "region 0,0 1280x720 (viewport fallback)") != NULL);
        break;
    }
    case 2:
        scene(d, 320, 180, 1280, 720);
        expect(d, 320, 180, 1280, 720, 1);
        break;
    case 3: {
        begin(d, 1);
        draw(-64, -64, 1408, 848, 0, 0, 1280, 720);
        end();
        expect(d, 0, 0, 1280, 720, 1);
        sdg_reset_table();
        // clipped by the render area and by the texture edges
        begin_area(d, 1, rect(10, 20, 1280, 720));
        draw(0, 0, 1920, 1584, 0, 0, 1920, 1584);
        end();
        expect(d, 10, 20, 1280, 720, 1);
        sdg_reset_table();
        begin(d, 1);
        draw(640, 864, 1920, 1584, 640, 864, 1920, 1584);
        end();
        expect(d, 640, 864, 1280, 720, 1);
        sdg_reset_table();
        // fractional edges round outward
        begin(d, 1);
        draw(10.5f, 20.5f, 1279.0f, 719.0f, 0, 0, 1920, 1584);
        end();
        expect(d, 10, 20, 1280, 720, 1);
        break;
    }
    case 4: {
        // 640x720 halves. Crossing the pairs would give a different union:
        // vp0 x 0..640, sc0 x 0..640; vp1 x 640..1280, sc1 x 640..1280.
        float v[8] = {0, 0, 1280, 720,   320, 0, 1280, 1000};
        int c[8] = {0, 0, 640, 720,      640, 0, 640, 720};
        begin(d, 1); multi(v, c, 2, 1); end();
        expect(d, 0, 0, 1280, 720, 1);
        sdg_reset_table();
        // vp1 is paired with a scissor that removes its lower part; using sc0 for both would extend to y=1000
        float v2[8] = {100, 100, 1280, 360,   100, 460, 1280, 1000};
        int c2[8] = {100, 100, 1280, 1000,    100, 460, 1280, 360};
        begin(d, 1); multi(v2, c2, 2, 1); end();
        expect(d, 100, 100, 1280, 720, 1);
        sdg_reset_table();
        // a disjoint pair contributes nothing
        float v3[8] = {0, 0, 1280, 720,   0, 1000, 100, 100};
        int c3[8] = {0, 0, 1280, 720,     1500, 1400, 100, 100};
        begin(d, 1); multi(v3, c3, 2, 1); end();
        expect(d, 0, 0, 1280, 720, 1);
        break;
    }
    case 5:
        begin(d, 1); draw1(0, 0, 1280, 720); draw1(0, 0, 1920, 1584); end();
        expect(nil, 0, 0, 0, 0, 0);
        sdg_reset_table();
        // the HUD in a later pass of the same depth texture also widens the union
        scene(d, 0, 0, 1280, 720);
        scene(d, 0, 0, 1920, 1584);
        expect(nil, 0, 0, 0, 0, 0);
        break;
    case 6: {
        RegionTex *small = tex(640, 360, MTLPixelFormatDepth32Float);
        RegionTex *big = tex(1280, 720, MTLPixelFormatDepth32Float);
        scene(d, 0, 0, 1280, 720);
        scene(small, 0, 0, 640, 360);
        expect(small, 0, 0, 640, 360, 0);
        sdg_reset_table();
        scene(small, 0, 0, 640, 360);
        scene(d, 0, 0, 1280, 720);
        expect(small, 0, 0, 640, 360, 0);
        sdg_reset_table();
        // within the same tier the larger one still wins
        scene(small, 0, 0, 640, 360);
        scene(big, 0, 0, 1280, 720);
        expect(big, 0, 0, 1280, 720, 0);
        break;
    }
    case 7: {
        g_track = 1; g_diag = 0;
        begin(d, 1);
        draw1(0, 0, 1280, 720);
        int locks = g_locks;
        struct Pipeline dyn = {.nviewport = 1};
        for (int i = 0; i < 10; i++) vk_stereo_draw_geom(&S, &dyn, 1);
        CHECK(g_locks == locks);
        S.sc[0] = rect(0, 0, 640, 360);   // a narrower draw inside the existing union changes nothing
        vk_stereo_draw_geom(&S, &dyn, 1);
        CHECK(g_locks == locks);
        end();
        CHECK(g_sdg_geo[0].known && g_sdg_geo[0].region_state == 1);
        CHECK(g_sdg_geo[0].nvp == 0 && g_sdg_geo[0].nsc == 0 && g_sdg_geo[0].ncolors == 0);
        expect(d, 0, 0, 1280, 720, 1);
        sdg_reset_table();

        // no geometry (native NVN, or an external pass recorded without it)
        uint32_t cf = MTLPixelFormatRGBA8Unorm;
        mtl_stereo_ext_pass_begin((__bridge void *)d, 0, 0, 1, MTLLoadActionClear, 1.0, 0, 1, &cf);
        mtl_stereo_ext_draw(1, MTLCompareFunctionLess, 1);
        mtl_stereo_ext_pass_end();
        expect(nil, 0, 0, 0, 0, 0);
        sdg_reset_table();
        begin(d, 1); mtl_stereo_ext_draw(1, MTLCompareFunctionLess, 1); end();
        expect(nil, 0, 0, 0, 0, 0);
        sdg_reset_table();

        // tracking off: nothing recorded
        g_track = 0;
        begin(d, 1);
        CHECK(S.sreg.active == 0);
        draw1(0, 0, 1280, 720);
        end();
        CHECK(g_sdg_n == 0);
        g_track = 1;

        // diagnostics still record the distinct lists
        g_diag = 1;
        scene(d, 0, 0, 1280, 720);
        CHECK(g_sdg_geo[0].nvp == 1 && g_sdg_geo[0].nsc == 1 && g_sdg_geo[0].ncolors == 1);
        expect(d, 0, 0, 1280, 720, 1);
        break;
    }
    case 8:
        scene(d, 0, 0, 224, 126);
        expect(nil, 0, 0, 0, 0, 0);
        sdg_reset_table();
        scene(d, 0, 0, 256, 144);
        expect(d, 0, 0, 256, 144, 1);
        break;
    case 9: {
        scene(d, 320, 180, 1280, 720);
        expect(d, 320, 180, 1280, 720, 1);
        sdg_reset_table();
        begin(d, 1); draw(320, 900, 1280, -720, 0, 0, 1920, 1584); end();
        expect(d, 320, 180, 1280, 720, 1);
        sdg_reset_table();
        // static pipeline state
        begin(d, 1);
        MTLViewport mv = {320, 900, 1280, -720, 0, 1};
        VkRect2D mr = rect(320, 180, 1280, 720);
        struct Pipeline sp = {.nviewport = 1, .vp = &mv, .sc = &mr};
        mtl_stereo_ext_draw(1, MTLCompareFunctionLess, 1);
        vk_stereo_draw_geom(&S, &sp, 1);
        end();
        expect(d, 320, 180, 1280, 720, 1);
        break;
    }
    case 10:
        g_diag = 1;
        begin(d, 1);
        for (int i = 11; i >= 0; i--) {
            // 12 horizontal strips; the first is the rightmost and the last the leftmost
            draw1(100 + i * 100, 50, 100, 675);
        }
        end();
        CHECK(g_sdg_geo[0].vp_more > 0);
        expect(d, 100, 50, 1200, 675, 1);
        break;
    case 11: {
        scene(d, 0, 0, 1280, 720);
        expect(d, 0, 0, 1280, 720, 1);
        test_snapshot(d);
        CHECK(g_allocs == 1 && g_snap.width == 1280 && g_snap.height == 720);
        CHECK(g_copy_origin.x == 0 && g_copy_origin.y == 0 && g_copy_size.width == 1280 && g_copy_size.height == 720);
        id first = g_snap;
        sdg_reset_table();
        scene(d, 0, 0, 1280, 720);
        expect(d, 0, 0, 1280, 720, 1);
        test_snapshot(d);
        CHECK(g_allocs == 1 && g_snap == first);
        sdg_reset_table();
        scene(d, 320, 180, 960, 540);
        expect(d, 320, 180, 960, 540, 1);
        test_snapshot(d);
        CHECK(g_allocs == 2 && g_snap.width == 960 && g_snap.height == 540);
        CHECK(g_copy_origin.x == 320 && g_copy_origin.y == 180 && g_copy_size.width == 960 && g_copy_size.height == 540);
        sdg_reset_table();
        scene(d, 0, 0, 1280, 720);
        expect(d, 0, 0, 1280, 720, 1);
        test_snapshot(d);
        CHECK(g_allocs == 3 && g_snap.width == 1280 && g_snap.height == 720);
        break;
    }
    case 12: {
        RegionTex *full = tex(1920, 1080, MTLPixelFormatDepth32Float);
        RegionTex *match = tex(1280, 720, MTLPixelFormatDepth32Float);
        // equal-size crop: the presented crop decides, whatever region was recorded
        scene(full, 320, 180, 640, 360);
        crop[0] = 160; crop[1] = 90;
        expect(full, 160, 90, 1280, 720, 0);
        test_snapshot(full);
        CHECK(g_copy_origin.x == 160 && g_copy_origin.y == 90 && g_copy_size.width == 1280 && g_copy_size.height == 720);
        sdg_reset_table();
        // exact aspect, different size: whole texture
        scene(match, 0, 0, 640, 360);
        expect(match, 0, 0, 1280, 720, 0);
        sdg_reset_table();
        // native path without geometry
        uint32_t cf = MTLPixelFormatRGBA8Unorm;
        mtl_stereo_ext_pass_begin((__bridge void *)full, 0, 0, 1, MTLLoadActionClear, 1.0, 0, 1, &cf);
        mtl_stereo_ext_draw(1, MTLCompareFunctionLess, 1);
        mtl_stereo_ext_pass_end();
        crop[0] = 0; crop[1] = 0;
        expect(full, 0, 0, 1280, 720, 0);
        g_diag = 1;
        expect(full, 0, 0, 1280, 720, 0);
        CHECK(strstr(g_log, "[stereo-picker] picked depth") != NULL);
        CHECK(strstr(g_log, "viewport fallback") == NULL);
        sdg_reset_table();
        // cleared after drawing: still rejected
        scene(d, 0, 0, 1280, 720);
        mtl_stereo_ext_depth_clear((__bridge void *)d, 0, 0, 1.0);
        expect(nil, 0, 0, 0, 0, 0);
        break;
    }
    default: return 2;
    }
    sdg_reset_table();
    printf("ok\n");
} return 0; }
'''


SNAPSHOT_FAKES = r'''
static int g_allocs;
static RegionTex *g_snap;
static MTLOrigin g_copy_origin;
static MTLSize g_copy_size;
#define SDEPTH_RING 3

@interface SnapFake : NSObject
@end
@implementation SnapFake
- (id)newTextureWithDescriptor:(MTLTextureDescriptor *)td {
    g_allocs++;
    RegionTex *t = [RegionTex new];
    t.width = td.width; t.height = td.height; t.pixelFormat = td.pixelFormat;
    return t;
}
- (void)reset {}
- (void)beginCommandBufferWithAllocator:(id)a {}
- (id)computeCommandEncoder { return self; }
- (void)barrierAfterQueueStages:(MTLStages)a beforeStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)v {}
- (void)barrierAfterStages:(MTLStages)a beforeQueueStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)v {}
- (void)copyFromTexture:(id)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl sourceOrigin:(MTLOrigin)o sourceSize:(MTLSize)z
              toTexture:(id)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl destinationOrigin:(MTLOrigin)dorig {
    g_copy_origin = o; g_copy_size = z; g_snap = d;
}
- (void)endEncoding {}
@end
static id g_sdepth_tex[SDEPTH_RING], g_sdepth_old[SDEPTH_RING], g_sdepth_ext_pin[SDEPTH_RING], g_sdepth_alloc[SDEPTH_RING], g_sdepth_cb[SDEPTH_RING];
static id g_dev;
static void snap_res_add(id o) {}
static void snap_res_remove_many(NSArray *o) {}
static void dm_stereo_release_depth(uint64_t t) {}
static MTL4VisibilityOptions resource_vis(void) { return MTL4VisibilityOptionDevice; }

static id<MTLTexture> run_snapshot(id<MTLTexture> dsrc, id<MTLTexture> src, const int crop[4], const stereo_region *region) {
    int k = 0; uint64_t ext_ev_val = 0, tok = 1;
    if (!g_dev) {
        g_dev = [SnapFake new];
        g_sdepth_alloc[0] = [SnapFake new];
        g_sdepth_cb[0] = [SnapFake new];
    }
@SNAPSHOT_BODY@
    return g_sdepth_tex[k];
}
'''


class VkStereoRegionFallbackTests(unittest.TestCase):
    # Vulkan depth whose full texture does not match the presented aspect, but whose rendered region does.

    def run_case(self, n):
        exe = type(self)._exe
        r = subprocess.run([str(exe), str(n)], capture_output=True, text=True, check=False)
        self.assertEqual(r.returncode, 0, f'case {n} failed:\n{r.stdout}\n{r.stderr}')
        self.assertEqual(r.stdout.strip(), 'ok')

    @classmethod
    def setUpClass(cls):
        text = NVN_MTL_M.read_text()
        vk = HLE_VK_M.read_text()
        sdg_start = text.index('typedef struct {\n    uint64_t pass; const void *depth; void *depth_ref;')
        sdg_pass = text[sdg_start:text.index('} sdg_pass;', sdg_start) + len('} sdg_pass;')]
        metal = [
            'static void sdg_reset_table(',
            'void mtl_stereo_ext_pass_begin(',
            'void mtl_stereo_ext_draw(',
            'void mtl_stereo_ext_pass_end(',
            'void mtl_stereo_ext_depth_clear(',
            'static const void *sdg_root_ptr(',
            'void mtl_stereo_ext_pass_area(',
            'void mtl_stereo_ext_pass_region(',
            'void mtl_stereo_ext_draw_geom(',
            'static int stereo_depth_fmt_ok(',
            'static int stereo_fallback_region(',
            'static id<MTLTexture> stereo_pick_depth(',
            'static void stereo_depth_copy_rect(',
        ]
        parts = []
        for sig in metal:
            if sig.startswith('static int stereo_fallback_region('):
                parts.append(extract_block(text, 'typedef struct { int fallback; unsigned long x, y, w, h; } stereo_region;', 'stereo_region;   // fallback: copy exactly this region of the depth texture'))
            f = extract_fn(text, sig)
            if sig == 'void mtl_stereo_ext_pass_region(':
                f = f.replace('if (!stereo_track_on()) return;', 'if (!stereo_track_on()) return;\n    extern_push_count();', 1)
                f = 'static void extern_push_count(void);\n' + f
            parts.append(f)
        vk_parts = [extract_fn(vk, sig) for sig in (
            'static void vk_stereo_region_flush(',
            'static const void *vk_stereo_root(',
            'static void vk_stereo_pass_area(',
            'static void vk_stereo_region_accum(',
            'static void vk_stereo_draw_geom(',
        )]
        field_start = vk.index('    struct vk_stereo_region {')
        field = vk[field_start:vk.index('} sreg;', field_start) + len('} sreg;')]

        snap = extract_fn(text, 'static id<MTLTexture> stereo_depth_snapshot(')
        a = snap.index('    unsigned long cx = 0, cy = 0, cw = 0, ch = 0;')
        b = snap.index('    [ce endEncoding];') + len('    [ce endEncoding];')
        body = snap[a:b]
        body = body.replace('id<MTLTexture>', 'RegionTex *')
        for proto in ('id<MTL4CommandBuffer>', 'id<MTL4ComputeCommandEncoder>'):
            body = body.replace(proto, 'id')
        snapshot = SNAPSHOT_FAKES.replace('@SNAPSHOT_BODY@', body)

        src = (REGION_HARNESS
               .replace('@SDG_PASS@', sdg_pass)
               .replace('@SDG_GEOM_TYPES@', extract_block(text, '#define SDG_GEOM_MAX 8', 'static sdg_geom g_sdg_geo[SDG_MAX];'))
               .replace('@METAL_FUNCS@', 'static int g_pushes;\nstatic void extern_push_count(void) { g_pushes++; }\n' + '\n'.join(parts))
               .replace('@VK_REGION_FIELD@', field)
               .replace('@VK_FUNCS@', '\n'.join(vk_parts))
               .replace('@SNAPSHOT_PART@', snapshot))
        cls._tmp = tempfile.TemporaryDirectory()
        path = Path(cls._tmp.name)
        (path / 'region.m').write_text(src)
        cls._exe = path / 'region'
        cc = subprocess.run(
            ['xcrun', 'clang', '-fobjc-arc', '-framework', 'Foundation', '-framework', 'Metal',
             str(path / 'region.m'), '-o', str(cls._exe)],
            capture_output=True, text=True, check=False)
        if cc.returncode:
            cls._tmp.cleanup()
            raise AssertionError(f'clang failed:\n{cc.stderr}')

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()
    def test_01_galaxy_copies_rendered_region(self):
        self.run_case(1)

    def test_02_offset_region_keeps_offset(self):
        self.run_case(2)

    def test_03_guard_band_render_area_and_texture_clipping(self):
        self.run_case(3)

    def test_04_viewports_pair_with_scissors_by_index(self):
        self.run_case(4)

    def test_05_full_size_depth_writing_hud_rejects(self):
        self.run_case(5)

    def test_06_full_texture_match_beats_larger_fallback(self):
        self.run_case(6)

    def test_07_tracking_without_diagnostics_records_geometry(self):
        self.run_case(7)

    def test_08_small_region_is_rejected(self):
        self.run_case(8)

    def test_09_negative_height_viewport_and_static_state(self):
        self.run_case(9)

    def test_10_more_than_eight_viewports(self):
        self.run_case(10)

    def test_11_dynamic_region_reallocates_snapshot(self):
        self.run_case(11)

    def test_12_existing_full_texture_and_equal_size_crop_unchanged(self):
        self.run_case(12)

    def test_region_wiring_is_visionos_only(self):
        vk = HLE_VK_M.read_text()
        mt = NVN_MTL_M.read_text()
        hd = NVN_MTL_H.read_text()
        end = extract_fn(vk, 'static void end_rp(')
        self.assertLess(end.index('if (!final || !d) return;'), end.index('vk_stereo_region_flush(s)'))
        self.assertLess(end.index('vk_stereo_region_flush(s)'), end.index('mtl_stereo_ext_pass_end()'))
        for sig in ('static void vk_stereo_region_accum(', 'static void vk_stereo_draw_geom('):
            body = extract_fn(vk, sig)
            self.assertNotIn('os_unfair_lock', body)
            self.assertNotIn('mtl_stereo_ext_pass_region(', body)
        present = extract_fn(mt, 'void stereo_diag_present(')
        self.assertLess(present.index('stereo_pick_depth(src, crop, &rev_z, &region)'), present.index('sdg_reset_table();', present.index('stereo_pick_depth(')))
        self.assertIn('stereo_depth_snapshot(early ? early : dsrc, &dev, &dtok, src, crop, &region,', present)
        for name, text in (('hle_vk.m', vk),) + tuple((p.name, p.read_text()) for p in NVN_STEREO_SOURCES + (REPO / 'dm/gfx/nvn/nvn_stereo.h',)) + (('nvn_mtl.h', hd),):
            guard = VkStereoDiagColorPassTests.vision_lines(text)
            if name == 'nvn_stereo.m':
                self.assertRegex(text, r'mtl_stereo_ext_pass_region|vk_stereo_region|stereo_fallback_region|stereo_region')
            for lineno, line in enumerate(text.splitlines(), 1):
                if re.search(r'mtl_stereo_ext_pass_region|vk_stereo_region|stereo_fallback_region|stereo_region', line) and lineno in guard:
                    self.assertTrue(guard[lineno], f'{name}:{lineno} uses stereo region tracking outside visionOS: {line}')


ENGINE_BRIDGE = REPO / 'dm/ios/Sources/Vision/EngineBridge.swift'
CURVED_SCREEN = REPO / 'dm/ios/Sources/Vision/CurvedScreen.swift'


def _definition(text, sig):
    i = text.index('\n' + sig)
    while text[i + 1:text.index('\n', i + 1)].rstrip().endswith(';'):
        i = text.index('\n' + sig, i + 1)
    return text[i + 1:text.index('\n}\n', i) + 3]


class VkStereoTraceDiagTests(unittest.TestCase):
    """DM_STEREO_DIAG=1 trace build: snapshot depth statistics, per-pass 5x5 probes, full-screen depth writes,
    snapshot path, g_q4 commit errors after 3D->2D, and the curved mirror's drawable queue order. Diagnostic only."""

    vision_lines = staticmethod(VkStereoDiagColorPassTests.vision_lines)

    def test_trace_entry_points_return_unless_diag_is_on(self):
        # Compiled behavioural test: call every trace entry point in nvn_mtl.m with stereo_diag_on() == 0
        # and verify every single one returns immediately with zero probes, draws, logs, or commit options.
        mt = NVN_MTL_M.read_text()
        fns = ''.join(_definition(mt, sig) + '\n' for sig in (
            'static void tr_encode_pass_probe(',
            'void mtl_stereo_diag_pass_probe(',
            'void mtl_stereo_diag_split_probe(',
            'void mtl_stereo_diag_fulldepth_draw(',
            'void mtl_stereo_diag_fulldepth_detail(',
            'static void tr_present_begin(',
            'static void tr_snapshot_encode(',
            'static void tr_present_end(',
            'static void tr_snappath(',
            'static void tr_toggle_released(',
            'static int tr_toggle_watch(',
            'void tr_toggle_present_commit(',
        ))
        harness = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <os/lock.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_diag = 0, g_side_effects = 0;
static int stereo_diag_on(void) { return g_diag; }
#define MLOG(...) do { g_side_effects++; } while (0)
typedef struct { int valid, fallback; unsigned long x, y, w, h; } stereo_region;
typedef struct tr_batch tr_batch;
typedef struct tr_probe {
    uint64_t frame, pass; const void *depth; uint32_t draws, dw_draws;
    int rect_kind; double x0, y0, x1, y1;
    unsigned long tx0, ty0, tx1, ty1, tw, th; uint32_t fmt;
    void *buf_ref, *keep_ref; _Atomic int done; int err;
    int split, load, extra; double clear;
    unsigned long ex, ey, ew, eh; int summary_grid, snapshot_match;
    tr_batch *batch; struct tr_probe *next;
} tr_probe;
struct tr_batch { uint64_t sample, frame; tr_probe **pr; int n; unsigned long rx, ry, rw, rh; tr_batch *next; };
typedef struct { uint64_t pass; uint32_t draw; const void *depth; double x0, y0, x1, y1; int nv, nf; float v[48]; char note[64]; char *detail; } tr_full;
#define TR_ROW 256
#define TR_PROBES 96
#define TR_SPLIT_PROBES 8
#define TR_FULL 64
#define TR_TOGGLE_PRESENTS 120
static os_unfair_lock g_tr_mu = OS_UNFAIR_LOCK_INIT, g_sdg_mu = OS_UNFAIR_LOCK_INIT;
static uint64_t g_tr_frame = 1, g_tr_active = 1, g_tr_last_sample = 0, g_tr_sample_id = 0;
static int g_tr_samples = 0, g_tr_sample_pending = 0, g_tr_prn = 0, g_tr_prcap = 0, g_tr_prdrop = 0, g_tr_fdn = 0, g_tr_fddrop = 0;
static tr_probe **g_tr_pr = NULL;
static tr_batch *g_tr_pending = NULL;
static tr_full g_tr_fd[TR_FULL];
static const void *g_tr_prev_depth = NULL;
static unsigned long g_tr_prev_x, g_tr_prev_y, g_tr_prev_w, g_tr_prev_h;
static _Atomic int g_tr_toggle_left = 10, g_tr_toggle_err = 0, g_tr_toggle_snap = 0, g_tr_tg_present = 0, g_tr_tg_snap = 0, g_tr_tg_err = 0, g_tr_toggle_reported = 0;
static _Atomic uint64_t g_tr_toggle_id = 0;
static os_unfair_lock g_sdepth_ring_mu = OS_UNFAIR_LOCK_INIT;
static uint64_t g_tr_handed_wait = 0;
static int g_tr_handed_n = 0, g_tr_handed_ok = 0;
static uint64_t g_tr_snap_seq = 0; static int g_tr_snap_rev = 0; static id<MTLBuffer> g_tr_snap_buf = nil;
static unsigned long g_tr_snap_w = 0, g_tr_snap_h = 0; static uint32_t g_tr_snap_fmt = 0;
typedef struct { uint64_t pass; const void *depth; uint32_t draws, dw_draws; int load, dw_seen; double clear; } sdg_pass;
static sdg_pass g_sdg[4]; static int g_sdg_cur = 0, g_sdg_n = 0;
static char g_tr_class[64] = "test";
static id<MTLDevice> g_dev = nil;
static id<MTLSharedEvent> g_sdepth_ev = nil;
@protocol FakeFBProto <NSObject>
@property (readonly) NSError *error;
@end
@interface FakeCommitOpts : NSObject
- (void)addFeedbackHandler:(void (^)(id<FakeFBProto>))h;
@end
@implementation FakeCommitOpts - (void)addFeedbackHandler:(void (^)(id<FakeFBProto>))h { (void)h; } @end
@protocol FakeTrCBProto <NSObject>
- (id)computeCommandEncoder;
@end
@interface FakeTrCB : NSObject <FakeTrCBProto> @end
@implementation FakeTrCB - (id)computeCommandEncoder { return nil; } @end
#define MTL4CommitOptions FakeCommitOpts
#define MTL4CommandBuffer FakeTrCBProto
#define MTL4CommitFeedback FakeFBProto
static int tr_probe_encode_one(id cb, id tex, unsigned long x, unsigned long y, unsigned long w, unsigned long h, void **b, void **k, tr_probe *p) { (void)cb;(void)tex;(void)x;(void)y;(void)w;(void)h;(void)b;(void)k;(void)p; g_side_effects++; return 0; }
static void tr_log_snapshot(void) { g_side_effects++; }
static tr_batch *tr_take_ready_locked(void) { g_side_effects++; return NULL; }
static void tr_log_ready(tr_batch *b) { (void)b; g_side_effects++; }
static void tr_clear_frame_locked(void) { g_side_effects++; }
static int tr_want_sample_locked(id dsrc, int portal) { (void)dsrc;(void)portal; g_side_effects++; return 1; }
static void tr_log_frame_locked(id dsrc, const stereo_region *r, const int c[4], id src) { (void)dsrc;(void)r;(void)c;(void)src; g_side_effects++; }
static void tr_probe_free(tr_probe *p) { free(p); }
static void tr_probe_completed(tr_probe *p, int err) { (void)p;(void)err; g_side_effects++; }
static void tr_grid(double x, double y, double w, double h, unsigned long tw, unsigned long th, unsigned long xs[5], unsigned long ys[5]) { (void)x;(void)y;(void)w;(void)h;(void)tw;(void)th;(void)xs;(void)ys; }
static MTLBlitOption tr_blit_opt(MTLPixelFormat f) { (void)f; return MTLBlitOptionNone; }
static float tr_decode(const void *p, uint32_t fmt) { (void)p;(void)fmt; return 0.0f; }
static void tr_stats_line(uint64_t sample, const char *which, float *v, size_t n, int reversed, int portal) { (void)sample;(void)which;(void)v;(void)n;(void)reversed;(void)portal; g_side_effects++; }
static void tr_log_values(const char *what, uint64_t sample, uint64_t pass, uint32_t draws, uint32_t dwd, const char *rect, id<MTLBuffer> buf, MTLPixelFormat fmt, const unsigned long *xs, const unsigned long *ys) { (void)what;(void)sample;(void)pass;(void)draws;(void)dwd;(void)rect;(void)buf;(void)fmt;(void)xs;(void)ys; g_side_effects++; }
static void tr_retire_locked(tr_probe *p) { (void)p; g_side_effects++; }
static void tr_toggle_feedback(const char *w, NSError *e) { (void)w;(void)e; g_side_effects++; }
static void stereo_depth_copy_rect(unsigned long dw, unsigned long dh, unsigned long sw, unsigned long sh, const int c[4], const stereo_region *r, unsigned long *x, unsigned long *y, unsigned long *w, unsigned long *h) { (void)dw;(void)dh;(void)sw;(void)sh;(void)c;(void)r; *x=0;*y=0;*w=1;*h=1; }
static void snap_res_add_many(__unsafe_unretained id<MTLAllocation> const *a, int n) { (void)a;(void)n; }
static void snap_res_remove_many(NSArray *a) { (void)a; }
static int resource_vis(void) { return 0; }
static const char *sdg_fmt_s(uint32_t f, char *b, size_t n) { (void)f; snprintf(b, n, "fmt"); return b; }
static void *g_q4 = NULL;
""" + fns + r"""
int main(void) { @autoreleasepool {
    g_diag = 0;
    stereo_region reg = {1, 0, 0, 1280, 720};
    int crop[4] = {0, 0, 1280, 720};
    float v[8] = {0};
    FakeCommitOpts *o = [FakeCommitOpts new];
    mtl_stereo_diag_pass_probe((void *)0x1, (void *)0x2, 1, 0, 0, 1280, 720);
    mtl_stereo_diag_split_probe((void *)0x1, (void *)0x2, 1, 0, 0, 1280, 720);
    mtl_stereo_diag_fulldepth_draw(0, 0, 1280, 720, 1, 4, v, "note");
    mtl_stereo_diag_fulldepth_detail("detail");
    tr_present_begin(nil, &reg, 1, crop, nil, 1);
    tr_snapshot_encode(nil, nil, 1, 1);
    tr_present_end(nil, &reg, crop, nil);
    tr_snappath(1, 1, 1, 0, 0, 1280, 720, &reg, 1);
    tr_toggle_released();
    int watch_off = tr_toggle_watch();
    id opts_off = tr_toggle_snap_options();
    tr_toggle_present_commit(o);
    g_diag = 1;
    int watch_on = tr_toggle_watch();
    printf("side_effects=%d prn=%d fdn=%d watch_off=%d opts_off_nil=%d watch_on=%d\n",
           g_side_effects, g_tr_prn, g_tr_fdn, watch_off, opts_off == nil, watch_on);
    return 0;
} }
"""
        with tempfile.TemporaryDirectory() as td:
            out = VkStereoReviewFixTests()._clang(td, 'tr_gate', harness).strip()
        self.assertEqual(out, 'side_effects=0 prn=0 fdn=0 watch_off=0 opts_off_nil=1 watch_on=1')

    def test_trace_call_sites_are_diag_gated(self):
        # Compiled behavioural test: extract the opening gate statement of each Vulkan trace helper
        # and verify it returns immediately when mtl_stereo_diag_enabled() == 0.
        vk = HLE_VK_M.read_text()
        guard_pre = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
static int g_diag = 0, g_calls = 0;
static int mtl_stereo_diag_enabled(void) { return g_diag; }
static void die_if_reached(void) { g_calls++; }
"""
        for name, sig, ret_expr in [
            ('vk_stereo_trace_fulldepth', 'static void vk_stereo_trace_fulldepth(', ''),
            ('vk_stereo_cpass_constants', 'static void vk_stereo_cpass_constants(', ''),
            ('tr_vk_draw_detail', 'static char *tr_vk_draw_detail(', 'NULL'),
        ]:
            fn_src = _definition(vk, sig)
            body = fn_src[fn_src.index('{') + 1:]
            first_stmt = [l.strip() for l in body.splitlines() if l.strip()][0]
            c_ret = 'void *' if ret_expr else 'void '
            ret_tail = ' return NULL;' if ret_expr else ''
            c_src = (
                '#import <Foundation/Foundation.h>\n'
                + guard_pre
                + '@interface FakeDA : NSObject @property (strong) id texture; @end @implementation FakeDA @end\n'
                + '@interface FakeRPD : NSObject @property (strong) FakeDA *depthAttachment; @end @implementation FakeRPD @end\n'
                + 'typedef struct { __unsafe_unretained FakeRPD *rpd; void *pipe; } rs_t;\n'
                + f'static {c_ret}run_{name}(rs_t *s, void *p, void *out) {{ '
                + f'(void)s;(void)p;(void)out; {first_stmt} die_if_reached();{ret_tail} }}\n'
                + 'int main(void) { @autoreleasepool { FakeDA *da = [FakeDA new]; da.texture = [NSObject new]; FakeRPD *rpd = [FakeRPD new]; rpd.depthAttachment = da; rs_t s = {rpd, (void *)1}; '
                + f'run_{name}(&s, (void *)1, (void *)1); printf("%d\\n", g_calls); }} return 0; }}\n'
            )
            with tempfile.TemporaryDirectory() as td:
                sf = Path(td) / f'{name}.m'
                bf = Path(td) / name
                sf.write_text(c_src)
                cc = subprocess.run(['xcrun', 'clang', '-fobjc-arc', '-framework', 'Foundation', str(sf), '-o', str(bf)], capture_output=True, text=True)
                self.assertEqual(cc.returncode, 0, f'{name} failed to compile:\n{cc.stderr}\n{c_src}')
                out = subprocess.run([str(bf)], capture_output=True, text=True, check=True).stdout.strip()
                self.assertEqual(out, '0', f'{name} did not return early when mtl_stereo_diag_enabled()==0')

    def test_trace_is_visionos_only(self):
        for path in (NVN_MTL_M, HLE_VK_M, NVN_MTL_H):
            text = path.read_text()
            guard = self.vision_lines(text)
            hits = 0
            for lineno, line in enumerate(text.splitlines(), 1):
                if re.search(r'\btr_[a-z_]+\(|\bg_tr_|mtl_stereo_diag_pass_probe|mtl_stereo_diag_fulldepth_draw|vk_stereo_trace_fulldepth', line):
                    hits += 1
                    self.assertTrue(guard.get(lineno, False), f'{path.name}:{lineno} trace code outside TARGET_OS_VISION: {line}')
            self.assertGreater(hits, 0, path.name)
        present = (REPO / 'dm/gfx/nvn/nvn_present.m').read_text()
        guard = self.vision_lines(present)
        seen = 0
        for lineno, line in enumerate(present.splitlines(), 1):
            if re.search(r'stereo_color_acquire\(|stereo_color_copy_on_cb\(|stereo_mirror_publish\(|stereo_diag_present\(|sdepth_tok_cleanup|scolor_tok_cleanup', line):
                seen += 1
                self.assertTrue(guard.get(lineno, False), f'nvn_present.m:{lineno} stereo present code outside TARGET_OS_VISION: {line}')
        self.assertGreater(seen, 0, 'nvn_present.m')
        stereo = (REPO / 'dm/gfx/nvn/nvn_stereo.m').read_text()
        self.assertIn('void stereo_diag_present(', stereo)

    def test_trace_does_not_change_the_snapshot_waits_or_release(self):
        # Compiled behavioural check: run real stereo_depth_snapshot with diag=0 vs diag=1
        # on both immediate and deferred paths and verify identical wait/commit/signal sequences.
        out_off = VkStereoReviewFixTests._run_snapshot_harness(diag=0)
        out_on = VkStereoReviewFixTests._run_snapshot_harness(diag=1)
        self.assertEqual(out_off, out_on)

    def test_portal_depth_cpu_formula_matches_swift(self):
        swift = ENGINE_BRIDGE.read_text()
        m = re.search(r'static inline float portal_depth\(float rawD, uint reversedZ\) \{\n(.*?)\n    \}', swift, re.S)
        self.assertIsNotNone(m)
        sw_lines = [l.split('//')[0].strip() for l in m.group(1).splitlines() if l.strip() and not l.strip().startswith('//')]
        self.assertEqual(len(sw_lines), 3, sw_lines)
        c = _definition(NVN_MTL_M.read_text(), 'static float tr_portal_depth(')
        self.assertIn('saturate(reversedZ ? (1.0 - rawD) : rawD)', sw_lines[0])
        self.assertIn('reversedZ ? (1.0f - rawD) : rawD', c)
        self.assertIn('z_ndc < 0.0f ? 0.0f : z_ndc > 1.0f ? 1.0f : z_ndc', c)   # saturate
        self.assertRegex(sw_lines[1], r'1\.0 / max\(1\.0 - z_ndc \* 0\.999, 0\.001\)')
        self.assertRegex(c, r'den = 1\.0f - z_ndc \* 0\.999f; den = den > 0\.001f \? den : 0\.001f;')
        self.assertRegex(c, r'z_view = 1\.0f / den;')
        self.assertRegex(sw_lines[2], r'clamp\(\(z_view - 1\.0\) / \(z_view \+ 14\.0\), 0\.0, 1\.0\)')
        self.assertRegex(c, r'r = \(z_view - 1\.0f\) / \(z_view \+ 14\.0f\);')
        self.assertIn('r < 0.0f ? 0.0f : r > 1.0f ? 1.0f : r', c)
        num = lambda t: sorted(float(x) for x in re.findall(r'(?<![\w.])(\d+\.\d+|\d+)f?(?![\w])', t))
        sw_nums = num('\n'.join(sw_lines))
        self.assertEqual(sw_nums, sorted([1.0, 1.0, 1.0, 0.999, 0.001, 1.0, 14.0, 0.0, 1.0]))
        # the C version writes saturate and clamp out as comparisons against 0 and 1, so compare the constants that shape the curve
        c_nums = num('\n'.join(l.split('//')[0] for l in c.splitlines()[1:]))
        for k in (0.999, 0.001, 14.0):
            self.assertEqual(sw_nums.count(k), 1)
            self.assertGreaterEqual(c_nums.count(k), 1, k)   # max() is written as a compare and an assignment
        self.assertTrue(set(c_nums) <= {0.0, 1.0, 0.999, 0.001, 14.0}, c_nums)

    def test_curved_diag_swift_is_behind_the_env_flag(self):
        eb = ENGINE_BRIDGE.read_text()
        cs = CURVED_SCREEN.read_text()
        self.assertIn('static let on = ProcessInfo.processInfo.environment["DM_STEREO_DIAG"] == "1"', eb)
        for sig in ('static func event(', 'static func detail(', 'static func stereoTeardown('):
            body = eb[eb.index(sig):]
            self.assertIn('guard on else { return }', body[:200], sig)
        calls = [l for t in (eb, cs) for l in t.splitlines() if 'CurvedDiag.' in l]
        self.assertGreaterEqual(len(calls), 6)
        self.assertIn('CurvedDiag.stereoTeardown(', eb)
        self.assertIn('CurvedDiag.detail("swap 2D before', cs)


TRACE2_COMMON = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdarg.h>
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #c); exit(1); } } while (0)
'''

class VkStereoTrace2Tests(unittest.TestCase):
    """Second diagnostic trace: deferred probe results, decoded vertex attributes and curved-screen diagnostics."""

    @classmethod
    def compile_and_run(cls, src):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / 't.m').write_text(src)
            cc = subprocess.run(['xcrun', 'clang', '-fobjc-arc', '-framework', 'Foundation', '-framework', 'Metal',
                                 '-I', str(REPO / 'dm/third_party/vulkan-headers/include'), str(p / 't.m'), '-o', str(p / 't')],
                                capture_output=True, text=True, check=False)
            if cc.returncode:
                raise AssertionError(f'clang failed:\n{cc.stderr}')
            r = subprocess.run([str(p / 't')], capture_output=True, text=True, check=False)
            if r.returncode:
                raise AssertionError(f'harness failed:\n{r.stdout}\n{r.stderr}')
            return r.stdout

    def test_vertex_attribute_decoder(self):
        vk = HLE_VK_M.read_text()
        a = vk.index('// BEGIN TR vertex decode')
        b = vk.index('// END TR vertex decode')
        src = TRACE2_COMMON + '#include <vulkan/vulkan_core.h>\n' + vk[a:b] + r'''
static void put(uint8_t *buf, size_t at, const void *v, size_t n) { memcpy(buf + at, v, n); }
static void near(double a, double b) { CHECK(fabs(a - b) < 1e-6); }
int main(void) {
    // Three vertex records. Binding 0 holds unused data; position is in binding 1, at offset 4, stride 32.
    uint8_t raw[8 + 3 * 32]; memset(raw, 0x5a, sizeof raw);
    tr_vbytes vb = {raw, sizeof raw};
    tr_vattr attrs[2] = {
        {3, 0, 0, VK_FORMAT_R32G32_SFLOAT, 8, 0},
        {1, 1, 4, VK_FORMAT_R32G32_SFLOAT, 32, 0},
    };
    CHECK(tr_vposition(attrs, 2, 1) == 1);
    CHECK(tr_vposition(attrs, 2, -1) == 1);
    attrs[0].location = 0;
    CHECK(tr_vposition(attrs, 2, 1) == 1);   // shader-named position wins over the lowest location
    uint32_t ff[3] = {VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT};
    uint32_t hf[3] = {VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16B16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT};
    tr_vresult r;
    for (int mode = 0; mode < 6; mode++) {
        tr_vattr a = attrs[1];
        a.format = mode < 3 ? ff[mode] : hf[mode - 3];
        int n = mode % 3 + 2;
        for (int v = 0; v < 3; v++) for (int c = 0; c < n; c++) {
            float f = (float)(10 * v + c) + 0.5f;
            size_t at = 8 + v * 32 + 4;
            if (mode < 3) put(raw, at + c * 4, &f, 4);
            else { _Float16 h = (_Float16)f; put(raw, at + c * 2, &h, 2); }
        }
        tr_vdraw d = {0, 2, 1, 0, 0, 0, 0, 0};
        tr_vbytes none = {0};
        tr_vdecode_draw(&a, vb, 8, none, &d, &r);
        CHECK(r.n == 2 && r.comps == n && !r.note[0]);
        CHECK(r.min_index == 1 && r.max_index == 2);
        for (int k = 0; k < 2; k++) {
            CHECK(r.v[k].index == (uint64_t)(k + 1));
            CHECK(r.v[k].at == (uint64_t)(8 + (k + 1) * 32 + 4));
            for (int c = 0; c < n; c++) near(r.v[k].v[c], 10 * (k + 1) + c + 0.5);
        }

        // indexed 16-bit with a negative vertex offset; indices before first must not be read
        uint16_t i16[6] = {99, 4, 2, 3, 0xffff, 2};
        tr_vbytes ib16 = {(const uint8_t *)i16, sizeof i16};
        tr_vdraw di = {1, 4, 1, 0, -2, 2, 0, 1};
        tr_vdecode_draw(&a, vb, 8, ib16, &di, &r);
        CHECK(r.n == 3 && r.restarts == 1 && !r.note[0]);
        CHECK(r.v[0].raw == 4 && r.v[0].index == 2 && r.v[1].index == 0 && r.v[2].index == 1);
        CHECK(r.min_index == 0 && r.max_index == 2);
        near(r.v[0].v[0], 20.5); near(r.v[1].v[n - 1], n - 1 + 0.5);

        // indexed 32-bit at a nonzero index-buffer offset
        uint32_t i32[3] = {77, 1, 0};
        tr_vbytes ib32 = {(const uint8_t *)i32, sizeof i32};
        tr_vdraw d32 = {1, 2, 0, 0, 2, 4, 4, 0};
        tr_vdecode_draw(&a, vb, 8, ib32, &d32, &r);
        CHECK(r.n == 0 && strstr(r.note, "out of bounds"));
        d32.base = 1;
        tr_vdecode_draw(&a, vb, 8, ib32, &d32, &r);
        CHECK(r.n == 2 && r.v[0].index == 2 && r.v[1].index == 1 && !r.note[0]);

        d32.count = 3;
        tr_vdecode_draw(&a, vb, 8, ib32, &d32, &r);
        CHECK(r.n == 0 && strstr(r.note, "index range"));
        d32.count = 1; d32.base = -2;
        tr_vdecode_draw(&a, vb, 8, ib32, &d32, &r);
        CHECK(r.n == 0 && strstr(r.note, "negative"));
    }
    near(tr_vhalf(0xbc00), -1.0); near(tr_vhalf(0x0001), ldexp(1.0, -24));
    near(tr_vhalf(0x7bff), 65504.0); CHECK(isinf(tr_vhalf(0x7c00)));
    int16_t sn[2] = {-32768, 32767}; double out[4]; uint64_t at = 0;
    tr_vattr sa = {0, 0, 0, VK_FORMAT_R16G16_SNORM, 0, 0};
    tr_vbytes sb = {(const uint8_t *)sn, sizeof sn};
    CHECK(tr_vdecode_attr(sb, 0, &sa, 9, out, &at)); near(out[0], -1); near(out[1], 1);
    tr_vattr bad = attrs[1]; bad.format = VK_FORMAT_UNDEFINED;
    CHECK(!tr_vdecode_attr(vb, 0, &bad, 0, out, &at));
    puts("ok");
    return 0;
}
'''
        self.assertEqual(self.compile_and_run(src).strip(), 'ok')

    def test_pending_probes_are_logged_when_gpu_completes(self):
        mt = NVN_MTL_M.read_text()
        s = mt.index('#define TR_ROW 256')
        e = mt.index('static float tr_portal_depth(')
        state = mt[s:e]
        types = next(l for l in mt.splitlines() if l.startswith('typedef struct { int fallback;'))
        a = mt.index('typedef struct { float min, max; int n, distinct256, unique, nonfinite; } tr_summary;')
        b = mt.index('// snapshot path, once per sampled snapshot', a)
        parts = [
            types, state,
            extract_fn(mt, 'static float tr_decode('),
            extract_fn(mt, 'static void tr_grid('),
            extract_fn(mt, 'static void tr_probe_free('),
            extract_fn(mt, 'static void tr_log_values('),
            mt[a:b],
        ]
        prefix = TRACE2_COMMON + r'''
static int g_diag = 1;
static int stereo_diag_on(void) { return g_diag; }
static char g_log[65536];
static void test_log(const char *fmt, ...) {
    size_t l = strlen(g_log); va_list ap; va_start(ap, fmt);
    vsnprintf(g_log + l, sizeof g_log - l - 2, fmt, ap); va_end(ap);
    strcat(g_log, "\n");
}
#define MLOG(...) test_log(__VA_ARGS__)
@interface T2Tex : NSObject
@property NSUInteger width, height;
@end
@implementation T2Tex
@end
@interface T2Buf : NSObject
@property void *contents;
@end
@implementation T2Buf
@end
static const char *sdg_load(int l) { return l == 2 ? "clear" : "load"; }
'''
        joined = '\n'.join(parts).replace('id<MTLTexture>', 'T2Tex *').replace('id<MTLBuffer>', 'T2Buf *')
        helper = r'''
static void stereo_depth_copy_rect(unsigned long dw, unsigned long dh, unsigned long sw, unsigned long sh, const int *crop,
                                   const stereo_region *region, unsigned long *x, unsigned long *y, unsigned long *w, unsigned long *h) {
    (void)dw; (void)dh; (void)sw; (void)sh; (void)crop; (void)region;
    *x = 0; *y = 0; *w = 1280; *h = 720;
}
'''
        joined = joined.replace('static void tr_present_end(', helper + 'static void tr_present_end(', 1)
        main = r'''
static T2Buf *g_bufs[8];
static tr_probe *make_probe(int slot, T2Tex *tex, uint64_t pass, int flat) {
    T2Buf *b = [T2Buf new];
    b.contents = calloc(50, TR_ROW);
    uint8_t *p = b.contents;
    for (int k = 0; k < 50; k++) { float v = flat ? 0.99999f : 0.84f + 0.005f * (float)(k % 25); memcpy(p + k * TR_ROW, &v, 4); }
    g_bufs[slot] = b;
    tr_probe *q = calloc(1, sizeof *q);
    q->buf_ref = (void *)CFBridgingRetain(b);
    q->pass = pass; q->depth = (__bridge const void *)tex;
    q->tw = tex.width; q->th = tex.height; q->fmt = MTLPixelFormatDepth32Float_Stencil8;
    q->x1 = 1280; q->y1 = 720; q->rect_kind = 1; q->load = MTLLoadActionLoad;
    if (!g_tr_pr) { g_tr_pr = calloc(8, sizeof *g_tr_pr); g_tr_prcap = 8; }
    g_tr_pr[g_tr_prn++] = q;
    return q;
}
static int count(const char *s) { int n = 0; for (const char *p = g_log; (p = strstr(p, s)); p += strlen(s)) n++; return n; }
int main(void) { @autoreleasepool {
    T2Tex *tex = [T2Tex new]; tex.width = 1920; tex.height = 1584;
    stereo_region region = {0};
    tr_probe *a = make_probe(0, tex, 37148, 0);
    tr_probe *b = make_probe(1, tex, 37149, 1);
    tr_probe_completed(a, 0);
    g_tr_sample_pending = 1; g_tr_sample_id = 89;
    tr_present_end(tex, &region, NULL, nil);
    CHECK(!strstr(g_log, "skipped"));
    CHECK(count("probe sample=89 ") == 0);   // retained until the whole sample is complete

    // a later unsampled frame must not lose or relabel the pending sample
    g_tr_sample_pending = 0;
    tr_present_end(tex, &region, NULL, nil);
    CHECK(count("probe sample=89 ") == 0);
    tr_probe_completed(b, 0);
    CHECK(count("probe sample=89 after-pass") == 2);
    CHECK(count("pass-depth sample=89") == 2);
    CHECK(strstr(g_log, "pass-depth sample=89 after-pass pass=37148"));
    CHECK(strstr(g_log, "min=0.840000 max=0.960000 distinct256=25"));
    CHECK(strstr(g_log, "depth-boundary sample=89 last_spread_pass=37148"));
    CHECK(strstr(g_log, "first_flat_after=37149"));
    CHECK(!g_tr_pending);

    // a later sample already completed at present is logged once
    g_log[0] = 0;
    tr_probe *c = make_probe(2, tex, 37200, 0);
    tr_probe_completed(c, 0);
    g_tr_sample_pending = 1; g_tr_sample_id = 90;
    tr_present_end(tex, &region, NULL, nil);
    CHECK(count("probe sample=90 after-pass") == 1);

    // a GPU error is reported as an error
    g_log[0] = 0;
    tr_probe *d = make_probe(3, tex, 37300, 0);
    g_tr_sample_pending = 1; g_tr_sample_id = 91;
    tr_present_end(tex, &region, NULL, nil);
    tr_probe_completed(d, 1);
    CHECK(strstr(g_log, "sample=91 after-pass pass=37300: command buffer error"));

    g_log[0] = 0; g_diag = 0;
    tr_present_end(tex, &region, NULL, nil);
    CHECK(!g_log[0]);
    for (int i = 0; i < 8; i++) if (g_bufs[i]) free(g_bufs[i].contents);
    free(g_tr_pr);
    puts("ok");
    return 0;
} }
'''
        self.assertEqual(self.compile_and_run(prefix + joined + main).strip(), 'ok')

    def test_extended_trace_is_gated_and_does_not_split_passes(self):
        # Platform-guard check: extended trace helpers stay inside #if TARGET_OS_VISION.
        vk = HLE_VK_M.read_text()
        guard = VkStereoDiagColorPassTests.vision_lines(vk)
        hits = 0
        for n, line in enumerate(vk.splitlines(), 1):
            if re.search(r'\btr_(?:vk_|vattr|vbytes|vdecode|vdraw|vresult|vformat|vposition|vpipeline|add\b|text)|\btr_diag\b|mtl_stereo_diag_split_probe|mtl_stereo_diag_fulldepth_detail', line):
                hits += 1
                self.assertTrue(guard.get(n, False), f'hle_vk.m:{n} outside TARGET_OS_VISION: {line}')
        self.assertGreater(hits, 0)
        hd = NVN_MTL_H.read_text()
        gh = VkStereoDiagColorPassTests.vision_lines(hd)
        for n, line in enumerate(hd.splitlines(), 1):
            if 'mtl_stereo_diag_split_probe' in line or 'mtl_stereo_diag_fulldepth_detail' in line:
                self.assertTrue(gh.get(n, False), f'{NVN_MTL_H.name}:{n}')

    def test_curved_extended_diagnostics_keep_the_env_gate(self):
        # Compiled Swift behavioural test: extract enum CurvedDiag verbatim from EngineBridge.swift,
        # compile with swiftc, and run with DM_STEREO_DIAG unset (must emit 0 logs) and =1 (must log).
        eb = ENGINE_BRIDGE.read_text()
        start = eb.index('enum CurvedDiag {')
        end = eb.index('final class CurvedTiming:', start)
        diag_src = eb[start:end]
        driver = r"""
import Foundation
import QuartzCore

nonisolated(unsafe) var loggedLines: [String] = []
func vision_log(_ s: String) { loggedLines.append(s) }

final class LowLevelTexture {}
class Entity { let id: UInt64 = 1; var parent: Entity? = nil; var scene: AnyObject? = nil }
struct FakeColor { struct Tex { let resource: AnyObject = NSObject() }; let texture: Tex? = Tex() }
struct UnlitMaterial { let color = FakeColor() }
enum FakeParam { case textureResource(AnyObject); case texture(FakeColor.Tex) }
struct ShaderGraphMaterial { func getParameter(name: String) -> FakeParam? { nil } }
struct FakeModel { let materials: [Any] = [UnlitMaterial()] }
final class ModelEntity: Entity { let model: FakeModel? = FakeModel() }
""" + diag_src + r"""
@main struct Runner {
    @MainActor static func main() {
        let l = LowLevelTexture(), r = LowLevelTexture()
        let p = ModelEntity(), root = Entity()
        let oid = CurvedDiag.objectID(l)
        CurvedDiag.event("direct")
        CurvedDiag.stereoTeardown(left: l, right: r, reason: "test")
        CurvedDiag.detail("swap 2D before test")
        let ms = CurvedDiag.materialState(p, root: root)
        print("LOGS=\(loggedLines.count) OID_EMPTY=\(oid.isEmpty) MS_EMPTY=\(ms.isEmpty)")
        for line in loggedLines { print("LINE: \(line)") }
    }
}
"""
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / 'curved_diag.swift'
            bf = Path(td) / 'curved_diag'
            sf.write_text(driver)
            sc = subprocess.run(['xcrun', 'swiftc', '-parse-as-library', str(sf), '-o', str(bf)], capture_output=True, text=True)
            self.assertEqual(sc.returncode, 0, sc.stderr)
            env_off = {k: v for k, v in os.environ.items() if k != 'DM_STEREO_DIAG'}
            out_off = subprocess.run([str(bf)], env=env_off, capture_output=True, text=True, check=True).stdout.strip()
            self.assertEqual(out_off, 'LOGS=0 OID_EMPTY=true MS_EMPTY=true')
            env_on = dict(env_off, DM_STEREO_DIAG='1')
            out_on = subprocess.run([str(bf)], env=env_on, capture_output=True, text=True, check=True).stdout
            self.assertIn('OID_EMPTY=false MS_EMPTY=false', out_on)
            self.assertIn('since_stereo_teardown=', out_on)
            self.assertIn('swap 2D before test', out_on)




class VkStereoPreWipeTests(unittest.TestCase):
    """Pre-wipe depth capture and the flat-depth window-plane gate."""

    def test_wipe_detection_rule(self):
        text = NVN_MTL_M.read_text()
        fn = extract_fn(text, 'static int stereo_wipe_draw(')
        src = (
            '#include <stdio.h>\n#include <stdint.h>\n'
            'enum { MTLCompareFunctionLess = 1, MTLCompareFunctionAlways = 7 };\n'
            + fn
            + 'int main(void) {\n'
            + 'printf("late %d\\n", stereo_wipe_draw(1, 7, 1, 1, 1.0, 40));\n'
            + 'printf("start-colour %d\\n", stereo_wipe_draw(1, 7, 0, 1, 1.0, 0));\n'
            + 'printf("start-before-scene %d\\n", stereo_wipe_draw(1, 7, 1, 1, 1.0, 0));\n'
            + 'printf("partial %d\\n", stereo_wipe_draw(1, 7, 1, 1, 0.5, 40));\n'
            + 'printf("less %d\\n", stereo_wipe_draw(1, 1, 1, 1, 1.0, 40));\n'
            + 'printf("nodw %d\\n", stereo_wipe_draw(0, 7, 1, 1, 1.0, 40));\n'
            + 'printf("cov95 %d\\n", stereo_wipe_draw(1, 7, 1, 1, 0.95, 3));\n'
            + 'printf("cov94 %d\\n", stereo_wipe_draw(1, 7, 1, 1, 0.94, 3));\n'
            + 'printf("norect %d\\n", stereo_wipe_draw(1, 7, 1, 0, 1.0, 3));\n'
            + 'return 0;\n}\n'
        )
        with tempfile.TemporaryDirectory() as td:
            m = Path(td) / 'w.c'
            b = Path(td) / 'w'
            m.write_text(src)
            cc = subprocess.run(['xcrun', 'clang', str(m), '-o', str(b)], capture_output=True, text=True)
            self.assertEqual(cc.returncode, 0, cc.stderr)
            out = subprocess.run([str(b)], capture_output=True, text=True, check=True).stdout
        got = dict(line.split() for line in out.strip().splitlines())
        self.assertEqual(got['late'], '1')
        self.assertEqual(got['start-colour'], '0')
        self.assertEqual(got['start-before-scene'], '0')
        self.assertEqual(got['partial'], '0')
        self.assertEqual(got['less'], '0')
        self.assertEqual(got['nodw'], '0')
        self.assertEqual(got['cov95'], '1')
        self.assertEqual(got['cov94'], '0')
        self.assertEqual(got['norect'], '0')

    def test_wipe_is_not_counted_as_later_clear(self):
        # Compiled behavioural check: run real mtl_stereo_ext_pass_begin + mtl_stereo_ext_note_draw
        # and verify a wipe draw never increments later_clears and a full-cov Always draw does not increment scene_dw.
        m = NVN_MTL_M.read_text()
        state = _extract_block_between(m, '#define SEARLY_RING 3', '// Pure detection rule (unit-tested).')
        fns = ''.join(extract_fn(m, sig) for sig in [
            'void mtl_stereo_ext_pass_begin(',
            'static int stereo_wipe_draw(', 'static int stereo_fullcov_always(',
            'static int searly_wipe_replaces(', 'static int searly_ring_choose(',
            'static const void *searly_root(', 'static uint64_t searly_cur_pass_locked_sdg(',
            'int mtl_stereo_ext_note_draw(',
        ])
        harness = SEARLY_HARNESS_PRE + r"""
static inline unsigned long mip_extent(unsigned long v, NSUInteger lv) { unsigned long r = v >> lv; return r ? r : 1; }
typedef struct {
    uint64_t pass, later_first; const void *depth; void *depth_ref;
    unsigned long w, h, samples, layers, level, slice;
    uint32_t dfmt, draws, dw_draws, later_uses, later_clears;
    uint16_t cmp; int layered, memless, load, store_known, dontcare, dt_off, dw_seen, nc;
    double clear; uint32_t cfmt[8];
} sdg_pass_full;
typedef struct { int known; } sdg_geom_stub;
static sdg_pass_full g_sdg_full[SDG_MAX];
static sdg_geom_stub g_sdg_geo[SDG_MAX];
static int g_sdg_n = 0; static uint64_t g_sdg_passes = 0, g_sdg_ext_pass = 0, g_sdg_drop = 0;
static const void *sdg_root_ptr(void *p) { return p; }
static id<MTLTexture> mk_dtex(NSUInteger w, NSUInteger h) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    return [g_dev newTextureWithDescriptor:td];
}
""" + state + fns.replace('sdg_pass *p = &g_sdg[', 'sdg_pass_full *p = &g_sdg_full[').replace('g_sdg[i]', 'g_sdg_full[i]').replace('g_sdg[g_sdg_cur]', 'g_sdg_full[g_sdg_cur]') + r"""
int main(void) { @autoreleasepool {
    g_dev = MTLCreateSystemDefaultDevice();
    id<MTLTexture> d = mk_dtex(1280, 720);
    uint32_t cf[1] = {70};
    mtl_stereo_ext_pass_begin((__bridge void *)d, 0, 0, 1, MTLLoadActionClear, 1.0, 0, 1, cf);
    int w0 = mtl_stereo_ext_note_draw((__bridge void *)d, 1, MTLCompareFunctionAlways, 0, 1, 0, 0, 1280, 720, 0, 0,0,0,0, 0, 0, 1280, 720);
    uint32_t sdw_after_always = g_searly_open.t[0].scene_dw;
    mtl_stereo_ext_note_draw((__bridge void *)d, 1, MTLCompareFunctionLess, 0, 1, 0, 0, 1280, 720, 0, 0,0,0,0, 0, 0, 1280, 720);
    uint32_t sdw_after_scene = g_searly_open.t[0].scene_dw;
    int w1 = mtl_stereo_ext_note_draw((__bridge void *)d, 1, MTLCompareFunctionAlways, 1, 1, 0, 0, 1280, 720, 0, 0,0,0,0, 0, 0, 1280, 720);
    printf("w0=%d sdw0=%u sdw1=%u w1=%d later_clears=%u\n", w0, sdw_after_always, sdw_after_scene, w1, g_sdg_full[0].later_clears);
    return 0;
} }
"""
        with tempfile.TemporaryDirectory() as td:
            out = VkStereoReviewFixTests()._clang(td, 'wipe_not_clear', harness).strip()
        self.assertEqual(out, 'w0=0 sdw0=0 sdw1=1 w1=1 later_clears=0')

    def test_prewipe_snapshot_selection_and_fallback(self):
        # Compiled behavioural test: run real searly_take + stereo_diag_present's snapshot selection & fallback.
        m = NVN_MTL_M.read_text()
        state = _extract_block_between(m, '#define SEARLY_RING 3', '// Pure detection rule (unit-tested).')
        funcs = ''.join(extract_fn(m, sig) for sig in [
            'static int stereo_wipe_draw(', 'static int stereo_fullcov_always(', 'static int searly_wipe_replaces(',
            'static int searly_ring_choose(', 'static const void *searly_root(', 'static uint64_t searly_cur_pass_locked_sdg(',
            'int mtl_stereo_ext_note_draw(', 'void mtl_stereo_ext_wipe_copy(', 'void mtl_stereo_ext_frame_seal(',
            'static id<MTLTexture> searly_take(', 'static void searly_frame_done(',
        ])
        present = extract_fn(m, 'void stereo_diag_present(')
        sel_line = [l.strip() for l in present.splitlines() if 'id<MTLTexture> early =' in l][0]
        snap_arg = 'early ? early : dsrc' if 'early ? early : dsrc' in present else 'dsrc'
        body = rf"""
static id<MTLTexture> select_for_present(id<MTLTexture> dsrc, int ext_frame, uint64_t *early_pass_out) {{
    uint64_t early_pass = 0;
    {sel_line}
    if (early_pass_out) *early_pass_out = early_pass;
    return {snap_arg};
}}
static id<MTLTexture> mk_dtex(NSUInteger w, NSUInteger h) {{
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    return [g_dev newTextureWithDescriptor:td];
}}
int main(void) {{ @autoreleasepool {{
    g_dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [g_dev newCommandQueue];
    id<MTLTexture> d1 = mk_dtex(1280, 720);
    id<MTLTexture> d2 = mk_dtex(1280, 720);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    g_sdg_cur = 0; g_sdg[0].pass = 11;
    mtl_stereo_ext_note_draw((__bridge void *)d1, 1, MTLCompareFunctionLess, 0, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    int cap = mtl_stereo_ext_note_draw((__bridge void *)d1, 1, MTLCompareFunctionAlways, 1, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    if (cap) mtl_stereo_ext_wipe_copy((__bridge void *)cb, (__bridge void *)d1);
    mtl_stereo_ext_frame_seal();

    uint64_t ep = 0;
    id<MTLTexture> nvn_pick = select_for_present(d1, 0, &ep);
    printf("nvn is_d1=%d sealed_still=%d\n", nvn_pick == d1, g_searly_sn);

    id<MTLTexture> mm_pick = select_for_present(d2, 1, &ep);
    printf("mismatch is_d2=%d\n", mm_pick == d2);

    id<MTLTexture> ok_pick = select_for_present(d1, 1, &ep);
    printf("match is_slot=%d pass=%llu\n", ok_pick == g_searly_slot[0] && ok_pick != d1, (unsigned long long)ep);
    searly_frame_done(10);

    mtl_stereo_ext_note_draw((__bridge void *)d1, 1, MTLCompareFunctionLess, 0, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    mtl_stereo_ext_frame_seal();
    id<MTLTexture> nowipe_pick = select_for_present(d1, 1, &ep);
    printf("nowipe is_d1=%d\n", nowipe_pick == d1);
    searly_frame_done(11);
    return 0;
}} }}
"""
        with tempfile.TemporaryDirectory() as td:
            out = VkStereoReviewFixTests()._clang(td, 'sel', SEARLY_HARNESS_PRE + state + funcs + body)
        got = dict(line.split(' ', 1) for line in out.strip().splitlines() if not line.startswith('LOG'))
        self.assertEqual(got['nvn'], 'is_d1=1 sealed_still=1')
        self.assertEqual(got['mismatch'], 'is_d2=1')
        self.assertEqual(got['match'], 'is_slot=1 pass=11')
        self.assertEqual(got['nowipe'], 'is_d1=1')

    def test_prewipe_hooks_are_visionos_and_ordered(self):
        # Compiled check: mtl_stereo_ext_pass_copy records region without touching cbp (no GPU copy)
        m = NVN_MTL_M.read_text()
        state = _extract_block_between(m, '#define SEARLY_RING 3', '// Pure detection rule (unit-tested).')
        fn_root = extract_fn(m, 'static const void *searly_root(')
        fn_pcopy = extract_fn(m, 'void mtl_stereo_ext_pass_copy(')
        hdr = r"""
typedef struct { int known, region_state; double rx0, ry0, rx1, ry1; } sdg_geom;
static sdg_geom g_sdg_geo[4];
"""
        main_body = r"""
int main(void) { @autoreleasepool {
    g_dev = MTLCreateSystemDefaultDevice();
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:1280 height:720 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> d = [g_dev newTextureWithDescriptor:td];
    g_searly_open.tn = 1; g_searly_open.t[0].depth = (__bridge const void *)d;
    g_sdg_cur = 0; g_sdg_geo[0] = (sdg_geom){1, 1, 10, 20, 640, 360};
    mtl_stereo_ext_pass_copy(NULL, (__bridge void *)d);
    printf("have=%d x0=%.0f y0=%.0f x1=%.0f y1=%.0f\n",
           g_searly_open.t[0].have, g_searly_open.t[0].x0, g_searly_open.t[0].y0, g_searly_open.t[0].x1, g_searly_open.t[0].y1);
    return 0;
} }
"""
        with tempfile.TemporaryDirectory() as td:
            out = VkStereoReviewFixTests()._clang(td, 'pcopy', SEARLY_HARNESS_PRE + state + fn_root + hdr + fn_pcopy + main_body).strip()
        self.assertEqual(out, 'have=1 x0=10 y0=20 x1=640 y1=360')

    def test_slot_lifetime_marks_busy_until_snapshot_event(self):
        # Compiled behavioural test: run real searly_take + searly_frame_done + searly_ring_choose.
        m = NVN_MTL_M.read_text()
        state = _extract_block_between(m, '#define SEARLY_RING 3', '// Pure detection rule (unit-tested).')
        funcs = ''.join(extract_fn(m, sig) for sig in [
            'static int stereo_wipe_draw(', 'static int stereo_fullcov_always(', 'static int searly_wipe_replaces(',
            'static int searly_ring_choose(', 'static const void *searly_root(', 'static uint64_t searly_cur_pass_locked_sdg(',
            'int mtl_stereo_ext_note_draw(', 'void mtl_stereo_ext_wipe_copy(', 'void mtl_stereo_ext_frame_seal(',
            'static id<MTLTexture> searly_take(', 'static void searly_frame_done(',
        ])
        body = r"""
static id<MTLTexture> mk_dtex(NSUInteger w, NSUInteger h) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    return [g_dev newTextureWithDescriptor:td];
}
int main(void) { @autoreleasepool {
    g_dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [g_dev newCommandQueue];
    id<MTLTexture> d = mk_dtex(1280, 720);
    id<MTLTexture> other = mk_dtex(640, 360);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    mtl_stereo_ext_note_draw((__bridge void *)d, 1, MTLCompareFunctionLess, 0, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    mtl_stereo_ext_note_draw((__bridge void *)d, 1, MTLCompareFunctionAlways, 1, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    mtl_stereo_ext_wipe_copy((__bridge void *)cb, (__bridge void *)d);
    mtl_stereo_ext_frame_seal();
    (void)searly_take(d, NULL);
    searly_frame_done(42);
    g_searly_slot_held[1] = 1; g_searly_slot_held[2] = 1;
    int at41 = searly_ring_choose(g_searly_slot_held, g_searly_busy_until, 41, SEARLY_RING);
    int at42 = searly_ring_choose(g_searly_slot_held, g_searly_busy_until, 42, SEARLY_RING);
    printf("used held=%d busy=%llu at41=%d at42=%d\n", g_searly_slot_held[0], (unsigned long long)g_searly_busy_until[0], at41, at42);

    g_searly_slot_held[1] = 0; g_searly_slot_held[2] = 0; g_searly_busy_until[0] = 0;
    mtl_stereo_ext_note_draw((__bridge void *)d, 1, MTLCompareFunctionLess, 0, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    mtl_stereo_ext_note_draw((__bridge void *)d, 1, MTLCompareFunctionAlways, 1, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    mtl_stereo_ext_wipe_copy((__bridge void *)cb, (__bridge void *)d);
    mtl_stereo_ext_frame_seal();
    (void)searly_take(other, NULL);
    searly_frame_done(99);
    printf("unused held=%d busy=%llu\n", g_searly_slot_held[0], (unsigned long long)g_searly_busy_until[0]);

    mtl_stereo_ext_note_draw((__bridge void *)d, 1, MTLCompareFunctionLess, 0, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    mtl_stereo_ext_note_draw((__bridge void *)d, 1, MTLCompareFunctionAlways, 1, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    mtl_stereo_ext_wipe_copy((__bridge void *)cb, (__bridge void *)d);
    mtl_stereo_ext_frame_seal();
    (void)searly_take(d, NULL);
    searly_frame_done(0);
    printf("ev0 held=%d busy=%llu\n", g_searly_slot_held[0], (unsigned long long)g_searly_busy_until[0]);
    return 0;
} }
"""
        with tempfile.TemporaryDirectory() as td:
            out = VkStereoReviewFixTests()._clang(td, 'slot_life', SEARLY_HARNESS_PRE + state + funcs + body)
        got = dict(line.split(' ', 1) for line in out.strip().splitlines() if not line.startswith('LOG'))
        self.assertEqual(got['used'], 'held=0 busy=42 at41=-1 at42=0')
        self.assertEqual(got['unused'], 'held=0 busy=0')
        self.assertEqual(got['ev0'], 'held=0 busy=0')

    def test_flat_gate_shader_thresholds_and_ramp(self):
        # Compiled Metal GPU test: extract Self.stereoShaders verbatim from EngineBridge.swift,
        # compile on the Mac GPU, and dispatch stereo_flat_reset/reduce/decide and stereo_warp with real textures.
        out = VkStereoReviewFixTests._run_flat_gpu_harness()
        got = dict(line.split(' ', 1) for line in out.strip().splitlines())
        self.assertEqual(got['uniform'], 'spread=0.0000 flat=1 kind=1 scale=0.9167')
        self.assertEqual(got['ramp_down_12'], 'flat=1 scale=0.0000')
        self.assertEqual(got['story_two_plane'], 'flat=1')
        self.assertEqual(got['outliers'], 'spread=0.0000 flat=1')
        self.assertEqual(got['hyst_from_flat'], 'flat=1')
        self.assertEqual(got['hyst_from_3d'], 'flat=0')
        self.assertEqual(got['gameplay_enter_3d'], 'flat=0 kind=2')
        self.assertEqual(got['ramp_up_12'], 'flat=0 scale=1.0000')
        self.assertEqual(got['reversed_odd'], 'seq=1 count=153 same=1 flat=0')
        self.assertEqual(got['disabled_gate'], 'seq=0')
        self.assertEqual(got['warp_flat_zero_parallax'], 'diff=0')
        self.assertEqual(got['warp_nil_nvn_parallax'], 'diff=1')


SEARLY_HARNESS_PRE = r'''
// Driver for test_wipe_state_machine_frames_and_slot_ring. The searly state and functions between this preamble and the
// body are extracted from dm/gfx/nvn/nvn_mtl.m at test time, so the harness always runs the current code.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <os/lock.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_portal = 1, g_diag = 0;
static int stereo_portal_on(void) { return g_portal; }
static int stereo_diag_on(void) { return g_diag; }
static inline int stereo_track_on(void) { return stereo_portal_on() || stereo_diag_on(); }

static uint64_t g_test_now_ns = 1000000000ULL;
static uint64_t now_ns(void) { return g_test_now_ns; }
// Route MLOG to stdout, prefixed so the test can tell log lines from result lines.
#define MLOG(...) do { printf("LOG "); printf(__VA_ARGS__); printf("\n"); } while (0)

static id<MTLDevice> g_dev;
static id<MTLSharedEvent> g_sdepth_ev;          // present-side snapshot completion event; signaledValue is the completed value
static void snap_res_add(id<MTLAllocation> o) { (void)o; }
static void snap_res_remove_many(NSArray<id<MTLAllocation>> *objs) { (void)objs; }

// Pass table read by searly_cur_pass_locked_sdg.
#define SDG_MAX 64
typedef struct { uint64_t pass; } sdg_pass;
static sdg_pass g_sdg[SDG_MAX];
static int g_sdg_cur = -1;
static os_unfair_lock g_sdg_mu = OS_UNFAIR_LOCK_INIT;

'''

SEARLY_HARNESS_BODY = r'''
static id<MTLTexture> mk(NSUInteger w, NSUInteger h) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    return [g_dev newTextureWithDescriptor:td];
}

static id<MTLCommandQueue> g_q;
static id<MTLCommandBuffer> g_cb;
static uint64_t g_pass_no = 100;

static void begin_pass(void) { g_sdg_cur = 0; g_sdg[0].pass = ++g_pass_no; }

// One depth draw over the 1280x720 scene region of a 1920x1080 depth texture, as vk_stereo_note_wipe reports it.
static int draw(id<MTLTexture> depth, int depth_write, MTLCompareFunction cmp, int colour_off) {
    return mtl_stereo_ext_note_draw((__bridge void *)depth, depth_write, (unsigned)cmp, colour_off,
                                    1, 0, 0, 1280, 720, 1, 0, 0, 1280, 720, 0, 0, 1920, 1080);
}
static void scene(id<MTLTexture> depth, int n) {
    for (int i = 0; i < n; i++)
        if (draw(depth, 1, MTLCompareFunctionLess, 0)) { printf("FAIL scene draw reported as wipe\n"); exit(1); }
}
// A wipe draw: hle_vk.m copies the depth right after note_draw returns 1.
static int wipe(id<MTLTexture> depth) {
    int c = draw(depth, 1, MTLCompareFunctionAlways, 1);
    if (c) mtl_stereo_ext_wipe_copy((__bridge void *)g_cb, (__bridge void *)depth);
    return c;
}
static int slot_of_open(void) { return g_searly_open.slot; }

// Present thread for one external frame: take the oldest sealed frame's pre-wipe copy, then retire it.
static int present(id<MTLTexture> dsrc, uint64_t *pass, uint64_t snap_ev) {
    uint64_t p = 0;
    id<MTLTexture> t = searly_take(dsrc, &p);
    if (pass) *pass = p;
    searly_frame_done(t ? snap_ev : 0);
    return t != nil;
}
static void drain(id<MTLTexture> dsrc) {
    while (g_searly_sn > 0) present(dsrc, NULL, 0);
    g_sdepth_ev.signaledValue = 0;
    for (int k = 0; k < SEARLY_RING; k++) { g_searly_busy_until[k] = 0; g_searly_slot_held[k] = 0; }
}

int main(void) { @autoreleasepool {
    g_dev = MTLCreateSystemDefaultDevice();
    if (!g_dev) { printf("FAIL no Metal device\n"); return 1; }
    g_q = [g_dev newCommandQueue];
    g_cb = [g_q commandBuffer];
    g_sdepth_ev = [g_dev newSharedEvent];
    id<MTLTexture> depth = mk(1920, 1080);
    id<MTLTexture> other = mk(1920, 1080);
    if (!depth || !other) { printf("FAIL no depth texture\n"); return 1; }
    g_searly_open.slot = -1;

    // Frame-start clear quad: full-screen ALWAYS depth write, but it writes colour and precedes any scene draw.
    begin_pass();
    int c = draw(depth, 1, MTLCompareFunctionAlways, 0);
    scene(depth, 5);
    mtl_stereo_ext_frame_seal();
    printf("start-colour capture=%d used=%d\n", c, present(depth, NULL, 0));
    drain(depth);

    // Scene in one pass, wipe as the first draw of the next pass.
    begin_pass();
    scene(depth, 5);
    begin_pass();
    c = wipe(depth);
    uint32_t wd = g_searly_open.wipe_draw;
    mtl_stereo_ext_frame_seal();
    printf("wipe-draw1 capture=%d draw=%u used=%d\n", c, wd, present(depth, NULL, 0));
    drain(depth);

    // Scene then wipe in the same pass: the wipe is draw 2.
    begin_pass();
    scene(depth, 1);
    c = wipe(depth);
    wd = g_searly_open.wipe_draw;
    mtl_stereo_ext_frame_seal();
    printf("wipe-draw2 capture=%d draw=%u used=%d\n", c, wd, present(depth, NULL, 0));
    drain(depth);

    // Off-screen (RTT) wipe after 2 scene depth writes, then the main scene with 30 and its late wipe: the late one is kept.
    begin_pass();
    scene(depth, 2);
    int rtt = wipe(depth);
    begin_pass();
    scene(depth, 30);
    int late = wipe(depth);
    uint64_t late_pass = g_sdg[0].pass, kept_pass = 0;
    mtl_stereo_ext_frame_seal();
    int used = present(depth, &kept_pass, 0);
    printf("rtt-then-scene rtt_wipe_capture=%d late_capture=%d kept_late=%d used=%d\n", rtt, late, kept_pass == late_pass, used);
    drain(depth);

    // No wipe: present falls back to the depth at present.
    begin_pass();
    scene(depth, 8);
    mtl_stereo_ext_frame_seal();
    printf("no-wipe used=%d\n", present(depth, NULL, 0));
    drain(depth);

    // Keep selection: a later wipe after more scene depth writes replaces the kept one; a later wipe after fewer does not;
    // a later wipe after the same number replaces it (tie: the later wipe).
    begin_pass(); scene(depth, 3); wipe(depth);
    begin_pass(); scene(depth, 10); wipe(depth);
    uint64_t big_pass = g_sdg[0].pass, p = 0;
    mtl_stereo_ext_frame_seal();
    present(depth, &p, 0);
    int kept_big = p == big_pass;
    drain(depth);

    begin_pass(); scene(depth, 10); wipe(depth);
    uint64_t first_pass = g_sdg[0].pass;
    begin_pass(); scene(depth, 3); wipe(depth);
    mtl_stereo_ext_frame_seal();
    present(depth, &p, 0);
    int kept_big_first = p == first_pass;
    drain(depth);

    begin_pass(); scene(depth, 6); wipe(depth);
    begin_pass(); scene(depth, 6); wipe(depth);
    uint64_t tie_pass = g_sdg[0].pass;
    mtl_stereo_ext_frame_seal();
    present(depth, &p, 0);
    int kept_later_tie = p == tie_pass;
    drain(depth);
    printf("multi kept_big=%d kept_big_first=%d kept_later_tie=%d kept_later_bigger=%d\n",
           kept_big, kept_big_first, kept_later_tie, kept_big && kept_later_tie);

    // Frames in flight: frame N+1 is sealed before frame N is presented. Each present takes its own frame.
    begin_pass(); scene(depth, 5); wipe(depth);
    uint64_t pass_n = g_sdg[0].pass;
    mtl_stereo_ext_frame_seal();
    begin_pass(); scene(depth, 5); mtl_stereo_ext_frame_seal();
    uint64_t pn = 0;
    int n_used = present(depth, &pn, 0);
    int n1_used = present(depth, NULL, 0);
    printf("ahead n_used=%d n_pass_ok=%d n1_used=%d\n", n_used, pn == pass_n, n1_used);
    drain(depth);

    // A sealed frame whose picked depth is a different texture is not given the copy.
    begin_pass(); scene(depth, 5); wipe(depth);
    mtl_stereo_ext_frame_seal();
    printf("other-depth used=%d\n", present(other, NULL, 0));
    drain(depth);

    // Slot ring: three sealed, unpresented frames hold three distinct slots; a fourth frame finds every slot held.
    int slots[3];
    for (int i = 0; i < 3; i++) {
        begin_pass(); scene(depth, 4); wipe(depth);
        slots[i] = slot_of_open();
        mtl_stereo_ext_frame_seal();
    }
    int distinct = slots[0] != slots[1] && slots[1] != slots[2] && slots[0] != slots[2];
    uint64_t fb0 = g_searly_busy_fallbacks;
    begin_pass(); scene(depth, 4);
    int busy_capture = wipe(depth);
    mtl_stereo_ext_frame_seal();
    printf("ring slots=%d,%d,%d distinct=%d busy_capture=%d fallbacks=%llu\n", slots[0], slots[1], slots[2], distinct,
           busy_capture, (unsigned long long)(g_searly_busy_fallbacks - fb0));
    // Present frame A; its snapshot copy completes at event value 10, so slot A stays busy until then. B and C stay sealed.
    present(depth, NULL, 10);
    g_sdepth_ev.signaledValue = 5;
    begin_pass(); scene(depth, 4);
    int still_busy = wipe(depth);
    printf("ring still-busy capture=%d fallbacks=%llu\n", still_busy, (unsigned long long)(g_searly_busy_fallbacks - fb0));
    g_sdepth_ev.signaledValue = 10;
    begin_pass(); scene(depth, 4);   // a wipe resets the scene count, so the next wipe needs scene draws before it
    int released = wipe(depth);
    printf("ring released capture=%d slot=%d\n", released, slot_of_open());
    mtl_stereo_ext_frame_seal();
    drain(depth);

    // 3D Portal off (diagnostics only): tracking runs, but no pre-wipe capture.
    g_portal = 0; g_diag = 1;
    begin_pass(); scene(depth, 4);
    c = wipe(depth);
    printf("portal-off capture=%d slot=%d\n", c, slot_of_open());
    g_portal = 1; g_diag = 0;

    // 9) SEARLY_TEX overflow: 5th distinct depth texture returns 0, increments counters, and logs rate-limited warning
    memset(&g_searly_open, 0, sizeof g_searly_open); g_searly_open.slot = -1;
    g_searly_tex_overflow = 0;
    id<MTLTexture> t1 = mk(1280, 720), t2 = mk(1280, 720), t3 = mk(1280, 720), t4 = mk(1280, 720), t5 = mk(1280, 720);
    mtl_stereo_ext_note_draw((__bridge void *)t1, 1, MTLCompareFunctionLess, 0, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    mtl_stereo_ext_note_draw((__bridge void *)t2, 1, MTLCompareFunctionLess, 0, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    mtl_stereo_ext_note_draw((__bridge void *)t3, 1, MTLCompareFunctionLess, 0, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    mtl_stereo_ext_note_draw((__bridge void *)t4, 1, MTLCompareFunctionLess, 0, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    int r5 = mtl_stereo_ext_note_draw((__bridge void *)t5, 1, MTLCompareFunctionLess, 0, 1, 0,0,1280,720, 0,0,0,0,0, 0,0,1280,720);
    printf("tex-ovf ret=%d ovf=%llu frame_ovf=%u\n", r5, (unsigned long long)g_searly_tex_overflow, g_searly_open.tex_overflow);
    // Many overflowing draws in the same frame: diagnostics keeps the per-draw count, the global count is per frame.
    int extra_ret = 0;
    for (int k = 0; k < 1000; k++) {
        extra_ret |= draw(t5, k & 1, (k % 3 == 0) ? MTLCompareFunctionAlways : MTLCompareFunctionLess, 1);
    }
    printf("tex-ovf-same ret=%d ovf=%llu frame_ovf=%u\n", extra_ret, (unsigned long long)g_searly_tex_overflow, g_searly_open.tex_overflow);
    mtl_stereo_ext_frame_seal();
    drain(depth);

    // A frame at the limit starts fresh and does not overflow.
    for (int pass_draws = 0; pass_draws < 2; pass_draws++) {
        draw(t1, 1, MTLCompareFunctionLess, 0); draw(t2, 1, MTLCompareFunctionLess, 0);
        draw(t3, 1, MTLCompareFunctionLess, 0); draw(t4, 1, MTLCompareFunctionLess, 0);
    }
    printf("tex-ovf-normal ovf=%llu frame_ovf=%u tracked=%d\n", (unsigned long long)g_searly_tex_overflow, g_searly_open.tex_overflow, g_searly_open.tn);
    mtl_stereo_ext_frame_seal();
    drain(depth);

    // Further overflowing frames, each ending through the real frame seal.
    int frames_ok = 1;
    for (int phase = 0; phase < 3; phase++) {
        int frames = phase == 0 ? 299 : 2;
        for (int fr = 0; fr < frames; fr++) {
            if (phase == 0) g_test_now_ns = 1000000000ULL + (uint64_t)(fr + 1) * 16000000ULL;
            if (phase == 0 && fr == frames - 1) g_test_now_ns = 1000000000ULL + 4999999999ULL;
            if (phase == 1) g_test_now_ns = 1000000000ULL + 5000000000ULL + (uint64_t)fr * 16000000ULL;
            if (phase == 2) {
                g_diag = 1;
                g_test_now_ns = 1000000000ULL + 10000000000ULL + (uint64_t)fr * 16000000ULL;
            }
            uint64_t before = g_searly_tex_overflow;
            if (g_searly_open.tex_overflow != 0) frames_ok = 0;
            draw(t1, 1, MTLCompareFunctionLess, 0); draw(t2, 1, MTLCompareFunctionLess, 0);
            draw(t3, 1, MTLCompareFunctionLess, 0); draw(t4, 1, MTLCompareFunctionLess, 0);
            for (int k = 0; k < 20; k++) extra_ret |= draw(t5, 1, MTLCompareFunctionLess, 0);
            if (g_searly_tex_overflow != before + 1 || g_searly_open.tex_overflow != 20) frames_ok = 0;
            mtl_stereo_ext_frame_seal();
            drain(depth);
        }
        printf("tex-ovf-phase%d ok=%d ret=%d ovf=%llu\n", phase, frames_ok, extra_ret, (unsigned long long)g_searly_tex_overflow);
    }
    g_diag = 0;
    [g_cb commit];
} return 0; }
'''


def _extract_block_between(text, start_marker, end_marker):
    a = text.index(start_marker)
    b = text.index(end_marker, a)
    return text[a:b]


FLAT_GATE_BRIDGE = r'''
private func testObject<T>(_ pointer: UnsafeRawPointer, _ type: T.Type) -> T {
    Unmanaged<AnyObject>.fromOpaque(pointer).takeUnretainedValue() as! T
}

private final class FlatGateCaller {
    let encoder: MTLComputeCommandEncoder
    var flatResetPipeline: MTLComputePipelineState?
    var flatReducePipeline: MTLComputePipelineState?
    var flatDecidePipeline: MTLComputePipelineState?
    var flatStateBuffer: MTLBuffer?
    var flatLogBuffers: [MTLBuffer] = []
    var flatLogNext = 0

    struct Frame { let depth: MTLTexture; let reversedZ: Bool }
    init(_ encoder: MTLComputeCommandEncoder) { self.encoder = encoder }

    func run(flatGate: Bool, frame: Frame) {
        let depthTex = frame.depth
        var flatLog: MTLBuffer? = nil
@@CALLER@@
    }
}

@_cdecl("dm_test_encode_flat_gate")
func dmTestEncodeFlatGate(_ encoder: UnsafeRawPointer, _ reset: UnsafeRawPointer, _ reduce: UnsafeRawPointer,
                          _ decide: UnsafeRawPointer, _ state: UnsafeRawPointer, _ depth: UnsafeRawPointer,
                          _ reversedZ: Int32, _ flatGate: Int32) {
    let caller = FlatGateCaller(testObject(encoder, MTLComputeCommandEncoder.self))
    caller.flatResetPipeline = testObject(reset, MTLComputePipelineState.self)
    caller.flatReducePipeline = testObject(reduce, MTLComputePipelineState.self)
    caller.flatDecidePipeline = testObject(decide, MTLComputePipelineState.self)
    caller.flatStateBuffer = testObject(state, MTLBuffer.self)
    caller.run(flatGate: flatGate != 0, frame: .init(depth: testObject(depth, MTLTexture.self), reversedZ: reversedZ != 0))
}
'''
FLAT_GATE_RECORDER = r'''
private struct RecordingDepth: FlatGateDepth {
    let width: Int
    let height: Int
}

private final class RecordingFlatGateEncoder: FlatGateEncoder {
    var calls: [String] = []
    func setComputePipelineState(_ state: String) { calls.append("pipeline \(state)") }
    func setBuffer(_ buffer: String?, offset: Int, index: Int) { calls.append("buffer \(buffer ?? "nil") offset=\(offset) index=\(index)") }
    func setTexture(_ texture: RecordingDepth?, index: Int) {
        if let texture { calls.append("texture depth \(texture.width)x\(texture.height) index=\(index)") }
        else { calls.append("texture nil index=\(index)") }
    }
    func setBytes(_ bytes: UnsafeRawPointer, length: Int, index: Int) {
        let value = length == 4 ? String(bytes.loadUnaligned(as: UInt32.self)) : "unknown"
        calls.append("bytes \(value) length=\(length) index=\(index)")
    }
    func dispatchThreads(_ grid: MTLSize, threadsPerThreadgroup tg: MTLSize) {
        calls.append("dispatch \(grid.width)x\(grid.height)x\(grid.depth) group \(tg.width)x\(tg.height)x\(tg.depth)")
    }
    func memoryBarrier(scope: MTLBarrierScope) {
        calls.append(scope == .buffers ? "barrier buffers" : "barrier scope=\(scope.rawValue)")
    }
}

@_cdecl("dm_test_record_flat_gate")
func dmTestRecordFlatGate() {
    let cases = [(64, 64, false), (65, 33, true), (1, 1, false)]
    for (w, h, reversed) in cases {
        let encoder = RecordingFlatGateEncoder()
        FlatGateEncoding.encode(encoder, reset: "reset", reduce: "reduce", decide: "decide", state: "state",
                                depthTex: RecordingDepth(width: w, height: h), reversedZ: reversed,
                                bins: VisionStereoMirror.flatBins)
        print("CASE \(w) \(h) \(reversed ? 1 : 0)")
        for call in encoder.calls { print(call) }
    }
}
'''

def _flat_gate_swift_source():
    """Assemble the production flat-gate encoder and its call site, extracted verbatim from EngineBridge.swift."""
    eb = ENGINE_BRIDGE.read_text()
    encoding = _extract_block_between(eb, '// Flat-gate encoding: begin\n', '// Flat-gate encoding: end\n')
    bins = re.search(r'^    static let flatBins\s*=.*$', eb[eb.index('final class VisionStereoMirror'):], re.M)
    if not bins:
        raise AssertionError('VisionStereoMirror.flatBins not found')
    caller = _extract_block_between(eb, '            if flatGate, let rb = flatResetPipeline',
                                    '            encoder.setComputePipelineState(warpPipeline)')
    # The recorder and the caller wrapper below are test doubles; the encoding and its call site are production code.
    return (
        'import Foundation\nimport Metal\n\n'
        + encoding
        + '\nprivate enum VisionStereoMirror {\n' + bins.group(0) + '\n}\n'
        + 'private enum CurvedDiag { static let on = false }\n'
        + FLAT_GATE_BRIDGE.replace('@@CALLER@@', caller)
        + FLAT_GATE_RECORDER
    )


def _build_flat_gate_program(td, harness):
    swift_path = Path(td) / 'flat_gate_encode.swift'
    swift_path.write_text(_flat_gate_swift_source())
    objc_path = Path(td) / 'flat_gpu.m'
    objc_path.write_text(harness)
    objc_obj = Path(td) / 'flat_gpu.o'
    binary = Path(td) / 'flat_gpu'
    cc = subprocess.run(['xcrun', 'clang', '-c', '-fobjc-arc', str(objc_path), '-o', str(objc_obj)],
                        capture_output=True, text=True)
    if cc.returncode != 0:
        raise AssertionError(cc.stderr)
    sc = subprocess.run(['xcrun', 'swiftc', '-parse-as-library', '-swift-version', '5', str(swift_path), str(objc_obj),
                         '-framework', 'Foundation', '-framework', 'Metal', '-o', str(binary)],
                        capture_output=True, text=True)
    if sc.returncode != 0:
        raise AssertionError(sc.stderr)
    return binary



class VkStereoReviewFixTests(unittest.TestCase):
    """Reverse Engineer's review fixes: compiled behavioural harnesses."""

    def _clang(self, td, name, src, frameworks=True):
        m = Path(td) / (name + '.m')
        b = Path(td) / name
        m.write_text(src)
        # The snapshot harness includes nvn_stereo.h, which is empty off visionOS: compile it for visionOS.
        cmd = ['xcrun', 'clang', '-fobjc-arc']
        if frameworks:
            cmd += ['-framework', 'Foundation', '-framework', 'Metal']
        cc = subprocess.run(cmd + ['-I', str(REPO / 'dm/gfx/nvn'), '-I', str(REPO / 'dm/host'), str(m), '-o', str(b)], capture_output=True, text=True)
        self.assertEqual(cc.returncode, 0, cc.stderr)
        return subprocess.run([str(b)], capture_output=True, text=True, check=True).stdout

    def test_wipe_state_machine_frames_and_slot_ring(self):
        src = NVN_MTL_M.read_text()
        state = _extract_block_between(src, '#define SEARLY_RING 3', '// Pure detection rule (unit-tested).')
        funcs = ''.join(extract_fn(src, sig) for sig in [
            'static int stereo_wipe_draw(', 'static int stereo_fullcov_always(', 'static int searly_wipe_replaces(',
            'static int searly_ring_choose(', 'static const void *searly_root(', 'static uint64_t searly_cur_pass_locked_sdg(',
            'int mtl_stereo_ext_note_draw(', 'void mtl_stereo_ext_wipe_copy(', 'void mtl_stereo_ext_frame_seal(', 'static id<MTLTexture> searly_take(',
            'static void searly_frame_done('])
        # The driver (stubs and scenarios) lives here in the test; the searly state and functions are extracted from
        # nvn_mtl.m below, so the harness always compiles and runs the current code and needs no file outside the repo.
        pre = SEARLY_HARNESS_PRE
        body = SEARLY_HARNESS_BODY
        with tempfile.TemporaryDirectory() as td:
            out = self._clang(td, 'searly', pre + state + funcs + body)
        got = dict(line.split(' ', 1) for line in out.strip().splitlines() if not line.startswith('LOG'))
        self.assertEqual(got['start-colour'], 'capture=0 used=0')
        self.assertEqual(got['wipe-draw1'], 'capture=1 draw=1 used=1')
        self.assertEqual(got['wipe-draw2'], 'capture=1 draw=2 used=1')
        self.assertEqual(got['rtt-then-scene'], 'rtt_wipe_capture=1 late_capture=1 kept_late=1 used=1')
        self.assertEqual(got['no-wipe'], 'used=0')
        self.assertIn('multi kept_big=1', out)
        self.assertIn('kept_later_bigger=1', out)
        self.assertIn('kept_big_first=1', out)     # a later wipe after fewer scene depth writes does not replace the kept one
        self.assertIn('kept_later_tie=1', out)     # tie: the later wipe is kept
        self.assertEqual(got['other-depth'], 'used=0')   # a sealed copy of another depth texture is not handed out
        self.assertEqual(got['ahead'], 'n_used=1 n_pass_ok=1 n1_used=0')
        self.assertIn('ring slots=0,1,2 distinct=1 busy_capture=0 fallbacks=1', out)
        self.assertIn('ring still-busy capture=0', out)
        self.assertIn('ring released capture=1', out)
        self.assertIn('pre-wipe slot ring busy', out)   # busy fallback is logged, not silent
        self.assertEqual(got['portal-off'], 'capture=0 slot=-1')
        self.assertEqual(got['tex-ovf'], 'ret=0 ovf=1 frame_ovf=1')
        self.assertEqual(got['tex-ovf-same'], 'ret=0 ovf=1 frame_ovf=1001')
        self.assertEqual(got['tex-ovf-normal'], 'ovf=1 frame_ovf=0 tracked=4')
        self.assertEqual(got['tex-ovf-phase0'], 'ok=1 ret=0 ovf=300')
        self.assertEqual(got['tex-ovf-phase1'], 'ok=1 ret=0 ovf=302')
        self.assertEqual(got['tex-ovf-phase2'], 'ok=1 ret=0 ovf=304')
        # Warnings precede the result line of the phase in which they were emitted.
        warnings = {}
        count = 0
        for line in out.splitlines():
            if line.startswith('LOG') and 'pre-wipe depth texture table full' in line:
                count += 1
            elif line.startswith('tex-ovf'):
                warnings[line.split(' ', 1)[0]] = count
        self.assertEqual(warnings, {
            'tex-ovf': 1, 'tex-ovf-same': 1, 'tex-ovf-normal': 1,
            'tex-ovf-phase0': 1,   # just under 5 s after the first warning
            'tex-ovf-phase1': 2,   # at 5 s
            'tex-ovf-phase2': 3,   # another 5 s, with diagnostics on
        })
        self.assertIn('pre-wipe depth texture table full (4 per frame, 1 frames so far)', out)

    def test_wipe_split_cap_reserves_visibility_slots(self):
        vk = HLE_VK_M.read_text()
        block = _extract_block_between(vk, '// Each kept-wipe split reopens the render encoder', '#endif\n\nstatic void load_rp(')
        harness = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef struct { uint32_t nvis, cap, wipe_splits, wipe_limit; } subq_t;
static int tracking;
static uint64_t clock_ns = 1;
static int logs, dropped;
static int mtl_stereo_tracking(void) { return tracking; }
static uint64_t now_ns(void) { return clock_ns; }
#define LOG(...) do { logs++; } while (0)
""" + block + r"""
static void start(subq_t *q) {
    if (q->nvis == q->cap) { dropped++; return; }
    q->nvis++;
}
int main(void) {
    subq_t off = {0}; off.cap = 1;
    tracking = 0; vk_stereo_wipe_reserve(&off);
    subq_t none = {0}; tracking = 1; vk_stereo_wipe_reserve(&none);
    printf("off %u %u none %u\n", off.cap, off.wipe_limit, none.cap);

    subq_t q = {0}; q.cap = 1;  // one occlusion query, exactly one slot without the reserve
    vk_stereo_wipe_reserve(&q);
    start(&q);
    int splits = 0;
    for (int i = 0; i < 10; i++) if (vk_stereo_wipe_split_allow(&q)) { splits++; start(&q); }
    printf("capped %d %u %u %d %llu %d\n", splits, q.nvis, q.cap, dropped,
           (unsigned long long)g_vk_wipe_cap_skips, logs);

    subq_t next = {0}; next.cap = 1;
    vk_stereo_wipe_reserve(&next);
    start(&next);
    printf("next %d\n", vk_stereo_wipe_split_allow(&next));
    clock_ns += 5000000000ULL;
    vk_stereo_wipe_split_allow(&q);
    printf("later %llu %d\n", (unsigned long long)g_vk_wipe_cap_skips, logs);
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            out = self._clang(td, 'wipe_cap', harness, frameworks=False)
        got = dict(line.split(' ', 1) for line in out.strip().splitlines())
        self.assertEqual(got['off'], '1 0 none 0')
        self.assertEqual(got['capped'], '4 5 5 0 6 1')
        self.assertEqual(got['next'], '1')
        self.assertEqual(got['later'], '7 2')

        pre = extract_fn(vk, 'static int pre_draw(')
        qsub = _definition(vk, 'VKB(vkQueueSubmit,')
        self.assertLess(qsub.index('vk_stereo_wipe_reserve(sq);'), qsub.index('if (sq->cap)'))

    @staticmethod
    def _run_snapshot_harness(diag=0):
        m = NVN_MTL_M.read_text()
        fn_snap = extract_fn(m, 'static id<MTLTexture> stereo_depth_snapshot(')
        # nvn_stereo.m reaches the recorder through its runtime hooks: take the wrappers and the replay-side
        # implementations (nvn_mtl.m mtl_stereo_snapshot_commit) too, so the harness still runs the real deferred path.
        # One-line wrappers end in "}", not a line of their own, so take the wrapper block by its bounds.
        w0 = m.index(chr(10) + 'static int rec_on(void) { return g_stereo_hooks') + 1
        w1 = m.index('#define g_pass stereo_pass_()', w0) + len('#define g_pass stereo_pass_()')
        impl = 'static int mtl_stereo_snapshot_commit(id<MTL4CommandBuffer> cb, MTL4CommitOptions *o, id<MTLSharedEvent> ext_ev, uint64_t ext_ev_val,'
        i0 = m.rindex(chr(10) + impl) + 1   # the definition, after its prototype
        fn_hooks = m[w0:w1] + chr(10) + extract_fn(m, 'static int stereo_snapshot_commit(') + m[i0:m.index(chr(10) + '}' + chr(10), i0) + 3]
        harness = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <os/lock.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

static int g_diag = """ + str(int(diag)) + r""";
static int g_rec = 0, g_harness_rb_started = 0;
static int harness_rec_on(void) { return g_rec; }
static int on_sub_thread(void) { return 0; }
static void rec_publish(void) {}
static int stereo_diag_on(void) { return g_diag; }
static int resource_vis(void) { return 0; }
static void snap_res_add(id o) { (void)o; }
static void snap_res_remove_many(NSArray *a) { (void)a; }
#define SDEPTH_RING 3
#define MLOG(...) ((void)0)
typedef struct { int valid; unsigned long x, y, w, h; } stereo_region;
typedef struct { int dummy; } sdepth_ring;
static sdepth_ring g_sdepth_ring;
static os_unfair_lock g_sdepth_ring_mu = OS_UNFAIR_LOCK_INIT, g_res_commit_mu = OS_UNFAIR_LOCK_INIT;
static uint64_t g_sdepth_seq = 0, g_sdepth_ext_wait_val = 0;
static _Atomic uint64_t g_sdepth_cmt = 0;
static int g_tr_snap_rev = 0, g_searly_log_deferred = 0, g_searly_log_waited = 0;
static id g_shud_pp_pre = nil, g_shud_pp_post = nil;
static id<MTLSharedEvent> g_sdepth_cons_ev[SDEPTH_RING];
static id<MTLTexture> g_sdepth_ext_pin[SDEPTH_RING];
static int sdepth_ring_choose(sdepth_ring *r, uint64_t ps, const uint64_t *cs, uint64_t *wp, uint64_t *wc) { (void)r;(void)ps;(void)cs; *wp = 0; *wc = 0; return 0; }
static uint64_t sdepth_ring_commit_acquire(sdepth_ring *r, int k, uint64_t ps, uint64_t cs) { (void)r;(void)k;(void)ps;(void)cs; return 1; }
static void rec_note_wait(_Atomic uint64_t *p, uint64_t v) { (void)p;(void)v; }
static void stereo_depth_copy_rect(unsigned long dw, unsigned long dh, unsigned long sw, unsigned long sh, const int c[4], const stereo_region *r, unsigned long *x, unsigned long *y, unsigned long *w, unsigned long *h) { (void)sw;(void)sh;(void)c;(void)r; *x=0;*y=0;*w=dw;*h=dh; }
static void sdepth_ring_set_prod_val(sdepth_ring *r, int k, uint64_t v) { (void)r;(void)k;(void)v; }
static void dm_stereo_release_depth(uint64_t tok) { (void)tok; }
static id stereo_hud_present(id s, const int c[4], id d, int k, id cb) { (void)s;(void)c;(void)d;(void)k;(void)cb; return nil; }
static void tr_snapshot_encode(id cb, id dst, int rev, uint64_t seq) { (void)cb;(void)dst;(void)rev;(void)seq; }
static void tr_snappath(int d, uint64_t e, int w, unsigned long x, unsigned long y, unsigned long cw, unsigned long ch, const stereo_region *r, uint64_t s) { (void)d;(void)e;(void)w;(void)x;(void)y;(void)cw;(void)ch;(void)r;(void)s; }
static void shud_pp_check_later(id a, id b, uint64_t v) { (void)a;(void)b;(void)v; }
static void harness_cb_end(id cb, id opts) { (void)cb;(void)opts; }

static NSMutableArray<NSString *> *g_trace;
@interface FakeOpts : NSObject @end
@implementation FakeOpts @end
static FakeOpts *tr_toggle_snap_options(void) { return nil; }
@protocol FakeCEProto <NSObject>
- (void)barrierAfterQueueStages:(NSUInteger)a beforeStages:(NSUInteger)b visibilityOptions:(int)v;
- (void)copyFromTexture:(id)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)sz toTexture:(id)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl destinationOrigin:(MTLOrigin)do_;
- (void)barrierAfterStages:(NSUInteger)a beforeQueueStages:(NSUInteger)b visibilityOptions:(int)v;
- (void)endEncoding;
@end
@interface FakeCE : NSObject <FakeCEProto> @end
@implementation FakeCE
- (void)barrierAfterQueueStages:(NSUInteger)a beforeStages:(NSUInteger)b visibilityOptions:(int)v { (void)a;(void)b;(void)v; }
- (void)copyFromTexture:(id)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)sz toTexture:(id)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl destinationOrigin:(MTLOrigin)do_ { (void)s;(void)ss;(void)sl;(void)so;(void)sz;(void)d;(void)ds;(void)dl;(void)do_; [g_trace addObject:@"copy"]; }
- (void)barrierAfterStages:(NSUInteger)a beforeQueueStages:(NSUInteger)b visibilityOptions:(int)v { (void)a;(void)b;(void)v; }
- (void)endEncoding {}
@end
@interface FakeAlloc : NSObject @end
@implementation FakeAlloc - (void)reset {} @end
@protocol FakeCBProto <NSObject>
- (void)beginCommandBufferWithAllocator:(id)a;
- (id<FakeCEProto>)computeCommandEncoder;
@end
@interface FakeCB : NSObject <FakeCBProto> @end
@implementation FakeCB
- (void)beginCommandBufferWithAllocator:(id)a { (void)a; }
- (id<FakeCEProto>)computeCommandEncoder { return [FakeCE new]; }
@end
@interface FakeQ4 : NSObject @end
@implementation FakeQ4
- (void)waitForEvent:(id)e value:(uint64_t)v { (void)e; [g_trace addObject:[NSString stringWithFormat:@"wait:%llu", (unsigned long long)v]]; }
- (void)commit:(id *)cbs count:(NSUInteger)n { (void)cbs;(void)n; [g_trace addObject:@"commit"]; }
- (void)commit:(id *)cbs count:(NSUInteger)n options:(id)o { (void)cbs;(void)n;(void)o; [g_trace addObject:@"commit_opts"]; }
- (void)signalEvent:(id)e value:(uint64_t)v { (void)e; [g_trace addObject:[NSString stringWithFormat:@"signal:%llu", (unsigned long long)v]]; }
@end
static FakeQ4 *g_q4;
static id<MTLSharedEvent> g_sdepth_ev;
static id<MTLTexture> g_sdepth_tex[3], g_sdepth_old[3];
static FakeAlloc *g_sdepth_alloc[3];
static id<FakeCBProto> g_sdepth_cb[3];
static id<MTLDevice> g_dev;
#define MTL4CommandBuffer FakeCBProto
#define MTL4ComputeCommandEncoder FakeCEProto
#define MTL4CommitOptions FakeOpts
#define MTLStageAll 0
#define MTLStageBlit 0

enum { RO_Q_BLOCK = 1, RO_COMMIT_REAL = 2, RO_SIGNAL = 3, RO_NOTE = 4 };
typedef struct { int n; int op[8]; uint64_t args[8][4]; } rec_blk;
static rec_blk g_blk;
static rec_blk *rec_own_begin(void) { memset(&g_blk, 0, sizeof g_blk); return &g_blk; }
static uint64_t *rec_own_putn(rec_blk *b, int op, int nobj, int nargs) { (void)nobj;(void)nargs; int i = b->n++; b->op[i] = op; return b->args[i]; }
static uint64_t rec_obj(id o) { return (uint64_t)(uintptr_t)(__bridge_retained void *)o; }
static void rec_own_push(rec_blk *b) {
    for (int i = 0; i < b->n; i++) {
        if (b->op[i] == RO_Q_BLOCK) {
            void (^blk)(void) = (__bridge_transfer void (^)(void))(void *)(uintptr_t)b->args[i][0];
            [g_trace addObject:@"RO_Q_BLOCK_BEGIN"];
            blk();
            [g_trace addObject:@"RO_Q_BLOCK_END"];
        } else if (b->op[i] == RO_COMMIT_REAL) {
            [g_trace addObject:@"RO_COMMIT_REAL"];
        } else if (b->op[i] == RO_SIGNAL) {
            [g_trace addObject:[NSString stringWithFormat:@"RO_SIGNAL:%llu", (unsigned long long)b->args[i][1]]];
        }
    }
}
static int harness_rb_started(void) { return g_harness_rb_started; }
static int stereo_depth_ensure_ring(void) { return 1; }
#define TARGET_OS_VISION 1   // host build of the visionOS-only nvn_stereo.h declarations
#include "nvn_stereo.h"
static nvn_stereo_hooks g_stereo_hooks;
""" + fn_hooks + r"""
static void stereo_hooks_install(void) {
    g_stereo_hooks.cb_end = (void (*)(id, id))harness_cb_end;
    g_stereo_hooks.rec_on = harness_rec_on;
    g_stereo_hooks.rb_started = harness_rb_started;
    g_stereo_hooks.rec_note_wait = rec_note_wait;
    g_stereo_hooks.snapshot_commit = mtl_stereo_snapshot_commit;
}
""" + fn_snap + r"""
int main(void) { @autoreleasepool {
    stereo_hooks_install();
    g_dev = MTLCreateSystemDefaultDevice();
    g_q4 = [FakeQ4 new]; g_sdepth_ev = [g_dev newSharedEvent];
    for (int i = 0; i < SDEPTH_RING; i++) g_sdepth_cons_ev[i] = [g_dev newSharedEvent];
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:1280 height:720 mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> dsrc = [g_dev newTextureWithDescriptor:td];
    id<MTLTexture> dst = [g_dev newTextureWithDescriptor:td];
    g_sdepth_tex[0] = dst; g_sdepth_alloc[0] = [FakeAlloc new]; g_sdepth_cb[0] = [FakeCB new];
    id<MTLSharedEvent> ext_ev = [g_dev newSharedEvent];
    int crop[4] = {0, 0, 1280, 720};
    stereo_region reg = {0};

    g_rec = 1; g_harness_rb_started = 1; g_trace = [NSMutableArray array];
    (void)stereo_depth_snapshot(dsrc, NULL, NULL, dsrc, crop, &reg, ext_ev, 77, NULL);
    printf("def_ext %s\n", [[g_trace componentsJoinedByString:@","] UTF8String]);

    g_rec = 0; g_harness_rb_started = 0; g_trace = [NSMutableArray array];
    (void)stereo_depth_snapshot(dsrc, NULL, NULL, dsrc, crop, &reg, ext_ev, 88, NULL);
    printf("imm_ext %s\n", [[g_trace componentsJoinedByString:@","] UTF8String]);

    g_rec = 1; g_harness_rb_started = 1; g_trace = [NSMutableArray array];
    (void)stereo_depth_snapshot(dsrc, NULL, NULL, dsrc, crop, &reg, ext_ev, 0, NULL);
    printf("def_nvn %s\n", [[g_trace componentsJoinedByString:@","] UTF8String]);

    g_rec = 0; g_harness_rb_started = 0; g_trace = [NSMutableArray array];
    (void)stereo_depth_snapshot(dsrc, NULL, NULL, dsrc, crop, &reg, ext_ev, 0, NULL);
    printf("imm_nvn %s\n", [[g_trace componentsJoinedByString:@","] UTF8String]);
    return 0;
} }
"""
        with tempfile.TemporaryDirectory() as td:
            out = VkStereoReviewFixTests()._clang(td, 'snap', harness)
        return dict(line.split(' ', 1) for line in out.strip().splitlines())

    @staticmethod
    def _run_flat_gpu_harness(record_only=False):
        swift = (REPO / 'dm/ios/Sources/Vision/EngineBridge.swift').read_text()
        s0 = swift.index('static let stereoShaders = """\n') + len('static let stereoShaders = """\n')
        s1 = swift.index('\n    """', s0)
        msl = swift[s0:s1]
        harness = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    uint32_t hist[256];
    uint32_t count;
    uint32_t flat;
    float scale;
    uint32_t logKind;
    float logSpread;
    uint32_t seq;
    uint32_t logFlat;
} StereoFlatState;

typedef struct {
    float eye;
    float maxShift;
    uint32_t reversedZ;
    uint32_t decodeSRGB;
    uint32_t hasHud;
} StereoParams;

static float raw_from_portal(float p) {
    if (p <= 0.0f) return 0.0f;
    if (p >= 0.998f) return 1.0f;
    float zv = (1.0f + 14.0f * p) / (1.0f - p);
    float z_ndc = (1.0f - 1.0f / zv) / 0.999f;
    return fminf(fmaxf(z_ndc, 0.0f), 1.0f);
}

static id<MTLTexture> make_depth(id<MTLDevice> dev, NSUInteger w, NSUInteger h, const float *portal_vals) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [dev newTextureWithDescriptor:td];
    float *raw = malloc(w * h * sizeof(float));
    for (NSUInteger i = 0; i < w * h; i++) raw[i] = raw_from_portal(portal_vals[i]);
    [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:raw bytesPerRow:w * sizeof(float)];
    free(raw);
    return t;
}


extern void dm_test_encode_flat_gate(void *encoder, void *reset, void *reduce, void *decide,
                                     void *state, void *depth, int32_t reversedZ, int32_t flatGate);
extern void dm_test_record_flat_gate(void);

static int32_t g_reversed = 0;
static void run_step(id<MTLCommandQueue> q, id<MTLComputePipelineState> rb, id<MTLComputePipelineState> rd,
                     id<MTLComputePipelineState> dc, id<MTLTexture> dtex, id<MTLBuffer> sb) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    // Execute the flat-gate call site and encoder extracted from EngineBridge.swift.
    dm_test_encode_flat_gate((__bridge void *)ce, (__bridge void *)rb, (__bridge void *)rd, (__bridge void *)dc,
                             (__bridge void *)sb, (__bridge void *)dtex, g_reversed, 1);
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

int main(int argc, char **argv) { @autoreleasepool {
    if (argc == 2 && !strcmp(argv[1], "--record")) { dm_test_record_flat_gate(); return 0; }
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&err];
    if (!src) { fprintf(stderr, "read msl failed: %s\n", err.localizedDescription.UTF8String); return 1; }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) { fprintf(stderr, "compile msl failed: %s\n", err.localizedDescription.UTF8String); return 1; }
    id<MTLComputePipelineState> rb = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stereo_flat_reset"] error:&err];
    id<MTLComputePipelineState> rd = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stereo_flat_reduce"] error:&err];
    id<MTLComputePipelineState> dc = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stereo_flat_decide"] error:&err];
    id<MTLComputePipelineState> wp = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stereo_warp"] error:&err];
    if (!rb || !rd || !dc || !wp) { fprintf(stderr, "pipeline failed: %s\n", err.localizedDescription.UTF8String); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];

    const NSUInteger W = 64, H = 64, N = W * H;
    float *vals = malloc(N * sizeof(float));
    id<MTLBuffer> sb = [dev newBufferWithLength:sizeof(StereoFlatState) options:MTLResourceStorageModeShared];
    StereoFlatState *st = (StereoFlatState *)sb.contents;

    memset(st, 0, sizeof *st); st->scale = 1.0f;
    for (NSUInteger i = 0; i < N; i++) vals[i] = 0.50f;
    id<MTLTexture> t_flat = make_depth(dev, W, H, vals);
    run_step(q, rb, rd, dc, t_flat, sb);
    printf("uniform spread=%.4f flat=%u kind=%u scale=%.4f\n", st->logSpread, st->flat, st->logKind, st->scale);
    for (int f = 0; f < 11; f++) run_step(q, rb, rd, dc, t_flat, sb);
    printf("ramp_down_12 flat=%u scale=%.4f\n", st->flat, st->scale);

    memset(st, 0, sizeof *st); st->scale = 1.0f;
    for (NSUInteger y = 0; y < H; y++)
        for (NSUInteger x = 0; x < W; x++)
            vals[y * W + x] = (y < (H * 76) / 100) ? 0.2658f : 0.2790f;
    id<MTLTexture> t_story = make_depth(dev, W, H, vals);
    run_step(q, rb, rd, dc, t_story, sb);
    printf("story_two_plane flat=%u\n", st->flat);

    memset(st, 0, sizeof *st); st->scale = 1.0f;
    for (NSUInteger y = 0; y < H; y++)
        for (NSUInteger x = 0; x < W; x++)
            vals[y * W + x] = (y < (H * 92) / 100) ? 0.80f : 0.30f;
    id<MTLTexture> t_out = make_depth(dev, W, H, vals);
    run_step(q, rb, rd, dc, t_out, sb);
    printf("outliers spread=%.4f flat=%u\n", st->logSpread, st->flat);

    for (NSUInteger y = 0; y < H; y++)
        for (NSUInteger x = 0; x < W; x++)
            vals[y * W + x] = (y < H / 2) ? 0.50f : 0.53f;
    id<MTLTexture> t_mid = make_depth(dev, W, H, vals);
    memset(st, 0, sizeof *st); st->flat = 1; st->scale = 0.0f;
    run_step(q, rb, rd, dc, t_mid, sb);
    printf("hyst_from_flat flat=%u\n", st->flat);
    memset(st, 0, sizeof *st); st->flat = 0; st->scale = 1.0f;
    run_step(q, rb, rd, dc, t_mid, sb);
    printf("hyst_from_3d flat=%u\n", st->flat);

    for (NSUInteger y = 0; y < H; y++)
        for (NSUInteger x = 0; x < W; x++)
            vals[y * W + x] = 0.20f + 0.60f * ((float)y / (float)(H - 1));
    id<MTLTexture> t_game = make_depth(dev, W, H, vals);
    memset(st, 0, sizeof *st); st->flat = 1; st->scale = 0.0f;
    run_step(q, rb, rd, dc, t_game, sb);
    printf("gameplay_enter_3d flat=%u kind=%u\n", st->flat, st->logKind);
    for (int f = 0; f < 11; f++) run_step(q, rb, rd, dc, t_game, sb);
    printf("ramp_up_12 flat=%u scale=%.4f\n", st->flat, st->scale);

    MTLTextureDescriptor *cd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
    cd.storageMode = MTLStorageModeShared; cd.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> ctex = [dev newTextureWithDescriptor:cd];
    uint8_t *rgba = malloc(W * H * 4);
    for (NSUInteger y = 0; y < H; y++)
        for (NSUInteger x = 0; x < W; x++) {
            uint8_t v = (x < W / 2) ? 255 : 0;
            rgba[(y * W + x) * 4 + 0] = v; rgba[(y * W + x) * 4 + 1] = v; rgba[(y * W + x) * 4 + 2] = v; rgba[(y * W + x) * 4 + 3] = 255;
        }
    [ctex replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:rgba bytesPerRow:W * 4];
    MTLTextureDescriptor *od = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:W height:H mipmapped:NO];
    od.storageMode = MTLStorageModeShared; od.usage = MTLTextureUsageShaderWrite;
    id<MTLTexture> lOut = [dev newTextureWithDescriptor:od], rOut = [dev newTextureWithDescriptor:od];
    uint8_t *lBuf = malloc(W * H * 4), *rBuf = malloc(W * H * 4);
    StereoParams p = {0, 0.05f, 0, 0, 0};

    memset(st, 0, sizeof *st); st->flat = 1; st->scale = 0.0f;
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:wp];
        [ce setTexture:ctex atIndex:0]; [ce setTexture:t_game atIndex:1]; [ce setTexture:lOut atIndex:2]; [ce setTexture:ctex atIndex:3]; [ce setTexture:rOut atIndex:4];
        [ce setBytes:&p length:sizeof p atIndex:0]; [ce setBuffer:sb offset:0 atIndex:1];
        [ce dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        [lOut getBytes:lBuf bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
        [rOut getBytes:rBuf bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
        int diff = 0;
        for (NSUInteger y = 0; y < H && !diff; y++)
            for (NSUInteger x = 8; x < W - 8 && !diff; x++)
                if (memcmp(lBuf + (y * W + x) * 4, rBuf + (y * W + x) * 4, 4) != 0) diff = 1;
        printf("warp_flat_zero_parallax diff=%d\n", diff);
    }
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:wp];
        [ce setTexture:ctex atIndex:0]; [ce setTexture:t_game atIndex:1]; [ce setTexture:lOut atIndex:2]; [ce setTexture:ctex atIndex:3]; [ce setTexture:rOut atIndex:4];
        [ce setBytes:&p length:sizeof p atIndex:0]; [ce setBuffer:nil offset:0 atIndex:1];
        [ce dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
        [lOut getBytes:lBuf bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
        [rOut getBytes:rBuf bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0];
        int diff = memcmp(lBuf, rBuf, W * H * 4) != 0;
        printf("warp_nil_nvn_parallax diff=%d\n", diff);
    }
    // Odd-sized texture and reversed depth, through the real Metal adapter.
    float odd_vals[33 * 17];
    for (int i = 0; i < 33 * 17; i++) odd_vals[i] = 0.15f + 0.65f * (float)(i % 33) / 32.0f;
    id<MTLTexture> t_forward = make_depth(dev, 33, 17, odd_vals);
    id<MTLTexture> t_reverse = make_depth(dev, 33, 17, odd_vals);
    float inverted[33 * 17];
    for (int i = 0; i < 33 * 17; i++) inverted[i] = 1.0f - raw_from_portal(odd_vals[i]);
    [t_reverse replaceRegion:MTLRegionMake2D(0, 0, 33, 17) mipmapLevel:0 withBytes:inverted bytesPerRow:33 * sizeof(float)];
    memset(st, 0, sizeof *st); st->scale = 1.0f;
    run_step(q, rb, rd, dc, t_forward, sb);
    StereoFlatState forward = *st;
    memset(st, 0, sizeof *st); st->scale = 1.0f;
    g_reversed = 1;
    run_step(q, rb, rd, dc, t_reverse, sb);
    g_reversed = 0;
    printf("reversed_odd seq=%u count=%u same=%d flat=%u\n", st->seq, st->count,
           memcmp(forward.hist, st->hist, sizeof forward.hist) == 0, st->flat);

    // With the flat gate disabled, the call site must not encode any of these passes.
    memset(st, 0, sizeof *st);
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        dm_test_encode_flat_gate((__bridge void *)ce, (__bridge void *)rb, (__bridge void *)rd, (__bridge void *)dc,
                                 (__bridge void *)sb, (__bridge void *)t_forward, 0, 0);
        [ce endEncoding]; [cb commit]; [cb waitUntilCompleted];
    }
    printf("disabled_gate seq=%u\n", st->seq);

    free(vals); free(rgba); free(lBuf); free(rBuf);
    return 0;
} }
"""
        with tempfile.TemporaryDirectory() as td:
            msl_path = Path(td) / 'stereo.metal'
            msl_path.write_text(msl)
            binp = _build_flat_gate_program(td, harness)
            if record_only:
                return subprocess.run([str(binp), '--record'], capture_output=True, text=True, check=True).stdout
            return subprocess.run([str(binp), str(msl_path)], capture_output=True, text=True, check=True).stdout

    def test_flat_gate_encoder_dispatch_sequence(self):
        # Compiled Swift test: the encoder extracted from EngineBridge.swift records into a fake encoder.
        recorded = self._run_flat_gpu_harness(record_only=True)
        expected = []
        for w, h, gw, gh, rev in [(64, 64, 32, 32, 0), (65, 33, 33, 17, 1), (1, 1, 1, 1, 0)]:
            expected += [
                f'CASE {w} {h} {rev}',
                'pipeline reset',
                'buffer state offset=0 index=0',
                'dispatch 256x1x1 group 256x1x1',
                'barrier buffers',
                'pipeline reduce',
                f'texture depth {w}x{h} index=0',
                'buffer state offset=0 index=0',
                f'bytes {rev} length=4 index=1',
                f'dispatch {gw}x{gh}x1 group 16x16x1',
                'barrier buffers',
                'pipeline decide',
                'buffer state offset=0 index=0',
                'dispatch 1x1x1 group 1x1x1',
                'barrier buffers',
            ]
        self.assertEqual(recorded.splitlines(), expected)

    def test_split_at_wipe_wiring(self):
        # Compiled behavioural check: run real pre_draw + end_rp + load_rp + reopen_rp + resume_rp
        # via VkStereoPassJoinTests and verify runtime split order, store/load actions, and cap enforcement.
        if VkStereoPassJoinTests._join_lines is None:
            VkStereoPassJoinTests().test_joined_passes_and_mid_join_wipe_split_behavior()
        lines = VkStereoPassJoinTests._join_lines
        self.assertEqual(lines['wipedraw'], 'ok=1 samples_target=1 wipe_copies=1 enc_ended=1 resumes=1 joined=0 join_chk=0 wipe_splits=1 re_open=1')
        self.assertEqual(lines['wipe_load_after'], 'd_load=1 c_load=1')

    def test_deferred_snapshot_waits_for_external_depth(self):
        # Compiled behavioural test: run real stereo_depth_snapshot from nvn_mtl.m on deferred and immediate paths.
        got = self._run_snapshot_harness(diag=0)
        self.assertEqual(got['def_ext'], 'copy,RO_Q_BLOCK_BEGIN,wait:77,RO_Q_BLOCK_END,RO_COMMIT_REAL,RO_SIGNAL:1')
        self.assertEqual(got['imm_ext'], 'copy,wait:88,commit,signal:2')
        self.assertEqual(got['def_nvn'], 'copy,RO_COMMIT_REAL,RO_SIGNAL:3')
        self.assertEqual(got['imm_nvn'], 'copy,commit,signal:4')

    def test_flat_decide_logic(self):
        # Compiled Metal GPU test covering the full histogram, percentiles, hysteresis and 12-frame ramp.
        out = self._run_flat_gpu_harness()
        got = dict(line.split(' ', 1) for line in out.strip().splitlines())
        self.assertEqual(got['uniform'], 'spread=0.0000 flat=1 kind=1 scale=0.9167')
        self.assertEqual(got['ramp_down_12'], 'flat=1 scale=0.0000')
        self.assertEqual(got['story_two_plane'], 'flat=1')
        self.assertEqual(got['outliers'], 'spread=0.0000 flat=1')
        self.assertEqual(got['hyst_from_flat'], 'flat=1')
        self.assertEqual(got['hyst_from_3d'], 'flat=0')
        self.assertEqual(got['gameplay_enter_3d'], 'flat=0 kind=2')
        self.assertEqual(got['ramp_up_12'], 'flat=0 scale=1.0000')

    def test_nvn_frames_skip_flat_gate(self):
        # Compiled Swift behavioural test: extract real flatGateForNVN and flatGateEnabled from EngineBridge.swift,
        # compile with swiftc, and run with DM_STEREO_FLAT_NVN unset and =1.
        swift = (REPO / 'dm/ios/Sources/Vision/EngineBridge.swift').read_text()
        m_env = re.search(r'^\s*(private static let flatGateForNVN\s*=.*)$', swift, re.M)
        m_fn = re.search(r'^\s*(static func flatGateEnabled\(depthExternal: Bool\) -> Bool \{[^}]*\})$', swift, re.M)
        self.assertIsNotNone(m_env, 'flatGateForNVN not found')
        self.assertIsNotNone(m_fn, 'flatGateEnabled not found')
        driver = (
            'import Foundation\n'
            'enum Gate {\n'
            f'    {m_env.group(1)}\n'
            f'    {m_fn.group(1)}\n'
            '}\n'
            'print("nvn=\\(Gate.flatGateEnabled(depthExternal: false)) ext=\\(Gate.flatGateEnabled(depthExternal: true))")\n'
        )
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / 'flat_gate.swift'
            bf = Path(td) / 'flat_gate'
            sf.write_text(driver)
            sc = subprocess.run(['xcrun', 'swiftc', str(sf), '-o', str(bf)], capture_output=True, text=True)
            self.assertEqual(sc.returncode, 0, sc.stderr)
            env_off = {k: v for k, v in os.environ.items() if k != 'DM_STEREO_FLAT_NVN'}
            out_off = subprocess.run([str(bf)], env=env_off, capture_output=True, text=True, check=True).stdout.strip()
            self.assertEqual(out_off, 'nvn=false ext=true')
            env_on = dict(env_off, DM_STEREO_FLAT_NVN='1')
            out_on = subprocess.run([str(bf)], env=env_on, capture_output=True, text=True, check=True).stdout.strip()
            self.assertEqual(out_on, 'nvn=true ext=true')

    def test_nvn_picker_and_snapshot_regression_guard(self):
        # Compiled behavioural check: NVN snapshot (ext_ev_val=0) never waits on ext_ev, and
        # stereo_pick_depth has zero searly/wipe dependency.
        got = self._run_snapshot_harness(diag=0)
        self.assertNotIn('wait:', got['def_nvn'])
        self.assertNotIn('wait:', got['imm_nvn'])
        m = NVN_MTL_M.read_text()
        pick = extract_fn(m, 'static id<MTLTexture> stereo_pick_depth(')
        self.assertNotIn('searly', pick)
        self.assertNotIn('wipe', pick)


class VkStereoPassJoinTests(unittest.TestCase):
    # Upstream Vulkan render-pass joining (hold_rp/join_rp) integrated with visionOS stereo tracking.
    _join_lines = None

    @classmethod
    def setUpClass(cls):
        cls._join_lines = None

    def test_hold_rp_and_join_rp_visionos_wiring(self):
        # Behavioural replacement for the former source-text checks of hold_rp/join_rp: the compiled harness runs the real
        # hold_rp, join_rp and vk_stereo_pass_begin. Platform guards stay source checks, since the harness builds for visionOS only.
        vk = HLE_VK_M.read_text()
        join = extract_fn(vk, 'static int join_rp(')
        self.assertIn('#if TARGET_OS_VISION', join)
        if type(self)._join_lines is None:
            self.test_joined_passes_and_mid_join_wipe_split_behavior()
        lines = type(self)._join_lines
        # hold_rp no longer refuses to hold a pass while stereo tracking is on (tracking is on throughout the harness)
        self.assertEqual(lines['hold'].split()[0], 'on=1')
        # the join commits while tracking is on, keeps the encoder open, and records the joined pass as a second stereo pass
        self.assertEqual(lines['join'], 'ok=1 joined=1 join_chk=1 njoin=1 enc_ended=0 st_d=1 passes=2 cur=1')
        # the closing hooks ran for the held pass before the joined pass opened: its region was flushed and recorded,
        # and it was not counted as a later clear
        self.assertEqual(lines['p1'], 'load=2 later_uses=1 later_clears=0 rstate=1 region=0,0..1280,720')
        # the joined pass loads depth: it does not inherit the held pass's Clear from the reused descriptor, and its depth is stored
        self.assertEqual(lines['p2'], 'load=1 dontcare=0 searly_have=1 searly_reg=0,0..1280,720')
        # with tracking off, a full-area join keeps upstream's depth store action (DONT_CARE here)
        self.assertEqual(lines['join_off'], 'ok=1 st_d_dontcare=1')

    def test_joined_passes_and_mid_join_wipe_split_behavior(self):
        vk = HLE_VK_M.read_text()
        m = NVN_MTL_M.read_text()

        fn_rect_covers = extract_fn(vk, 'static int rect_covers_tex(')
        fn_store_a = [l for l in vk.splitlines() if l.startswith('static MTLStoreAction store_a(')][0]
        fn_tex_root = [l for l in vk.splitlines() if l.startswith('static id<MTLTexture> tex_root(')][0]
        fn_same_target = extract_fn(vk, 'static int same_target(')
        fn_hold_rp = extract_fn(vk, 'static int hold_rp(')
        fn_join_rp = extract_fn(vk, 'static int join_rp(')
        fn_region_flush = extract_fn(vk, 'static void vk_stereo_region_flush(')
        fn_pass_begin = extract_fn(vk, 'static void vk_stereo_pass_begin(')
        fn_stereo_root = extract_fn(vk, 'static const void *vk_stereo_root(')
        fn_pass_area = extract_fn(vk, 'static void vk_stereo_pass_area(')
        fn_region_accum = extract_fn(vk, 'static void vk_stereo_region_accum(')
        fn_note_wipe = extract_fn(vk, 'static int vk_stereo_note_wipe(')
        fn_draw_geom = extract_fn(vk, 'static void vk_stereo_draw_geom(')
        fn_cpass_begin = extract_fn(vk, 'static void vk_stereo_cpass_begin(')
        fn_re_state_reset = extract_fn(vk, 'static inline void re_state_reset(')
        fn_keep = extract_fn(vk, 'static MTLStoreAction keep(')
        fn_end_blit = [l for l in vk.splitlines() if l.startswith('static void end_blit(')][0]
        fn_end_comp = [l for l in vk.splitlines() if l.startswith('static void end_comp(')][0]
        fn_end_rp = extract_fn(vk, 'static void end_rp(')
        fn_wipe_reserve = vk[vk.index('// Each kept-wipe split reopens the render encoder'):vk.index('#endif\n\nstatic void load_rp(')]
        fn_load_rp = extract_fn(vk, 'static void load_rp(')
        fn_reopen_rp = extract_fn(vk, 'static void reopen_rp(')
        fn_pipe_stores = extract_fn(vk, 'static int pipe_stores(')
        fn_shader_set = extract_fn(vk, 'static VkDescriptorSet shader_set(')
        fn_samples_target = extract_fn(vk, 'static int samples_target(')
        fn_vert_stage = [l for l in vk.splitlines() if l.startswith('static int vert_stage_of(')][0]
        fn_pre_draw = extract_fn(vk, 'static int pre_draw(')
        cut = fn_pre_draw.index('    if (s->applied != p) {')
        assert fn_pre_draw.index('if (s->joined && (s->join_chk') < cut
        fn_pre_draw = fn_pre_draw[:cut] + '    return 1;\n}\n'

        fn_ext_pass_begin = extract_fn(m, 'void mtl_stereo_ext_pass_begin(')
        fn_ext_draw = extract_fn(m, 'void mtl_stereo_ext_draw(')
        fn_ext_pass_end = extract_fn(m, 'void mtl_stereo_ext_pass_end(')
        fn_ext_pass_area = extract_fn(m, 'void mtl_stereo_ext_pass_area(')
        fn_ext_pass_region = extract_fn(m, 'void mtl_stereo_ext_pass_region(')
        fn_wipe_rule = extract_fn(m, 'static int stereo_wipe_draw(')
        fn_fullcov = extract_fn(m, 'static int stereo_fullcov_always(')
        fn_replaces = extract_fn(m, 'static int searly_wipe_replaces(')
        fn_ring_choose = extract_fn(m, 'static int searly_ring_choose(')
        fn_note_draw = extract_fn(m, 'int mtl_stereo_ext_note_draw(')
        fn_pass_copy = extract_fn(m, 'void mtl_stereo_ext_pass_copy(')

        harness = r'''
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <os/lock.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#undef TARGET_OS_VISION
#define TARGET_OS_VISION 1

typedef struct { int32_t x, y; } VkOffset2D;
typedef struct { uint32_t width, height; } VkExtent2D;
typedef struct { VkOffset2D offset; VkExtent2D extent; } VkRect2D;
typedef struct { float x, y, width, height, minDepth, maxDepth; } VkViewport;
typedef int VkAttachmentLoadOp;
typedef int VkAttachmentStoreOp;
typedef uint32_t VkFormat;
enum { VK_ATTACHMENT_LOAD_OP_LOAD = 0, VK_ATTACHMENT_LOAD_OP_CLEAR = 1, VK_ATTACHMENT_LOAD_OP_DONT_CARE = 2 };
enum { VK_ATTACHMENT_STORE_OP_STORE = 0, VK_ATTACHMENT_STORE_OP_DONT_CARE = 1 };
enum { MAX_VIEWPORTS = 8, EDS_VP_COUNT = 1u << 3, EDS_SC_COUNT = 1u << 4 };
static inline uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
static inline uint32_t max_viewports(void) { return MAX_VIEWPORTS; }
static inline unsigned long mip_extent(unsigned long v, NSUInteger lv) { unsigned long r = v >> lv; return r ? r : 1; }

@interface FakeTex : NSObject
@property NSUInteger width, height, sampleCount, arrayLength, parentRelativeLevel, parentRelativeSlice;
@property MTLPixelFormat pixelFormat;
@property MTLTextureType textureType;
@property MTLStorageMode storageMode;
@property (strong) FakeTex *parentTexture;
@property (strong) id buffer;
@end
@implementation FakeTex @end

@interface FakeAtt : NSObject
@property (strong) FakeTex *texture;
@property (strong) id resolveTexture;
@property NSUInteger level, slice;
@property MTLLoadAction loadAction;
@property double clearDepth;
@property MTLStoreAction storeAction;
@property NSUInteger resolveLevel, resolveSlice;
@end
@implementation FakeAtt @end

@interface FakeRPD : NSObject
@property (strong) NSArray<FakeAtt *> *colorAttachments;
@property (strong) FakeAtt *depthAttachment;
@property (strong) FakeAtt *stencilAttachment;
@end
@implementation FakeRPD
+ (instancetype)renderPassDescriptor { return [self new]; }
- (instancetype)init {
    self = [super init];
    NSMutableArray *a = [NSMutableArray arrayWithCapacity:8];
    for (int i = 0; i < 8; i++) [a addObject:[FakeAtt new]];
    _colorAttachments = a;
    _depthAttachment = [FakeAtt new];
    _stencilAttachment = [FakeAtt new];
    return self;
}
@end

static int g_enc_ended = 0;
@interface FakeEnc : NSObject
@property int ended;
@end
@implementation FakeEnc
- (void)endEncoding { self.ended = 1; g_enc_ended++; }
- (void)setColorStoreAction:(MTLStoreAction)a atIndex:(NSUInteger)i { (void)a; (void)i; }
- (void)setDepthStoreAction:(MTLStoreAction)a { (void)a; }
- (void)setStencilStoreAction:(MTLStoreAction)a { (void)a; }
- (void)setRenderPipelineState:(id)p { (void)p; }
- (void)setDepthStencilState:(id)p { (void)p; }
- (void)setTriangleFillMode:(MTLTriangleFillMode)m { (void)m; }
- (void)setDepthClipMode:(MTLDepthClipMode)m { (void)m; }
- (void)setDepthBias:(float)a slopeScale:(float)b clamp:(float)c { (void)a; (void)b; (void)c; }
- (void)setBlendColorRed:(float)r green:(float)g blue:(float)b alpha:(float)a { (void)r; (void)g; (void)b; (void)a; }
- (void)setStencilFrontReferenceValue:(uint32_t)f backReferenceValue:(uint32_t)b { (void)f; (void)b; }
- (void)setCullMode:(MTLCullMode)m { (void)m; }
- (void)setFrontFacingWinding:(MTLWinding)w { (void)w; }
@end

@interface FakeCB : NSObject
@end
@implementation FakeCB
- (id)renderCommandEncoderWithDescriptor:(id)d { (void)d; return [FakeEnc new]; }
- (id)blitCommandEncoder { return nil; }
@end

typedef struct { int has_d, has_s; } fmt_t;
static fmt_t g_fmt_col = {0, 0}, g_fmt_d = {1, 0};
static const fmt_t *fmt_of(VkFormat f) { return f == 1 ? &g_fmt_d : &g_fmt_col; }
static int fmt_has_depth(const fmt_t *f) { return f->has_d; }
static int fmt_has_stencil(const fmt_t *f) { return f->has_s; }

typedef struct { int swap; } vk_img_t;
typedef struct { __unsafe_unretained id<MTLTexture> tex; vk_img_t *img; } vk_view_t;
typedef struct { VkFormat fmt; VkAttachmentLoadOp load, sload; VkAttachmentStoreOp store, sstore; } ratt;
typedef struct { uint32_t ncol; int col[8], res[8], depth; ratt att[10]; } *VkRenderPass;
typedef struct { uint32_t w, h, layers, n; vk_view_t *v[10]; } *VkFramebuffer;
typedef struct { VkRenderPass rp; VkFramebuffer fb; VkRect2D area; } c_brp;
typedef struct { char kind; uint8_t set, slot; uint16_t count, binding; } shres;
typedef struct { int nres; uint8_t geom_out_prim; shres *res; } shinfo;
typedef int VkDescriptorType;
typedef int VkStencilOpState;
typedef int VkCullModeFlags;
typedef void *VkBuffer;
typedef unsigned long VkDeviceSize;
enum { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE = 3, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER = 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC = 9 };
typedef struct { uint32_t binding, count, base; VkDescriptorType type; } lbind;
typedef struct { lbind b[4]; int8_t idx[128]; } *VkDescriptorSetLayout;
typedef struct { id<MTLTexture> tex; } desc_t;
typedef struct { VkDescriptorSetLayout L; void *pool; desc_t *d; } *VkDescriptorSet;
enum { ST_VERT, ST_FRAG, ST_COMP, ST_TESS_VERT, ST_TESS_CTRL, ST_TESS_EVAL, ST_GEOM, ST_COUNT };
enum { DBND_OFF, DBND_TEST, DBND_EMPTY };
enum { EDS_CULL = 1u << 0, EDS_WIND = 1u << 1, EDS_DB_EN = 1u << 9, EDS_DSS_MASK_PLACEHOLDER = 0 };
enum { VK_CULL_MODE_FRONT_AND_BACK = 3 };
enum { EDS_STRIDE = 1u << 5, EDS_DTEST = 1u << 6, EDS_DWRITE = 1u << 7, EDS_DCMP = 1u << 8 };
typedef struct {
    uint32_t eds, nviewport;
    MTLViewport *vp; VkRect2D *sc;
    uint8_t stereo_colour_off;
    id pso;
    const shinfo *vs, *tc, *te, *gs, *fs;
    int stores, told, logic, cull_both, geom, db_ok, db_en, dyn_db, dbk, input_points;
    int has_depth, dtest, dwrite; MTLCompareFunction dcmp;
    float db[2];
    uint32_t nset; VkDescriptorSetLayout set[8];
    uint64_t compat[8];
    int dyn_smask, dyn_sref, dyn_bias, dyn_blend, bias, has_stencil, stencil;
    MTLCullMode cull; MTLWinding wind; MTLTriangleFillMode fill; MTLDepthClipMode clip;
    float bias_c, bias_s, bias_cl, blend[4]; uint32_t sref_f, sref_b;
    id dss;
    uint32_t vb_mask; uint8_t vb_slot[14]; uint32_t vb_stride[14];
    VkStencilOpState sf, sb;
} *VkPipeline;
typedef void *VkQueryPool;

typedef struct {
    uint64_t v;
    uint32_t nvis, cap;
#if TARGET_OS_VISION
    uint32_t wipe_splits, wipe_limit;
#endif
} subq_t;

typedef struct {
    __unsafe_unretained id cb;
    __strong id re;   // strong like rs_t.re: a resumed encoder is otherwise released before the next use
    __unsafe_unretained id be;
    __unsafe_unretained id ce;
    VkPipeline pipe;
    subq_t *sq;
    struct { VkDescriptorSet s; uint64_t compat; } set[8];
    const void *cmd;
    uint64_t enc_id;
    int have_cull, have_wind, have_db_en, db_en, have_db, have_dtest, dtest, have_dwrite, dwrite, have_dcmp;
    int have_blend, have_bias, d_dirty, s_dirty, eds_dirty, dyn_unused;
    MTLCompareFunction dcmp;
    VkCullModeFlags cull; MTLWinding wind;
    float blend[4], bias[3], db[2], db_cur[2];
    uint32_t sdyn[3][2]; int sdyn_set[3];
    VkStencilOpState sop[2]; int have_sop[2], have_stest, stest;
    VkBuffer vb[14]; VkDeviceSize vbo[14], vbs[14]; uint32_t vb_smask;
    __unsafe_unretained FakeRPD *rpd;
    const fmt_t *rt_color[8];
    MTLStoreAction st_col[8], st_d, st_s;
    int cut;
    VkRect2D rp_area;
    __unsafe_unretained id<MTLTexture> rp_res[8];
    int sdg_cp_active, sdg_cp_detail;
    struct vk_stereo_region {
        int active, cached, seen, valid, invalid;
        uint32_t nv, ns;
        double x0, y0, x1, y1;
        double vp[MAX_VIEWPORTS][4];
        VkRect2D sc[MAX_VIEWPORTS];
    } sreg;
    int held, joined, join_chk, stored;
    __unsafe_unretained id<MTLTexture> rt_root[10];
    uint32_t nroot;
    VkQueryPool aq;
    uint32_t rt_w, rt_h, rt_layers;
    VkPipeline applied;
    __unsafe_unretained id cur_dss;
    int vp_dirty, sc_dirty, db_live;
    uint32_t vb_dirty, res_dirty, pc_dirty;
    int enc_cull, enc_wind, enc_fill, enc_clip;
    uint32_t vp_n, sc_n, have_vp, have_sc;
    VkViewport vp[MAX_VIEWPORTS];
    VkRect2D sc[MAX_VIEWPORTS];
} rs_t;

static uint64_t g_n_join = 0;

static int g_track = 1, g_diag = 0, g_portal = 1;
static int stereo_track_on(void) { return g_track; }
static int stereo_diag_on(void) { return g_diag; }
static int stereo_portal_on(void) { return g_portal; }
static int mtl_stereo_tracking(void) { return g_track; }
static int mtl_stereo_diag_enabled(void) { return g_diag; }

typedef struct { void *tex; unsigned long w, h; uint32_t fmt; int swap; unsigned long level; } mtl_sdg_tex;
static int g_cpass_begins = 0, g_cpass_ends = 0;
static void mtl_stereo_ext_cpass_begin(int32_t x, int32_t y, uint32_t w, uint32_t h, int hd, int nc, const mtl_sdg_tex *c) { (void)x;(void)y;(void)w;(void)h;(void)hd;(void)nc;(void)c; g_cpass_begins++; }
static void mtl_stereo_ext_cpass_end(void) { g_cpass_ends++; }
static void mtl_stereo_ext_draw_geom(const float *vp, uint32_t nvp, const int32_t *sc, uint32_t nsc) { (void)vp;(void)nvp;(void)sc;(void)nsc; }

#define MLOG(...) ((void)0)
#define SDG_MAX 64
typedef struct {
    uint64_t pass, later_first;
    const void *depth; void *depth_ref;
    unsigned long w, h, samples, layers, level, slice;
    uint32_t dfmt, draws, dw_draws, later_uses, later_clears;
    uint16_t cmp; int layered, memless, load, store_known, dontcare, dt_off, dw_seen, nc;
    double clear; uint32_t cfmt[8];
} sdg_pass;
typedef struct {
    int known, ncolors, region_state;
    int32_t ax, ay; uint32_t aw, ah;
    const void *ctex[8]; unsigned long cw[8], ch[8]; uint32_t cfmt[8];
    double rx0, ry0, rx1, ry1;
} sdg_geom;
static sdg_pass g_sdg[SDG_MAX];
static sdg_geom g_sdg_geo[SDG_MAX];
static int g_sdg_n = 0, g_sdg_cur = -1;
static uint64_t g_sdg_passes = 0, g_sdg_ext_pass = 0, g_sdg_drop = 0;
static os_unfair_lock g_sdg_mu = OS_UNFAIR_LOCK_INIT;
static const void *sdg_root_ptr(void *p) { return p; }

static id<MTLSharedEvent> g_sdepth_ev = nil;
@SEARLY_STATE@
static const void *searly_root(void *p) {
    FakeTex *t = (__bridge FakeTex *)p;
    while (t.parentTexture) t = t.parentTexture;
    return (__bridge const void *)t;
}
static uint64_t searly_cur_pass_locked_sdg(void) {
    uint64_t pass = 0;
    os_unfair_lock_lock(&g_sdg_mu);
    if (g_sdg_cur >= 0) pass = g_sdg[g_sdg_cur].pass;
    os_unfair_lock_unlock(&g_sdg_mu);
    return pass;
}

@EXT_PASS_BEGIN@
@EXT_DRAW@
@EXT_PASS_END@
@EXT_PASS_AREA@
@EXT_PASS_REGION@
@WIPE_RULE@
@FULLCOV@
@REPLACES@
@RING_CHOOSE@
static uint64_t now_ns(void);
@NOTE_DRAW@
@PASS_COPY@

#define MTLRenderPassDescriptor FakeRPD
#define RED1(...) ((void)0)
#define LOG(...) ((void)0)
static id<MTLDevice> g_dev;
static id<MTLDepthStencilState> g_dss_off;
static uint64_t g_enc_id, g_n_resume, g_n_skip;
static uint64_t g_vk_wipe_cap_skips, g_vk_wipe_cap_last_log;
static uint64_t now_ns(void) { return 1; }
static int mtl_depth_bounds_hw(void) { return 0; }
static MTLPrimitiveType draw_prim(const rs_t *s, int *fan) { (void)s; *fan = 0; return MTLPrimitiveTypeTriangle; }
static void fan_prepare(rs_t *s, const void *h) { (void)s; (void)h; }
static void occ_start(rs_t *s) { (void)s; }
static void apply_viewports(rs_t *s, VkPipeline p) { (void)s; (void)p; }
static void bind_res(rs_t *s, VkPipeline p, const shinfo *sh, int st) { (void)s; (void)p; (void)sh; (void)st; }
static int bind_args(rs_t *s, VkPipeline p, const shinfo *sh, int st) { (void)s; (void)p; (void)sh; (void)st; return 1; }
static void bind_push(rs_t *s, VkPipeline p, const shinfo *sh, int st) { (void)s; (void)p; (void)sh; (void)st; }
static int g_wipe_copies = 0;
static void mtl_stereo_ext_wipe_copy(void *cb, void *depth) { (void)cb; (void)depth; g_wipe_copies++; }
static void mtl_stereo_diag_split_probe(void *cb, void *t, int k, double a, double b, double c, double d) { (void)cb;(void)t;(void)k;(void)a;(void)b;(void)c;(void)d; }
static void mtl_stereo_diag_pass_probe(void *cb, void *t, int k, double a, double b, double c, double d) { (void)cb;(void)t;(void)k;(void)a;(void)b;(void)c;(void)d; }
static void vk_stereo_cpass_draw(rs_t *s, VkPipeline p) { (void)s; (void)p; }
static int dbnd_resolve(int enable, float a, float b, float *out) { (void)enable; (void)a; (void)b; (void)out; return DBND_OFF; }
static MTLCullMode cull_mtl(VkCullModeFlags c) { return (MTLCullMode)c; }
typedef struct { int dtest, dwrite; uint8_t dcmp; int stest; uint8_t f_fail, f_pass, f_dfail, f_cmp, f_rmask, f_wmask, b_fail, b_pass, b_dfail, b_cmp, b_rmask, b_wmask; } dss_key_t;
static id dss_get(const dss_key_t *k) { (void)k; return nil; }
static id mem_buf(void *m) { (void)m; return nil; }
@RE_STATE_RESET@
@RECT_COVERS@
@STORE_A@
@REGION_FLUSH@
@PASS_BEGIN@
@STEREO_ROOT@
@PASS_AREA@
@REGION_ACCUM@
@NOTE_WIPE@
@DRAW_GEOM@
@CPASS_BEGIN@
@TEX_ROOT@
@SAME_TARGET@
@HOLD_RP@
@JOIN_RP@
@KEEP@
@END_BLIT@
@END_COMP@
@END_RP@
@WIPE_RESERVE@
@LOAD_RP@
typedef __typeof__(((rs_t *)0)->set[0]) replay_set;
@REOPEN_RP@
static void resume_rp(rs_t *s) { load_rp(s); reopen_rp(s); }
@PIPE_STORES@
@SHADER_SET@
@SAMPLES_TARGET@
@VERT_STAGE@
@PRE_DRAW@

static FakeTex *mk_tex(NSUInteger w, NSUInteger h, MTLPixelFormat pf) {
    FakeTex *t = [FakeTex new];
    t.width = w; t.height = h; t.sampleCount = 1; t.arrayLength = 1;
    t.pixelFormat = pf; t.textureType = MTLTextureType2D; t.storageMode = MTLStorageModePrivate;
    return t;
}

int main(void) { @autoreleasepool {
    memset(&g_searly_open, 0, sizeof g_searly_open);
    g_searly_open.slot = -1;

    FakeTex *colTex = mk_tex(1920, 1080, MTLPixelFormatBGRA8Unorm);
    FakeTex *depTex = mk_tex(1920, 1080, MTLPixelFormatDepth32Float);
    FakeTex *otherDep = mk_tex(1920, 1080, MTLPixelFormatDepth32Float);
    FakeRPD *rpd = [FakeRPD new];
    rpd.colorAttachments[0].texture = colTex;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.depthAttachment.texture = depTex;
    rpd.depthAttachment.loadAction = MTLLoadActionClear;
    rpd.depthAttachment.clearDepth = 1.0;

    FakeEnc *enc1 = [FakeEnc new];
    rs_t S; memset(&S, 0, sizeof S);
    S.re = enc1; S.rpd = rpd;
    S.rt_color[0] = &g_fmt_col;
    S.st_col[0] = MTLStoreActionStore;
    S.st_d = MTLStoreActionStore;
    S.st_s = MTLStoreActionStore;
    S.rt_w = 1920; S.rt_h = 1080; S.rt_layers = 1;
    S.rp_area = (VkRect2D){{0, 0}, {1920, 1080}};

    int hold_on = hold_rp(&S);
    S.aq = (void *)1;
    int hold_aq = hold_rp(&S);
    S.aq = NULL;
    printf("hold on=%d aq=%d\n", hold_on, hold_aq);

    vk_stereo_pass_begin(rpd, 1, 1, 1.0, S.st_d);
    vk_stereo_pass_area(&S, rpd);
    struct { uint32_t eds, nviewport; MTLViewport *vp; VkRect2D *sc; uint8_t stereo_colour_off; } scene_p = {0, 1, NULL, NULL, 0};
    S.have_vp = 1; S.vp[0] = (VkViewport){0, 0, 1280, 720, 0, 1};
    S.have_sc = 1; S.sc[0] = (VkRect2D){{0, 0}, {1280, 720}};
    for (int i = 0; i < 150; i++) {
        int w = vk_stereo_note_wipe(&S, (VkPipeline)&scene_p, 1, MTLCompareFunctionLess);
        if (w) { printf("FAIL unexpected wipe on scene draw\n"); return 1; }
        mtl_stereo_ext_draw(1, MTLCompareFunctionLess, 1);
        vk_stereo_draw_geom(&S, (VkPipeline)&scene_p, 1);
    }

    vk_img_t img_c = {0}, img_d = {0};
    vk_view_t vc = {(__bridge id<MTLTexture>)((__bridge void *)colTex), &img_c};
    vk_view_t vd = {(__bridge id<MTLTexture>)((__bridge void *)depTex), &img_d};
    vk_view_t vd_other = {(__bridge id<MTLTexture>)((__bridge void *)otherDep), &img_d};
    struct { uint32_t ncol; int col[8], res[8], depth; ratt att[10]; } rp2;
    memset(&rp2, 0, sizeof rp2);
    rp2.ncol = 1; rp2.col[0] = 0; rp2.res[0] = -1; rp2.depth = 1;
    for (int i = 1; i < 8; i++) { rp2.col[i] = -1; rp2.res[i] = -1; }
    rp2.att[0] = (ratt){0, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, VK_ATTACHMENT_STORE_OP_STORE};
    rp2.att[1] = (ratt){1, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE};
    struct { uint32_t w, h, layers, n; vk_view_t *v[10]; } fb2 = {1920, 1080, 1, 2, {&vc, &vd}};
    c_brp c2 = {(VkRenderPass)&rp2, (VkFramebuffer)&fb2, {{0, 0}, {1920, 1080}}};

    struct { uint32_t w, h, layers, n; vk_view_t *v[10]; } fb_bad = {1920, 1080, 1, 2, {&vc, &vd_other}};
    c_brp c_bad = {(VkRenderPass)&rp2, (VkFramebuffer)&fb_bad, {{0, 0}, {1920, 1080}}};
    int j_bad = join_rp(&S, &c_bad);
    printf("bad_join ok=%d passes=%d cur=%d enc_ended=%d\n", j_bad, g_sdg_n, g_sdg_cur, g_enc_ended);

    int j_ok = join_rp(&S, &c2);
    printf("join ok=%d joined=%d join_chk=%d njoin=%llu enc_ended=%d st_d=%lu passes=%d cur=%d\n",
           j_ok, S.joined, S.join_chk, (unsigned long long)g_n_join, g_enc_ended, (unsigned long)S.st_d, g_sdg_n, g_sdg_cur);
    printf("p1 load=%d later_uses=%u later_clears=%u rstate=%d region=%.0f,%.0f..%.0f,%.0f\n",
           g_sdg[0].load, g_sdg[0].later_uses, g_sdg[0].later_clears, g_sdg_geo[0].region_state,
           g_sdg_geo[0].rx0, g_sdg_geo[0].ry0, g_sdg_geo[0].rx1, g_sdg_geo[0].ry1);
    printf("p2 load=%d dontcare=%d searly_have=%d searly_reg=%.0f,%.0f..%.0f,%.0f\n",
           g_sdg[1].load, g_sdg[1].dontcare, g_searly_open.t[0].have,
           g_searly_open.t[0].x0, g_searly_open.t[0].y0, g_searly_open.t[0].x1, g_searly_open.t[0].y1);

    struct { uint32_t eds, nviewport; MTLViewport *vp; VkRect2D *sc; uint8_t stereo_colour_off; } wipe_p = {0, 1, NULL, NULL, 1};
    int wipe_hit = vk_stereo_note_wipe(&S, (VkPipeline)&wipe_p, 1, MTLCompareFunctionAlways);
    if (wipe_hit) {
        [S.re endEncoding]; S.re = nil; S.cut = 1;
        rpd.depthAttachment.loadAction = MTLLoadActionLoad;
        FakeEnc *enc2 = [FakeEnc new]; S.re = enc2; S.cut = 0;
        re_state_reset(&S);
    }
    printf("wipe hit=%d joined_after=%d join_chk_after=%d enc_ended=%d cur_pass=%d wipe_pass=%llu wipe_draw=%u best_scene=%u\n",
           wipe_hit, S.joined, S.join_chk, g_enc_ended, g_sdg_cur,
           (unsigned long long)g_searly_open.pass, g_searly_open.wipe_draw, g_searly_open.best_scene);


    // Scene pass joined into a wipe pass: the wipe draw goes through the real pre_draw, which decides the pre-wipe split
    // and then the joined-target split. The wipe pipeline samples the joined colour target, so a joined-target split would
    // happen if the wipe split had not already ended the join.
    g_track = 1;
    memset(&g_sdg, 0, sizeof g_sdg); memset(&g_sdg_geo, 0, sizeof g_sdg_geo);
    g_sdg_n = 0; g_sdg_cur = -1; g_sdg_passes = 0;
    memset(&g_searly_open, 0, sizeof g_searly_open); g_searly_open.slot = -1;
    g_enc_ended = 0; g_wipe_copies = 0; g_n_resume = 0;

    FakeCB *cb = [FakeCB new];
    FakeEnc *enc3 = [FakeEnc new];
    FakeRPD *rpd3 = [FakeRPD new];
    rpd3.colorAttachments[0].texture = colTex;
    rpd3.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd3.depthAttachment.texture = depTex;
    rpd3.depthAttachment.loadAction = MTLLoadActionClear;
    rpd3.depthAttachment.clearDepth = 1.0;
    rs_t W; memset(&W, 0, sizeof W);
    W.cb = cb; W.re = enc3; W.rpd = rpd3;
    W.rt_color[0] = &g_fmt_col;
    W.st_col[0] = MTLStoreActionStore; W.st_d = MTLStoreActionStore; W.st_s = MTLStoreActionStore;
    W.rt_w = 1920; W.rt_h = 1080; W.rt_layers = 1;
    W.rp_area = (VkRect2D){{0, 0}, {1920, 1080}};
    subq_t Q; memset(&Q, 0, sizeof Q);
    vk_stereo_wipe_reserve(&Q);
    W.sq = &Q;

    vk_stereo_pass_begin(rpd3, 1, 1, 1.0, W.st_d);
    vk_stereo_pass_area(&W, rpd3);
    W.have_vp = 1; W.vp[0] = (VkViewport){0, 0, 1280, 720, 0, 1};
    W.have_sc = 1; W.sc[0] = (VkRect2D){{0, 0}, {1280, 720}};
    for (int i = 0; i < 150; i++) {
        int w = vk_stereo_note_wipe(&W, (VkPipeline)&scene_p, 1, MTLCompareFunctionLess);
        if (w) { printf("FAIL unexpected wipe on scene draw (join into wipe)\n"); return 1; }
        mtl_stereo_ext_draw(1, MTLCompareFunctionLess, 1);
        vk_stereo_draw_geom(&W, (VkPipeline)&scene_p, 1);
    }
    int held_ok = hold_rp(&W);
    int jw = join_rp(&W, &c2);
    printf("wipejoin hold=%d join=%d joined=%d join_chk=%d enc_ended=%d passes=%d\n", held_ok, jw, W.joined, W.join_chk, g_enc_ended, g_sdg_n);

    shres fres = {'t', 0, 0, 1, 0};
    shinfo fsi; memset(&fsi, 0, sizeof fsi); fsi.nres = 1; fsi.res = &fres;
    static struct {
        uint32_t eds, nviewport; MTLViewport *vp; VkRect2D *sc; uint8_t stereo_colour_off; id pso;
        const shinfo *vs, *tc, *te, *gs, *fs;
        int stores, told, logic, cull_both, geom, db_ok, db_en, dyn_db, dbk, input_points;
        int has_depth, dtest, dwrite; MTLCompareFunction dcmp; float db[2];
        uint32_t nset; VkDescriptorSetLayout set[8];
    } wipe_pipe;
    memset(&wipe_pipe, 0, sizeof wipe_pipe);
    wipe_pipe.nviewport = 1; wipe_pipe.stereo_colour_off = 1; wipe_pipe.pso = [NSObject new];
    wipe_pipe.fs = &fsi; wipe_pipe.stores = 1;
    wipe_pipe.has_depth = 1; wipe_pipe.dtest = 1; wipe_pipe.dwrite = 1; wipe_pipe.dcmp = MTLCompareFunctionAlways;
    lbind lb = {0, 1, 0};
    struct { lbind b[4]; int8_t idx[128]; } layout; memset(&layout, 0, sizeof layout);
    layout.b[0] = lb; for (int i = 0; i < 128; i++) layout.idx[i] = -1; layout.idx[0] = 0;
    desc_t dd[1]; dd[0].tex = (id<MTLTexture>)colTex;
    struct { VkDescriptorSetLayout L; void *pool; desc_t *d; } dset = {(VkDescriptorSetLayout)&layout, (void *)1, dd};
    W.set[0].s = (VkDescriptorSet)&dset;
    W.have_vp = 1; W.vp[0] = (VkViewport){0, 0, 1920, 1080, 0, 1};
    W.have_sc = 1; W.sc[0] = (VkRect2D){{0, 0}, {1920, 1080}};
    W.pipe = (VkPipeline)&wipe_pipe;
    int samples = samples_target(&W, W.pipe);
    int pd = pre_draw(&W);
    printf("wipedraw ok=%d samples_target=%d wipe_copies=%d enc_ended=%d resumes=%llu joined=%d join_chk=%d wipe_splits=%u re_open=%d\n",
           pd, samples, g_wipe_copies, g_enc_ended, (unsigned long long)g_n_resume, W.joined, W.join_chk, Q.wipe_splits, W.re != nil);
    printf("wipe_load_after d_load=%d c_load=%d\n", W.rpd.depthAttachment.loadAction == MTLLoadActionLoad, W.rpd.colorAttachments[0].loadAction == MTLLoadActionLoad);

    g_track = 0;
    int j_off = join_rp(&S, &c2);
    printf("join_off ok=%d st_d_dontcare=%d\n", j_off, S.st_d == MTLStoreActionDontCare);
} return 0; }
'''
        searly_state = _extract_block_between(m, '#define SEARLY_RING 3', '// Pure detection rule (unit-tested).')
        src_m = (
            harness
            .replace('@SEARLY_STATE@', searly_state)
            .replace('@EXT_PASS_BEGIN@', fn_ext_pass_begin)
            .replace('@EXT_DRAW@', fn_ext_draw)
            .replace('@EXT_PASS_END@', fn_ext_pass_end)
            .replace('@EXT_PASS_AREA@', fn_ext_pass_area)
            .replace('@EXT_PASS_REGION@', fn_ext_pass_region)
            .replace('@WIPE_RULE@', fn_wipe_rule)
            .replace('@FULLCOV@', fn_fullcov)
            .replace('@REPLACES@', fn_replaces)
            .replace('@RING_CHOOSE@', fn_ring_choose)
            .replace('@NOTE_DRAW@', fn_note_draw)
            .replace('@PASS_COPY@', fn_pass_copy)
            .replace('@RE_STATE_RESET@', fn_re_state_reset)
            .replace('@RECT_COVERS@', fn_rect_covers)
            .replace('@STORE_A@', fn_store_a)
            .replace('@REGION_FLUSH@', fn_region_flush)
            .replace('@PASS_BEGIN@', fn_pass_begin)
            .replace('@STEREO_ROOT@', fn_stereo_root)
            .replace('@PASS_AREA@', fn_pass_area)
            .replace('@REGION_ACCUM@', fn_region_accum)
            .replace('@NOTE_WIPE@', fn_note_wipe)
            .replace('@DRAW_GEOM@', fn_draw_geom)
            .replace('@CPASS_BEGIN@', fn_cpass_begin)
            .replace('@TEX_ROOT@', fn_tex_root)
            .replace('@SAME_TARGET@', fn_same_target)
            .replace('@HOLD_RP@', fn_hold_rp)
            .replace('@JOIN_RP@', fn_join_rp)
            .replace('@KEEP@', fn_keep)
            .replace('@END_BLIT@', fn_end_blit)
            .replace('@END_COMP@', fn_end_comp)
            .replace('@END_RP@', fn_end_rp)
            .replace('@WIPE_RESERVE@', fn_wipe_reserve)
            .replace('@LOAD_RP@', fn_load_rp)
            .replace('@REOPEN_RP@', fn_reopen_rp)
            .replace('@PIPE_STORES@', fn_pipe_stores)
            .replace('@SHADER_SET@', fn_shader_set)
            .replace('@SAMPLES_TARGET@', fn_samples_target)
            .replace('@VERT_STAGE@', fn_vert_stage)
            .replace('@PRE_DRAW@', fn_pre_draw)
        )
        with tempfile.TemporaryDirectory() as td:
            m_path = Path(td) / 'join_stereo.m'
            bin_path = Path(td) / 'join_stereo'
            m_path.write_text(src_m)
            cc = subprocess.run(
                ['xcrun', 'clang', '-fobjc-arc', '-framework', 'Foundation', '-framework', 'Metal',
                 str(m_path), '-o', str(bin_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cc.returncode, 0, f'clang failed:\n{cc.stderr}')
            run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=True)
            lines = dict(line.split(' ', 1) for line in run.stdout.strip().splitlines())
            self.assertEqual(lines['hold'], 'on=1 aq=0')
            self.assertEqual(lines['bad_join'], 'ok=0 passes=1 cur=0 enc_ended=0')
            self.assertEqual(lines['join'], 'ok=1 joined=1 join_chk=1 njoin=1 enc_ended=0 st_d=1 passes=2 cur=1')
            self.assertEqual(lines['p1'], 'load=2 later_uses=1 later_clears=0 rstate=1 region=0,0..1280,720')
            self.assertEqual(lines['p2'], 'load=1 dontcare=0 searly_have=1 searly_reg=0,0..1280,720')
            self.assertEqual(lines['wipe'], 'hit=1 joined_after=0 join_chk_after=0 enc_ended=1 cur_pass=1 wipe_pass=2 wipe_draw=1 best_scene=150')
            self.assertEqual(lines['join_off'], 'ok=1 st_d_dontcare=1')
            self.assertEqual(lines['wipejoin'], 'hold=1 join=1 joined=1 join_chk=1 enc_ended=0 passes=2')
            # in order: exactly one wipe split (one wipe copy, one encoder end), no joined-target split (no second end or resume),
            # joined == 0 after the resume, and wipe_splits incremented exactly once
            self.assertEqual(lines['wipedraw'], 'ok=1 samples_target=1 wipe_copies=1 enc_ended=1 resumes=1 joined=0 join_chk=0 wipe_splits=1 re_open=1')
            type(self)._join_lines = lines

if __name__ == '__main__':
    unittest.main()
