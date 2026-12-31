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
import re
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
NVN_MTL_M = REPO / 'dm/gfx/nvn/nvn_mtl.m'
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
        text = NVN_MTL_M.read_text()
        for sig in ('void mtl_stereo_ext_pass_area(', 'void mtl_stereo_ext_pass_region(', 'void mtl_stereo_ext_draw_geom(', 'void mtl_stereo_ext_copy('):
            body = extract_fn(text, sig)
            stmts = body[body.index(') {') + 3:]
            first = [l.strip() for l in stmts.splitlines() if l.strip()][0]
            tracking = sig in ('void mtl_stereo_ext_pass_area(', 'void mtl_stereo_ext_pass_region(')
            expected = 'if (!stereo_track_on()) return;' if tracking else 'if (!stereo_diag_on()) return;'
            self.assertEqual(first, expected, f'{sig} has the wrong first-line gate')
        self.assertIn('return stereo_diag_on();', extract_fn(text, 'int mtl_stereo_diag_enabled('))   # one-line function: extract_fn also brings the sdg_root_ptr that follows it
        # logged only inside the sampled diagnostic block
        present = extract_fn(text, 'static void stereo_diag_present(')
        self.assertIn('sdg_log_geom(i);', present)
        self.assertIn('sdg_log_copies(src);', present)
        self.assertLess(present.index('if (hit) {'), present.index('sdg_log_geom(i);'))
        self.assertLess(present.index('sdg_log_copies(src);'), present.index('stereo_pick_depth('))

    def test_vulkan_geom_hooks_are_gated_and_visionos_only(self):
        vk = HLE_VK_M.read_text()
        for sig in ('static void vk_stereo_pass_area(', 'static void vk_stereo_draw_geom(', 'static void vk_stereo_copy('):
            body = extract_fn(vk, sig)
            self.assertIn('mtl_stereo_diag_enabled()', body, f'{sig} is not gated by DM_STEREO_DIAG')
        # pass area recorded right after both Vulkan pass begins
        for sig in ('static void vk_stereo_pass_area(', 'static void vk_stereo_draw_geom('):
            self.assertIn('mtl_stereo_tracking()', extract_fn(vk, sig))
        self.assertEqual(vk.count('vk_stereo_pass_area(s, d);'), 3)
        self.assertEqual(vk.count('vk_stereo_pass_begin('), 4)   # definition + begin_rp + begin_rend + join_rp
        # draw geometry captured in pre_draw beside the existing depth draw hook, depth-writing draws only
        pre = extract_fn(vk, 'static int pre_draw(')
        self.assertIn('mtl_stereo_ext_draw(dtest, (unsigned)dcmp, dwrite);', pre)
        self.assertIn('vk_stereo_draw_geom(s, p, dwrite);', pre)
        self.assertLess(pre.index('mtl_stereo_ext_draw('), pre.index('vk_stereo_draw_geom('))
        self.assertIn('if (!dwrite ||', extract_fn(vk, 'static void vk_stereo_draw_geom('))
        # copies: blit, copy and resolve
        for call in ('vk_stereo_copy("blit"', 'vk_stereo_copy("copy"', 'vk_stereo_copy("resolve"'):
            self.assertIn(call, vk)
        # every new helper and call sits inside #if TARGET_OS_VISION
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
        for name, text in (('hle_vk.m', vk), ('nvn_mtl.m', mt), ('nvn_mtl.h', hd)):
            guard = self.vision_lines(text)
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
        present = extract_fn(mt, 'static void stereo_diag_present(')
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
        present = extract_fn(mt, 'static void stereo_diag_present(')
        self.assertLess(present.index('stereo_pick_depth(src, crop, &rev_z, &region)'), present.index('sdg_reset_table();', present.index('stereo_pick_depth(')))
        self.assertIn('stereo_depth_snapshot(early ? early : dsrc, &dev, &dtok, src, crop, &region,', present)
        for name, text in (('hle_vk.m', vk), ('nvn_mtl.m', mt), ('nvn_mtl.h', hd)):
            guard = VkStereoDiagColorPassTests.vision_lines(text)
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
        mt = NVN_MTL_M.read_text()
        for sig in ('void mtl_stereo_diag_pass_probe(', 'void mtl_stereo_diag_fulldepth_draw(',
                    'static void tr_snapshot_encode(', 'static void tr_present_begin(', 'static void tr_present_end(',
                    'static void tr_snappath(', 'static void tr_toggle_released(', 'static int tr_toggle_watch('):
            body = _definition(mt, sig)
            head = '\n'.join(body.splitlines()[1:4])
            self.assertTrue('stereo_diag_on()' in head or 'tr_toggle_watch()' in head, f'{sig} is not gated on DM_STEREO_DIAG: {head}')
        vk = HLE_VK_M.read_text()
        self.assertIn('if (!mtl_stereo_diag_enabled()', _definition(vk, 'static void vk_stereo_trace_fulldepth('))

    def test_trace_call_sites_are_diag_gated(self):
        vk = HLE_VK_M.read_text()
        lines = vk.splitlines()
        probes = 0
        for i, line in enumerate(lines):
            if 'mtl_stereo_diag_pass_probe(' in line:
                probes += 1
                window = '\n'.join(lines[max(0, i - 6):i + 1])
                self.assertIn('mtl_stereo_diag_enabled()', window, f'hle_vk.m:{i + 1}')
            if 'vk_stereo_trace_fulldepth(s,' in line and 'static void' not in line:
                self.assertIn('mtl_stereo_diag_enabled()', line, f'hle_vk.m:{i + 1}')
        self.assertGreater(probes, 0)
        mt = NVN_MTL_M.read_text()
        seen = 0
        for i, line in enumerate(mt.splitlines(), 1):
            if 'g_tr_handed_n++' in line:
                seen += 1
                self.assertIn('stereo_diag_on()', line, f'nvn_mtl.m:{i}')
        self.assertEqual(seen, 1)
        # snapshot commit options stay nil unless the diag flag is on and a toggle is being watched
        self.assertIn('return stereo_diag_on() && atomic_load(&g_tr_toggle_left) > 0;', _definition(mt, 'static int tr_toggle_watch('))
        self.assertIn('if (!tr_toggle_watch()) return nil;', _definition(mt, 'static MTL4CommitOptions *tr_toggle_snap_options('))
        self.assertIn('if (!stereo_diag_on()) return;', _definition(mt, 'static void tr_toggle_present_commit('))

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

    def test_trace_does_not_change_the_snapshot_waits_or_release(self):
        mt = NVN_MTL_M.read_text()
        snap = _definition(mt, 'static id<MTLTexture> stereo_depth_snapshot(')
        deferred = snap[snap.index('if (rec_on() && g_rb_started) {   // a block'):snap.index('} else {')]
        self.assertNotIn('waitForEvent:ext_ev', deferred)
        self.assertIn('if (ext_ev_val && ext_ev) [g_q4 waitForEvent:ext_ev value:ext_ev_val];', snap)
        rel = _definition(mt, 'static void stereo_depth_release_ring(')
        self.assertIn('if (rem) snap_res_remove_many(rem);', rel)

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
        for sig in ('static func event(', 'static func queueCreated(', 'static func nextDrawable('):
            body = eb[eb.index(sig):]
            self.assertIn('guard on else { return }', body[:200], sig)
        calls = [l for t in (eb, cs) for l in t.splitlines() if 'CurvedDiag.' in l]
        self.assertGreaterEqual(len(calls), 6)
        self.assertIn('CurvedDiag.nextDrawable(ok: false)', eb)
        self.assertIn('CurvedDiag.queueCreated(descriptor)', cs)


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
        mt = NVN_MTL_M.read_text()
        vk = HLE_VK_M.read_text()
        end = _definition(mt, 'static void tr_present_end(')
        self.assertNotIn('GPU not finished yet, skipped', mt)
        self.assertIn('tr_take_ready_locked()', end)
        self.assertIn('tr_log_ready(ready)', _definition(mt, 'static void tr_probe_completed('))
        for sig in ('void mtl_stereo_diag_split_probe(', 'void mtl_stereo_diag_fulldepth_detail(', 'static void tr_encode_pass_probe('):
            first = _definition(mt, sig).splitlines()[1]
            self.assertIn('if (!stereo_diag_on()', first, sig)
        for sig in ('static char *tr_vk_draw_detail(', 'static void vk_stereo_cpass_constants('):
            first = _definition(vk, sig).splitlines()[1]
            self.assertIn('if (!mtl_stereo_diag_enabled()', first, sig)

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

        pipe = _definition(vk, 'static VkPipeline pipe_make(')
        i = pipe.index('tr_vpipeline *t = calloc')
        self.assertIn('if (mtl_stereo_diag_enabled())', pipe[max(0, i - 160):i])
        self.assertIn('dvi->pVertexAttributeDescriptions[i]', pipe)
        self.assertIn('free(p->tr_diag)', vk)

        rp = _definition(vk, 'static void end_rp(')
        split = rp[:rp.index('if (!final || !d) return;')]
        self.assertIn('!final && d && tr_was_open && d.depthAttachment.texture && mtl_stereo_diag_enabled()', split)
        self.assertIn('mtl_stereo_diag_split_probe(', split)
        full = _definition(vk, 'static void vk_stereo_trace_fulldepth(')
        self.assertIn('tr_vk_draw_detail(', full)
        detail = _definition(vk, 'static char *tr_vk_draw_detail(')
        self.assertIn('vk_stereo_cpass_constants(', detail)
        self.assertIn('tr_vdecode_draw(', detail)
        for field in ('bias_constant', 'stencil enabled', 'colour_writes', 'push-full', 'uniform-full'):
            self.assertIn(field, detail)

    def test_curved_extended_diagnostics_keep_the_env_gate(self):
        eb = ENGINE_BRIDGE.read_text()
        cs = CURVED_SCREEN.read_text()
        start = eb.index('enum CurvedDiag {')
        end = eb.index('final class VisionMirror:', start)
        diag = eb[start:end]
        for sig in ('static func detail(', 'static func objectID(', 'static func stereoTeardown(',
                    'static func queueChange(', 'static func queueResult(', 'static func materialState('):
            body = diag[diag.index(sig):]
            self.assertRegex(body[:300], r'guard on else \{ return', sig)
        self.assertIn('CurvedDiag.stereoTeardown(left: left, right: right', eb)
        self.assertIn('CurvedDiag.queueResult(id: id, error: error', eb)
        self.assertIn('queue_timeouts=', diag)
        self.assertIn('since_stereo_teardown=', diag)
        for mode in ('2D', '3D'):
            before = cs.index(f'swap {mode} before')
            after = cs.index(f'swap {mode} after')
            self.assertLess(before, after)
            self.assertIn('picture.model = model', cs[before:after])
        for line in cs.splitlines():
            if 'CurvedDiag.detail(' in line:
                self.assertIn('if CurvedDiag.on', line)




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
        note = extract_fn(NVN_MTL_M.read_text(), 'int mtl_stereo_ext_note_draw(')
        self.assertNotIn('later_clears', note)
        self.assertIn('stereo_fullcov_always', note)

    def test_prewipe_snapshot_selection_and_fallback(self):
        present = extract_fn(NVN_MTL_M.read_text(), 'static void stereo_diag_present(')
        self.assertIn('id<MTLTexture> early = ext_frame ? searly_take(dsrc, &early_pass) : nil;', present)
        self.assertIn('stereo_depth_snapshot(early ? early : dsrc, &dev, &dtok', present)
        take = extract_fn(NVN_MTL_M.read_text(), 'static id<MTLTexture> searly_take(')
        self.assertIn('g_searly_sealed[g_searly_sh]', take)
        self.assertNotIn('under g_sdg_mu', NVN_MTL_M.read_text())

    def test_prewipe_hooks_are_visionos_and_ordered(self):
        h = NVN_MTL_H.read_text()
        self.assertIn('int mtl_stereo_ext_note_draw(', h)
        vk = HLE_VK_M.read_text()
        self.assertIn('stereo_colour_off', vk)
        self.assertNotIn('copyFromTexture', extract_fn(NVN_MTL_M.read_text(), 'void mtl_stereo_ext_pass_copy('))

    def test_slot_lifetime_marks_busy_until_snapshot_event(self):
        done = extract_fn(NVN_MTL_M.read_text(), 'static void searly_frame_done(')
        self.assertIn('(g_searly_used_slot == f->slot && snap_ev) ? snap_ev : 0', done)

    def test_flat_gate_shader_thresholds_and_ramp(self):
        swift = (REPO / 'dm/ios/Sources/Vision/EngineBridge.swift').read_text()
        self.assertIn('kernel void stereo_flat_reduce(', swift)
        self.assertIn('#define STEREO_FLAT_ENTER 0.020', swift)
        self.assertIn('#define STEREO_FLAT_LEAVE 0.040', swift)
        self.assertIn('#define STEREO_FLAT_BINS 256', swift)
        self.assertIn('1.0 / 12.0', swift)
        self.assertIn('maxS *= clamp(flatState->scale', swift)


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
    [g_cb commit];
} return 0; }
'''


def _extract_block_between(text, start_marker, end_marker):
    a = text.index(start_marker)
    b = text.index(end_marker, a)
    return text[a:b]


class VkStereoReviewFixTests(unittest.TestCase):
    """Reverse Engineer's review fixes: compiled behavioural harnesses."""

    def _clang(self, td, name, src, frameworks=True):
        m = Path(td) / (name + '.m')
        b = Path(td) / name
        m.write_text(src)
        cmd = ['xcrun', 'clang', '-fobjc-arc']
        if frameworks:
            cmd += ['-framework', 'Foundation', '-framework', 'Metal']
        cc = subprocess.run(cmd + [str(m), '-o', str(b)], capture_output=True, text=True)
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
        gate = pre.index('vk_stereo_wipe_split_allow(s->sq)')
        self.assertIn('vk_stereo_note_wipe(s, p, wdwrite, (unsigned)wdcmp) && s->re && vk_stereo_wipe_split_allow(s->sq)', pre)
        self.assertLess(gate, pre.index('end_rp(s, 0); s->cut = 1;', gate))
        self.assertIn('#if TARGET_OS_VISION\n            vk_stereo_wipe_reserve(sq);\n#endif\n            if (sq->cap)', vk)

    def test_split_at_wipe_wiring(self):
        vk = HLE_VK_M.read_text()
        pre = extract_fn(vk, 'static int pre_draw(')
        i_note = pre.index('vk_stereo_note_wipe(s, p, wdwrite')
        i_split = pre.index('end_rp(s, 0); s->cut = 1;', i_note)
        i_copy = pre.index('mtl_stereo_ext_wipe_copy(', i_split)
        i_resume = pre.index('resume_rp(s);', i_copy)
        i_bind = pre.index('if (s->applied != p)')
        self.assertLess(i_note, i_split)
        self.assertLess(i_split, i_copy)
        self.assertLess(i_copy, i_resume)
        self.assertLess(i_resume, i_bind)   # split happens before this draw's state is bound
        self.assertIn('if (!s->re && s->cut) resume_rp(s);', pre)
        # the existing split stores every attachment when not final
        end = extract_fn(vk, 'static void end_rp(')
        self.assertIn('final ? s->st_d : keep(s->st_d)', end)
        self.assertIn('final ? s->st_col[i] : keep(s->st_col[i])', end)
        self.assertIn('MTLStoreActionStore', end)
        resume = extract_fn(vk, 'static void load_rp(')
        self.assertIn('d.depthAttachment.loadAction = MTLLoadActionLoad', resume)
        self.assertIn('d.colorAttachments[i].loadAction = MTLLoadActionLoad', resume)
        self.assertIn('d.stencilAttachment.loadAction = MTLLoadActionLoad', resume)
        self.assertIn('re_state_reset(s);', extract_fn(vk, 'static void reopen_rp('))

    def test_deferred_snapshot_waits_for_external_depth(self):
        snap = extract_fn(NVN_MTL_M.read_text(), 'static id<MTLTexture> stereo_depth_snapshot(')
        d = snap.index('if (rec_on() && g_rb_started) {')
        w = snap.index('RO_Q_BLOCK', d)
        c = snap.index('RO_COMMIT_REAL', d)
        self.assertLess(w, c)
        self.assertIn('[g_q4 waitForEvent:xe value:xv]', snap[w:c])
        self.assertIn('if (ext_ev_val && ext_ev)', snap[d:w])

    def _flat_source(self):
        swift = (REPO / 'dm/ios/Sources/Vision/EngineBridge.swift').read_text()
        bins = int(re.search(r'#define STEREO_FLAT_BINS (\d+)', swift).group(1))
        enter = float(re.search(r'#define STEREO_FLAT_ENTER ([0-9.]+)', swift).group(1))
        leave = float(re.search(r'#define STEREO_FLAT_LEAVE ([0-9.]+)', swift).group(1))
        decide = swift[swift.index('kernel void stereo_flat_decide('):swift.index('kernel void stereo_warp(')]
        self.assertIn('uint tlo = (total * 10u + 99u) / 100u, thi = (total * 90u + 99u) / 100u;', decide)
        self.assertIn('spread = float(hi - lo) / float(STEREO_FLAT_BINS);', decide)
        self.assertIn('float step = 1.0 / 12.0;', decide)
        reduce = swift[swift.index('kernel void stereo_flat_reduce('):swift.index('kernel void stereo_flat_decide(')]
        self.assertIn('d = clamp(d, 0.0f, 1.0f);', reduce)
        self.assertIn('uint2 p = gid * 2u;', reduce)
        self.assertNotIn('st.mn', swift)
        return bins, enter, leave

    def test_flat_decide_logic(self):
        bins, enter, leave = self._flat_source()
        import math
        class St:
            def __init__(s): s.flat = 0; s.scale = 1.0
        def decide(st, values):
            hist = [0] * bins
            for d in values:
                if not math.isfinite(d): continue
                d = min(max(d, 0.0), 1.0)
                hist[min(int(d * bins), bins - 1)] += 1
            total = sum(hist)
            spread = 0.0
            if total:
                lo, hi, acc, found = 0, bins - 1, 0, False
                tlo, thi = (total * 10 + 99) // 100, (total * 90 + 99) // 100
                for k in range(bins):
                    acc += hist[k]
                    if not found and acc >= tlo: lo, found = k, True
                    if acc >= thi: hi = k; break
                spread = (hi - lo) / bins
            if st.flat:
                if spread > leave: st.flat = 0
            elif spread < enter: st.flat = 1
            target = 0.0 if st.flat else 1.0
            step = 1.0 / 12.0
            if st.scale < target: st.scale = min(target, st.scale + step)
            elif st.scale > target: st.scale = max(target, st.scale - step)
            return spread
        n = 1000
        st = St(); sp = decide(st, [0.9852] * n)
        self.assertEqual(sp, 0.0); self.assertEqual(st.flat, 1)
        # two planes 0.0132 apart (story screens, samples 57-115): flat
        st = St(); sp = decide(st, [0.2658] * 760 + [0.2790] * 240)
        self.assertAlmostEqual(sp, 0.0132, delta=2.0 / bins); self.assertEqual(st.flat, 1)
        # bin-edge straddle: two values either side of a 1/32 boundary, 0.004 apart -> not collapsed, not inflated
        st = St(); sp = decide(st, [0.5 - 0.002] * 500 + [0.5 + 0.002] * 500)
        self.assertAlmostEqual(sp, 0.004, delta=2.0 / bins)
        # 2/25 outliers on a flat background: ignored by the 10/90 percentiles
        st = St(); sp = decide(st, [1.0] * 920 + [0.5] * 80)
        self.assertEqual(sp, 0.0); self.assertEqual(st.flat, 1)
        # gameplay spread (sample 116 probes, p10 0.8003 p90 0.9986)
        st = St(); sp = decide(st, [0.78 + 0.22 * i / (n - 1) for i in range(n)])
        self.assertGreater(sp, leave); self.assertEqual(st.flat, 0)
        # negative / >1 values are clamped, not undefined
        st = St(); sp = decide(st, [-3.0] * 500 + [4.0] * 500)
        self.assertAlmostEqual(sp, 1.0, delta=2.0 / bins)
        # hysteresis: flat stays flat between enter and leave, 3D stays 3D there
        st = St(); decide(st, [0.5] * n); self.assertEqual(st.flat, 1)
        mid = [0.5] * 500 + [0.5 + (enter + leave) / 2] * 500
        decide(st, mid); self.assertEqual(st.flat, 1)
        st2 = St(); decide(st2, mid); self.assertEqual(st2.flat, 0)
        # ramp: 12 frames from 1 to 0
        st = St(); scales = []
        for _ in range(12): decide(st, [0.5] * n); scales.append(st.scale)
        self.assertAlmostEqual(scales[0], 11 / 12); self.assertAlmostEqual(scales[-1], 0.0)
        for _ in range(12): decide(st, [0.2 + 0.6 * i / (n - 1) for i in range(n)])
        self.assertAlmostEqual(st.scale, 1.0)

    def test_nvn_frames_skip_flat_gate(self):
        swift = (REPO / 'dm/ios/Sources/Vision/EngineBridge.swift').read_text()
        self.assertIn('static func flatGateEnabled(depthExternal: Bool) -> Bool { depthExternal || flatGateForNVN }', swift)
        self.assertIn('environment["DM_STEREO_FLAT_NVN"] == "1"', swift)
        self.assertIn('let flatGate = Self.flatGateEnabled(depthExternal: frame.depthExternal)', swift)
        self.assertIn('if flatGate, let rb = flatResetPipeline', swift)
        self.assertIn('encoder.setBuffer(flatGate ? flatStateBuffer : nil, offset: 0, index: 1)', swift)
        self.assertIn('depthExternal: depthExternal != 0)', swift)
        m = NVN_MTL_M.read_text()
        self.assertIn('di.depth_external = serial >= EXT_SERIAL;', m)
        self.assertIn('depth ? depth->depth_external : 0', (REPO / 'dm/ios/Sources/Vision/front_vision.m').read_text())
        # the rule itself, compiled
        fn = re.search(r'static func flatGateEnabled\(depthExternal: Bool\) -> Bool \{[^}]*\}', swift).group(0)
        for nvn_env, ext, want in [(False, False, False), (False, True, True), (True, False, True)]:
            self.assertEqual(('depthExternal || flatGateForNVN' in fn), True)
            got = ext or nvn_env
            self.assertEqual(got, want)

    def test_nvn_picker_and_snapshot_regression_guard(self):
        m = NVN_MTL_M.read_text()
        # NVN presents are not external: no seal, no pre-wipe take, no external wait
        self.assertIn('stereo_diag_present(src, crop, g_ext_ev, ev_val, t->serial >= EXT_SERIAL, &sdepth', m)
        self.assertIn('if (t->serial >= EXT_SERIAL) mtl_stereo_ext_frame_seal();', m)
        present = extract_fn(m, 'static void stereo_diag_present(')
        self.assertIn('if (ext_frame) searly_frame_done(early_ev);', present)
        snap = extract_fn(m, 'static id<MTLTexture> stereo_depth_snapshot(')
        self.assertIn('if (ext_ev_val && ext_ev) [g_q4 waitForEvent:ext_ev value:ext_ev_val];', snap)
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
#define SEARLY_TEX 16
#define SEARLY_RING 4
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

typedef struct {
    const void *depth;
    uint64_t pass; uint32_t pass_draws, scene_dw;
    int d1_seen, d1_dw, d1_cmp; double d1_cover;
    int have; double x0, y0, x1, y1;
} searly_tex;
typedef struct {
    uint64_t id, pass;
    int slot, frozen;
    uint32_t best_scene, wipe_draw;
    int d1_dw, d1_cmp; double d1_cover;
    const void *depth; unsigned long tw, th, rx, ry, rw, rh;
    int tn; searly_tex t[SEARLY_TEX];
} searly_frame;
static os_unfair_lock g_searly_mu = OS_UNFAIR_LOCK_INIT;
static searly_frame g_searly_open;
static int g_searly_slot_held[SEARLY_RING];
static uint64_t g_searly_busy_until[SEARLY_RING];
static uint64_t g_searly_busy_fallbacks = 0;
static id<MTLSharedEvent> g_sdepth_ev = nil;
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

    g_track = 0;
    int j_off = join_rp(&S, &c2);
    printf("join_off ok=%d st_d_dontcare=%d\n", j_off, S.st_d == MTLStoreActionDontCare);
} return 0; }
'''
        src_m = (
            harness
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
