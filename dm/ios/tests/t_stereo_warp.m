// Real Metal GPU regression tests for VisionStereoMirror's stereo_warp kernel
// (extracted verbatim from dm/ios/Sources/Vision/EngineBridge.swift by test_stereo_warp.py).
// Compile: xcrun clang -fobjc-arc -O2 -Wall -Wextra -Werror -framework Metal -framework Foundation t_stereo_warp.m -o t_stereo_warp
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <math.h>
#import <stdint.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>

typedef struct {
    float eye;
    float maxShift;
    uint32_t reversedZ;
    uint32_t decodeSRGB;
    uint32_t hasHud;
} StereoParams;

static int g_checks = 0, g_fails = 0;
#define CHECK(cond, fmt, ...) do { \
    g_checks++; \
    if (!(cond)) { \
        g_fails++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __func__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static id<MTLTexture> make_rgba32f(id<MTLDevice> dev, NSUInteger w, NSUInteger h, const float *rgba, BOOL writable) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = writable ? (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite) : MTLTextureUsageShaderRead;
    id<MTLTexture> t = [dev newTextureWithDescriptor:td];
    if (rgba && t) [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:rgba bytesPerRow:w * 4 * sizeof(float)];
    return t;
}

static id<MTLTexture> make_r32f(id<MTLDevice> dev, NSUInteger w, NSUInteger h, const float *data) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [dev newTextureWithDescriptor:td];
    if (data && t) [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:data bytesPerRow:w * sizeof(float)];
    return t;
}

static id<MTLTexture> make_r8(id<MTLDevice> dev, NSUInteger w, NSUInteger h, const uint8_t *data) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [dev newTextureWithDescriptor:td];
    if (data && t) [t replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:data bytesPerRow:w];
    return t;
}

static void run_warp(id<MTLCommandQueue> q, id<MTLComputePipelineState> pso,
                     id<MTLTexture> color, id<MTLTexture> depth, id<MTLTexture> out, id<MTLTexture> hud,
                     StereoParams params) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setTexture:color atIndex:0];
    [enc setTexture:depth atIndex:1];
    [enc setTexture:out atIndex:2];
    [enc setTexture:(hud ? hud : color) atIndex:3];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    MTLSize tg = MTLSizeMake(16, 16, 1);
    [enc dispatchThreads:MTLSizeMake(out.width, out.height, 1) threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "command buffer failed: %s", cb.error.localizedDescription.UTF8String);
}

static float lum_at(const float *rgba, NSUInteger w, NSUInteger x, NSUInteger y) {
    const float *p = rgba + (y * w + x) * 4;
    return 0.2126f * p[0] + 0.7152f * p[1] + 0.0722f * p[2];
}

// Build BotW-like scene: sloped foreground occluder with bright 4px FXAA/bloom/rim halo on clean background.
static void fill_botw_scene(NSUInteger cw, NSUInteger ch, NSUInteger dw, NSUInteger dh,
                            int reversedZ, float *color, float *depth) {
    const float bgR = 0.35f, bgG = 0.38f, bgB = 0.32f;
    const float fgR = 0.15f, fgG = 0.25f, fgB = 0.40f;
    const float haloR = 0.97f, haloG = 0.94f, haloB = 0.85f; // ~(247, 241, 217)/255
    const float dBg = reversedZ ? 0.001f : 0.999f;
    const float dFg = reversedZ ? 0.250f : 0.750f;
    const float halfW = 120.0f; // occluder half-width in color pixels

    for (NSUInteger y = 0; y < dh; y++) {
        float yc = ((float)y + 0.5f) * ((float)ch / (float)dh);
        float xCenter = 1280.0f + 0.15f * (yc - (float)ch * 0.5f);
        float xL = xCenter - halfW, xR = xCenter + halfW;
        for (NSUInteger x = 0; x < dw; x++) {
            float xc = ((float)x + 0.5f) * ((float)cw / (float)dw);
            depth[y * dw + x] = (xc >= xL && xc <= xR) ? dFg : dBg;
        }
    }
    for (NSUInteger y = 0; y < ch; y++) {
        float xCenter = 1280.0f + 0.15f * ((float)y - (float)ch * 0.5f);
        float xL = xCenter - halfW, xR = xCenter + halfW;
        for (NSUInteger x = 0; x < cw; x++) {
            float *p = color + (y * cw + x) * 4;
            float xf = (float)x + 0.5f;
            if (xf >= xL && xf <= xR) {
                float dEdge = fminf(xf - xL, xR - xf);
                float rim = (dEdge < 3.0f) ? (1.0f - dEdge / 3.0f) : 0.0f;
                p[0] = fgR + (haloR - fgR) * rim;
                p[1] = fgG + (haloG - fgG) * rim;
                p[2] = fgB + (haloB - fgB) * rim;
                p[3] = 1.0f;
            } else {
                float dOut = (xf < xL) ? (xL - xf) : (xf - xR);
                // 4px bright FXAA/bloom/rim-light halo bleeding just outside the foreground edge
                float h = (dOut < 4.0f) ? (1.0f - dOut / 4.0f) : 0.0f;
                p[0] = bgR + (haloR - bgR) * h;
                p[1] = bgG + (haloG - bgG) * h;
                p[2] = bgB + (haloB - bgB) * h;
                p[3] = 1.0f;
            }
        }
    }
}

typedef struct {
    float max_dev;
    float p2p_stripe;
    float mean_peak_spacing;
    float max_row_jump;
    int peak_count;
} BandStats;

static BandStats measure_disocclusion_band(const float *out, NSUInteger w, NSUInteger ch,
                                           int eyeIdx, float bgLum) {
    BandStats st = {0};
    const float halfW = 120.0f;
    float prevRowMean = -1.0f;
    double spacingSum = 0.0;
    int spacingN = 0;

    for (NSUInteger y = ch / 2 - 40; y <= ch / 2 + 40; y++) {
        float xCenter = 1280.0f + 0.15f * ((float)y - (float)ch * 0.5f);
        // Eye 0 (eye=-1): foreground shifts left by ~10px, background shifts left by ~56px -> disocclusion band is to the LEFT of xL - 10
        // Eye 1 (eye=+1): foreground shifts right by ~10px, background shifts right by ~56px -> disocclusion band is to the RIGHT of xR + 10
        int x0, x1;
        if (eyeIdx == 0) {
            int edge = (int)floorf(xCenter - halfW);
            x0 = edge - 44;
            x1 = edge - 14;
        } else {
            int edge = (int)ceilf(xCenter + halfW);
            x0 = edge + 14;
            x1 = edge + 44;
        }
        float rowMin = 1e9f, rowMax = -1e9f, rowSum = 0.0f;
        int n = x1 - x0 + 1;
        float vals[64];
        for (int x = x0; x <= x1; x++) {
            float l = lum_at(out, w, (NSUInteger)x, y);
            vals[x - x0] = l;
            float dev = fabsf(l - bgLum);
            if (dev > st.max_dev) st.max_dev = dev;
            if (l < rowMin) rowMin = l;
            if (l > rowMax) rowMax = l;
            rowSum += l;
        }
        float p2p = rowMax - rowMin;
        if (p2p > st.p2p_stripe) st.p2p_stripe = p2p;
        float rowMean = rowSum / (float)n;
        if (prevRowMean >= 0.0f) {
            float jump = fabsf(rowMean - prevRowMean);
            if (jump > st.max_row_jump) st.max_row_jump = jump;
        }
        prevRowMean = rowMean;

        // Detect local maxima along the scanline (for stripe period measurement)
        if (p2p > 0.02f) {
            int lastPeak = -1;
            for (int i = 1; i < n - 1; i++) {
                if (vals[i] > vals[i - 1] + 0.005f && vals[i] >= vals[i + 1] + 0.005f) {
                    if (lastPeak >= 0) {
                        spacingSum += (double)(i - lastPeak);
                        spacingN++;
                    }
                    lastPeak = i;
                }
            }
        }
    }
    st.peak_count = spacingN;
    st.mean_peak_spacing = spacingN > 0 ? (float)(spacingSum / (double)spacingN) : 0.0f;
    return st;
}

static void case_a_and_c_botw(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pso,
                              NSUInteger dw, NSUInteger dh, int reversedZ, const char *label,
                              float *out_eye0_copy) {
    const NSUInteger cw = 2560, ch = 1440;
    float *color = calloc(cw * ch * 4, sizeof(float));
    float *depth = calloc(dw * dh, sizeof(float));
    float *outBuf = calloc(cw * ch * 4, sizeof(float));
    fill_botw_scene(cw, ch, dw, dh, reversedZ, color, depth);

    id<MTLTexture> cTex = make_rgba32f(dev, cw, ch, color, NO);
    id<MTLTexture> dTex = make_r32f(dev, dw, dh, depth);
    id<MTLTexture> oTex = make_rgba32f(dev, cw, ch, NULL, YES);

    const float bgLum = 0.2126f * 0.35f + 0.7152f * 0.38f + 0.0722f * 0.32f;
    const float maxShift = 0.0285f * 0.80f;

    for (int eyeIdx = 0; eyeIdx < 2; eyeIdx++) {
        StereoParams p = { .eye = eyeIdx == 0 ? -1.0f : 1.0f, .maxShift = maxShift, .reversedZ = (uint32_t)reversedZ, .decodeSRGB = 0, .hasHud = 0 };
        run_warp(q, pso, cTex, dTex, oTex, nil, p);
        [oTex getBytes:outBuf bytesPerRow:cw * 4 * sizeof(float) fromRegion:MTLRegionMake2D(0, 0, cw, ch) mipmapLevel:0];
        if (eyeIdx == 0 && out_eye0_copy) memcpy(out_eye0_copy, outBuf, cw * ch * 4 * sizeof(float));

        BandStats st = measure_disocclusion_band(outBuf, cw, ch, eyeIdx, bgLum);
        printf("[%s] eye=%d: max_dev=%.4f p2p_stripe=%.4f peak_spacing=%.3fpx (n=%d) max_row_jump=%.4f\n",
               label, eyeIdx, st.max_dev, st.p2p_stripe, st.mean_peak_spacing, st.peak_count, st.max_row_jump);
        CHECK(st.max_dev < 0.02f, "%s eye=%d halo leaked into disocclusion band (max_dev=%.4f)", label, eyeIdx, st.max_dev);
        CHECK(st.p2p_stripe < 0.01f, "%s eye=%d vertical striping in disocclusion band (p2p=%.4f, spacing=%.3fpx)", label, eyeIdx, st.p2p_stripe, st.mean_peak_spacing);
        CHECK(st.max_row_jump < 0.01f, "%s eye=%d horizontal depth-staircase banding (row_jump=%.4f)", label, eyeIdx, st.max_row_jump);
    }

    free(color); free(depth); free(outBuf);
}

static void case_b_symmetry(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pso) {
    const NSUInteger cw = 1280, ch = 720, dw = 800, dh = 450;
    float *color = calloc(cw * ch * 4, sizeof(float));
    float *depth = calloc(dw * dh, sizeof(float));
    float *out0 = calloc(cw * ch * 4, sizeof(float));
    float *out1 = calloc(cw * ch * 4, sizeof(float));
    const float bgR = 0.30f, bgG = 0.45f, bgB = 0.35f;
    const float fgR = 0.20f, fgG = 0.20f, fgB = 0.50f;
    const float halo = 0.95f;
    for (NSUInteger y = 0; y < dh; y++) {
        for (NSUInteger x = 0; x < dw; x++) {
            float u = ((float)x + 0.5f) / (float)dw;
            depth[y * dw + x] = (u >= 0.45f && u <= 0.55f) ? 0.75f : 0.999f;
        }
    }
    for (NSUInteger y = 0; y < ch; y++) {
        for (NSUInteger x = 0; x < cw; x++) {
            float *p = color + (y * cw + x) * 4;
            float u = ((float)x + 0.5f) / (float)cw;
            if (u >= 0.45f && u <= 0.55f) {
                p[0] = fgR; p[1] = fgG; p[2] = fgB; p[3] = 1.0f;
            } else {
                float dPx = fminf(fabsf(u - 0.45f), fabsf(u - 0.55f)) * (float)cw;
                float h = (dPx < 4.0f) ? (1.0f - dPx / 4.0f) : 0.0f;
                p[0] = bgR + (halo - bgR) * h;
                p[1] = bgG + (halo - bgG) * h;
                p[2] = bgB + (halo - bgB) * h;
                p[3] = 1.0f;
            }
        }
    }
    id<MTLTexture> cTex = make_rgba32f(dev, cw, ch, color, NO);
    id<MTLTexture> dTex = make_r32f(dev, dw, dh, depth);
    id<MTLTexture> oTex = make_rgba32f(dev, cw, ch, NULL, YES);
    StereoParams p0 = { .eye = -1.0f, .maxShift = 0.0285f * 0.80f, .reversedZ = 0, .decodeSRGB = 0, .hasHud = 0 };
    StereoParams p1 = { .eye =  1.0f, .maxShift = 0.0285f * 0.80f, .reversedZ = 0, .decodeSRGB = 0, .hasHud = 0 };
    run_warp(q, pso, cTex, dTex, oTex, nil, p0);
    [oTex getBytes:out0 bytesPerRow:cw * 4 * sizeof(float) fromRegion:MTLRegionMake2D(0, 0, cw, ch) mipmapLevel:0];
    run_warp(q, pso, cTex, dTex, oTex, nil, p1);
    [oTex getBytes:out1 bytesPerRow:cw * 4 * sizeof(float) fromRegion:MTLRegionMake2D(0, 0, cw, ch) mipmapLevel:0];

    float maxDiff = 0.0f;
    NSUInteger y = ch / 2;
    for (NSUInteger x = 550; x <= 570; x++) {
        NSUInteger mx = cw - 1 - x;
        for (int c = 0; c < 3; c++) {
            float d = fabsf(out0[(y * cw + x) * 4 + c] - out1[(y * cw + mx) * 4 + c]);
            if (d > maxDiff) maxDiff = d;
        }
    }
    printf("[Case B symmetry] max_mirror_diff=%.5f\n", maxDiff);
    CHECK(maxDiff < 0.01f, "Eye 0 vs Eye 1 symmetry mismatch: %.5f", maxDiff);
    free(color); free(depth); free(out0); free(out1);
}

static void case_d_edge_clamp(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pso) {
    const NSUInteger cw = 640, ch = 360;
    float *color = calloc(cw * ch * 4, sizeof(float));
    float *depth = calloc(cw * ch, sizeof(float));
    float *outBuf = calloc(cw * ch * 4, sizeof(float));
    for (NSUInteger y = 0; y < ch; y++) {
        for (NSUInteger x = 0; x < cw; x++) {
            BOOL nearEdge = (x < 24 || x >= cw - 24);
            depth[y * cw + x] = nearEdge ? 0.70f : 0.999f;
            float *p = color + (y * cw + x) * 4;
            p[0] = nearEdge ? 0.8f : 0.3f; p[1] = 0.4f; p[2] = 0.5f; p[3] = 1.0f;
        }
    }
    id<MTLTexture> cTex = make_rgba32f(dev, cw, ch, color, NO);
    id<MTLTexture> dTex = make_r32f(dev, cw, ch, depth);
    id<MTLTexture> oTex = make_rgba32f(dev, cw, ch, NULL, YES);
    int bad = 0;
    for (int eyeIdx = 0; eyeIdx < 2; eyeIdx++) {
        StereoParams p = { .eye = eyeIdx == 0 ? -1.0f : 1.0f, .maxShift = 0.0285f, .reversedZ = 0, .decodeSRGB = 0, .hasHud = 0 };
        run_warp(q, pso, cTex, dTex, oTex, nil, p);
        [oTex getBytes:outBuf bytesPerRow:cw * 4 * sizeof(float) fromRegion:MTLRegionMake2D(0, 0, cw, ch) mipmapLevel:0];
        for (NSUInteger i = 0; i < cw * ch * 4; i++) {
            if (!isfinite(outBuf[i]) || outBuf[i] < -0.001f || outBuf[i] > 1.001f) bad++;
        }
    }
    printf("[Case D edge clamp] invalid_samples=%d\n", bad);
    CHECK(bad == 0, "Found %d NaN/Inf/out-of-range samples near screen edge", bad);
    free(color); free(depth); free(outBuf);
}

static void case_e_narrow_gap(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pso) {
    // Two foreground pillars separated by a narrow 3px green background gap.
    // Left pillar: red (0.9, 0.1, 0.1), x in [400, 600].
    // Gap: green (0.2, 0.7, 0.2), x in [601, 603] (only 3px wide!).
    // Right pillar: blue (0.1, 0.1, 0.9), x in [604, 800].
    const NSUInteger cw = 1280, ch = 720;
    float *color = calloc(cw * ch * 4, sizeof(float));
    float *depth = calloc(cw * ch, sizeof(float));
    float *outBuf = calloc(cw * ch * 4, sizeof(float));
    for (NSUInteger y = 0; y < ch; y++) {
        for (NSUInteger x = 0; x < cw; x++) {
            float *p = color + (y * cw + x) * 4;
            if (x >= 400 && x <= 600) {
                depth[y * cw + x] = 0.70f; p[0] = 0.9f; p[1] = 0.1f; p[2] = 0.1f;
            } else if (x >= 604 && x <= 800) {
                depth[y * cw + x] = 0.70f; p[0] = 0.1f; p[1] = 0.1f; p[2] = 0.9f;
            } else {
                depth[y * cw + x] = 0.999f; p[0] = 0.2f; p[1] = 0.7f; p[2] = 0.2f;
            }
            p[3] = 1.0f;
        }
    }
    id<MTLTexture> cTex = make_rgba32f(dev, cw, ch, color, NO);
    id<MTLTexture> dTex = make_r32f(dev, cw, ch, depth);
    id<MTLTexture> oTex = make_rgba32f(dev, cw, ch, NULL, YES);
    // Eye 0 (eye = -1): ray marches rightward from gap toward right pillar; backoff steps leftward toward left pillar.
    // Must NOT jump into the red left pillar!
    StereoParams p = { .eye = -1.0f, .maxShift = 0.0285f * 0.80f, .reversedZ = 0, .decodeSRGB = 0, .hasHud = 0 };
    run_warp(q, pso, cTex, dTex, oTex, nil, p);
    [oTex getBytes:outBuf bytesPerRow:cw * 4 * sizeof(float) fromRegion:MTLRegionMake2D(0, 0, cw, ch) mipmapLevel:0];
    NSUInteger y = ch / 2;
    // Sample inside the disoccluded gap (around x = 599..601 in output where left pillar shifted left by ~5px)
    int redLeaks = 0, greenSeen = 0;
    for (NSUInteger x = 595; x <= 603; x++) {
        const float *px = outBuf + (y * cw + x) * 4;
        if (px[1] > 0.55f && px[0] < 0.35f) greenSeen++;
        // A disoccluded pixel in the gap (to the right of shifted left pillar) must not be contaminated by red
        if (x >= 598 && x <= 600 && px[0] > 0.50f && px[1] < 0.40f) redLeaks++;
    }
    printf("[Case E narrow gap] green_pixels=%d red_leaks=%d\n", greenSeen, redLeaks);
    CHECK(greenSeen >= 1, "Narrow gap background disappeared");
    CHECK(redLeaks == 0, "Backoff jumped across 3px gap into left foreground occluder (%d red leaks)", redLeaks);
    free(color); free(depth); free(outBuf);
}

static void case_f_hud_protection(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> pso) {
    // Top-left HUD zone (uv.y < 0.15 -> y < 108 on 720p):
    // HUD box: bright magenta (1.0, 0.0, 1.0) at x in [500, 560], y in [20, 80].
    // Foreground occluder right next to it: x in [563, 700], y in [20, 80] (only 3px from HUD!).
    // Background: teal (0.1, 0.6, 0.6).
    const NSUInteger cw = 1280, ch = 720;
    float *color = calloc(cw * ch * 4, sizeof(float));
    float *depth = calloc(cw * ch, sizeof(float));
    uint8_t *hud = calloc(cw * ch, 1);
    float *outBuf = calloc(cw * ch * 4, sizeof(float));
    for (NSUInteger y = 0; y < ch; y++) {
        for (NSUInteger x = 0; x < cw; x++) {
            float *p = color + (y * cw + x) * 4;
            if (y >= 20 && y <= 80 && x >= 500 && x <= 560) {
                hud[y * cw + x] = 255;
                depth[y * cw + x] = 0.999f;
                p[0] = 1.0f; p[1] = 0.0f; p[2] = 1.0f;
            } else if (y >= 20 && y <= 80 && x >= 563 && x <= 700) {
                depth[y * cw + x] = 0.70f;
                p[0] = 0.2f; p[1] = 0.2f; p[2] = 0.4f;
            } else {
                depth[y * cw + x] = 0.999f;
                p[0] = 0.1f; p[1] = 0.6f; p[2] = 0.6f;
            }
            p[3] = 1.0f;
        }
    }
    id<MTLTexture> cTex = make_rgba32f(dev, cw, ch, color, NO);
    id<MTLTexture> dTex = make_r32f(dev, cw, ch, depth);
    id<MTLTexture> hTex = make_r8(dev, cw, ch, hud);
    id<MTLTexture> oTex = make_rgba32f(dev, cw, ch, NULL, YES);
    StereoParams p = { .eye = -1.0f, .maxShift = 0.0285f * 0.80f, .reversedZ = 0, .decodeSRGB = 0, .hasHud = 1 };
    run_warp(q, pso, cTex, dTex, oTex, hTex, p);
    [oTex getBytes:outBuf bytesPerRow:cw * 4 * sizeof(float) fromRegion:MTLRegionMake2D(0, 0, cw, ch) mipmapLevel:0];

    NSUInteger y = 50;
    // 1. HUD pixel stays exact magenta unwarped
    const float *hudPx = outBuf + (y * cw + 530) * 4;
    CHECK(hudPx[0] > 0.99f && hudPx[1] < 0.01f && hudPx[2] > 0.99f,
          "HUD pixel warped/altered: (%.3f, %.3f, %.3f)", hudPx[0], hudPx[1], hudPx[2]);
    // 2. Non-HUD pixel in the 3px gap between HUD and occluder must NOT leak magenta HUD color
    const float *gapPx = outBuf + (y * cw + 562) * 4;
    int magentaLeak = (gapPx[0] > 0.5f && gapPx[1] < 0.2f && gapPx[2] > 0.5f);
    printf("[Case F HUD] hud=(%.2f,%.2f,%.2f) gap=(%.2f,%.2f,%.2f) leak=%d\n",
           hudPx[0], hudPx[1], hudPx[2], gapPx[0], gapPx[1], gapPx[2], magentaLeak);
    CHECK(!magentaLeak, "Backoff leaked magenta HUD pixel into warped scene");
    free(color); free(depth); free(hud); free(outBuf);
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        if (argc < 2) { fprintf(stderr, "usage: %s <stereo_shaders.metal>\n", argv[0]); return 2; }
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&err];
        if (!src) { fprintf(stderr, "failed to read shader: %s\n", err.localizedDescription.UTF8String); return 2; }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 2; }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) { fprintf(stderr, "shader compile failed: %s\n", err.localizedDescription.UTF8String); return 2; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"stereo_warp"];
        if (!fn) { fprintf(stderr, "stereo_warp function not found\n"); return 2; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "pipeline creation failed: %s\n", err.localizedDescription.UTF8String); return 2; }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        printf("Metal device: %s\n", dev.name.UTF8String);
        float *fwd0 = calloc(2560 * 1440 * 4, sizeof(float));
        float *rev0 = calloc(2560 * 1440 * 4, sizeof(float));

        // Case A: BotW 1600x900 forward-Z
        case_a_and_c_botw(dev, q, pso, 1600, 900, 0, "Case A BotW 1600x900 fwdZ", fwd0);
        // Case B: Symmetry
        case_b_symmetry(dev, q, pso);
        // Case C: Reversed-Z (must also match forward-Z output!)
        case_a_and_c_botw(dev, q, pso, 1600, 900, 1, "Case C BotW 1600x900 revZ", rev0);
        float maxRevDiff = 0.0f;
        for (NSUInteger i = 0; i < 2560 * 1440 * 4; i++) {
            float d = fabsf(fwd0[i] - rev0[i]);
            if (d > maxRevDiff) maxRevDiff = d;
        }
        printf("[Case C fwdZ vs revZ] max_diff=%.6f\n", maxRevDiff);
        CHECK(maxRevDiff < 0.002f, "Reversed-Z output diverged from forward-Z: %.6f", maxRevDiff);
        free(fwd0); free(rev0);

        // Case D: Edge clamping
        case_d_edge_clamp(dev, q, pso);
        // Case E: Narrow gap
        case_e_narrow_gap(dev, q, pso);
        // Case F: Flat HUD protection
        case_f_hud_protection(dev, q, pso);
        // Case G: Dynamic resolution mismatch (1280x720 depth vs 2560x1440 color)
        case_a_and_c_botw(dev, q, pso, 1280, 720, 0, "Case G BotW 1280x720 fwdZ", NULL);

        printf("stereo_warp GPU tests: %d checks, %d failed\n", g_checks, g_fails);
        return g_fails ? 1 : 0;
    }
}
