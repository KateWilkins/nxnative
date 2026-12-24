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

static void run_warp_both(id<MTLCommandQueue> q, id<MTLComputePipelineState> pso,
                          id<MTLTexture> color, id<MTLTexture> depth,
                          id<MTLTexture> leftOut, id<MTLTexture> rightOut,
                          id<MTLTexture> hud, StereoParams params) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setTexture:color atIndex:0];
    [enc setTexture:depth atIndex:1];
    [enc setTexture:leftOut atIndex:2];
    [enc setTexture:(hud ? hud : color) atIndex:3];
    [enc setTexture:rightOut atIndex:4];
    [enc setBytes:&params length:sizeof(params) atIndex:0];
    MTLSize tg = MTLSizeMake(64, 1, 1);
    [enc dispatchThreads:MTLSizeMake(leftOut.width, leftOut.height, 1) threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "command buffer failed: %s", cb.error.localizedDescription.UTF8String);
}

static void run_warp(id<MTLCommandQueue> q, id<MTLComputePipelineState> pso,
                     id<MTLTexture> color, id<MTLTexture> depth, id<MTLTexture> out, id<MTLTexture> hud,
                     StereoParams params) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:out.pixelFormat width:out.width height:out.height mipmapped:NO];
    td.storageMode = MTLStorageModePrivate;
    td.usage = MTLTextureUsageShaderWrite;
    id<MTLTexture> scratch = [out.device newTextureWithDescriptor:td];
    id<MTLTexture> lOut = (params.eye < 0.0f) ? out : scratch;
    id<MTLTexture> rOut = (params.eye < 0.0f) ? scratch : out;
    run_warp_both(q, pso, color, depth, lOut, rOut, hud, params);
}

static void run_warp_ref(id<MTLCommandQueue> q, id<MTLComputePipelineState> psoRef,
                         id<MTLTexture> color, id<MTLTexture> depth,
                         id<MTLTexture> leftOut, id<MTLTexture> rightOut,
                         id<MTLTexture> hud, StereoParams params) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:psoRef];
    [enc setTexture:color atIndex:0];
    [enc setTexture:depth atIndex:1];
    [enc setTexture:(hud ? hud : color) atIndex:3];
    MTLSize tg = MTLSizeMake(16, 16, 1);
    StereoParams pL = params; pL.eye = -1.0f;
    [enc setTexture:leftOut atIndex:2];
    [enc setBytes:&pL length:sizeof(pL) atIndex:0];
    [enc dispatchThreads:MTLSizeMake(leftOut.width, leftOut.height, 1) threadsPerThreadgroup:tg];
    StereoParams pR = params; pR.eye = 1.0f;
    [enc setTexture:rightOut atIndex:2];
    [enc setBytes:&pR length:sizeof(pR) atIndex:0];
    [enc dispatchThreads:MTLSizeMake(rightOut.width, rightOut.height, 1) threadsPerThreadgroup:tg];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "ref command buffer failed: %s", cb.error.localizedDescription.UTF8String);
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


static NSString *kRefStereoShader = @R"REFMETAL(    #include <metal_stdlib>
    using namespace metal;

    struct StereoParams {
        float eye;          // -1.0 left, +1.0 right
        float maxShift;     // max per-eye horizontal UV shift (>= 0)
        uint reversedZ;     // 1 = reversed-Z (1 near, 0 far), 0 = forward-Z (0 near, 1 far)
        uint decodeSRGB;    // 1 = decode sRGB to linear, 0 = already linear
        uint hasHud;        // 1 = hudMask holds this frame's flat 2D HUD mask
    };

    static inline float3 to_linear(float3 c, uint decodeSRGB) {
        if (!decodeSRGB) return c;
        float3 lo = c / 12.92;
        float3 hi = pow(max((c + 0.055) / 1.055, 0.0), 2.4);
        return select(hi, lo, c <= 0.04045);
    }

    // Where the flat HUD applies: 1 around the outer edges and corners (hearts, buttons, minimap, counters), fading smoothly to 0
    // toward the middle of the screen (world-anchored overlays such as Navi's glow and NPC prompts stay in 3D with the world).
    static inline float hud_zone(float2 p) {
        float dx = min(p.x, 1.0 - p.x);
        float dy = min(p.y, 1.0 - p.y);
        float topBot = 1.0 - smoothstep(0.16, 0.26, dy);
        float corner = (1.0 - smoothstep(0.20, 0.30, dx)) * (1.0 - smoothstep(0.36, 0.44, dy));
        return max(topBot, corner);
    }

    // A sample the flat HUD covers, even faintly (mask x edge zone above 0.05): not used as warped scene background.
    static inline bool is_hud_sample(texture2d<float, access::sample> hudMask, sampler smp, float2 p) {
        return hudMask.sample(smp, p).r * hud_zone(p) > 0.05;
    }

    // Maps raw hardware depth to normalized behind-the-glass portal depth in [0, 1].
    // 0 = flush on the window glass (zero pop-out); 1 = farthest skybox depth behind the window.
    static inline float portal_depth(float rawD, uint reversedZ) {
        float z_ndc = saturate(reversedZ ? (1.0 - rawD) : rawD);
        // Hyperbolic perspective linearization (ratio n/f ~ 0.001): maps z_ndc in [0,1] -> z_view in [1, 1000]
        float z_view = 1.0 / max(1.0 - z_ndc * 0.999, 0.001);
        // Physical behind-the-glass parallax curve: strictly >= 0 (never negative / never pops out)
        return clamp((z_view - 1.0) / (z_view + 14.0), 0.0, 1.0);
    }

    kernel void stereo_copy_flat(
        texture2d<float, access::sample> colorTex [[texture(0)]],
        texture2d<float, access::write> outTex [[texture(1)]],
        constant StereoParams &p [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;
        constexpr sampler s_lin(filter::linear, address::clamp_to_edge);
        float2 uv = (float2(gid) + 0.5) / float2(outTex.get_width(), outTex.get_height());
        float4 c = colorTex.sample(s_lin, uv);
        outTex.write(float4(to_linear(c.rgb, p.decodeSRGB), 1.0), gid);
    }

    kernel void stereo_warp_ref(
        texture2d<float, access::sample> colorTex [[texture(0)]],
        texture2d<float, access::sample> depthTex [[texture(1)]],
        texture2d<float, access::write> outTex [[texture(2)]],
        texture2d<float, access::sample> hudMask [[texture(3)]],
        constant StereoParams &p [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;
        constexpr sampler s_lin(filter::linear, address::clamp_to_edge);
        constexpr sampler s_near(filter::nearest, address::clamp_to_edge);

        float2 uv = (float2(gid) + 0.5) / float2(outTex.get_width(), outTex.get_height());
        float maxS = p.maxShift;

        // Flat 2D HUD: a HUD pixel stays where it is drawn, on the glass plane, with its exact presented colour and no stereo shift.
        float hudHere = p.hasHud ? hudMask.sample(s_lin, uv).r * hud_zone(uv) : 0.0;
        if (hudHere >= 0.999) {
            float4 hc = colorTex.sample(s_lin, uv);
            outTex.write(float4(to_linear(hc.rgb, p.decodeSRGB), 1.0), gid);
            return;
        }

        // Behind-the-glass uncrossed parallax:
        // Source point at u_src with disparity disp (>= 0) lands at u_out = u_src + eye * disp.
        // Searching t from 0 -> maxS along u_cand = u_out - eye * t finds the CLOSEST surface
        // that projects to u_out (proper foreground occlusion). Disoccluded gaps fall back to the
        // farthest background sample along the search ray instead of smearing foreground edges.
        const int STEPS = 36;
        float stepT = maxS / float(STEPS);

        float u0 = uv.x;
        float d0 = portal_depth(depthTex.sample(s_near, float2(u0, uv.y)).r, p.reversedZ);
        float predPrev = d0 * maxS;
        float errPrev = predPrev;   // at t = 0: err = pred_t - 0
        float tPrev = 0.0;

        float bestU = u0;
        bool hit = (predPrev <= 0.5 * stepT);
        // The search left the picture: u_cand = uv.x - eye * t moves one way only as t grows, so every later step is outside too.
        bool exited = false;
        // On a partial HUD rim (0.05 < hudHere < 0.999) uv itself is a HUD pixel: start below any depth so a clean
        // non-HUD pixel along the ray can become the background instead of staying stuck on u0.
        float bgD = (hudHere > 0.05) ? -1.0 : d0;
        float bgU = u0;
        float bgT = 0.0;
        bool hasOcc = false;
        float occLo = 0.0, occHi = 0.0, occBgD = 0.0;
        // A valid depth hit was rejected only because it landed on a HUD pixel.
        bool hudBlocked = false;

        if (!hit) {
            for (int i = 1; i <= STEPS; i++) {
                float t = float(i) * stepT;
                // Not clamped: a clamped edge column sampled again and again is the smear at the left and right edges.
                float uCand = uv.x - p.eye * t;
                if (uCand < 0.0 || uCand > 1.0) { exited = true; break; }
                float d = portal_depth(depthTex.sample(s_near, float2(uCand, uv.y)).r, p.reversedZ);
                float pred = d * maxS;
                float err = pred - t;

                // A sample under the HUD would drag HUD pixels into the warped scene: it is not used as the background.
                bool candHud = p.hasHud && is_hud_sample(hudMask, s_lin, float2(uCand, uv.y));
                // Farther samples become the background; on a uniform-depth background (sky, walls, floors) bgU keeps
                // advancing along the ray up to the true parallax shift pred, without overshooting past it.
                if (!candHud && (d > bgD + 0.002 || (abs(d - bgD) <= 0.002 && t <= pred + stepT))) {
                    bgD = max(bgD, d);
                    bgU = uCand;
                    bgT = t;
                }

                if (errPrev > 0.0 && err <= 0.0) {
                    // Reject sharp far->near drops (disocclusion edge where foreground sits closer than t)
                    if ((predPrev - pred) <= 2.5 * stepT) {
                        float denom = errPrev - err;
                        float frac = denom > 1e-6 ? clamp(errPrev / denom, 0.0, 1.0) : 0.5;
                        float tHit = mix(tPrev, t, frac);
                        float hitU = uv.x - p.eye * tHit;
                        if (!(p.hasHud && is_hud_sample(hudMask, s_lin, float2(hitU, uv.y)))) {
                            bestU = hitU;
                            hit = true;
                            break;
                        }
                        hudBlocked = true;
                    } else {
                        hasOcc = true;
                        occLo = tPrev;
                        occHi = t;
                        occBgD = predPrev / max(maxS, 1e-5);
                    }
                }
                tPrev = t;
                predPrev = pred;
                errPrev = err;
            }
        }

        // Disocclusion fallback: refine the occluder edge to remove the mod-stepT aliasing sawtooth,
        // then back off into clean background away from foreground FXAA/bloom/rim-light halos and
        // nearest-depth staircases.
        if (!hit && !exited && maxS > 1e-5) {
            if (!hasOcc && bgT + stepT <= maxS) {
                float uHi = uv.x - p.eye * (bgT + stepT);
                if (uHi >= 0.0 && uHi <= 1.0) {
                    float dHi = portal_depth(depthTex.sample(s_near, float2(uHi, uv.y)).r, p.reversedZ);
                    if (dHi < bgD - 0.02) {
                        hasOcc = true;
                        occLo = bgT;
                        occHi = bgT + stepT;
                        occBgD = bgD;
                    }
                }
            }
            if (hasOcc && occBgD >= bgD - 0.02) {
                float tLo = occLo, tHi = occHi;
                for (int b = 0; b < 5; b++) {
                    float tMid = 0.5 * (tLo + tHi);
                    float uMid = uv.x - p.eye * tMid;
                    float dMid = portal_depth(depthTex.sample(s_near, float2(uMid, uv.y)).r, p.reversedZ);
                    if (dMid < occBgD - 0.02) tHi = tMid;
                    else tLo = tMid;
                }
                float uEdge = clamp(uv.x - p.eye * tLo, 0.0, 1.0);
                float dPx = 1.0 / float(max(depthTex.get_width(), 1u));
                float cPx = 1.0 / float(max(colorTex.get_width(), 1u));
                float backoff = max(3.5 * dPx, 5.0 * cPx);
                bool backed = false;
                for (int s = 3; s >= 1; s--) {
                    float uTry = clamp(uEdge + p.eye * (backoff * (float(s) / 3.0)), 0.0, 1.0);
                    float dTry = portal_depth(depthTex.sample(s_near, float2(uTry, uv.y)).r, p.reversedZ);
                    bool hudTry = p.hasHud && is_hud_sample(hudMask, s_lin, float2(uTry, uv.y));
                    if (!hudTry && dTry >= occBgD - 0.025) {
                        bgU = uTry;
                        backed = true;
                        break;
                    }
                }
                if (!backed) {
                    bool hudEdge = p.hasHud && is_hud_sample(hudMask, s_lin, float2(uEdge, uv.y));
                    if (!hudEdge) bgU = uEdge;
                }
            }
        }

        float sampleU = hit ? bestU : bgU;
        float4 c = colorTex.sample(s_lin, float2(sampleU, uv.y));
        if (p.hasHud && is_hud_sample(hudMask, s_lin, float2(sampleU, uv.y))) c = colorTex.sample(s_lin, uv);   // never paint a HUD pixel into the scene
        float3 sceneRgb = to_linear(c.rgb, p.decodeSRGB);
        // Black portal frame: on each eye's occluded side (right edge for left eye, left edge for right eye), fade real unstretched
        // pixels smoothly to black as sampleU approaches the picture border, so alpha reaches 0 before any out-of-picture stretched
        // strip begins. Out-of-picture pixels (!hit && exited) stay solid black.
        float px = 1.0 / float(outTex.get_width());
        float fadeW = clamp(maxS * 0.75, 8.0 * px, 48.0 * px);
        float alpha = 1.0;
        // A ray blocked by the HUD falls back to bgU instead of painting a black silhouette next to the HUD.
        if (!hit && !hudBlocked && exited) {
            alpha = 0.0;
        } else {
            float distIn = (p.eye < 0.0) ? (1.0 - sampleU) : sampleU;
            alpha = smoothstep(0.0, fadeW, distIn);
        }
        float3 rgb = sceneRgb * alpha;
        if (hudHere > 0.0) {   // translucent HUD or anti-aliased HUD edge: blend the flat HUD over the warped scene
            float3 flatC = to_linear(colorTex.sample(s_lin, uv).rgb, p.decodeSRGB);
            rgb = mix(rgb, flatC, hudHere);
        }
        outTex.write(float4(rgb, 1.0), gid);
    }

    // Spatial Photo capture: one linear rgba16Float eye -> opaque sRGB BGRA8 bytes (B, G, R, 255), tightly packed.
    kernel void stereo_capture_srgb(
        texture2d<float, access::read> eyeTex [[texture(0)]],
        device uchar4 *out [[buffer(0)]],
        constant uint2 &size [[buffer(1)]],
        uint2 gid [[thread_position_in_grid]])
    {
        if (gid.x >= size.x || gid.y >= size.y) return;
        float3 c = clamp(eyeTex.read(gid).rgb, 0.0, 1.0);
        float3 lo = 12.92 * c;
        float3 hi = 1.055 * pow(c, 1.0 / 2.4) - 0.055;
        float3 s = clamp(select(hi, lo, c <= 0.0031308), 0.0, 1.0);
        uchar3 q = uchar3(rint(s * 255.0));
        out[gid.y * size.x + gid.x] = uchar4(q.b, q.g, q.r, 255);
    })REFMETAL";

static id<MTLTexture> make_rgba16f(id<MTLDevice> dev, NSUInteger w, NSUInteger h) {
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    return [dev newTextureWithDescriptor:td];
}

static void check_equiv_config(id<MTLDevice> dev, id<MTLCommandQueue> q,
                               id<MTLComputePipelineState> psoOpt, id<MTLComputePipelineState> psoRef,
                               id<MTLTexture> cTex, id<MTLTexture> dTex, id<MTLTexture> hTex,
                               NSUInteger cw, NSUInteger ch, StereoParams p, const char *label) {
    id<MTLTexture> refL = make_rgba32f(dev, cw, ch, NULL, YES);
    id<MTLTexture> refR = make_rgba32f(dev, cw, ch, NULL, YES);
    id<MTLTexture> optL = make_rgba32f(dev, cw, ch, NULL, YES);
    id<MTLTexture> optR = make_rgba32f(dev, cw, ch, NULL, YES);
    run_warp_ref(q, psoRef, cTex, dTex, refL, refR, hTex, p);
    run_warp_both(q, psoOpt, cTex, dTex, optL, optR, hTex, p);

    size_t n = cw * ch * 4;
    float *a = malloc(n * sizeof(float));
    float *b = malloc(n * sizeof(float));
    float maxDiff = 0.0f;
    size_t diffGt1e5 = 0;
    for (int eye = 0; eye < 2; eye++) {
        [(eye == 0 ? refL : refR) getBytes:a bytesPerRow:cw * 4 * sizeof(float) fromRegion:MTLRegionMake2D(0, 0, cw, ch) mipmapLevel:0];
        [(eye == 0 ? optL : optR) getBytes:b bytesPerRow:cw * 4 * sizeof(float) fromRegion:MTLRegionMake2D(0, 0, cw, ch) mipmapLevel:0];
        for (size_t i = 0; i < n; i++) {
            float d = fabsf(a[i] - b[i]);
            if (d > maxDiff) maxDiff = d;
            if (d > 1e-5f) diffGt1e5++;
        }
    }
    free(a); free(b);

    // Also verify in real headset output format (rgba16Float)
    id<MTLTexture> ref16L = make_rgba16f(dev, cw, ch), ref16R = make_rgba16f(dev, cw, ch);
    id<MTLTexture> opt16L = make_rgba16f(dev, cw, ch), opt16R = make_rgba16f(dev, cw, ch);
    run_warp_ref(q, psoRef, cTex, dTex, ref16L, ref16R, hTex, p);
    run_warp_both(q, psoOpt, cTex, dTex, opt16L, opt16R, hTex, p);
    uint16_t *hA = malloc(n * sizeof(uint16_t));
    uint16_t *hB = malloc(n * sizeof(uint16_t));
    size_t halfDiffs = 0;
    int maxUlp = 0;
    for (int eye = 0; eye < 2; eye++) {
        [(eye == 0 ? ref16L : ref16R) getBytes:hA bytesPerRow:cw * 8 fromRegion:MTLRegionMake2D(0, 0, cw, ch) mipmapLevel:0];
        [(eye == 0 ? opt16L : opt16R) getBytes:hB bytesPerRow:cw * 8 fromRegion:MTLRegionMake2D(0, 0, cw, ch) mipmapLevel:0];
        for (size_t i = 0; i < n; i++) {
            if (hA[i] != hB[i]) {
                halfDiffs++;
                int u = abs((int)hA[i] - (int)hB[i]);
                if (u > maxUlp) maxUlp = u;
            }
        }
    }
    free(hA); free(hB);
    printf("[Case H equiv %s] f32_max=%.7f (>1e-5: %zu) | f16_diffs=%zu/%zu (maxUlp=%d)\n",
           label, maxDiff, diffGt1e5, halfDiffs, n * 2, maxUlp);
    CHECK(maxDiff <= 2e-4f, "%s float32 max diff %.7f exceeds 2e-4", label, maxDiff);
    CHECK(maxUlp <= 2, "%s float16 max ULP %d exceeds 2", label, maxUlp);
}

static void case_h_reference_equivalence(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> psoOpt) {
    NSError *err = nil;
    id<MTLLibrary> libRef = [dev newLibraryWithSource:kRefStereoShader options:nil error:&err];
    CHECK(libRef != nil, "ref shader compile failed: %s", err.localizedDescription.UTF8String);
    if (!libRef) return;
    id<MTLComputePipelineState> psoRef = [dev newComputePipelineStateWithFunction:[libRef newFunctionWithName:@"stereo_warp_ref"] error:&err];
    CHECK(psoRef != nil, "ref pipeline failed: %s", err.localizedDescription.UTF8String);
    if (!psoRef) return;

    const NSUInteger cw = 1280, ch = 720, dw = 960, dh = 540;
    float *col = calloc(cw * ch * 4, sizeof(float));
    float *depGame = calloc(dw * dh, sizeof(float));
    float *depGameRev = calloc(dw * dh, sizeof(float));
    float *depVary = calloc(dw * dh, sizeof(float));
    uint8_t *hud = calloc(dw * dh, 1);

    for (NSUInteger y = 0; y < ch; y++) for (NSUInteger x = 0; x < cw; x++) {
        float u = (x + 0.5f) / cw, v = (y + 0.5f) / ch;
        float *c = col + (y * cw + x) * 4;
        c[0] = 0.08f + 0.80f * u;
        c[1] = 0.12f + 0.72f * v;
        c[2] = 0.50f + 0.30f * sinf(u * 25.0f) * cosf(v * 17.0f);
        if (x > 450 && x < 575 && y > 200 && y < 600) { c[0] = 0.90f; c[1] = 0.22f; c[2] = 0.16f; }
        c[3] = 1.0f;
    }
    for (NSUInteger y = 0; y < dh; y++) for (NSUInteger x = 0; x < dw; x++) {
        float u = (x + 0.5f) / dw, v = (y + 0.5f) / dh;
        float d = (v < 0.45f) ? 0.9999f : (0.985f + 0.012f * (1.0f - v));
        if (u > 0.35f && u < 0.45f && v > 0.28f && v < 0.83f) d = 0.72f;
        if (u > 0.625f && u < 0.665f && v > 0.21f && v < 0.76f) d = 0.60f;
        if (fabsf(u - (0.20f + 0.15f * v)) < 0.025f && v > 0.30f && v < 0.80f) d = 0.65f;
        // Foreground near left/right portal borders too
        if (u < 0.03f || u > 0.97f) d = 0.90f;
        depGame[y * dw + x] = d;
        depGameRev[y * dw + x] = 1.0f - d;

        float dv = 0.96f + 0.0175f * sinf(u * 13.0f + v * 7.0f) + 0.0175f;
        if (u > 0.35f && u < 0.45f && v > 0.28f && v < 0.83f) dv = 0.70f + 0.05f * u;
        depVary[y * dw + x] = dv;

        // Full HUD (top-left), anti-aliased partial HUD rim (bottom-right), and mid-edge HUD
        uint8_t h = 0;
        if (u > 0.04f && u < 0.22f && v > 0.04f && v < 0.14f) h = 255;
        if (u > 0.78f && u < 0.95f && v > 0.72f && v < 0.94f) {
            float edge = fminf(fminf(u - 0.78f, 0.95f - u), fminf(v - 0.72f, 0.94f - v)) * 200.0f;
            h = (uint8_t)(fminf(1.0f, fmaxf(0.0f, edge)) * 255.0f);
        }
        hud[y * dw + x] = h;
    }

    id<MTLTexture> cTex = make_rgba32f(dev, cw, ch, col, NO);
    id<MTLTexture> dGame = make_r32f(dev, dw, dh, depGame);
    id<MTLTexture> dRev = make_r32f(dev, dw, dh, depGameRev);
    id<MTLTexture> dVary = make_r32f(dev, dw, dh, depVary);
    id<MTLTexture> hTex = make_r8(dev, dw, dh, hud);

    check_equiv_config(dev, q, psoOpt, psoRef, cTex, dGame, hTex, cw, ch,
                       (StereoParams){ 0, 0.0285f * 0.50f, 0, 0, 0 }, "game noHud s=0.5");
    check_equiv_config(dev, q, psoOpt, psoRef, cTex, dGame, hTex, cw, ch,
                       (StereoParams){ 0, 0.0285f * 0.50f, 0, 1, 1 }, "game hud+sRGB s=0.5");
    check_equiv_config(dev, q, psoOpt, psoRef, cTex, dRev, hTex, cw, ch,
                       (StereoParams){ 0, 0.0285f * 1.00f, 1, 1, 1 }, "game revZ+hud s=1.0");
    check_equiv_config(dev, q, psoOpt, psoRef, cTex, dGame, hTex, cw, ch,
                       (StereoParams){ 0, 0.0285f * 0.05f, 0, 0, 1 }, "game smallShift<backoff s=0.05");
    check_equiv_config(dev, q, psoOpt, psoRef, cTex, dVary, hTex, cw, ch,
                       (StereoParams){ 0, 0.0285f * 0.50f, 0, 1, 0 }, "vary noHud s=0.5");
    check_equiv_config(dev, q, psoOpt, psoRef, cTex, dVary, hTex, cw, ch,
                       (StereoParams){ 0, 0.0285f * 0.50f, 0, 1, 1 }, "vary hud+sRGB s=0.5");

    free(col); free(depGame); free(depGameRev); free(depVary); free(hud);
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
        // Case H: Pixel equivalence against the pre-optimisation stereo_warp kernel
        case_h_reference_equivalence(dev, q, pso);

        printf("stereo_warp GPU tests: %d checks, %d failed\n", g_checks, g_fails);
        return g_fails ? 1 : 0;
    }
}
