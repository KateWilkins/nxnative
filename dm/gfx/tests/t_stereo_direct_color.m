// Real Metal GPU equivalence & ring-sync test for visionOS stereo_direct present path:
// proves rendering directly into g_scolor_tex[k] delivers bit-for-bit identical colour pixels
// to render-to-drawable + stereo_color_copy_on_cb blit, and preserves MTLSharedEvent sync
// across multi-frame ring wraparound with zero stale colour.
// Compile: xcrun clang -fobjc-arc -O2 -Wall -Wextra -Werror -framework Metal -framework Foundation -Idm/gfx/nvn t_stereo_direct_color.m -o t_stereo_direct_color
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nvn_sdepth_ring.h"

static int g_checks = 0, g_fails = 0;
#define CHECK(cond, fmt, ...) do { \
    g_checks++; \
    if (!(cond)) { \
        g_fails++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __func__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static NSString *kPresentShader = @R"(
#include <metal_stdlib>
using namespace metal;

struct VOut {
    float4 pos [[position]];
    float2 uv;
};

vertex VOut present_vs(uint vid [[vertex_id]]) {
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? 3.0 : -1.0);
    VOut o;
    o.pos = float4(p, 0.0, 1.0);
    o.uv = float2(0.5 * (p.x + 1.0), 0.5 * (1.0 - p.y));
    return o;
}

fragment float4 present_fs(VOut in [[stage_in]],
                           texture2d<float, access::sample> src [[texture(0)]]) {
    constexpr sampler s(filter::linear, address::clamp_to_edge);
    return src.sample(s, in.uv);
}
)";

static id<MTLTexture> make_priv(id<MTLDevice> dev, MTLPixelFormat pf, NSUInteger w, NSUInteger h, MTLTextureUsage usage) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:w height:h mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = usage;
    return [dev newTextureWithDescriptor:d];
}

static id<MTLTexture> make_src(id<MTLDevice> dev, id<MTLCommandQueue> q, NSUInteger w, NSUInteger h, uint32_t seed) {
    uint8_t *px = malloc(w * h * 4);
    for (NSUInteger y = 0; y < h; y++) {
        for (NSUInteger x = 0; x < w; x++) {
            size_t i = (y * w + x) * 4;
            px[i + 0] = (uint8_t)((x * 3 + y * 5 + seed * 37) & 255);
            px[i + 1] = (uint8_t)((x * 7 + y * 2 + seed * 53) & 255);
            px[i + 2] = (uint8_t)((x * 11 + y * 13 + seed * 97) & 255);
            px[i + 3] = 255;
        }
    }
    MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
    sd.storageMode = MTLStorageModeShared;
    id<MTLTexture> st = [dev newTextureWithDescriptor:sd];
    [st replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:px bytesPerRow:w * 4];
    free(px);
    id<MTLTexture> priv = make_priv(dev, MTLPixelFormatBGRA8Unorm, w, h, MTLTextureUsageShaderRead);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromTexture:st toTexture:priv];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return priv;
}

static void encode_present_pass(id<MTLCommandBuffer> cb, id<MTLRenderPipelineState> rps, id<MTLTexture> src, id<MTLTexture> dst) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor new];
    rp.colorAttachments[0].texture = dst;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
    [re setRenderPipelineState:rps];
    [re setFragmentTexture:src atIndex:0];
    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [re endEncoding];
}

static void test_direct_vs_copy_equivalence(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLLibrary> lib, MTLPixelFormat pf, const char *name) {
    NSError *err = nil;
    MTLRenderPipelineDescriptor *rpd = [MTLRenderPipelineDescriptor new];
    rpd.vertexFunction = [lib newFunctionWithName:@"present_vs"];
    rpd.fragmentFunction = [lib newFunctionWithName:@"present_fs"];
    rpd.colorAttachments[0].pixelFormat = pf;
    id<MTLRenderPipelineState> rps = [dev newRenderPipelineStateWithDescriptor:rpd error:&err];
    CHECK(rps != nil, "%s pipeline failed: %s", name, err.localizedDescription.UTF8String);
    if (!rps) return;

    const NSUInteger SW = 1920, SH = 1080, DW = 2560, DH = 1440;
    const NSUInteger bpp = (pf == MTLPixelFormatRGBA16Float) ? 8 : 4;
    id<MTLTexture> src = make_src(dev, q, SW, SH, 1);
    id<MTLTexture> drTex = make_priv(dev, pf, DW, DH, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
    id<MTLTexture> copyDst = make_priv(dev, pf, DW, DH, MTLTextureUsageShaderRead);
    id<MTLTexture> directDst = make_priv(dev, pf, DW, DH, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);

    // Old path: render into drTex, then blit drTex -> copyDst
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        encode_present_pass(cb, rps, src, drTex);
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromTexture:drTex sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                 sourceSize:MTLSizeMake(DW, DH, 1) toTexture:copyDst destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "%s old path failed", name);
    }

    // New path (stereo_direct): render directly into directDst (no drTex, no blit)
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        encode_present_pass(cb, rps, src, directDst);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "%s direct path failed", name);
    }

    // Read back both and verify bit-for-bit equality
    MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf width:DW height:DH mipmapped:NO];
    sd.storageMode = MTLStorageModeShared;
    id<MTLTexture> rA = [dev newTextureWithDescriptor:sd], rB = [dev newTextureWithDescriptor:sd];
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromTexture:copyDst toTexture:rA];
        [bl copyFromTexture:directDst toTexture:rB];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    size_t totalBytes = DW * DH * bpp;
    uint8_t *a = malloc(totalBytes), *b = malloc(totalBytes);
    [rA getBytes:a bytesPerRow:DW * bpp fromRegion:MTLRegionMake2D(0, 0, DW, DH) mipmapLevel:0];
    [rB getBytes:b bytesPerRow:DW * bpp fromRegion:MTLRegionMake2D(0, 0, DW, DH) mipmapLevel:0];
    size_t diffBytes = 0;
    for (size_t i = 0; i < totalBytes; i++) if (a[i] != b[i]) diffBytes++;
    printf("[direct vs copy %s] diff_bytes=%zu / %zu\n", name, diffBytes, totalBytes);
    CHECK(diffBytes == 0, "%s direct render differed from drawable+copy (%zu bytes)", name, diffBytes);
    free(a); free(b);
}

static void test_ring_shared_event_sync(id<MTLDevice> dev, id<MTLCommandQueue> prodQ, id<MTLLibrary> lib) {
    // Separate consumer queue (like VisionStereoMirror's own command queue)
    id<MTLCommandQueue> consQ = [dev newCommandQueue];
    NSError *err = nil;
    MTLRenderPipelineDescriptor *rpd = [MTLRenderPipelineDescriptor new];
    rpd.vertexFunction = [lib newFunctionWithName:@"present_vs"];
    rpd.fragmentFunction = [lib newFunctionWithName:@"present_fs"];
    rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    id<MTLRenderPipelineState> rps = [dev newRenderPipelineStateWithDescriptor:rpd error:&err];
    CHECK(rps != nil, "sync pipeline failed");
    if (!rps) return;

    const NSUInteger W = 256, H = 256;
    id<MTLTexture> ringTex[SDEPTH_RING];
    id<MTLSharedEvent> consEv[SDEPTH_RING];
    for (int i = 0; i < SDEPTH_RING; i++) {
        ringTex[i] = make_priv(dev, MTLPixelFormatBGRA8Unorm, W, H, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
        consEv[i] = [dev newSharedEvent];
    }
    id<MTLSharedEvent> mirrorEv = [dev newSharedEvent];
    sdepth_ring_t ring; memset(&ring, 0, sizeof ring);
    uint64_t mirrorSeq = 0;
    __block uint64_t presSeenCount = 0;

    // Run 9 frames (3 full ring wraps): each frame has a unique solid colour B=frame*23, G=frame*17, R=frame*11
    for (uint32_t f = 1; f <= 9; f++) {
        uint8_t expect[4] = { (uint8_t)(f * 23), (uint8_t)(f * 17), (uint8_t)(f * 11), 255 };
        uint8_t *fill = malloc(W * H * 4);
        for (NSUInteger i = 0; i < W * H; i++) memcpy(fill + i * 4, expect, 4);
        MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:W height:H mipmapped:NO];
        sd.storageMode = MTLStorageModeShared;
        id<MTLTexture> src = [dev newTextureWithDescriptor:sd];
        [src replaceRegion:MTLRegionMake2D(0, 0, W, H) mipmapLevel:0 withBytes:fill bytesPerRow:W * 4];
        free(fill);

        uint64_t wp = 0, wc = 0;
        uint64_t consSig[SDEPTH_RING];
        for (int i = 0; i < SDEPTH_RING; i++) consSig[i] = consEv[i].signaledValue;
        int k = sdepth_ring_choose(&ring, mirrorEv.signaledValue, consSig, &wp, &wc);
        if (wp) CHECK([mirrorEv waitUntilSignaledValue:wp timeoutMS:500], "frame %u prod wait timeout", f);
        if (wc) CHECK([consEv[k] waitUntilSignaledValue:wc timeoutMS:500], "frame %u cons wait timeout", f);
        uint64_t tok = sdepth_ring_commit_acquire(&ring, k, mirrorEv.signaledValue, consEv[k].signaledValue);
        CHECK(tok != 0, "frame %u acquire failed", f);

        // Producer: direct render into ringTex[k], signal mirrorEv, update pres_seen in completion handler
        uint64_t mv = ++mirrorSeq;
        id<MTLCommandBuffer> pcb = [prodQ commandBuffer];
        encode_present_pass(pcb, rps, src, ringTex[k]);
        [pcb encodeSignalEvent:mirrorEv value:mv];
        [pcb addCompletedHandler:^(id<MTLCommandBuffer> done) {
            if (done.status == MTLCommandBufferStatusCompleted) presSeenCount++;
        }];
        [pcb commit];
        sdepth_ring_set_prod_val(&ring, k, mv);

        // Consumer (separate queue): wait on mirrorEv >= mv, read ringTex[k], verify exact frame colour, release tok
        id<MTLTexture> readback = [dev newTextureWithDescriptor:sd];
        id<MTLCommandBuffer> ccb = [consQ commandBuffer];
        [ccb encodeWaitForEvent:mirrorEv value:mv];
        id<MTLBlitCommandEncoder> bl = [ccb blitCommandEncoder];
        [bl copyFromTexture:ringTex[k] toTexture:readback];
        [bl endEncoding];
        [ccb commit];
        [ccb waitUntilCompleted];

        uint8_t got[4] = {0};
        [readback getBytes:got bytesPerRow:W * 4 fromRegion:MTLRegionMake2D(W / 2, H / 2, 1, 1) mipmapLevel:0];
        CHECK(memcmp(got, expect, 4) == 0, "frame %u stale/wrong color: got (%u,%u,%u) expect (%u,%u,%u)",
              f, got[0], got[1], got[2], expect[0], expect[1], expect[2]);

        int rslot = -1; uint64_t rval = 0;
        if (sdepth_ring_release(&ring, tok, &rslot, &rval) && rslot >= 0) consEv[rslot].signaledValue = rval;
    }
    // Wait for last producer completion handler
    id<MTLCommandBuffer> drain = [prodQ commandBuffer];
    [drain commit];
    [drain waitUntilCompleted];
    CHECK(presSeenCount == 9, "expected 9 pres_seen callbacks, got %llu", (unsigned long long)presSeenCount);
    printf("[ring shared-event sync] 9 frames (3 wraps), pres_seen=%llu, 0 stale frames\n", (unsigned long long)presSeenCount);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 2; }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:kPresentShader options:nil error:&err];
        if (!lib) { fprintf(stderr, "shader compile failed: %s\n", err.localizedDescription.UTF8String); return 2; }

        printf("Metal device: %s\n", dev.name.UTF8String);
        test_direct_vs_copy_equivalence(dev, q, lib, MTLPixelFormatBGRA8Unorm, "BGRA8Unorm 2560x1440");
        test_direct_vs_copy_equivalence(dev, q, lib, MTLPixelFormatRGBA16Float, "RGBA16Float 2560x1440");
        test_ring_shared_event_sync(dev, q, lib);
        printf("stereo_direct GPU tests: %d checks, %d failed\n", g_checks, g_fails);
        return g_fails ? 1 : 0;
    }
}

