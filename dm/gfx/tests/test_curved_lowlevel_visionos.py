"""Curved 2D screen and 3D portal ring-slot tests on visionOS.

Compiled behavioural tests. They extract the production VisionMirror, CurvedTiming and VisionStereoMirror from
dm/ios/Sources/Vision/EngineBridge.swift, installCurvedTexture from CurvedScreen.swift, and
vision_present_mode_set from front_vision.m, compile them with swiftc/clang on the Mac, and run them.
Nothing is read from outside the repository.
"""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ENGINE_BRIDGE = REPO / 'dm/ios/Sources/Vision/EngineBridge.swift'
CURVED_SCREEN = REPO / 'dm/ios/Sources/Vision/CurvedScreen.swift'
FRONT_VISION = REPO / 'dm/ios/Sources/Vision/front_vision.m'
VISION_FRONT_H = REPO / 'dm/ios/Sources/Vision/vision_front.h'

STUBS = r'''
enum CurvedDiag {
    static let on = false
    @MainActor static func detail(_ s: String) {}
    @MainActor static func materialState(_ p: ModelEntity, root: Entity) -> String { "" }
    @MainActor static func objectID(_ o: AnyObject?) -> String { "" }
    @MainActor static func stereoTeardown(left: LowLevelTexture?, right: LowLevelTexture?, reason: String) {}
}
enum Engine {
    static func log(_ s: String) { print("ENGINE: \(s)") }
    nonisolated static func screenshotFeedback(_ text: String, flash: Bool = false) {}
}
func AudioServicesPlaySystemSound(_ id: UInt32) {}
nonisolated(unsafe) var loggedLines: [String] = []
func vision_log(_ s: String) { loggedLines.append(s) }
nonisolated(unsafe) var released: [UInt64] = []
nonisolated(unsafe) var releasedDepth: [UInt64] = []
let relLock = NSLock()
func vision_stereo_release_color(_ t: UInt64) { relLock.lock(); released.append(t); relLock.unlock() }
func vision_stereo_release_depth(_ t: UInt64) { relLock.lock(); releasedDepth.append(t); relLock.unlock() }
func count(_ t: UInt64) -> Int { relLock.lock(); defer { relLock.unlock() }; return released.filter { $0 == t }.count }
func countDepth(_ t: UInt64) -> Int { relLock.lock(); defer { relLock.unlock() }; return releasedDepth.filter { $0 == t }.count }
func releasedCount(in range: ClosedRange<UInt64>) -> Int {
    relLock.lock(); defer { relLock.unlock() }
    return released.filter { range.contains($0) }.count
}
func releasedDepthCount(in range: ClosedRange<UInt64>) -> Int {
    relLock.lock(); defer { relLock.unlock() }
    return releasedDepth.filter { range.contains($0) }.count
}
func encodeFlatGate(_ encoder: MTLComputeCommandEncoder, reset: MTLComputePipelineState, reduce: MTLComputePipelineState,
                    decide: MTLComputePipelineState, state: MTLBuffer, depth: MTLTexture, reversedZ: Bool) {}
'''

SCREEN = r'''
@MainActor final class Screen {
    let mirror = VisionMirror()
    var textureGeneration = 0
    var stereoActive = false
    var textureKey = ""
    let picture = ModelEntity()
    let root = Entity()
    init() { picture.model = ModelComponent(mesh: .generateBox(size: 1), materials: [UnlitMaterial(color: .black)]) }
    func requestTexture(_ frame: (width: Int, height: Int, hdr: Bool), key: String) {
        mirror.clear()
        textureKey = key
        textureGeneration += 1
        let gen = textureGeneration
        Task { @MainActor [weak self] in await self?.installCurvedTexture(frame, generation: gen) }
    }
'''

STEREO_EXTRA = r'''
    struct SpatialShot {}
    @MainActor private func dumpHudMask(_ mask: MTLTexture, device: MTLDevice, in buffer: MTLCommandBuffer) {}
    @MainActor private func encodeSpatialShot(left: MTLTexture, right: MTLTexture, device: MTLDevice, in buffer: MTLCommandBuffer) -> SpatialShot? { nil }
    private static func finishSpatialShot(_ shot: SpatialShot, status: MTLCommandBufferStatus, error: String?) {}
'''

RUNNER = r'''
@main struct Runner {
    @MainActor static func waitUntil(_ limit: Double = 5, _ done: @MainActor () -> Bool) async {
        let t = Date()
        while !done(), Date().timeIntervalSince(t) < limit { try? await Task.sleep(nanoseconds: 5_000_000) }
    }
    @MainActor static func source(_ device: MTLDevice, _ format: MTLPixelFormat = .bgra8Unorm) -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: 256, height: 144, mipmapped: false)
        d.usage = [.shaderRead, .renderTarget]
        d.storageMode = .shared
        return device.makeTexture(descriptor: d)!
    }
    @MainActor static func main() async {
        let device = MTLCreateSystemDefaultDevice()!
        let src = source(device)
        let screen = Screen()
        screen.mirror.log = { _ in }

        // 1. The curved texture is a LowLevelTexture put on the mesh as an UnlitMaterial, with no scene-update wait.
        CurvedTiming.shared.curvedShowing("test switch")
        screen.requestTexture((256, 144, false), key: "k")
        await waitUntil { (screen.picture.model?.materials.first as? UnlitMaterial)?.color.texture != nil }
        let mat = screen.picture.model?.materials.first as? UnlitMaterial
        print("TEXTURE_ON_MESH=\(mat?.color.texture != nil)")
        screen.mirror.setActive(true)

        // 2. A frame is copied only after the present queue's event is signalled; its slot is held until then and released once after.
        let ev = device.makeSharedEvent()!
        screen.mirror.enqueue(color: src, event: ev, value: 5, colorToken: 11)
        try? await Task.sleep(nanoseconds: 300_000_000)
        print("BEFORE_SIGNAL copied=\(screen.mirror.stats.copied) released11=\(count(11))")
        ev.signaledValue = 5
        await waitUntil { screen.mirror.stats.copied >= 1 && count(11) >= 1 }
        print("AFTER_SIGNAL copied=\(screen.mirror.stats.copied) released11=\(count(11))")

        // 3. Clearing the texture drops waiting frames and releases their slots; frames arriving with no texture are released immediately.
        screen.mirror.clear()
        screen.mirror.enqueue(color: src, event: nil, value: 0, colorToken: 21)
        print("NO_TEXTURE released21=\(count(21))")

        // 4. Turning curved inactive drops any waiting frame and releases its slot.
        let low = try! LowLevelTexture(descriptor: .init(pixelFormat: .bgra8Unorm_srgb, width: 256, height: 144,
                                                         textureUsage: [.shaderRead, .renderTarget]))
        screen.mirror.install(low, format: .bgra8Unorm_srgb)
        screen.mirror.enqueue(color: src, event: nil, value: 0, colorToken: 31)
        screen.mirror.setActive(false)
        print("INACTIVE released31=\(count(31))")
        screen.mirror.setActive(true)

        // 5. R1: Curved ring-exhaustion bound (SDEPTH_RING = 3 -> at most 2 tokens held).
        // Hold frame 1 in flight on an unsignalled shared event while bursting 30 more frames.
        // After every enqueue (before the next present_now acquire), held tokens must never exceed 2.
        let holdEv = device.makeSharedEvent()!
        let r1Base: UInt64 = 500
        let r1Count: UInt64 = 31
        screen.mirror.enqueue(color: src, event: holdEv, value: 1, colorToken: r1Base)
        try? await Task.sleep(nanoseconds: 100_000_000)
        var curvedMaxHeld = 1 - releasedCount(in: r1Base...r1Base)
        for i in 1..<r1Count {
            let tok = r1Base + i
            screen.mirror.enqueue(color: src, event: holdEv, value: 1, colorToken: tok)
            let enqueued = Int(i + 1)
            let held = enqueued - releasedCount(in: r1Base...(r1Base + i))
            if held > curvedMaxHeld { curvedMaxHeld = held }
            if i % 5 == 0 { await Task.yield() }
        }
        holdEv.signaledValue = 1
        await waitUntil { (r1Base..<(r1Base + r1Count)).allSatisfy { count($0) > 0 } }
        let curvedR1Once = (r1Base..<(r1Base + r1Count)).allSatisfy { count($0) == 1 }
        print("CURVED_R1 max_held=\(curvedMaxHeld) all_once=\(curvedR1Once)")

        // 6. Bursts: more frames than copies in flight; every slot is released exactly once, and newer frames replace older waiting ones.
        for i in 0..<200 {
            screen.mirror.enqueue(color: src, event: nil, value: 0, colorToken: UInt64(1000 + i))
            if i % 20 == 0 { await Task.yield() }
        }
        await waitUntil { (1000..<1200).allSatisfy { count(UInt64($0)) > 0 } }
        let burst = (1000..<1200).map { count(UInt64($0)) }
        print("BURST all_once=\(burst.allSatisfy { $0 == 1 }) copied=\(screen.mirror.stats.copied) replaced=\(screen.mirror.stats.replaced)")
        screen.mirror.clear()
        try? await Task.sleep(nanoseconds: 200_000_000)
        let after = (1000..<1200).map { count(UInt64($0)) }
        print("AFTER_CLEAR all_once=\(after.allSatisfy { $0 == 1 })")

        // 7. sRGB guard: a linear rgba16Float source into a bgra8Unorm_srgb target must not be double-sRGB-decoded.
        let floatSrc = source(device, .rgba16Float)
        let linPx: [Float16] = [0.214, 0.214, 0.214, 1.0]
        floatSrc.replace(region: MTLRegionMake2D(0, 0, 256, 144), mipmapLevel: 0,
                         withBytes: [Float16]((0..<(256 * 144)).flatMap { _ in linPx }), bytesPerRow: 256 * 8)
        let srgbDst = source(device, .bgra8Unorm_srgb)
        let q = device.makeCommandQueue()!
        let cb = q.makeCommandBuffer()!
        let okCopy = screen.mirror.encodeCopy(from: floatSrc, to: srgbDst, in: cb)
        cb.commit()
        cb.waitUntilCompleted()
        var outPx = [UInt8](repeating: 0, count: 4)
        srgbDst.getBytes(&outPx, bytesPerRow: 4, from: MTLRegionMake2D(10, 10, 1, 1), mipmapLevel: 0)
        print("FLOAT_TO_SRGB ok=\(okCopy) rgb=\(outPx[2]),\(outPx[1]),\(outPx[0])")

        // 8. R1 for 3D portal (VisionStereoMirror): same ring-exhaustion bound for both colour and depth tokens.
        let stereo = VisionStereoMirror()
        let eyeL = try! LowLevelTexture(descriptor: .init(pixelFormat: .rgba16Float, width: 256, height: 144,
                                                          textureUsage: [.shaderRead, .shaderWrite]))
        let eyeR = try! LowLevelTexture(descriptor: .init(pixelFormat: .rgba16Float, width: 256, height: 144,
                                                          textureUsage: [.shaderRead, .shaderWrite]))
        stereo.install(left: eyeL, right: eyeR, width: 256, height: 144)
        let sEv = device.makeSharedEvent()!
        let sBase: UInt64 = 5000
        let sCount: UInt64 = 31
        stereo.enqueue(color: src, colorEvent: sEv, colorValue: 1, depth: nil, depthEvent: nil, depthValue: 0,
                       reversedZ: false, hud: nil, depthToken: sBase, colorToken: sBase, depthExternal: false)
        try? await Task.sleep(nanoseconds: 100_000_000)
        var stereoMaxColorHeld = 1 - releasedCount(in: sBase...sBase)
        var stereoMaxDepthHeld = 1 - releasedDepthCount(in: sBase...sBase)
        for i in 1..<sCount {
            let tok = sBase + i
            stereo.enqueue(color: src, colorEvent: sEv, colorValue: 1, depth: nil, depthEvent: nil, depthValue: 0,
                           reversedZ: false, hud: nil, depthToken: tok, colorToken: tok, depthExternal: false)
            let enqueued = Int(i + 1)
            let ch = enqueued - releasedCount(in: sBase...(sBase + i))
            let dh = enqueued - releasedDepthCount(in: sBase...(sBase + i))
            if ch > stereoMaxColorHeld { stereoMaxColorHeld = ch }
            if dh > stereoMaxDepthHeld { stereoMaxDepthHeld = dh }
            if i % 5 == 0 { await Task.yield() }
        }
        sEv.signaledValue = 1
        await waitUntil { (sBase..<(sBase + sCount)).allSatisfy { count($0) > 0 && countDepth($0) > 0 } }
        let stereoColorOnce = (sBase..<(sBase + sCount)).allSatisfy { count($0) == 1 }
        let stereoDepthOnce = (sBase..<(sBase + sCount)).allSatisfy { countDepth($0) == 1 }
        stereo.clear()
        print("STEREO_R1 max_color_held=\(stereoMaxColorHeld) max_depth_held=\(stereoMaxDepthHeld) color_once=\(stereoColorOnce) depth_once=\(stereoDepthOnce)")

        // 9. DM_STEREO_DIAG timing lines: first curved frame after the switch, and the 1 s arrival-to-copy summary.
        screen.mirror.install(try! LowLevelTexture(descriptor: .init(pixelFormat: .bgra8Unorm_srgb, width: 256, height: 144,
                                                                     textureUsage: [.shaderRead, .renderTarget])), format: .bgra8Unorm_srgb)
        try? await Task.sleep(nanoseconds: 1_100_000_000)
        for i in 0..<5 {
            screen.mirror.enqueue(color: src, event: nil, value: 0, colorToken: UInt64(2000 + i))
            try? await Task.sleep(nanoseconds: 20_000_000)
        }
        await waitUntil { (2000..<2005).allSatisfy { count(UInt64($0)) > 0 } }
        for line in loggedLines where line.hasPrefix("curved timing") { print("LINE: \(line)") }
        print("TIMING_LINES=\(loggedLines.filter { $0.hasPrefix("curved timing") }.count)")
    }
}
'''


def _slice(text, start_marker, end_marker):
    a = text.index(start_marker)
    b = text.index(end_marker, a)
    return text[a:b]


class CurvedLowLevelTextureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if subprocess.run(['xcrun', '--find', 'swiftc'], capture_output=True).returncode != 0:
            raise unittest.SkipTest('swiftc not available')
        eb = ENGINE_BRIDGE.read_text()
        cs = CURVED_SCREEN.read_text()
        mirror = _slice(eb, '/// DM_STEREO_DIAG=1 only: how long the curved screen', '// Frames copied to the curved screen so far')
        stereo_head = _slice(eb, 'final class VisionStereoMirror: @unchecked Sendable {',
                             '    // DM_STEREO_DIAG=1: copies the R8Unorm HUD mask')
        stereo_shaders = _slice(eb, '    static let stereoShaders = """', '@_cdecl("vision_present_stereo")')
        install = _slice(cs, '    private func installCurvedTexture(', '    func teardownStereo() {')
        cls.driver = ('import Foundation\nimport Metal\nimport RealityKit\nimport QuartzCore\n'
                      + STUBS + mirror + stereo_head + STEREO_EXTRA + stereo_shaders + SCREEN + install + '}\n' + RUNNER)

    def _run(self, diag):
        with tempfile.TemporaryDirectory() as td:
            sf = Path(td) / 'curved.swift'
            bf = Path(td) / 'curved'
            sf.write_text(self.driver)
            sc = subprocess.run(['xcrun', 'swiftc', '-swift-version', '5', '-parse-as-library', str(sf), '-o', str(bf)],
                                capture_output=True, text=True)
            self.assertEqual(sc.returncode, 0, sc.stderr)
            env = {k: v for k, v in os.environ.items() if k != 'DM_STEREO_DIAG'}
            if diag:
                env['DM_STEREO_DIAG'] = '1'
            r = subprocess.run([str(bf)], env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr)
            return r.stdout

    def test_curved_texture_and_colour_ring_slots(self):
        out = self._run(diag=True)
        self.assertIn('TEXTURE_ON_MESH=true', out)
        self.assertIn('BEFORE_SIGNAL copied=0 released11=0', out, out)
        self.assertIn('AFTER_SIGNAL copied=1 released11=1', out, out)
        self.assertIn('NO_TEXTURE released21=1', out, out)
        self.assertIn('INACTIVE released31=1', out, out)
        # R1: SDEPTH_RING is 3, so max tokens held must never exceed 2 (SDEPTH_RING - 1).
        self.assertIn('CURVED_R1 max_held=2 all_once=true', out, out)
        self.assertIn('STEREO_R1 max_color_held=2 max_depth_held=2 color_once=true depth_once=true', out, out)
        self.assertIn('BURST all_once=true', out, out)
        self.assertIn('AFTER_CLEAR all_once=true', out, out)
        # sRGB guard: linear 0.214 into bgra8Unorm_srgb encodes to ~127..128, not ~55.
        self.assertIn('FLOAT_TO_SRGB ok=true', out, out)
        for line in out.splitlines():
            if line.startswith('FLOAT_TO_SRGB '):
                rgb = [int(x) for x in line.split('rgb=')[1].split(',')]
                for ch in rgb:
                    self.assertGreaterEqual(ch, 124, line)
                    self.assertLessEqual(ch, 131, line)
        self.assertIn('curved timing: first curved frame', out, out)
        self.assertIn('arrival to copy done p50=', out, out)

    def test_timing_lines_need_the_diag_flag(self):
        out = self._run(diag=False)
        self.assertIn('AFTER_SIGNAL copied=1 released11=1', out, out)
        self.assertIn('TIMING_LINES=0', out, out)

    def test_front_vision_present_mode_hook_ownership(self):
        """S1: compile the real vision_present_mode_set from front_vision.m and verify all transitions."""
        if subprocess.run(['xcrun', '--find', 'clang'], capture_output=True).returncode != 0:
            raise unittest.SkipTest('clang not available')
        fv = FRONT_VISION.read_text()
        vf = VISION_FRONT_H.read_text()
        enum_line = [ln for ln in vf.splitlines() if 'VISION_PRESENT_FLAT' in ln]
        self.assertEqual(len(enum_line), 1, 'VISION_PRESENT_* enum not found in vision_front.h')
        bridge_and_setter = _slice(fv, 'static void vision_stereo_bridge(', 'void vision_stereo_hud_set(')
        harness = f"""
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>
{enum_line[0]}
typedef struct {{
    void *depth_texture; void *depth_event; uint64_t depth_value; int reversed_z;
    void *hud_mask; uint64_t depth_token; uint64_t color_token; int depth_external;
}} dm_stereo_depth_info;
typedef void (*dm_present_stereo_fn)(void *, void *, uint64_t, const dm_stereo_depth_info *);
static dm_present_stereo_fn g_hook = NULL;
static int g_stereo_on = -1;
static int g_bridge_calls = 0;
void dm_present_stereo_set(dm_present_stereo_fn fn) {{ g_hook = fn; }}
void dm_stereo_set(int on) {{ g_stereo_on = on; }}
void vision_present_stereo(void *a, void *b, uint64_t c, void *d, void *e, uint64_t f, int g, void *h, uint64_t i, uint64_t j, int k) {{
    (void)a; (void)b; (void)c; (void)d; (void)e; (void)f; (void)g; (void)h; (void)i; (void)j; (void)k;
    g_bridge_calls++;
}}
{bridge_and_setter}
int main(void) {{
    // Transition across all modes in both directions: flat -> curved -> portal -> curved -> flat -> portal -> flat
    vision_present_mode_set(VISION_PRESENT_FLAT);
    assert(g_hook == NULL && g_stereo_on == 0);

    vision_present_mode_set(VISION_PRESENT_CURVED);
    assert(g_hook == vision_stereo_bridge && g_stereo_on == 0);

    vision_present_mode_set(VISION_PRESENT_PORTAL);
    assert(g_hook == vision_stereo_bridge && g_stereo_on == 1);

    vision_present_mode_set(VISION_PRESENT_CURVED);
    assert(g_hook == vision_stereo_bridge && g_stereo_on == 0);

    vision_present_mode_set(VISION_PRESENT_FLAT);
    assert(g_hook == NULL && g_stereo_on == 0);

    vision_present_mode_set(VISION_PRESENT_PORTAL);
    assert(g_hook == vision_stereo_bridge && g_stereo_on == 1);

    vision_present_mode_set(VISION_PRESENT_FLAT);
    assert(g_hook == NULL && g_stereo_on == 0);

    // Invalid mode fails safe to flat (no hook, no stereo).
    vision_present_mode_set(99);
    assert(g_hook == NULL && g_stereo_on == 0);

    // Bridge forwards into vision_present_stereo.
    vision_present_mode_set(VISION_PRESENT_CURVED);
    g_hook((void *)1, NULL, 7, NULL);
    assert(g_bridge_calls == 1);
    puts("HOOK_MODES_OK");
    return 0;
}}
"""
        with tempfile.TemporaryDirectory() as td:
            cf = Path(td) / 'hook_mode.c'
            bf = Path(td) / 'hook_mode'
            cf.write_text(harness)
            cc = subprocess.run(['xcrun', 'clang', '-Wall', '-Werror', str(cf), '-o', str(bf)],
                                capture_output=True, text=True)
            self.assertEqual(cc.returncode, 0, cc.stderr)
            r = subprocess.run([str(bf)], capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('HOOK_MODES_OK', r.stdout)

if __name__ == '__main__':
    unittest.main()
