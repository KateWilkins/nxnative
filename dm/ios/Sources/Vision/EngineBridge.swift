// The Swift side of the visionOS front's C interface (vision_front.h, front_vision.m). The views and PlayerModel reach the engine only through here,
// so the simulator UI harness (dm/ios/tests/vision) swaps the engine for a stub by linking its own vision_front.h implementation.
import AudioToolbox   // AudioServicesPlaySystemSound: the camera shutter sound for the Spatial Photo screenshot
import ImageIO
import Metal
import Photos
import RealityKit
import SwiftUI
import UIKit
import UniformTypeIdentifiers

enum SceneID {
    static let play = "play"
}

// Notifications front_vision.m posts on the main queue.
enum EngineNote {
    static let play = Notification.Name("dm.vision.play")          // the game view exists and the guest is starting
    static let picture = Notification.Name("dm.vision.picture")    // userInfo w, h: the presented picture's shape
    static let hdr = Notification.Name("dm.vision.hdr")            // userInfo mode: the layer's format changed
    static let pads = Notification.Name("dm.vision.pads")          // a controller came or went
    static let fps = Notification.Name("dm.vision.fps")            // userInfo fps: the frame-rate counter's rate changed (counted from the presents)
    static let progress = Notification.Name("dm.vision.progress")  // userInfo title, done, total, budgetPct (when a prewarm memory budget is active): the shader / pipeline prepare's progress; no title: it ended
    static let scene = Notification.Name("dm.vision.scene")        // userInfo scene (absent if none): the host view appeared in a window scene
    static let fpsShown = Notification.Name("dm.vision.fpsShown")  // userInfo on: the frame-rate counter (DM_SHOW_FPS) was turned on or off
    static let screenshot = Notification.Name("dm.vision.screenshot")  // userInfo text, flash: a screenshot's toast, and 1 for the white shutter flash (front_vision.m shot_toast, and the Spatial Photo below)
}

@MainActor
final class EngineGuest: GuestControl {
    func setPaused(_ on: Bool) { vision_pause(on ? 1 : 0) }
    func setSettingsOpen(_ on: Bool) { vision_settings_open(on ? 1 : 0) }
}

@MainActor
enum Engine {
    // Curved: the flat picture keeps presenting (the mirror copies each frame) but is not shown, and touches come from the mesh instead.
    // The frame-rate counter's setting and latest rate (front_vision.m), read when the Play window starts listening and on each counter note.
    static func fpsState() -> (shown: Bool, fps: Int?) {
        var fps: Int32 = -1
        let shown = vision_fps_state(&fps) != 0
        return (shown, fps >= 0 ? Int(fps) : nil)
    }

    private static var lastScreenState: (curved: Bool, stereo: Bool)?

    static func showCurved(_ on: Bool) {
        showScreen(curved: on, stereo: false)
    }

    static func showScreen(curved: Bool, stereo: Bool) {
        if let prev = lastScreenState, prev.curved == curved && prev.stereo == stereo { return }
        lastScreenState = (curved, stereo)
        log("screen: curved=\(curved ? "on" : "off"), stereo=\(stereo ? "on" : "off")")
        let showReality = curved || stereo
        if !showReality {
            VisionMirror.shared.clear()
            VisionStereoMirror.shared.clear()
            vision_mirror_set(0)
            vision_stereo_set(0)
            vision_picture_hidden(0)
            vision_touch_replace(nil, nil, nil, 0)
        } else if stereo {
            VisionMirror.shared.clear()
            vision_mirror_set(0)
            vision_stereo_set(1)
            vision_picture_hidden(1)
        } else {
            VisionStereoMirror.shared.clear()
            vision_stereo_set(0)
            vision_mirror_set(1)
            vision_picture_hidden(1)
        }
    }

    static func setStereoDepth(_ strength: Float) {
        VisionStereoMirror.shared.setDepthStrength(strength)
    }

    static func setFlatHud(_ on: Bool) {
        vision_stereo_hud_set(on ? 1 : 0)
    }

    static func focus(_ phase: ScenePhase) {
        switch phase {
        case .inactive: vision_focus(0)
        case .background: vision_focus(1)
        case .active:
            vision_focus(2)
            vision_focus(3)
        @unknown default: break
        }
    }

    // The presented frame's pixel size and whether it is RGBA16Float. Nil until the game view has a drawable.
    static func frame() -> (width: Int, height: Int, hdr: Bool)? {
        var w: Int32 = 0, h: Int32 = 0, hdr: Int32 = 0
        guard vision_frame_desc(&w, &h, &hdr) != 0, w > 1, h > 1 else { return nil }
        return (Int(w), Int(h), hdr != 0)
    }

    static func touches(_ touches: [(id: UInt32, u: Float, v: Float)]) {
        guard !touches.isEmpty else { vision_touch_replace(nil, nil, nil, 0); return }
        let ids = touches.map(\.id), us = touches.map(\.u), vs = touches.map(\.v)
        ids.withUnsafeBufferPointer { ip in
            us.withUnsafeBufferPointer { up in
                vs.withUnsafeBufferPointer { vp in
                    vision_touch_replace(ip.baseAddress, up.baseAddress, vp.baseAddress, Int32(touches.count))
                }
            }
        }
    }

    static func log(_ line: String) { vision_log(line) }

    // The screenshot flash and toast, drawn by the Play window (DmVisionApp.swift) in front of the picture, flat, curved or 3D portal alike.
    // The 2D screenshot posts the same notification from front_vision.m shot_toast.
    // Called from the background queue that saves the Spatial Photo too, so not tied to the main actor; the post itself hops to the main queue.
    nonisolated static func screenshotFeedback(_ text: String, flash: Bool = false) {
        DispatchQueue.main.async {
            NotificationCenter.default.post(name: EngineNote.screenshot, object: nil, userInfo: ["text": text, "flash": flash ? 1 : 0])
        }
    }

    // Settings' Quit Game: delivers the exit request to an exit-locked game, waits up to 15 s for it to save, flushes the cloud save and exits,
    // so the next open starts at the select screen (front_vision.m front_ios_quit).
    static func quit() { front_ios_quit() }
}

// The game's UIKit view controller (front_vision.m DmVisionVC): the launcher first, then the Metal view the guest presents to.
struct GameHostView: UIViewControllerRepresentable {
    let onScene: (UIWindowScene) -> Void

    func makeUIViewController(context: Context) -> UIViewController { vision_root_controller() }

    func updateUIViewController(_ controller: UIViewController, context: Context) {
        if let scene = controller.view.window?.windowScene { onScene(scene) }
    }
}

// Copies each presented frame onto the curved mesh (CurvedScreen.swift), in two steps so the game's present thread never waits for RealityKit.
//
// 1. On the caller's thread (nvn_mtl.m present_now): a small render pass draws the presented texture into one of three textures of our own, the
//    size and format of the curve's DrawableQueue. It waits for the shared event present_now signals once its Metal 4 queue has drawn the frame,
//    which this classic queue does not otherwise follow. It scales (any frame size works) and, for an 8-bit frame, decodes its sRGB-encoded
//    values so the sRGB queue re-encodes the same bytes (RealityKit reads a non-sRGB 8-bit texture as linear, which washes the picture out).
//    HDR frames (RGBA16Float) pass through. Nothing here blocks.
// 2. On the mirror's own thread: take the newest finished texture, wait for a drawable from the queue (TextureResource.DrawableQueue.nextDrawable
//    blocks until RealityKit hands one back) and blit into it. Frames that arrive meanwhile replace the waiting one.
//
// Calling nextDrawable on the caller's thread, as the first version did, could keep the curve black: in the simulator harness, which presents on
// the main thread, the queue then never handed out a drawable (3 runs in 4, 11 Dec 2026); on the headset it would hold the game's present thread
// for up to a second per frame.
//
// The game log says "curved mirror:" when a queue is installed or removed, on the first frame shown, the first time a frame is skipped and why,
// and a count every 600 frames presented, so a headset run shows whether frames reach the curve.

// DM_STEREO_DIAG=1 trace only (read from the environment, which main.m fills from Documents/env.txt): timestamps of the curved
// mirror's drawable queue creation, texture/material swap and nextDrawable calls, to see their order. Logs only; changes nothing.
enum CurvedDiag {
    static let on = ProcessInfo.processInfo.environment["DM_STEREO_DIAG"] == "1"
    private static let lock = NSLock()
    nonisolated(unsafe) private static var materialSwaps = 0
    nonisolated(unsafe) private static var nextDrawables = 0
    nonisolated(unsafe) private static var seq = 0
    static func event(_ what: String) {
        guard on else { return }
        lock.lock(); seq += 1; let n = seq
        if what.hasPrefix("material") { materialSwaps += 1 }
        let swaps = materialSwaps
        lock.unlock()
        vision_log("curved diag: #\(n) t=\(String(format: "%.3f", CACurrentMediaTime())) \(what) (material swaps so far \(swaps))")
    }
    static func queueCreated(_ d: TextureResource.DrawableQueue.Descriptor) {
        guard on else { return }
        event("DrawableQueue created: descriptor pixelFormat=\(d.pixelFormat.rawValue) size=\(d.width)x\(d.height) usage=\(d.usage.rawValue) mipmapsMode=\(d.mipmapsMode) count=not part of DrawableQueue.Descriptor")
    }
    static func nextDrawable(ok: Bool) {
        guard on else { return }
        lock.lock(); nextDrawables += 1; let n = nextDrawables; let swaps = materialSwaps; lock.unlock()
        if n <= 5 || !ok && n % 60 == 0 {
            event("nextDrawable #\(n) \(ok ? "ok" : "failed")\(swaps == 0 ? " BEFORE any material swap" : " after \(swaps) material swap(s)")")
        }
    }

    private struct QueueCounts { var requests = 0, timeouts = 0, otherErrors = 0, successes = 0; var installed = CACurrentMediaTime() }
    nonisolated(unsafe) private static var queues: [Int: QueueCounts] = [:]
    nonisolated(unsafe) private static var lastStereoTeardown: CFTimeInterval?
    nonisolated(unsafe) private static var stereoTeardowns = 0
    nonisolated(unsafe) private static var totalTimeouts = 0

    static func detail(_ what: @autoclosure () -> String) {
        guard on else { return }
        lock.lock()
        let last = lastStereoTeardown, downs = stereoTeardowns
        lock.unlock()
        let since = last.map { String(format: "%.3fms", (CACurrentMediaTime() - $0) * 1000) } ?? "never"
        let wall = ISO8601DateFormatter.string(from: Date(), timeZone: .current, formatOptions: [.withInternetDateTime, .withFractionalSeconds])
        event("\(what()) wall=\(wall) stereo_teardowns=\(downs) since_stereo_teardown=\(since)")
    }

    @MainActor static func objectID(_ object: AnyObject?) -> String {
        guard on else { return "" }
        guard let object else { return "nil" }
        return String(format: "0x%llx", UInt64(UInt(bitPattern: Unmanaged.passUnretained(object).toOpaque())))
    }

    @MainActor static func stereoTeardown(left: LowLevelTexture?, right: LowLevelTexture?, reason: String) {
        guard on else { return }
        lock.lock()
        lastStereoTeardown = CACurrentMediaTime()
        stereoTeardowns += 1
        lock.unlock()
        detail("stereo LowLevelTexture teardown reason=\(reason) left=\(objectID(left)) right=\(objectID(right))")
    }

    static func queueChange(id: Int, installed: Bool) {
        guard on else { return }
        lock.lock()
        var summary = ""
        if installed {
            if queues[id] == nil { queues[id] = QueueCounts() }
            summary = "queue-instance=\(id) installed"
        } else if let q = queues.removeValue(forKey: id) {
            summary = "queue-instance=\(id) removed requests=\(q.requests) successes=\(q.successes) timeouts=\(q.timeouts) other_errors=\(q.otherErrors)"
        } else {
            summary = "queue-instance=\(id) removed requests=0 successes=0 timeouts=0 other_errors=0"
        }
        lock.unlock()
        detail(summary)
    }

    static func queueResult(id: Int, error: Error?, started: CFTimeInterval) {
        guard on else { return }
        let message = error?.localizedDescription ?? ""
        // The queue enables allowsNextDrawableTimeout; a timeout is the error observed on the headset.
        let timeout = error != nil && (message.localizedCaseInsensitiveContains("timeout") || message.localizedCaseInsensitiveContains("timed out"))
        lock.lock()
        var q = queues[id] ?? QueueCounts()
        q.requests += 1
        if error == nil { q.successes += 1 }
        else if timeout { q.timeouts += 1; totalTimeouts += 1 }
        else { q.otherErrors += 1 }
        // The queue may already have been replaced while this request was waiting; keep its final counts only for this log.
        if queues[id] != nil { queues[id] = q }
        let total = totalTimeouts
        lock.unlock()
        if error != nil {
            let kind = timeout ? "nextDrawable timeout" : "nextDrawable error"
            detail("\(kind) queue-instance=\(id) queue_timeouts=\(q.timeouts) total_timeouts=\(total) queue_errors=\(q.otherErrors) requests=\(q.requests) waited=\(String(format: "%.3f", (CACurrentMediaTime() - started) * 1000))ms queue_age=\(String(format: "%.3f", (CACurrentMediaTime() - q.installed) * 1000))ms error=\(message)")
        } else if q.successes == 1 || total > 0 && q.requests == q.timeouts + q.otherErrors + 1 {
            detail("nextDrawable first success queue-instance=\(id) queue_timeouts=\(q.timeouts) requests=\(q.requests)")
        }
    }

    @MainActor static func materialState(_ picture: ModelEntity, root: Entity) -> String {
        guard on else { return "" }
        var materials: [String] = []
        if let model = picture.model {
            for m in model.materials {
                if let u = m as? UnlitMaterial {
                    materials.append("UnlitMaterial(texture=\(objectID(u.color.texture?.resource)))")
                } else if let g = m as? ShaderGraphMaterial {
                    var parts: [String] = []
                    for name in ["leftEye", "rightEye"] {
                        let value = g.getParameter(name: name)
                        switch value {
                        case .textureResource(let t)?: parts.append("\(name)=\(objectID(t))")
                        case .texture(let t)?: parts.append("\(name)=\(objectID(t.resource))")
                        default: parts.append("\(name)=none")
                        }
                    }
                    materials.append("ShaderGraphMaterial(\(parts.joined(separator: ",")))")
                } else {
                    materials.append(String(describing: type(of: m)))
                }
            }
        } else { materials.append("no-model") }
        return "entity=\(objectID(picture))/id:\(picture.id) root=\(objectID(root))/id:\(root.id) parent=\(objectID(picture.parent)) scene=\(picture.scene != nil) materials=[\(materials.joined(separator: "; "))]"
    }
}

final class VisionMirror: @unchecked Sendable {
    static let shared = VisionMirror()

    struct Stats: Equatable {
        var calls = 0, staged = 0, copied = 0, noQueue = 0, noDrawable = 0, noPipeline = 0
    }

    private let cond = NSCondition()   // guards everything below
    private var queue: TextureResource.DrawableQueue?
    private var queueID = 0
    private var width = 0, height = 0
    private var format: MTLPixelFormat = .invalid
    private var staging: [MTLTexture] = []
    private var stagingInFlight = Set<Int>()   // being drawn on the GPU (step 1)
    private var ready: Int?                    // the newest finished one, waiting for step 2
    private var reading: Int?                  // the one step 2 is copying from
    private var nextSlot = 0
    private var commands: MTLCommandQueue?
    private var pipelines: [UInt: MTLRenderPipelineState] = [:]
    private var logged = Set<String>()
    private var worker: Thread?
    private var _stats = Stats()
    var stats: Stats { cond.lock(); defer { cond.unlock() }; return _stats }
    var log: (String) -> Void = { line in vision_log("curved mirror: " + line) }
    // Called (on the mirror's thread) when the queue has given no drawable for stuckAfter frames in a row; CurvedScreen makes a new queue.
    private var onStuck: (@Sendable () -> Void)?
    static let stuckAfter = 60
    private var failedInARow = 0

    // The queue's format for a presented format: the sRGB variant for 8-bit frames, the same format otherwise.
    static func queueFormat(for source: MTLPixelFormat) -> MTLPixelFormat {
        switch source {
        case .bgra8Unorm, .bgra8Unorm_srgb: return .bgra8Unorm_srgb
        case .rgba8Unorm, .rgba8Unorm_srgb: return .rgba8Unorm_srgb
        default: return source
        }
    }

    static func queueDescriptor(width: Int, height: Int, sourceFormat: MTLPixelFormat) -> TextureResource.DrawableQueue.Descriptor {
        .init(pixelFormat: queueFormat(for: sourceFormat), width: max(width, 1), height: max(height, 1), usage: [.shaderRead, .renderTarget], mipmapsMode: .none)
    }

    func install(_ queue: TextureResource.DrawableQueue, width: Int, height: Int, sourceFormat: MTLPixelFormat, onStuck: (@Sendable () -> Void)? = nil) {
        queue.allowsNextDrawableTimeout = true
        cond.lock()
        self.onStuck = onStuck
        self.queue = queue
        queueID += 1
        self.width = max(width, 1)
        self.height = max(height, 1)
        format = Self.queueFormat(for: sourceFormat)
        staging = []
        ready = nil
        failedInARow = 0
        logged.remove("copied")
        logged.remove("noDrawable")
        if worker == nil {
            let t = Thread { self.run() }   // lives as long as the process; the shared mirror is never released
            t.name = "curved-mirror"
            t.qualityOfService = .userInteractive
            worker = t
            t.start()
        }
        let diagID = queueID
        cond.broadcast()
        cond.unlock()
        CurvedDiag.queueChange(id: diagID, installed: true)   // DM_STEREO_DIAG=1 trace only
        log("queue \(width)x\(height) \(Self.name(format)) installed")
    }

    func clear() {
        cond.lock()
        let had = queue != nil
        let diagID = queueID
        queue = nil
        queueID += 1
        ready = nil
        let copied = _stats.copied
        cond.broadcast()
        cond.unlock()
        if had { CurvedDiag.queueChange(id: diagID, installed: false) }   // DM_STEREO_DIAG=1 trace only
        if had { log("queue removed after \(copied) frames shown") }
    }

    // Step 1. source: the presented texture. event/value: wait for the present queue's signal first (nil when the frame is already complete).
    func copy(_ source: MTLTexture, after event: MTLSharedEvent? = nil, value: UInt64 = 0) {
        cond.lock()
        _stats.calls += 1
        if _stats.calls % 600 == 0 { let st = _stats; cond.unlock(); log("\(st.calls) frames presented: \(st.staged) staged, \(st.copied) shown; skipped: no queue \(st.noQueue), no drawable \(st.noDrawable), busy or no pipeline \(st.noPipeline)"); cond.lock() }
        guard queue != nil else { cond.unlock(); return skip("noQueue", "a frame arrived with no queue installed") }
        if commands == nil || commands?.device !== source.device { commands = source.device.makeCommandQueue(); pipelines = [:]; staging = [] }
        if staging.isEmpty {
            let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
            d.usage = [.renderTarget, .shaderRead]
            d.storageMode = .private
            staging = (0..<3).compactMap { _ in source.device.makeTexture(descriptor: d) }
            stagingInFlight = []
            ready = nil
            reading = nil
        }
        // A slot neither drawn, waiting nor being read. With three there is always one unless two frames are still on the GPU: then skip this one.
        guard staging.count == 3, let slot = (0..<3).map({ (nextSlot + $0) % 3 }).first(where: { !stagingInFlight.contains($0) && $0 != ready && $0 != reading }),
              let commands = self.commands, let buffer = commands.makeCommandBuffer() else {
            cond.unlock(); return skip("busy", "a frame arrived while the previous ones were still being copied; skipped")
        }
        nextSlot = (slot + 1) % 3
        stagingInFlight.insert(slot)
        let target = staging[slot], id = queueID
        cond.unlock()
        if let event { buffer.encodeWaitForEvent(event, value: value) }
        guard encodeCopy(from: source, to: target, in: buffer) else {
            cond.lock(); stagingInFlight.remove(slot); cond.unlock()
            return skip("noPipeline", "no copy pipeline for \(Self.name(target.pixelFormat))")
        }
        buffer.addCompletedHandler { [weak self] b in
            withExtendedLifetime(source) {}
            guard let self else { return }
            self.cond.lock()
            self.stagingInFlight.remove(slot)
            if b.error == nil, id == self.queueID {
                self.ready = slot
                self._stats.staged += 1
                self.cond.broadcast()
            }
            self.cond.unlock()
        }
        buffer.commit()
    }

    // Step 2, on the mirror's thread.
    private func run() {
        while true {
            cond.lock()
            while ready == nil || queue == nil { cond.wait() }
            let slot = ready!, queue = self.queue!, id = queueID, texture = staging[slot], commands = self.commands
            ready = nil
            reading = slot
            cond.unlock()
            let done = { [weak self] in
                guard let self else { return }
                self.cond.lock(); if self.reading == slot { self.reading = nil }; self.cond.broadcast(); self.cond.unlock()
            }
            let drawable: TextureResource.Drawable
            let diagStarted: CFTimeInterval = CurvedDiag.on ? CACurrentMediaTime() : 0
            do { drawable = try queue.nextDrawable(); CurvedDiag.nextDrawable(ok: true); CurvedDiag.queueResult(id: id, error: nil, started: diagStarted) } catch {
                CurvedDiag.nextDrawable(ok: false)
                CurvedDiag.queueResult(id: id, error: error, started: diagStarted)
                done()
                skip("noDrawable", "no drawable from the queue: \(error.localizedDescription)")
                cond.lock()
                failedInARow += 1
                let stuck = failedInARow == Self.stuckAfter && id == queueID, onStuck = self.onStuck
                cond.unlock()
                if stuck { log("no drawable for \(Self.stuckAfter) frames in a row"); onStuck?() }
                continue
            }
            cond.lock(); let current = id == queueID; cond.unlock()
            guard current, let commands, let buffer = commands.makeCommandBuffer(), let blit = buffer.makeBlitCommandEncoder() else { done(); continue }
            blit.copy(from: texture, to: drawable.texture)
            blit.endEncoding()
            buffer.present(drawable)
            // Hold the drawable and its queue until the GPU is done. RealityKit's present completion runs on this buffer and uses the queue; if
            // the main thread had dropped it meanwhile (curve off, resize, format change) that completion crashed (11 Dec 2026, simulator:
            // EXC_BAD_ACCESS in REDrawablePresentWithCommandBuffer). Handlers run in the order added, so this one outlives RealityKit's.
            buffer.addCompletedHandler { _ in withExtendedLifetime((drawable, queue, texture)) {}; done() }
            buffer.commit()
            cond.lock()
            failedInARow = 0
            _stats.copied += 1
            let first = logged.insert("copied").inserted
            cond.unlock()
            if first { log("showing frames: \(texture.width)x\(texture.height) \(Self.name(texture.pixelFormat))") }
        }
    }

    private func skip(_ reason: String, _ line: String) {
        cond.lock()
        switch reason {
        case "noQueue": _stats.noQueue += 1
        case "noDrawable": _stats.noDrawable += 1
        default: _stats.noPipeline += 1
        }
        let first = logged.insert(reason).inserted
        cond.unlock()
        if first { log(line) }
    }

    // Draws source over the whole of target, scaled, decoding sRGB values when target is an sRGB format and source is not.
    func encodeCopy(from source: MTLTexture, to target: MTLTexture, in buffer: MTLCommandBuffer) -> Bool {
        guard let pipeline = pipeline(for: target.pixelFormat, decodeSRGB: Self.isSRGB(target.pixelFormat) && !Self.isSRGB(source.pixelFormat), device: target.device) else { return false }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        guard let encoder = buffer.makeRenderCommandEncoder(descriptor: pass) else { return false }
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentTexture(source, index: 0)
        encoder.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        encoder.endEncoding()
        return true
    }

    private func pipeline(for format: MTLPixelFormat, decodeSRGB: Bool, device: MTLDevice) -> MTLRenderPipelineState? {
        let key = format.rawValue << 1 | (decodeSRGB ? 1 : 0)
        cond.lock(); defer { cond.unlock() }
        if let p = pipelines[key] { return p }
        do {
            let library = try device.makeLibrary(source: Self.shaders, options: nil)
            let desc = MTLRenderPipelineDescriptor()
            desc.vertexFunction = library.makeFunction(name: "mirror_vertex")
            desc.fragmentFunction = library.makeFunction(name: decodeSRGB ? "mirror_decode_srgb" : "mirror_copy")
            desc.colorAttachments[0].pixelFormat = format
            let p = try device.makeRenderPipelineState(descriptor: desc)
            pipelines[key] = p
            return p
        } catch {
            vision_log("curved mirror: copy pipeline: \(error.localizedDescription)")
            return nil
        }
    }

    static func isSRGB(_ f: MTLPixelFormat) -> Bool { f == .bgra8Unorm_srgb || f == .rgba8Unorm_srgb }

    static func name(_ f: MTLPixelFormat) -> String {
        switch f {
        case .bgra8Unorm: return "BGRA8Unorm"
        case .bgra8Unorm_srgb: return "BGRA8Unorm_sRGB"
        case .rgba8Unorm: return "RGBA8Unorm"
        case .rgba8Unorm_srgb: return "RGBA8Unorm_sRGB"
        case .rgba16Float: return "RGBA16Float"
        default: return "format \(f.rawValue)"
        }
    }

    private static let shaders = """
    #include <metal_stdlib>
    using namespace metal;
    struct V { float4 position [[position]]; float2 uv; };
    vertex V mirror_vertex(uint id [[vertex_id]]) {
        float2 p = float2((id << 1) & 2, id & 2);          // (0,0) (2,0) (0,2): one triangle covering the target
        V v; v.position = float4(p * 2 - 1, 0, 1); v.uv = float2(p.x, 1 - p.y); return v;
    }
    constexpr sampler linear_clamp(filter::linear, address::clamp_to_edge);
    fragment float4 mirror_copy(V in [[stage_in]], texture2d<float> src [[texture(0)]]) { return src.sample(linear_clamp, in.uv); }
    fragment float4 mirror_decode_srgb(V in [[stage_in]], texture2d<float> src [[texture(0)]]) {
        float4 c = src.sample(linear_clamp, in.uv);
        float3 lo = c.rgb / 12.92, hi = pow((c.rgb + 0.055) / 1.055, 2.4);
        return float4(select(hi, lo, c.rgb <= 0.04045), c.a);
    }
    """
}

// Called on the present thread (nvn_mtl.m present_now through dm_present_mirror_set) while the curved screen shows. event: an MTLSharedEvent the
// present queue signals with value once it has drawn this frame (present_mirror.h).
@_cdecl("vision_present_mirror")
func vision_present_mirror(_ raw: UnsafeMutableRawPointer?, _ event: UnsafeMutableRawPointer?, _ value: UInt64) {
    guard let raw else { return }
    let texture = Unmanaged<MTLTexture>.fromOpaque(raw).takeUnretainedValue()
    let shared = event.map { Unmanaged<MTLSharedEvent>.fromOpaque($0).takeUnretainedValue() }
    VisionMirror.shared.copy(texture, after: shared, value: value)
}

// Frames copied to the curved screen so far (VisionMirror.stats.copied), for the simulator harness's on-screen state.
@_cdecl("vision_mirror_copied")
func vision_mirror_copied() -> Int { VisionMirror.shared.stats.copied }


// Flat-gate encoding: begin
private protocol FlatGateDepth {
    var width: Int { get }
    var height: Int { get }
}

private protocol FlatGateEncoder {
    associatedtype Pipeline
    associatedtype Buffer
    associatedtype Depth: FlatGateDepth

    func setComputePipelineState(_ state: Pipeline)
    func setBuffer(_ buffer: Buffer?, offset: Int, index: Int)
    func setTexture(_ texture: Depth?, index: Int)
    func setBytes(_ bytes: UnsafeRawPointer, length: Int, index: Int)
    func dispatchThreads(_ threadsPerGrid: MTLSize, threadsPerThreadgroup: MTLSize)
    func memoryBarrier(scope: MTLBarrierScope)
}

private struct MetalFlatGateDepth: FlatGateDepth {
    let base: MTLTexture
    var width: Int { base.width }
    var height: Int { base.height }
}

private struct MetalFlatGateEncoder: FlatGateEncoder {
    let base: MTLComputeCommandEncoder

    func setComputePipelineState(_ state: MTLComputePipelineState) { base.setComputePipelineState(state) }
    func setBuffer(_ buffer: MTLBuffer?, offset: Int, index: Int) { base.setBuffer(buffer, offset: offset, index: index) }
    func setTexture(_ texture: MetalFlatGateDepth?, index: Int) { base.setTexture(texture?.base, index: index) }
    func setBytes(_ bytes: UnsafeRawPointer, length: Int, index: Int) { base.setBytes(bytes, length: length, index: index) }
    func dispatchThreads(_ threadsPerGrid: MTLSize, threadsPerThreadgroup: MTLSize) {
        base.dispatchThreads(threadsPerGrid, threadsPerThreadgroup: threadsPerThreadgroup)
    }
    func memoryBarrier(scope: MTLBarrierScope) { base.memoryBarrier(scope: scope) }
}

private enum FlatGateEncoding {
    static func encode<E: FlatGateEncoder>(_ encoder: E, reset: E.Pipeline, reduce: E.Pipeline, decide: E.Pipeline,
                                           state: E.Buffer, depthTex: E.Depth, reversedZ: Bool, bins: Int) {
        encoder.setComputePipelineState(reset)
        encoder.setBuffer(state, offset: 0, index: 0)
        encoder.dispatchThreads(MTLSize(width: bins, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: bins, height: 1, depth: 1))
        encoder.memoryBarrier(scope: .buffers)   // dispatches in one encoder may overlap; the reduction must see the reset
        encoder.setComputePipelineState(reduce)
        encoder.setTexture(depthTex, index: 0)
        encoder.setBuffer(state, offset: 0, index: 0)
        var rev: UInt32 = reversedZ ? 1 : 0
        encoder.setBytes(&rev, length: 4, index: 1)
        encoder.dispatchThreads(MTLSize(width: (depthTex.width + 1) / 2, height: (depthTex.height + 1) / 2, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        encoder.memoryBarrier(scope: .buffers)
        encoder.setComputePipelineState(decide)
        encoder.setBuffer(state, offset: 0, index: 0)
        encoder.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        encoder.memoryBarrier(scope: .buffers)
    }
}

private func encodeFlatGate(_ encoder: MTLComputeCommandEncoder, reset: MTLComputePipelineState, reduce: MTLComputePipelineState,
                            decide: MTLComputePipelineState, state: MTLBuffer, depth: MTLTexture, reversedZ: Bool) {
    FlatGateEncoding.encode(MetalFlatGateEncoder(base: encoder), reset: reset, reduce: reduce, decide: decide, state: state,
                            depthTex: MetalFlatGateDepth(base: depth), reversedZ: reversedZ, bins: VisionStereoMirror.flatBins)
}
// Flat-gate encoding: end

// Behind-the-glass 3D portal renderer (visionOS only).
// Receives presented color + depth snapshot from nvn_mtl.m on the present thread, coalesces to the freshest frame,
// and dispatches a Metal compute warp into RealityKit's Left/Right LowLevelTextures on MainActor.
final class VisionStereoMirror: @unchecked Sendable {
    static let shared = VisionStereoMirror()

    private struct PendingFrame {
        let color: MTLTexture
        let colorEvent: MTLSharedEvent?
        let colorValue: UInt64
        let depth: MTLTexture?
        let depthEvent: MTLSharedEvent?
        let depthValue: UInt64
        let reversedZ: Bool
        let hud: MTLTexture?
        let depthToken: UInt64
        let colorToken: UInt64
        let depthExternal: Bool
    }

    private static func releaseTokens(_ frame: PendingFrame) {
        if frame.depthToken != 0 { vision_stereo_release_depth(frame.depthToken) }
        if frame.colorToken != 0 { vision_stereo_release_color(frame.colorToken) }
    }

    private struct StereoParams {
        var eye: Float
        var maxShift: Float
        var reversedZ: UInt32
        var decodeSRGB: UInt32
        var hasHud: UInt32
    }

    private let lock = NSLock()
    private var pending: PendingFrame?
    private var drainScheduled = false
    private var depthStrength: Float = 0.5
    private var inFlight = 0
    // Screenshot button: a Spatial Photo of the next stereo frame is wanted (under lock).
    private var spatialShotRequested = false

    @MainActor private var left: LowLevelTexture?
    @MainActor private var right: LowLevelTexture?
    @MainActor private var width = 0
    @MainActor private var height = 0
    @MainActor private var commands: MTLCommandQueue?
    @MainActor private var warpPipeline: MTLComputePipelineState?
    @MainActor private var flatPipeline: MTLComputePipelineState?
    @MainActor private var flatResetPipeline: MTLComputePipelineState?
    @MainActor private var flatReducePipeline: MTLComputePipelineState?
    @MainActor private var flatDecidePipeline: MTLComputePipelineState?
    @MainActor private var flatStateBuffer: MTLBuffer?
    // Per-frame copy of the decide kernel's log fields (logKind, logSpread, seq, logFlat), so a later frame cannot overwrite
    // them before this frame's completion handler reads them. Ring of 3: at most 2 frames are in flight.
    @MainActor private var flatLogBuffers: [MTLBuffer] = []
    @MainActor private var flatLogNext = 0
    @MainActor private var flatFrameSeq: UInt64 = 0
    // Flat gate scope: on for external (Vulkan) frames; NVN frames skip it unless DM_STEREO_FLAT_NVN=1.
    static let flatDiagLock = NSLock()
    nonisolated(unsafe) static var flatDiagLast: CFAbsoluteTime = 0
    nonisolated(unsafe) static var flatDiagSpreads: [Float] = []
    nonisolated(unsafe) static var flatDiagFlatFrames = 0
    nonisolated(unsafe) static var flatDiag3DFrames = 0
    private static let flatGateForNVN = ProcessInfo.processInfo.environment["DM_STEREO_FLAT_NVN"] == "1"
    static func flatGateEnabled(depthExternal: Bool) -> Bool { depthExternal || flatGateForNVN }

    // Mirrors the tail of the Metal struct StereoFlatState (after atomic_uint hist[256]).
    struct StereoFlatStateTail {
        var count: UInt32 = 0
        var flat: UInt32 = 0
        var scale: Float = 1
        var logKind: UInt32 = 0
        var logSpread: Float = 0
        var seq: UInt32 = 0
        var logFlat: UInt32 = 0
    }
    static let flatBins = 256
    static var flatTailOffset: Int { flatBins * MemoryLayout<UInt32>.stride }
    static var flatStateBytes: Int { flatTailOffset + MemoryLayout<StereoFlatStateTail>.stride }
    @MainActor private var lastMode3D: Bool?
    @MainActor private var frameCount: UInt64 = 0

    // DM_STEREO_DIAG=1 only: one-shot dump of the flat HUD mask to Documents/hud_mask.png (touched only on the main actor).
    @MainActor private let hudMaskDumpWanted: Bool = ProcessInfo.processInfo.environment["DM_STEREO_DIAG"] == "1"
    @MainActor private var hudMaskFrames = 0
    @MainActor private var hudMaskDumpDone = false
    // Spatial Photo capture: made on the first request, so nothing is allocated while no screenshot is taken.
    @MainActor private var capturePipeline: MTLComputePipelineState?
    @MainActor private var spatialShotSeq: UInt64 = 0

    func setDepthStrength(_ value: Float) {
        let clamped = value.isFinite ? min(max(value, 0), 1) : 0.5
        lock.lock()
        depthStrength = clamped
        lock.unlock()
    }

    // Screenshot button (ModeOrnament): asks for a Spatial Photo of the next stereo frame the portal draws. Returns false when the portal has no
    // eye textures (3D off, or still loading), so the caller takes the ordinary 2D screenshot instead. A second press before the frame arrives changes nothing.
    @MainActor
    func requestSpatialScreenshot() -> Bool {
        guard left != nil, right != nil else { return false }
        lock.lock()
        let already = spatialShotRequested
        spatialShotRequested = true
        lock.unlock()
        if !already { vision_log("spatial screenshot: requested, capturing the next stereo frame") }
        return true
    }

    @MainActor
    func install(left: LowLevelTexture, right: LowLevelTexture, width: Int, height: Int) {
        if CurvedDiag.on && self.left != nil { CurvedDiag.stereoTeardown(left: self.left, right: self.right, reason: "replaced by new stereo textures") }
        self.left = left
        self.right = right
        self.width = max(width, 1)
        self.height = max(height, 1)
        self.lastMode3D = nil
        vision_log("stereo portal: installed \(width)x\(height) L/R eye textures")
    }

    @MainActor
    func clear() {
        let had = left != nil
        if CurvedDiag.on && had { CurvedDiag.stereoTeardown(left: left, right: right, reason: "stereo cleared") }
        left = nil
        right = nil
        lastMode3D = nil
        lock.lock()
        let dropped = pending
        pending = nil
        let shotLost = spatialShotRequested
        spatialShotRequested = false
        lock.unlock()
        if let dropped { Self.releaseTokens(dropped) }
        if shotLost {
            vision_log("spatial screenshot: not taken, the 3D portal closed before the next stereo frame")
            Engine.screenshotFeedback("Screenshot not saved")
        }
        if had { vision_log("stereo portal: cleared after \(frameCount) frames") }
    }

    func enqueue(color: MTLTexture, colorEvent: MTLSharedEvent?, colorValue: UInt64,
                 depth: MTLTexture?, depthEvent: MTLSharedEvent?, depthValue: UInt64, reversedZ: Bool, hud: MTLTexture?,
                 depthToken: UInt64, colorToken: UInt64, depthExternal: Bool) {
        let frame = PendingFrame(color: color, colorEvent: colorEvent, colorValue: colorValue,
                                 depth: depth, depthEvent: depthEvent, depthValue: depthValue, reversedZ: reversedZ, hud: hud,
                                 depthToken: depthToken, colorToken: colorToken, depthExternal: depthExternal)
        lock.lock()
        let dropped = pending
        pending = frame
        let shouldSchedule = !drainScheduled
        if shouldSchedule { drainScheduled = true }
        lock.unlock()
        if let dropped { Self.releaseTokens(dropped) }
        if shouldSchedule {
            DispatchQueue.main.async { [weak self] in
                MainActor.assumeIsolated { self?.drainOnMain() }
            }
        }
    }

    @MainActor
    private func ensurePipelines(device: MTLDevice) -> Bool {
        if let q = commands, q.device === device, warpPipeline != nil, flatPipeline != nil { return true }
        commands = device.makeCommandQueue()
        warpPipeline = nil
        flatPipeline = nil
        do {
            let library = try device.makeLibrary(source: Self.stereoShaders, options: nil)
            guard let wf = library.makeFunction(name: "stereo_warp"),
                  let ff = library.makeFunction(name: "stereo_copy_flat") else { return false }
            warpPipeline = try device.makeComputePipelineState(function: wf)
            flatPipeline = try device.makeComputePipelineState(function: ff)
            if let a = library.makeFunction(name: "stereo_flat_reset"),
               let b = library.makeFunction(name: "stereo_flat_reduce"),
               let c = library.makeFunction(name: "stereo_flat_decide") {
                flatResetPipeline = try device.makeComputePipelineState(function: a)
                flatReducePipeline = try device.makeComputePipelineState(function: b)
                flatDecidePipeline = try device.makeComputePipelineState(function: c)
            }
            if flatStateBuffer == nil, let sb = device.makeBuffer(length: Self.flatStateBytes, options: .storageModeShared) {
                memset(sb.contents(), 0, Self.flatStateBytes)
                var tail = StereoFlatStateTail()
                tail.scale = 1
                withUnsafeBytes(of: tail) { sb.contents().advanced(by: Self.flatTailOffset).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
                flatStateBuffer = sb
            }
            if flatLogBuffers.isEmpty {
                flatLogBuffers = (0..<3).compactMap { _ in device.makeBuffer(length: MemoryLayout<StereoFlatStateTail>.stride, options: .storageModeShared) }
            }
            return commands != nil
        } catch {
            vision_log("stereo portal: compute pipeline error: \(error.localizedDescription)")
            return false
        }
    }

    @MainActor
    private func drainOnMain() {
        lock.lock()
        let frame = pending
        pending = nil
        drainScheduled = false
        let strength = depthStrength
        let busy = inFlight >= 2
        if !busy && frame != nil { inFlight += 1 }
        lock.unlock()

        guard let frame else { return }
        if busy {
            Self.releaseTokens(frame)
            return
        }
        let releaseFlight = { [weak self] in
            guard let self else { return }
            self.lock.lock()
            self.inFlight = max(0, self.inFlight - 1)
            self.lock.unlock()
        }

        guard let left, let right,
              ensurePipelines(device: frame.color.device),
              let commands,
              let warpPipeline,
              let flatPipeline,
              let buffer = commands.makeCommandBuffer() else {
            Self.releaseTokens(frame)
            releaseFlight()
            return
        }

        if let ev = frame.colorEvent { buffer.encodeWaitForEvent(ev, value: frame.colorValue) }
        let use3D = frame.depth != nil && strength > 0.001
        if use3D, let dev = frame.depthEvent { buffer.encodeWaitForEvent(dev, value: frame.depthValue) }

        let lDst = left.replace(using: buffer)
        let rDst = right.replace(using: buffer)
        guard let encoder = buffer.makeComputeCommandEncoder() else {
            Self.releaseTokens(frame)
            releaseFlight()
            return
        }

        let pf = frame.color.pixelFormat
        let decodeSRGB: UInt32 = (!VisionMirror.isSRGB(pf) && pf != .rgba16Float) ? 1 : 0
        // Cap max per-eye horizontal shift at 2.85% of image width at strength=1.0 (~1.4% at default 0.5).
        let maxShift: Float = 0.0285 * strength
        let tg = MTLSize(width: 16, height: 16, depth: 1)

        var flatLog: MTLBuffer? = nil
        if use3D, let depthTex = frame.depth {
            let flatGate = Self.flatGateEnabled(depthExternal: frame.depthExternal)
            if flatGate, let rb = flatResetPipeline, let rd = flatReducePipeline, let dc = flatDecidePipeline, let sb = flatStateBuffer {
                encodeFlatGate(encoder, reset: rb, reduce: rd, decide: dc, state: sb, depth: depthTex, reversedZ: frame.reversedZ)
                if CurvedDiag.on, flatLogBuffers.count == 3 {
                    flatLog = flatLogBuffers[flatLogNext]
                    flatLogNext = (flatLogNext + 1) % 3
                }
            }
            encoder.setComputePipelineState(warpPipeline)
            encoder.setTexture(frame.color, index: 0)
            encoder.setTexture(depthTex, index: 1)
            encoder.setTexture(lDst, index: 2)
            let hudTex = frame.hud
            encoder.setTexture(hudTex ?? frame.color, index: 3)   // unused when hasHud == 0
            encoder.setTexture(rDst, index: 4)
            var params = StereoParams(eye: 0, maxShift: maxShift,
                                      reversedZ: frame.reversedZ ? 1 : 0, decodeSRGB: decodeSRGB, hasHud: hudTex != nil ? 1 : 0)
            encoder.setBytes(&params, length: MemoryLayout<StereoParams>.size, index: 0)
            encoder.setBuffer(flatGate ? flatStateBuffer : nil, offset: 0, index: 1)   // nil: the warp leaves maxShift unchanged
            let warpTg = MTLSize(width: 64, height: 1, depth: 1)
            encoder.dispatchThreads(MTLSize(width: min(lDst.width, rDst.width), height: min(lDst.height, rDst.height), depth: 1),
                                    threadsPerThreadgroup: warpTg)
        } else {
            encoder.setComputePipelineState(flatPipeline)
            encoder.setTexture(frame.color, index: 0)
            var params = StereoParams(eye: 0, maxShift: 0, reversedZ: 0, decodeSRGB: decodeSRGB, hasHud: 0)
            encoder.setBytes(&params, length: MemoryLayout<StereoParams>.size, index: 0)
            for dst in [lDst, rDst] {
                encoder.setTexture(dst, index: 1)
                encoder.dispatchThreads(MTLSize(width: dst.width, height: dst.height, depth: 1), threadsPerThreadgroup: tg)
            }
        }
        encoder.endEncoding()
        if let lb = flatLog, let sb = flatStateBuffer, let be = buffer.makeBlitCommandEncoder() {
            // This frame's own copy of the decide output, read by its completion handler.
            be.copy(from: sb, sourceOffset: Self.flatTailOffset, to: lb, destinationOffset: 0, size: MemoryLayout<StereoFlatStateTail>.stride)
            be.endEncoding()
        }

        if hudMaskDumpWanted, !hudMaskDumpDone, use3D, let hudTex = frame.hud {
            hudMaskFrames += 1
            if hudMaskFrames >= 30 { dumpHudMask(hudTex, device: frame.color.device, in: buffer) }
        }

        var shot: SpatialShot? = nil
        lock.lock()
        let wantShot = spatialShotRequested
        if wantShot { spatialShotRequested = false }
        lock.unlock()
        if wantShot { shot = encodeSpatialShot(left: lDst, right: rDst, device: frame.color.device, in: buffer) }
        // Shutter sound as soon as the capture is on this frame's command buffer, so it lands with the frame being captured.
        if shot != nil {
            AudioServicesPlaySystemSound(1108)
            Engine.screenshotFeedback("Saving screenshot…", flash: true)
        } else if wantShot {
            Engine.screenshotFeedback("Screenshot not saved")
        }

        struct Keep: @unchecked Sendable { let c: AnyObject; let d: AnyObject?; let h: AnyObject?; let f: MTLBuffer? }
        let keep = Keep(c: frame.color, d: frame.depth, h: frame.hud, f: flatLog)
        let depthToken = frame.depthToken
        let colorToken = frame.colorToken
        let flatDiag = CurvedDiag.on   // DM_STEREO_DIAG=1
        flatFrameSeq += 1
        let flatFrame = flatFrameSeq
        buffer.addCompletedHandler { done in
            withExtendedLifetime(keep) {}
            if let fb = keep.f, flatDiag {
                // Routine flat/3D transition logs and 1s spread histograms stay behind DM_STEREO_DIAG=1.
                let tail = fb.contents().load(as: StereoFlatStateTail.self)
                if tail.logKind == 1 { vision_log(String(format: "stereo portal: depth flat -> window plane (spread %.4f)", tail.logSpread)) }
                else if tail.logKind == 2 { vision_log(String(format: "stereo portal: depth 3D again (spread %.4f)", tail.logSpread)) }
                VisionStereoMirror.flatDiagLock.lock()
                VisionStereoMirror.flatDiagSpreads.append(tail.logSpread)
                if tail.logFlat != 0 { VisionStereoMirror.flatDiagFlatFrames += 1 }
                else { VisionStereoMirror.flatDiag3DFrames += 1 }
                let now = CFAbsoluteTimeGetCurrent()
                if VisionStereoMirror.flatDiagLast == 0 {
                    VisionStereoMirror.flatDiagLast = now
                } else if now - VisionStereoMirror.flatDiagLast >= 1.0 {
                    VisionStereoMirror.flatDiagLast = now
                    let sorted = VisionStereoMirror.flatDiagSpreads.sorted()
                    let n = sorted.count
                    let flatN = VisionStereoMirror.flatDiagFlatFrames
                    let d3N = VisionStereoMirror.flatDiag3DFrames
                    VisionStereoMirror.flatDiagSpreads.removeAll(keepingCapacity: true)
                    VisionStereoMirror.flatDiagFlatFrames = 0
                    VisionStereoMirror.flatDiag3DFrames = 0
                    if n > 0 {
                        let p = { (q: Double) -> Float in sorted[min(n - 1, max(0, Int((Double(n - 1) * q).rounded())))] }
                        vision_log(String(format: "stereo portal: flat gate (1s) frame=%llu seq=%u n=%d flat=%d 3d=%d spread min=%.4f p10=%.4f p50=%.4f p90=%.4f max=%.4f state=%@ scale=%.2f",
                                          flatFrame, tail.seq, n, flatN, d3N, sorted[0], p(0.10), p(0.50), p(0.90), sorted[n - 1],
                                          tail.logFlat != 0 ? "flat" : "3D", tail.scale))
                    }
                }
                VisionStereoMirror.flatDiagLock.unlock()
            }
            if depthToken != 0 { vision_stereo_release_depth(depthToken) }
            if colorToken != 0 { vision_stereo_release_color(colorToken) }
            releaseFlight()
            if let shot {
                let status = done.status
                let error = done.error?.localizedDescription
                DispatchQueue.global(qos: .userInitiated).async { Self.finishSpatialShot(shot, status: status, error: error) }
            }
        }
        buffer.commit()

        frameCount += 1
        if lastMode3D != use3D {
            lastMode3D = use3D
            if use3D, let d = frame.depth {
                vision_log("stereo portal: active 3D (color \(frame.color.width)x\(frame.color.height), depth \(d.width)x\(d.height), \(frame.reversedZ ? "reversed-Z" : "forward-Z"))")
            } else {
                vision_log("stereo portal: flat 2D pass-through (color \(frame.color.width)x\(frame.color.height))")
            }
        }
    }

    // DM_STEREO_DIAG=1: copies the R8Unorm HUD mask (private storage) into a shared buffer on this frame's command buffer and, once the GPU is done,
    // writes it as an 8-bit grayscale PNG to Documents/hud_mask.png with coverage stats in the log. Once per launch; the PNG work runs off the render path.
    @MainActor
    private func dumpHudMask(_ mask: MTLTexture, device: MTLDevice, in buffer: MTLCommandBuffer) {
        guard mask.pixelFormat == .r8Unorm, mask.textureType == .type2D else {
            hudMaskDumpDone = true
            vision_log("stereo-diag hud mask: skipped, unexpected mask format \(mask.pixelFormat.rawValue) / type \(mask.textureType.rawValue)")
            return
        }
        let w = mask.width, h = mask.height
        let rowBytes = (w + 255) & ~255
        guard let out = device.makeBuffer(length: rowBytes * h, options: .storageModeShared),
              let blit = buffer.makeBlitCommandEncoder() else {
            vision_log("stereo-diag hud mask: could not create the readback buffer or blit encoder, retrying next masked frame")
            return
        }
        blit.copy(from: mask, sourceSlice: 0, sourceLevel: 0,
                  sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0), sourceSize: MTLSize(width: w, height: h, depth: 1),
                  to: out, destinationOffset: 0, destinationBytesPerRow: rowBytes, destinationBytesPerImage: rowBytes * h)
        blit.endEncoding()
        hudMaskDumpDone = true
        let frames = hudMaskFrames
        struct DumpKeep: @unchecked Sendable { let mask: MTLTexture; let out: MTLBuffer }
        let dumpKeep = DumpKeep(mask: mask, out: out)
        buffer.addCompletedHandler { _ in
            DispatchQueue.global(qos: .utility).async {
                let mask = dumpKeep.mask, out = dumpKeep.out
                withExtendedLifetime(mask) {}
                let bytes = out.contents().assumingMemoryBound(to: UInt8.self)
                var packed = [UInt8](repeating: 0, count: w * h)
                var above12 = 0, above127 = 0, maxValue = 0
                for y in 0..<h {
                    for x in 0..<w {
                        let v = Int(bytes[y * rowBytes + x])
                        packed[y * w + x] = UInt8(v)
                        if v > 12 { above12 += 1 }
                        if v > 127 { above127 += 1 }
                        if v > maxValue { maxValue = v }
                    }
                }
                let total = w * h
                func pct(_ n: Int) -> String { String(format: "%.2f", total > 0 ? 100.0 * Double(n) / Double(total) : 0) }
                let stats = "\(w)x\(h) R8Unorm, \(total) pixels: >12 (0.05) \(above12) (\(pct(above12))%), >127 (0.5) \(above127) (\(pct(above127))%), max \(maxValue), after \(frames) masked frames"
                guard let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
                    vision_log("stereo-diag hud mask: \(stats); no Documents directory")
                    return
                }
                let url = dir.appendingPathComponent("hud_mask.png")
                let data = Data(packed)
                guard let provider = CGDataProvider(data: data as CFData),
                      let image = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8, bytesPerRow: w,
                                          space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                          provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
                      let png = UIImage(cgImage: image).pngData() else {
                    vision_log("stereo-diag hud mask: \(stats); could not build the PNG")
                    return
                }
                do {
                    try png.write(to: url, options: .atomic)
                    vision_log("stereo-diag hud mask: \(stats); saved \(url.path)")
                } catch {
                    vision_log("stereo-diag hud mask: \(stats); could not write \(url.path): \(error.localizedDescription)")
                }
            }
        }
    }

    // Spatial Photo (Screenshot button in the 3D portal): both eye textures, linear rgba16Float as the portal shows them, are converted on the GPU to
    // opaque sRGB BGRA8 in two shared buffers on this frame's command buffer. Encoded and saved once the GPU is done, off the main thread.
    struct SpatialShot: @unchecked Sendable {
        let left: MTLBuffer
        let right: MTLBuffer
        let width: Int
        let height: Int
        let seq: UInt64
        let eyes: [MTLTexture]
    }

    @MainActor
    private func ensureCapturePipeline(device: MTLDevice) -> MTLComputePipelineState? {
        if let capturePipeline { return capturePipeline }
        do {
            let library = try device.makeLibrary(source: Self.stereoShaders, options: nil)
            guard let f = library.makeFunction(name: "stereo_capture_srgb") else { return nil }
            capturePipeline = try device.makeComputePipelineState(function: f)
        } catch {
            vision_log("spatial screenshot: compute pipeline error: \(error.localizedDescription)")
        }
        return capturePipeline
    }

    @MainActor
    private func encodeSpatialShot(left: MTLTexture, right: MTLTexture, device: MTLDevice, in buffer: MTLCommandBuffer) -> SpatialShot? {
        guard left.pixelFormat == .rgba16Float, right.pixelFormat == .rgba16Float,
              left.width == right.width, left.height == right.height else {
            vision_log("spatial screenshot: not taken, unexpected eye textures \(left.width)x\(left.height) format \(left.pixelFormat.rawValue) / \(right.width)x\(right.height) format \(right.pixelFormat.rawValue)")
            return nil
        }
        guard let pipeline = ensureCapturePipeline(device: device) else {
            vision_log("spatial screenshot: not taken, the capture shader is not available")
            return nil
        }
        let w = left.width, h = left.height
        let bytes = w * h * 4
        guard let lb = device.makeBuffer(length: bytes, options: .storageModeShared),
              let rb = device.makeBuffer(length: bytes, options: .storageModeShared),
              let encoder = buffer.makeComputeCommandEncoder() else {
            vision_log("spatial screenshot: not taken, could not create the readback buffers or compute encoder")
            return nil
        }
        encoder.setComputePipelineState(pipeline)
        var size = SIMD2<UInt32>(UInt32(w), UInt32(h))
        encoder.setBytes(&size, length: MemoryLayout<SIMD2<UInt32>>.size, index: 1)
        for (tex, out) in [(left, lb), (right, rb)] {
            encoder.setTexture(tex, index: 0)
            encoder.setBuffer(out, offset: 0, index: 0)
            encoder.dispatchThreads(MTLSize(width: w, height: h, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        }
        encoder.endEncoding()
        spatialShotSeq += 1
        return SpatialShot(left: lb, right: rb, width: w, height: h, seq: spatialShotSeq, eyes: [left, right])
    }

    // Background queue, after the GPU finished the frame.
    private static func finishSpatialShot(_ shot: SpatialShot, status: MTLCommandBufferStatus, error: String?) {
        withExtendedLifetime(shot.eyes) {}
        let tag = "spatial screenshot"
        guard status == .completed else {
            vision_log("\(tag): not saved, the GPU frame did not complete (\(error ?? "status \(status.rawValue)"))")
            Engine.screenshotFeedback("Screenshot not saved")
            return
        }
        let w = shot.width, h = shot.height
        guard let l = bgraImage(shot.left, width: w, height: h), let r = bgraImage(shot.right, width: w, height: h) else {
            vision_log("\(tag): not saved, could not build the eye images")
            Engine.screenshotFeedback("Screenshot not saved")
            return
        }
        guard let heic = spatialHEIC(left: l, right: r) else {
            vision_log("\(tag): not saved, HEIC encoding failed (\(w)x\(h))")
            Engine.screenshotFeedback("Screenshot not saved")
            return
        }
        saveSpatialPhoto(heic, width: w, height: h)
    }

    // Opaque sRGB BGRA8 bytes (B, G, R, A in memory) -> CGImage. Little-endian 32-bit with alpha skipped first is that byte order.
    private static func bgraImage(_ buffer: MTLBuffer, width w: Int, height h: Int) -> CGImage? {
        let data = Data(bytes: buffer.contents(), count: w * h * 4)
        guard let provider = CGDataProvider(data: data as CFData), let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        let info = CGBitmapInfo(rawValue: CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue)
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                       space: space, bitmapInfo: info, provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }

    // Two-image HEIC with the stereo pair group and camera metadata Apple documents for Spatial Photos
    // ("Writing spatial photos"): baseline 64 mm, ~55 degrees horizontal field of view, no disparity adjustment.
    private static func spatialHEIC(left: CGImage, right: CGImage) -> Data? {
        let w = Double(left.width), h = Double(left.height)
        let fov = 55.0 * Double.pi / 180.0
        let f = (w * 0.5) / tan(fov * 0.5)
        let intrinsics: [Double] = [f, 0, w * 0.5, 0, f, h * 0.5, 0, 0, 1]
        let rotation: [Double] = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        func props(isLeft: Bool, x: Double) -> [CFString: Any] {
            [
                kCGImagePropertyGroups: [
                    kCGImagePropertyGroupIndex: 0,
                    kCGImagePropertyGroupType: kCGImagePropertyGroupTypeStereoPair,
                    (isLeft ? kCGImagePropertyGroupImageIsLeftImage : kCGImagePropertyGroupImageIsRightImage): true,
                    kCGImagePropertyGroupImageDisparityAdjustment: 0,
                ] as [CFString: Any],
                kCGImagePropertyHEIFDictionary: [
                    kIIOMetadata_CameraExtrinsicsKey: [
                        kIIOCameraExtrinsics_Position: [x, 0.0, 0.0],
                        kIIOCameraExtrinsics_Rotation: rotation,
                    ] as [CFString: Any],
                    kIIOMetadata_CameraModelKey: [
                        kIIOCameraModel_ModelType: kIIOCameraModelType_SimplifiedPinhole,
                        kIIOCameraModel_Intrinsics: intrinsics,
                    ] as [CFString: Any],
                ] as [CFString: Any],
                kCGImagePropertyHasAlpha: false,
            ]
        }
        let data = NSMutableData()
        let destProps: [CFString: Any] = [kCGImagePropertyPrimaryImage: 0]
        guard let dest = CGImageDestinationCreateWithData(data, UTType.heic.identifier as CFString, 2, destProps as CFDictionary) else { return nil }
        CGImageDestinationAddImage(dest, left, props(isLeft: true, x: 0.0) as CFDictionary)
        CGImageDestinationAddImage(dest, right, props(isLeft: false, x: 0.064) as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }

    private static func saveSpatialPhoto(_ heic: Data, width w: Int, height h: Int) {
        let tag = "spatial screenshot"
        let fallback = { (why: String) in
            guard let dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask).first else {
                vision_log("\(tag): not saved (\(why); no Documents directory)")
                    Engine.screenshotFeedback("Screenshot not saved")
                    return
            }
            let df = DateFormatter()
            df.dateFormat = "yyyy-MM-dd_HH.mm.ss"
            df.locale = Locale(identifier: "en_US_POSIX")
            let url = dir.appendingPathComponent("spatial_\(df.string(from: Date())).heic")
            do {
                try heic.write(to: url, options: .withoutOverwriting)
                vision_log("\(tag): saved to Files (\(why)): \(url.path)")
                Engine.screenshotFeedback("Screenshot saved to Files")
            } catch {
                vision_log("\(tag): not saved (\(why); fallback write failed: \(error.localizedDescription))")
                Engine.screenshotFeedback("Screenshot not saved")
            }
        }
        let commit = { (st: PHAuthorizationStatus) in
            guard st == .authorized || st == .limited else { fallback("Photos add permission not granted"); return }
            PHPhotoLibrary.shared().performChanges {
                let opts = PHAssetResourceCreationOptions()
                opts.uniformTypeIdentifier = UTType.heic.identifier
                PHAssetCreationRequest.forAsset().addResource(with: .photo, data: heic, options: opts)
            } completionHandler: { ok, error in
                if ok {
                    vision_log("\(tag): Spatial Photo saved to Photos (\(w)x\(h), \(heic.count) bytes)")
                    Engine.screenshotFeedback("Screenshot saved to Photos")
                }
                else { fallback(error?.localizedDescription ?? "Photos import failed") }
            }
        }
        let st = PHPhotoLibrary.authorizationStatus(for: .addOnly)
        if st == .notDetermined { PHPhotoLibrary.requestAuthorization(for: .addOnly, handler: commit) } else { commit(st) }
    }

    static let stereoShaders = """
    #include <metal_stdlib>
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

    static inline float hud_zone_row(float u, float topBot, float dyCorner) {
        float dx = min(u, 1.0 - u);
        float corner = (1.0 - smoothstep(0.20, 0.30, dx)) * dyCorner;
        return max(topBot, corner);
    }

    static inline bool is_hud_sample_row(texture2d<float, access::sample> hudMask, sampler smp, float u, float uvY, float topBot, float dyCorner) {
        float hz = hud_zone_row(u, topBot, dyCorner);
        if (hz <= 0.05) return false;
        return hudMask.sample(smp, float2(u, uvY)).r * hz > 0.05;
    }

    // Exact smooth-tile solver: guaranteed hit with no occlusion jump (tileMaxD - tileMinD <= 2.49 / STEPS),
    // no HUD in tile, and interior uv.x (ray cannot exit [0, 1]). Skips steps i < floor(tileMinD * STEPS)
    // where err = pred - t > 0 is guaranteed.
    static inline float3 warp_eye_smooth(
        float eye, float2 uv, float maxS, float d0, int iStart, float fadeW,
        threadgroup const float *rowDepth, int dMin, float dWf, int dWMax,
        texture2d<float, access::sample> colorTex, sampler s_lin, uint decodeSRGB)
    {
        const int STEPS = 36;
        float stepT = maxS / float(STEPS);
        float sampleU = uv.x;
        float pred0 = d0 * maxS;
        if (pred0 > 0.5 * stepT) {
            float tPrev = float(iStart - 1) * stepT;
            float uPrev = uv.x - eye * tPrev;
            float dPrev = (iStart == 1) ? d0 : rowDepth[min(int(uPrev * dWf), dWMax) - dMin];
            float errPrev = dPrev * maxS - tPrev;
            for (int i = iStart; i <= STEPS; i++) {
                float t = float(i) * stepT;
                float uCand = uv.x - eye * t;
                float d = rowDepth[min(int(uCand * dWf), dWMax) - dMin];
                float err = d * maxS - t;
                if (errPrev > 0.0 && err <= 0.0) {
                    float denom = errPrev - err;
                    float frac = denom > 1e-6 ? clamp(errPrev / denom, 0.0, 1.0) : 0.5;
                    float tHit = mix(tPrev, t, frac);
                    sampleU = uv.x - eye * tHit;
                    break;
                }
                tPrev = t;
                errPrev = err;
            }
        }
        float4 c = colorTex.sample(s_lin, float2(sampleU, uv.y));
        float3 sceneRgb = to_linear(c.rgb, decodeSRGB);
        float distIn = (eye < 0.0) ? (1.0 - sampleU) : sampleU;
        float alpha = smoothstep(0.0, fadeW, distIn);
        return sceneRgb * alpha;
    }

    template<bool TileHud, bool UseCache>
    static inline float3 warp_eye_full(
        float eye, float2 uv, float maxS, float d0, float hudHere, float3 flatC, bool hasFlatC,
        float topBot, float dyCorner,
        threadgroup const float *rowDepth, int dMin, float dWf, int dWMax,
        float backoff, float fadeW,
        texture2d<float, access::sample> colorTex,
        texture2d<float, access::sample> depthTex,
        texture2d<float, access::sample> hudMask,
        sampler s_lin, sampler s_near, uint reversedZ, uint decodeSRGB)
    {
        // Behind-the-glass uncrossed parallax:
        // Source point at u_src with disparity disp (>= 0) lands at u_out = u_src + eye * disp.
        // Searching t from 0 -> maxS along u_cand = u_out - eye * t finds the CLOSEST surface
        // that projects to u_out (proper foreground occlusion). Disoccluded gaps fall back to the
        // farthest background sample along the search ray instead of smearing foreground edges.
        const int STEPS = 36;
        float stepT = maxS / float(STEPS);

        float u0 = uv.x;
        float predPrev = d0 * maxS;
        float errPrev = predPrev;   // at t = 0: err = pred_t - 0
        float tPrev = 0.0;

        float bestU = u0;
        bool hit = (predPrev <= 0.5 * stepT);
        // The search left the picture: u_cand = uv.x - eye * t moves one way only as t grows, so every later step is outside too.
        bool exited = false;
        // On a partial HUD rim (0.05 < hudHere < 0.999) uv itself is a HUD pixel: start below any depth so a clean
        // non-HUD pixel along the ray can become the background instead of staying stuck on u0.
        float bgD = (TileHud && hudHere > 0.05) ? -1.0 : d0;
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
                float uCand = uv.x - eye * t;
                if (uCand < 0.0 || uCand > 1.0) { exited = true; break; }
                float d = UseCache ? rowDepth[min(int(uCand * dWf), dWMax) - dMin]
                                   : portal_depth(depthTex.sample(s_near, float2(uCand, uv.y)).r, reversedZ);
                float pred = d * maxS;
                float err = pred - t;

                // A sample under the HUD would drag HUD pixels into the warped scene: it is not used as the background.
                bool candHud = TileHud ? is_hud_sample_row(hudMask, s_lin, uCand, uv.y, topBot, dyCorner) : false;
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
                        float hitU = uv.x - eye * tHit;
                        if (!(TileHud && is_hud_sample_row(hudMask, s_lin, hitU, uv.y, topBot, dyCorner))) {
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
                float uHi = uv.x - eye * (bgT + stepT);
                if (uHi >= 0.0 && uHi <= 1.0) {
                    float dHi = UseCache ? rowDepth[min(int(uHi * dWf), dWMax) - dMin]
                                         : portal_depth(depthTex.sample(s_near, float2(uHi, uv.y)).r, reversedZ);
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
                    float uMid = uv.x - eye * tMid;
                    float dMid = UseCache ? rowDepth[min(int(uMid * dWf), dWMax) - dMin]
                                          : portal_depth(depthTex.sample(s_near, float2(uMid, uv.y)).r, reversedZ);
                    if (dMid < occBgD - 0.02) tHi = tMid;
                    else tLo = tMid;
                }
                float uEdge = clamp(uv.x - eye * tLo, 0.0, 1.0);
                bool backed = false;
                for (int s = 3; s >= 1; s--) {
                    float uTry = clamp(uEdge + eye * (backoff * (float(s) / 3.0)), 0.0, 1.0);
                    float dTry = UseCache ? rowDepth[min(int(uTry * dWf), dWMax) - dMin]
                                          : portal_depth(depthTex.sample(s_near, float2(uTry, uv.y)).r, reversedZ);
                    bool hudTry = TileHud ? is_hud_sample_row(hudMask, s_lin, uTry, uv.y, topBot, dyCorner) : false;
                    if (!hudTry && dTry >= occBgD - 0.025) {
                        bgU = uTry;
                        backed = true;
                        break;
                    }
                }
                if (!backed) {
                    bool hudEdge = TileHud ? is_hud_sample_row(hudMask, s_lin, uEdge, uv.y, topBot, dyCorner) : false;
                    if (!hudEdge) bgU = uEdge;
                }
            }
        }

        float sampleU = hit ? bestU : bgU;
        bool sampleHud = TileHud ? is_hud_sample_row(hudMask, s_lin, sampleU, uv.y, topBot, dyCorner) : false;
        float3 sceneRgb;
        if (TileHud && sampleHud && hasFlatC) {
            sceneRgb = flatC;
        } else {
            float4 c = colorTex.sample(s_lin, sampleHud ? uv : float2(sampleU, uv.y));
            sceneRgb = to_linear(c.rgb, decodeSRGB);
        }
        // Black portal frame: on each eye's occluded side (right edge for left eye, left edge for right eye), fade real unstretched
        // pixels smoothly to black as sampleU approaches the picture border, so alpha reaches 0 before any out-of-picture stretched
        // strip begins. Out-of-picture pixels (!hit && exited) stay solid black.
        float alpha = 1.0;
        // A ray blocked by the HUD falls back to bgU instead of painting a black silhouette next to the HUD.
        if (!hit && !hudBlocked && exited) {
            alpha = 0.0;
        } else {
            float distIn = (eye < 0.0) ? (1.0 - sampleU) : sampleU;
            alpha = smoothstep(0.0, fadeW, distIn);
        }
        float3 rgb = sceneRgb * alpha;
        if (TileHud && hudHere > 0.0) {   // translucent HUD or anti-aliased HUD edge: blend the flat HUD over the warped scene
            rgb = mix(rgb, flatC, hudHere);
        }
        return rgb;
    }

    // Single-pass dual-eye stereo warp: 64x1 horizontal tiles cooperatively cache linearized portal depth along the row,
    // check tile-wide HUD presence and depth range, and warp both eyes while keeping the exact 36-step search,
    // occlusion/disocclusion fallback, portal border fade, and flat HUD handling.

    // Flat-depth gate: a depth snapshot whose content barely varies (title, story screens, or a depth buffer wiped before the snapshot)
    // would otherwise be pushed as one sheet to the far limit. Measure the spread of portal depth over the snapshot on the GPU, and scale
    // the warp's shift toward 0 while it is flat, so the picture sits on the window plane. No CPU readback on the frame path.
    // STEREO_FLAT_BINS bins of portal depth. Spread = portal depth span between the 10th and 90th percentile of the histogram, so a few
    // outlier pixels (Galaxy story screens: 2 of 25 probes differ from the flat background) do not count as depth.
    // Thresholds, checked against the Galaxy 1 headset session of 31 Dec 2026 (DM_STEREO_DIAG, this 256-bin histogram, 703 one-second
    // summaries, 42499 frames). Every second in which all frames were flat (301 s: title, menus and the story/movie screens) had spread
    // <= 0.0039; every second in which all frames were 3D (374 s of gameplay) had spread >= 0.0430 (per-second p50 of spread: p10 0.3867,
    // median 0.5586). No logged spread fell between 0.0039 and 0.0430. Flat below 0.020: margin 0.0161 above the highest flat spread and
    // 0.0230 below the lowest gameplay spread. Stays flat until the spread exceeds 0.040: margin 0.0030 (under one bin) below the lowest
    // gameplay spread, which is kept because a 3D frame already in 3D only returns to flat below 0.020, and the lowest spread logged on a
    // flat -> 3D transition was 0.0469. (The earlier diag7 5x5 probes gave 0.0132 for two-plane story screens; no such spread appeared here.)
    // 256 bins resolve spread to 1/256 = 0.0039, so neither threshold falls between bins.
    // Scale moves by 1/12 per frame (12 frames, about 0.2 s at 60 fps). In that session the gate changed state 41 times; the shortest 3D
    // excursion lasted 2 frames and the shortest flat dips inside gameplay 4-8 frames, so those moved the scale by at most 8/12 before
    // reversing, while every sustained transition reached scale 0 or 1 within the same one-second summary.
    #define STEREO_FLAT_BINS 256
    #define STEREO_FLAT_ENTER 0.020
    #define STEREO_FLAT_LEAVE 0.040
    struct StereoFlatState {
        atomic_uint hist[STEREO_FLAT_BINS]; // portal depth histogram
        uint count;
        uint flat;            // 1 = currently classified flat
        float scale;          // multiplier applied to maxShift, ramped over 12 frames
        uint logKind;         // 0 none, 1 became flat, 2 became 3D
        float logSpread;
        uint seq;             // frames decided so far
        uint logFlat;         // classification after this frame's decision
    };

    kernel void stereo_flat_reset(device StereoFlatState &st [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        if (i == 0) st.count = 0;
        if (i < STEREO_FLAT_BINS) atomic_store_explicit(&st.hist[i], 0u, memory_order_relaxed);
    }

    // Every 2nd pixel in each direction; each threadgroup builds its own histogram and adds it to the global one once.
    kernel void stereo_flat_reduce(texture2d<float, access::read> depthTex [[texture(0)]],
                                   device StereoFlatState &st [[buffer(0)]],
                                   constant uint &reversedZ [[buffer(1)]],
                                   uint2 gid [[thread_position_in_grid]],
                                   uint2 tid [[thread_position_in_threadgroup]],
                                   uint2 tptg [[threads_per_threadgroup]]) {
        uint ti = tid.y * tptg.x + tid.x;
        uint tn = tptg.x * tptg.y;
        threadgroup atomic_uint local[STEREO_FLAT_BINS];
        for (uint k = ti; k < STEREO_FLAT_BINS; k += tn) atomic_store_explicit(&local[k], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint2 p = gid * 2u;
        if (p.x < depthTex.get_width() && p.y < depthTex.get_height()) {
            float d = portal_depth(depthTex.read(p).r, reversedZ);
            if (isfinite(d)) {
                d = clamp(d, 0.0f, 1.0f);
                uint bin = min(uint(d * float(STEREO_FLAT_BINS)), uint(STEREO_FLAT_BINS - 1));
                atomic_fetch_add_explicit(&local[bin], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = ti; k < STEREO_FLAT_BINS; k += tn) {
            uint c = atomic_load_explicit(&local[k], memory_order_relaxed);
            if (c) atomic_fetch_add_explicit(&st.hist[k], c, memory_order_relaxed);
        }
    }

    kernel void stereo_flat_decide(device StereoFlatState &st [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        if (i != 0) return;
        uint total = 0;
        for (uint k = 0; k < STEREO_FLAT_BINS; k++) total += atomic_load_explicit(&st.hist[k], memory_order_relaxed);
        st.count = total;
        float spread = 0.0;
        if (total > 0) {
            uint lo = 0, hi = STEREO_FLAT_BINS - 1, acc = 0;
            uint tlo = (total * 10u + 99u) / 100u, thi = (total * 90u + 99u) / 100u;
            int foundLo = 0;
            for (uint k = 0; k < STEREO_FLAT_BINS; k++) {
                acc += atomic_load_explicit(&st.hist[k], memory_order_relaxed);
                if (!foundLo && acc >= tlo) { lo = k; foundLo = 1; }
                if (acc >= thi) { hi = k; break; }
            }
            spread = float(hi - lo) / float(STEREO_FLAT_BINS);
        }
        uint was = st.flat;
        if (st.flat) { if (spread > STEREO_FLAT_LEAVE) st.flat = 0; }
        else { if (spread < STEREO_FLAT_ENTER) st.flat = 1; }
        float target = st.flat ? 0.0 : 1.0;
        float step = 1.0 / 12.0;
        if (st.scale < target) st.scale = min(target, st.scale + step);
        else if (st.scale > target) st.scale = max(target, st.scale - step);
        st.logKind = (st.flat != was) ? (st.flat ? 1u : 2u) : 0u;
        st.logSpread = spread;
        st.seq = st.seq + 1u;
        st.logFlat = st.flat;
    }

    kernel void stereo_warp(
        texture2d<float, access::sample> colorTex [[texture(0)]],
        texture2d<float, access::sample> depthTex [[texture(1)]],
        texture2d<float, access::write> leftOut [[texture(2)]],
        texture2d<float, access::sample> hudMask [[texture(3)]],
        texture2d<float, access::write> rightOut [[texture(4)]],
        constant StereoParams &p [[buffer(0)]],
        uint2 gid [[thread_position_in_grid]],
        uint2 tid [[thread_position_in_threadgroup]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint simd_size [[threads_per_simdgroup]],
        device StereoFlatState *flatState [[buffer(1)]])
    {
        constexpr uint TG_W = 64;
        constexpr uint DEPTH_CACHE_MAX = 512;
        uint outW = min(leftOut.get_width(), rightOut.get_width());
        uint outH = min(leftOut.get_height(), rightOut.get_height());
        uint dW = max(depthTex.get_width(), 1u);
        uint dH = max(depthTex.get_height(), 1u);
        float dWf = float(dW);
        int dWMax = int(dW) - 1;
        float maxS = p.maxShift;
        if (flatState) maxS *= clamp(flatState->scale, 0.0f, 1.0f);
        float backoff = max(3.5 / dWf, 5.0 / float(max(colorTex.get_width(), 1u)));
        float halo = max(maxS, backoff);
        float uvY = (float(gid.y) + 0.5) / float(outH);

        threadgroup float rowDepth[DEPTH_CACHE_MAX];
        threadgroup float sgMin[8], sgMax[8];
        threadgroup uint sgHud[8];

        uint xStart = tgid.x * TG_W;
        uint xEnd = min(xStart + TG_W - 1u, outW - 1u);
        float uStart = (float(xStart) + 0.5) / float(outW);
        float uEnd = (float(xEnd) + 0.5) / float(outW);
        float uMin = max(0.0, uStart - halo);
        float uMax = min(1.0, uEnd + halo);
        int dMin = clamp(int(floor(uMin * dWf)), 0, dWMax);
        int dMax = clamp(int(floor(uMax * dWf)), 0, dWMax);
        uint cacheCount = uint(dMax - dMin + 1);
        bool useCache = (cacheCount <= DEPTH_CACHE_MAX) && (gid.y < outH);

        float localMin = 2.0, localMax = -1.0;
        if (useCache) {
            uint dyIdx = uint(clamp(int(floor(uvY * float(dH))), 0, int(dH) - 1));
            for (uint idx = tid.x; idx < cacheCount; idx += TG_W) {
                float d = portal_depth(depthTex.read(uint2(uint(dMin) + idx, dyIdx)).r, p.reversedZ);
                rowDepth[idx] = d;
                localMin = min(localMin, d);
                localMax = max(localMax, d);
            }
        }
        localMin = simd_min(localMin);
        localMax = simd_max(localMax);

        float dy = min(uvY, 1.0 - uvY);
        bool rowCanHud = (p.hasHud != 0) && (dy < 0.44);
        uint localHud = 0u;
        if (rowCanHud && gid.y < outH) {
            uint hW = max(hudMask.get_width(), 1u);
            uint hH = max(hudMask.get_height(), 1u);
            int hMin = clamp(int(floor(uMin * float(hW))) - 1, 0, int(hW) - 1);
            int hMax = clamp(int(floor(uMax * float(hW))) + 1, 0, int(hW) - 1);
            float hyf = uvY * float(hH) - 0.5;
            uint hy0 = uint(clamp(int(floor(hyf)), 0, int(hH) - 1));
            uint hy1 = min(hy0 + 1u, hH - 1u);
            for (uint hx = uint(hMin) + tid.x; hx <= uint(hMax); hx += TG_W) {
                if (hudMask.read(uint2(hx, hy0)).r > 0.0 || hudMask.read(uint2(hx, hy1)).r > 0.0) localHud = 1u;
            }
        }
        localHud = simd_or(localHud);

        uint numSg = min((TG_W + max(simd_size, 1u) - 1u) / max(simd_size, 1u), 8u);
        if (simd_lane == 0 && simd_id < numSg) {
            sgMin[simd_id] = localMin;
            sgMax[simd_id] = localMax;
            sgHud[simd_id] = localHud;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (gid.x >= outW || gid.y >= outH) return;

        float tileMinD = sgMin[0], tileMaxD = sgMax[0];
        uint tileHudOr = sgHud[0];
        for (uint s = 1u; s < numSg; s++) {
            tileMinD = min(tileMinD, sgMin[s]);
            tileMaxD = max(tileMaxD, sgMax[s]);
            tileHudOr |= sgHud[s];
        }
        bool tileHud = rowCanHud && (tileHudOr != 0u);

        constexpr sampler s_lin(filter::linear, address::clamp_to_edge);
        constexpr sampler s_near(filter::nearest, address::clamp_to_edge);
        float2 uv = float2((float(gid.x) + 0.5) / float(outW), uvY);
        float px = 1.0 / float(outW);
        float fadeW = clamp(maxS * 0.75, 8.0 * px, 48.0 * px);
        float d0 = useCache ? rowDepth[min(int(uv.x * dWf), dWMax) - dMin]
                            : portal_depth(depthTex.sample(s_near, uv).r, p.reversedZ);

        // Exact O(tileRange) smooth-depth fast path for interior non-HUD tiles without occlusion jumps.
        if (useCache && !tileHud && uv.x >= maxS && uv.x <= 1.0 - maxS && maxS > 1e-5 && (tileMaxD - tileMinD) <= (2.49 / 36.0)) {
            int iStart = max(1, int(floor(tileMinD * 36.0)));
            float3 rgbL = warp_eye_smooth(-1.0, uv, maxS, d0, iStart, fadeW, rowDepth, dMin, dWf, dWMax, colorTex, s_lin, p.decodeSRGB);
            leftOut.write(float4(rgbL, 1.0), gid);
            float3 rgbR = warp_eye_smooth( 1.0, uv, maxS, d0, iStart, fadeW, rowDepth, dMin, dWf, dWMax, colorTex, s_lin, p.decodeSRGB);
            rightOut.write(float4(rgbR, 1.0), gid);
            return;
        }

        if (!tileHud) {
            float3 rgbL, rgbR;
            if (useCache) {
                rgbL = warp_eye_full<false, true>(-1.0, uv, maxS, d0, 0.0, float3(0.0), false, 0.0, 0.0,
                                                  rowDepth, dMin, dWf, dWMax, backoff, fadeW, colorTex, depthTex, hudMask, s_lin, s_near, p.reversedZ, p.decodeSRGB);
                rgbR = warp_eye_full<false, true>( 1.0, uv, maxS, d0, 0.0, float3(0.0), false, 0.0, 0.0,
                                                  rowDepth, dMin, dWf, dWMax, backoff, fadeW, colorTex, depthTex, hudMask, s_lin, s_near, p.reversedZ, p.decodeSRGB);
            } else {
                rgbL = warp_eye_full<false, false>(-1.0, uv, maxS, d0, 0.0, float3(0.0), false, 0.0, 0.0,
                                                   rowDepth, dMin, dWf, dWMax, backoff, fadeW, colorTex, depthTex, hudMask, s_lin, s_near, p.reversedZ, p.decodeSRGB);
                rgbR = warp_eye_full<false, false>( 1.0, uv, maxS, d0, 0.0, float3(0.0), false, 0.0, 0.0,
                                                   rowDepth, dMin, dWf, dWMax, backoff, fadeW, colorTex, depthTex, hudMask, s_lin, s_near, p.reversedZ, p.decodeSRGB);
            }
            leftOut.write(float4(rgbL, 1.0), gid);
            rightOut.write(float4(rgbR, 1.0), gid);
            return;
        }

        // Flat 2D HUD: a HUD pixel stays where it is drawn, on the glass plane, with its exact presented colour and no stereo shift.
        float topBot = 1.0 - smoothstep(0.16, 0.26, dy);
        float dyCorner = 1.0 - smoothstep(0.36, 0.44, dy);
        float hz = hud_zone_row(uv.x, topBot, dyCorner);
        float hudHere = (hz > 0.0) ? (hudMask.sample(s_lin, uv).r * hz) : 0.0;
        if (hudHere >= 0.999) {
            float4 outC = float4(to_linear(colorTex.sample(s_lin, uv).rgb, p.decodeSRGB), 1.0);
            leftOut.write(outC, gid);
            rightOut.write(outC, gid);
            return;
        }
        bool hasFlatC = hudHere > 0.0;
        float3 flatC = hasFlatC ? to_linear(colorTex.sample(s_lin, uv).rgb, p.decodeSRGB) : float3(0.0);

        float3 rgbL, rgbR;
        if (useCache) {
            rgbL = warp_eye_full<true, true>(-1.0, uv, maxS, d0, hudHere, flatC, hasFlatC, topBot, dyCorner,
                                             rowDepth, dMin, dWf, dWMax, backoff, fadeW, colorTex, depthTex, hudMask, s_lin, s_near, p.reversedZ, p.decodeSRGB);
            rgbR = warp_eye_full<true, true>( 1.0, uv, maxS, d0, hudHere, flatC, hasFlatC, topBot, dyCorner,
                                             rowDepth, dMin, dWf, dWMax, backoff, fadeW, colorTex, depthTex, hudMask, s_lin, s_near, p.reversedZ, p.decodeSRGB);
        } else {
            rgbL = warp_eye_full<true, false>(-1.0, uv, maxS, d0, hudHere, flatC, hasFlatC, topBot, dyCorner,
                                              rowDepth, dMin, dWf, dWMax, backoff, fadeW, colorTex, depthTex, hudMask, s_lin, s_near, p.reversedZ, p.decodeSRGB);
            rgbR = warp_eye_full<true, false>( 1.0, uv, maxS, d0, hudHere, flatC, hasFlatC, topBot, dyCorner,
                                              rowDepth, dMin, dWf, dWMax, backoff, fadeW, colorTex, depthTex, hudMask, s_lin, s_near, p.reversedZ, p.decodeSRGB);
        }
        leftOut.write(float4(rgbL, 1.0), gid);
        rightOut.write(float4(rgbR, 1.0), gid);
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
    }
    """
}

@_cdecl("vision_present_stereo")
func vision_present_stereo(_ colorRaw: UnsafeMutableRawPointer?, _ colorEventRaw: UnsafeMutableRawPointer?, _ colorValue: UInt64,
                           _ depthRaw: UnsafeMutableRawPointer?, _ depthEventRaw: UnsafeMutableRawPointer?, _ depthValue: UInt64,
                           _ reversedZ: Int32, _ hudRaw: UnsafeMutableRawPointer?,
                           _ depthToken: UInt64, _ colorToken: UInt64, _ depthExternal: Int32) {
    let releaseBoth = {
        if depthToken != 0 { vision_stereo_release_depth(depthToken) }
        if colorToken != 0 { vision_stereo_release_color(colorToken) }
    }
    guard let colorRaw else { releaseBoth(); return }
    let color = Unmanaged<AnyObject>.fromOpaque(colorRaw).takeUnretainedValue()
    guard let colorTex = color as? MTLTexture else { releaseBoth(); return }
    let hudTex = hudRaw.flatMap { Unmanaged<AnyObject>.fromOpaque($0).takeUnretainedValue() as? MTLTexture }
    let colorEvent = colorEventRaw.flatMap { Unmanaged<AnyObject>.fromOpaque($0).takeUnretainedValue() as? MTLSharedEvent }
    let depthTex = depthRaw.flatMap { Unmanaged<AnyObject>.fromOpaque($0).takeUnretainedValue() as? MTLTexture }
    let depthEvent = depthEventRaw.flatMap { Unmanaged<AnyObject>.fromOpaque($0).takeUnretainedValue() as? MTLSharedEvent }
    VisionStereoMirror.shared.enqueue(color: colorTex, colorEvent: colorEvent, colorValue: colorValue,
                                      depth: depthTex, depthEvent: depthEvent, depthValue: depthValue,
                                      reversedZ: reversedZ != 0, hud: hudTex,
                                      depthToken: depthToken, colorToken: colorToken, depthExternal: depthExternal != 0)
}
