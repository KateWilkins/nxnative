// The curved screen's frames come through the stereo colour ring and are drawn into its LowLevelTexture on the main actor, while the main
// thread may replace or drop that texture at any moment (the curve or 3D is turned off, the window resizes, the format changes). A frame that
// is dropped, replaced or still being copied must release its colour-ring token exactly once, or the ring slot is never reused.
import Metal
import RealityKit
import XCTest
@testable import VisionShell

// Counts the colour tokens the mirror releases (vision_stereo_release_color in front_vision.m; the harness links this stub).

@MainActor
final class VisionMirrorTests: XCTestCase {
    private func released(_ token: UInt64) -> Int {
        let n = Int(g_shell_released_color_n)
        return withUnsafePointer(to: g_shell_released_color) { p in
            p.withMemoryRebound(to: UInt64.self, capacity: 4096) { a in (0..<n).filter { a[$0] == token }.count }
        }
    }

    private func source(_ device: MTLDevice, _ format: MTLPixelFormat = .bgra8Unorm, _ w: Int = 256, _ h: Int = 144) throws -> MTLTexture {
        try texture(device, format, w, h)
    }

    private func lowLevel(_ format: MTLPixelFormat, _ w: Int, _ h: Int) throws -> LowLevelTexture {
        try LowLevelTexture(descriptor: .init(pixelFormat: format, width: w, height: h, textureUsage: [.shaderRead, .renderTarget]))
    }

    // Frames that arrive while no texture is installed, or while the curved screen is not the one showing, are dropped and their slot released.
    func testFramesWithoutATextureOrWhileInactiveReleaseTheirSlot() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let src = try source(device)
        let mirror = VisionMirror()
        mirror.log = { _ in }
        mirror.setActive(true)
        mirror.enqueue(color: src, event: nil, value: 0, colorToken: 101)
        XCTAssertEqual(released(101), 1, "no texture installed: dropped and released")
        let low = try lowLevel(.bgra8Unorm_srgb, 256, 144)
        mirror.install(low, format: .bgra8Unorm_srgb)
        mirror.setActive(false)
        mirror.enqueue(color: src, event: nil, value: 0, colorToken: 102)
        XCTAssertEqual(released(102), 1, "curved screen not showing: dropped and released")
    }

    // A frame waiting for the main actor is released when the texture is cleared, and a copied frame's slot is released once the copy is done.
    func testClearReleasesAWaitingFrameAndACopiedFrameIsReleasedOnce() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let src = try source(device)
        let mirror = VisionMirror()
        mirror.log = { _ in }
        mirror.setActive(true)
        mirror.install(try lowLevel(.bgra8Unorm_srgb, 256, 144), format: .bgra8Unorm_srgb)
        mirror.enqueue(color: src, event: nil, value: 0, colorToken: 201)
        mirror.clear()
        XCTAssertEqual(released(201), 1, "cleared before the copy ran: released")

        mirror.install(try lowLevel(.bgra8Unorm_srgb, 256, 144), format: .bgra8Unorm_srgb)
        let before = mirror.stats.copied
        mirror.enqueue(color: src, event: nil, value: 0, colorToken: 202)
        let deadline = Date().addingTimeInterval(5)
        while mirror.stats.copied == before, Date() < deadline { RunLoop.main.run(until: Date().addingTimeInterval(0.01)) }
        XCTAssertEqual(mirror.stats.copied, before + 1, "the frame was drawn into the LowLevelTexture")
        XCTAssertEqual(released(202), 1, "copied: released once, after the copy")
        XCTAssertEqual(released(201), 1)
    }

    // Frames arriving on the present thread while the main thread keeps installing and clearing the texture: every token is released exactly
    // once, and nothing crashes.
    func testInstallingAndClearingWhileFramesArriveReleasesEverySlotOnce() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let src = try source(device)
        let mirror = VisionMirror()
        mirror.log = { _ in }
        mirror.setActive(true)
        let base: UInt64 = 1000
        let count = 400
        nonisolated(unsafe) let m = mirror
        nonisolated(unsafe) let s = src
        let presenter = Thread {
            for i in 0..<count {
                m.enqueue(color: s, event: nil, value: 0, colorToken: base + UInt64(i))
                usleep(500)
            }
        }
        presenter.start()
        let end = Date().addingTimeInterval(0.4)
        while Date() < end {
            mirror.install(try lowLevel(.bgra8Unorm_srgb, 256, 144), format: .bgra8Unorm_srgb)
            RunLoop.main.run(until: Date().addingTimeInterval(0.004))
            mirror.clear()
        }
        while !presenter.isFinished { RunLoop.main.run(until: Date().addingTimeInterval(0.01)) }
        mirror.clear()
        RunLoop.main.run(until: Date().addingTimeInterval(1.0))
        mirror.clear()
        for i in 0..<count {
            XCTAssertEqual(released(base + UInt64(i)), 1, "token \(base + UInt64(i)) released exactly once")
        }
    }

    // The headset's frame: 2560x1440 BGRA8Unorm (front_vision.m locks the drawable at the window's pixel size), sRGB-encoded values.
    // The copy into the BGRA8Unorm_sRGB texture must give back the same bytes: RealityKit then decodes them as the layer's colorspace would.
    func testHeadsetFrameCopiesByteForByte() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let w = 2560, h = 1440
        let src = try texture(device, .bgra8Unorm, w, h)
        var bytes = [UInt8](repeating: 0, count: w * h * 4)
        for y in 0..<h { for x in 0..<w {
            let i = (y * w + x) * 4
            bytes[i] = UInt8(x & 255); bytes[i + 1] = UInt8(y & 255); bytes[i + 2] = UInt8((x + y) & 255); bytes[i + 3] = 255
        } }
        src.replace(region: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0, withBytes: bytes, bytesPerRow: w * 4)
        XCTAssertEqual(VisionMirror.textureFormat(for: .bgra8Unorm), .bgra8Unorm_srgb)
        let target = try texture(device, VisionMirror.textureFormat(for: .bgra8Unorm), w, h)
        try render(device, src, target)
        var out = [UInt8](repeating: 0, count: w * h * 4)
        target.getBytes(&out, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        var worst = 0
        for i in stride(from: 0, to: out.count, by: 97) { worst = max(worst, abs(Int(out[i]) - Int(bytes[i]))) }
        XCTAssertLessThanOrEqual(worst, 1, "bytes changed by up to \(worst)")
    }

    // A frame of another size than the texture (the window resized, the game changed resolution) is scaled, not skipped.
    func testOtherSizeIsScaledNotSkipped() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let src = try texture(device, .bgra8Unorm, 1920, 1080)
        let colour: [UInt8] = [40, 160, 220, 255]   // B G R A
        src.replace(region: MTLRegionMake2D(0, 0, 1920, 1080), mipmapLevel: 0,
                    withBytes: [UInt8]((0..<(1920 * 1080)).flatMap { _ in colour }), bytesPerRow: 1920 * 4)
        let target = try texture(device, .bgra8Unorm_srgb, 2560, 1440)
        try render(device, src, target)
        var px = [UInt8](repeating: 0, count: 4)
        target.getBytes(&px, bytesPerRow: 4, from: MTLRegionMake2D(1280, 720, 1, 1), mipmapLevel: 0)
        for c in 0..<4 { XCTAssertEqual(Int(px[c]), Int(colour[c]), accuracy: 1) }
    }

    // HDR frames (RGBA16Float, linear, values above 1) go through unchanged.
    func testHDRFramePassesThrough() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let src = try texture(device, .rgba16Float, 64, 36)
        let v: [Float16] = [2.5, 0.25, 1, 1]
        src.replace(region: MTLRegionMake2D(0, 0, 64, 36), mipmapLevel: 0, withBytes: [Float16]((0..<(64 * 36)).flatMap { _ in v }), bytesPerRow: 64 * 8)
        XCTAssertEqual(VisionMirror.textureFormat(for: .rgba16Float), .rgba16Float)
        let target = try texture(device, .rgba16Float, 64, 36)
        try render(device, src, target)
        var px = [Float16](repeating: 0, count: 4)
        target.getBytes(&px, bytesPerRow: 8, from: MTLRegionMake2D(10, 10, 1, 1), mipmapLevel: 0)
        for c in 0..<4 { XCTAssertEqual(Float(px[c]), Float(v[c]), accuracy: 0.01) }
    }

    // A float source (linear values, e.g. RGBA16Float) copied into an sRGB target must not be sRGB-decoded as if it were 8-bit unorm.
    func testFloatSourceIntoSRGBTargetDoesNotDoubleDecode() throws {
        let device = try XCTUnwrap(MTLCreateSystemDefaultDevice())
        let src = try texture(device, .rgba16Float, 64, 36)
        let lin: [Float16] = [0.214, 0.214, 0.214, 1.0]   // linear ~0.214 -> sRGB ~128/255; a wrong sRGB decode would crush it to ~0.037 -> ~55/255
        src.replace(region: MTLRegionMake2D(0, 0, 64, 36), mipmapLevel: 0,
                    withBytes: [Float16]((0..<(64 * 36)).flatMap { _ in lin }), bytesPerRow: 64 * 8)
        let target = try texture(device, .bgra8Unorm_srgb, 64, 36)
        try render(device, src, target)
        var px = [UInt8](repeating: 0, count: 4)
        target.getBytes(&px, bytesPerRow: 4, from: MTLRegionMake2D(10, 10, 1, 1), mipmapLevel: 0)
        // Expected sRGB byte for linear 0.214 is ~127..128 (if wrongly decoded it would be ~55).
        for c in 0..<3 { XCTAssertEqual(Int(px[c]), 128, accuracy: 3, "channel \(c) was \(px[c])") }
    }

    private func texture(_ device: MTLDevice, _ format: MTLPixelFormat, _ w: Int, _ h: Int) throws -> MTLTexture {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: w, height: h, mipmapped: false)
        d.usage = [.shaderRead, .renderTarget]
        d.storageMode = .shared
        return try XCTUnwrap(device.makeTexture(descriptor: d))
    }

    private func render(_ device: MTLDevice, _ source: MTLTexture, _ target: MTLTexture) throws {
        let queue = try XCTUnwrap(device.makeCommandQueue()), buffer = try XCTUnwrap(queue.makeCommandBuffer())
        let mirror = VisionMirror()
        mirror.log = { _ in }
        XCTAssertTrue(mirror.encodeCopy(from: source, to: target, in: buffer))
        buffer.commit()
        buffer.waitUntilCompleted()
        XCTAssertNil(buffer.error)
    }
}
