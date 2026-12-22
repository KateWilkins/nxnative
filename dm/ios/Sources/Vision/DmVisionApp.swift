// visionOS player: one window and one model.
// Play (Window "play") shows the game, flat in its UIKit Metal view or curved on a RealityKit mesh inside the same window (CurvedScreen.swift).
// A leading ornament holds Play/Pause, 3D, Screenshot and Settings (ModeOrnament.swift). Settings is a sheet inside the Play window, so Play is always the app's only
// window: closing it backgrounds the scene, and reopening resumes the game where it was (a separate Settings window made closing Play destroy its scene).
// The game keeps running behind the sheet, and only the Play button pauses (PlayerModel). There is no immersive space: dimming is the window's
// preferredSurroundingsEffect.
import SwiftUI
import UIKit

@main
struct DmVisionApp: App {
    @State private var model: PlayerModel

    init() {
        _ = front_player_prepare()   // main.m: log, environment and preload, before any view asks for the game controller
        _model = State(initialValue: PlayerModel(guest: EngineGuest()))
    }

    var body: some Scene {
        Window("Play", id: SceneID.play) {
            PlayWindow(model: model)
        }
        // Default (glass) style: the glass is what gives a window its floor shadow; .plain had none.
        .defaultSize(width: 1280, height: 720)
    }
}

extension Dimming {
    var effect: SurroundingsEffect? {
        switch self {
        case .off: return nil
        case .semiDark: return .semiDark
        case .dark: return .dark
        }
    }
}

struct PlayWindow: View {
    @Bindable var model: PlayerModel
    @Environment(\.scenePhase) private var scenePhase
    @State private var shaper = WindowShaper()
    @Environment(\.physicalMetrics) private var metrics
    // The Play window's content size in points, for the tray to follow the curved screen's edge (PlayLayout.trayFollow).
    @State private var contentSize = CGSize.zero
    private var curvedShowing: Bool { model.curved && model.gameRunning }
    private var stereoShowing: Bool { model.stereo && model.gameRunning }
    private var screenShowing: Bool { curvedShowing || stereoShowing }
    // Curved, how far the tray moves with the curved screen's left edge, forwards and right, keeping trayGap from it (PlayLayout.trayFollow).
    // Flat, none. The curvature is not animated anywhere, so the tray is not either: it follows the slider as the mesh does.
    // Where the frame-rate counter sits, in points from the window's top-left corner (x, y) and in front of the glass (z), at the picture's top-left
    // corner plus the old label's 16 pt padding. The picture fits the window like the curved mesh (CurvedScreenEntity.update: width
    // min(window width, window height x aspect)), centred, so its corner is inset by half of what is left over; the window is kept at the picture's
    // shape (WindowShaper), so that inset is normally none.
    // Flat, the picture is GameHostView at z 1; curved (even at curvature 0) it is the mesh, glassLift (1 mm) in front of the glass. The counter stands
    // fpsStandoff in front of that. Curved, the picture's left edge moves right by dx and forward by dz as the curve grows (trayFollow, as the tray),
    // and the counter moves with it, translation only. z never passes PlayLayout.sceneDepth, the front of the window's content.
    private static let fpsStandoff: CGFloat = 2
    private var fpsPlacement: (x: CGFloat, y: CGFloat, z: CGFloat) {
        let a = model.pictureAspect > 0.2 ? CGFloat(model.pictureAspect) : 16 / 9
        let w = contentSize.width, h = contentSize.height
        let pictureWidth = w > 0 && h > 0 ? min(w, h * a) : w
        let insetX = max(0, (w - pictureWidth) / 2), insetY = max(0, (h - pictureWidth / a) / 2)
        let follow = curvedShowing ? trayFollow : (dx: 0, dz: 0)
        return (insetX + follow.dx + 16, insetY + 16, overlayZ)
    }

    // How far in front of the glass the overlays stand (the counter, the progress screen): flat, 1 pt (GameHostView) plus fpsStandoff; curved, the mesh's lift plus the
    // curve's edge depth (trayFollow.dz, the most forward part of the mesh) plus fpsStandoff, so a flat overlay is in front of the whole curve. Never past sceneDepth.
    private var overlayZ: CGFloat {
        let glassLift = CGFloat(metrics.convert(Double(CurvedScreen.glassLift), from: .meters))
        let base = screenShowing ? glassLift : 1
        return min(base + trayFollow.dz + Self.fpsStandoff, PlayLayout.sceneDepth)
    }

    // The picture's size in points: it fits the window like the curved mesh (CurvedScreenEntity.update). Zero until the window has a size.
    private var pictureSize: CGSize {
        let a = model.pictureAspect > 0.2 ? CGFloat(model.pictureAspect) : 16 / 9
        let w = contentSize.width, h = contentSize.height
        guard w > 0, h > 0 else { return .zero }
        let pictureWidth = min(w, h * a)
        return CGSize(width: pictureWidth, height: pictureWidth / a)
    }

    // The tray's depth: flat, back by trayStandoff (visionOS floats an ornament forward); as the curve grows that pull-back shrinks to nothing, so at
    // the strongest curve the tray is level with the curve's front edge instead of 20 pt behind it, where the mesh clipped and tinted it.
    private var trayZ: CGFloat {
        let dz = trayFollow.dz
        let t = min(max(dz / PlayLayout.sceneDepth, 0), 1)
        return dz - PlayLayout.trayStandoff * (1 - t)
    }

    private var trayFollow: (dx: CGFloat, dz: CGFloat) {
        guard curvedShowing else { return (0, 0) }
        return PlayLayout.trayFollow(windowWidth: contentSize.width, windowHeight: contentSize.height, aspect: model.pictureAspect,
                                     amount: model.curveAmount, metrics: metrics)
    }

    var body: some View {
        // Aligned to the back (the glass) in depth, so the flat overlays measure z from the glass. Children overlap as in a ZStack.
        SpatialContainer(alignment: .back) {
            // A point in front of the window glass: on it, the two z-fight.
            GameHostView { shaper.attach($0, aspect: model.pictureAspect) }.offset(z: 1)
            if screenShowing {
                CurvedScreen(model: model)
            }
            // The shader / pipeline prepare's progress (dm.vision.progress): a dim panel over the picture, after the curved screen like the counter. The UIKit view it
            // replaces was added to the host view and the curved mesh stood in front of it. One point behind the counter, so the two never share a depth.
            if let progress = model.progress {
                let size = pictureSize
                ProgressPanel(progress: progress)
                    .frame(maxWidth: size.width > 0 ? size.width : CGFloat.infinity, maxHeight: size.height > 0 ? size.height : CGFloat.infinity)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
                    .frame(depth: PlayLayout.sceneDepth, alignment: .back)
                    .offset(z: overlayZ - 1)
                    .allowsHitTesting(false)
                    .accessibilityIdentifier("play.progress")
                    .transition(.opacity)
            }
            // Screenshot feedback (dm.vision.screenshot), from the 2D screenshot (front_vision.m shot_toast) and the Spatial Photo alike: the white shutter
            // flash, then the toast at the bottom left. After the curved screen and in front of it (overlayZ), so it shows flat, curved and in the 3D portal,
            // where the UIKit picture underneath is hidden.
            if model.screenshotFlashCount > 0 {
                ScreenshotFlash(count: model.screenshotFlashCount)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .frame(depth: PlayLayout.sceneDepth, alignment: .back)
                    .offset(z: overlayZ)
                    .allowsHitTesting(false)
            }
            if let toast = model.screenshotToast {
                ScreenshotToast(text: toast, count: model.screenshotToastCount) { model.screenshotToastExpired($0) }
                    .padding(.leading, 16)
                    .padding(.bottom, 16)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottomLeading)
                    .frame(depth: PlayLayout.sceneDepth, alignment: .back)
                    .offset(z: overlayZ)
                    .allowsHitTesting(false)
                    .accessibilityIdentifier("play.screenshotToast")
            }
            // The frame-rate counter (DM_SHOW_FPS), after the curved screen, pinned to the picture's top-left corner (fpsPlacement).
            if model.fpsShown {
                let place = fpsPlacement
                Text(model.fps.map { "\($0) fps" } ?? "-- fps")
                    .font(.system(size: 13, weight: .semibold).monospacedDigit())
                    .foregroundStyle(.white)
                    .padding(.horizontal, 8)
                    .frame(height: 22)
                    .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 6))
                    .padding(.leading, place.x)
                    .padding(.top, place.y)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    // Curved, the ZStack is the RealityView's full depth and centres flat children in it (100 pt forward): measure z from the glass.
                    .frame(depth: PlayLayout.sceneDepth, alignment: .back)
                    .offset(z: place.z)
                    .allowsHitTesting(false)
                    .accessibilityIdentifier("play.fps")
            }
        }
        // One depth for the window's content whatever the mode: turning the curve on must not change the scene's bounds (the window may move,
        // the controls may go, when content depth changes). Content is at the back, on the glass, and comes forward at most this far.
        .frame(depth: PlayLayout.sceneDepth, alignment: .back)
        .onGeometryChange3D(for: CGSize.self, of: { CGSize(width: $0.size.width, height: $0.size.height) }) { contentSize = $0 }
        .onGeometryChange3D(for: [Int].self, of: { [Int($0.size.width), Int($0.size.height), Int($0.size.depth)] }) { size in
            Engine.log("play window: content \(size[0]) x \(size[1]) pt, \(size[2]) pt deep, \(curvedShowing ? "curved" : "flat")\(stereoShowing ? " + 3D portal" : "")")
        }
        .background(screenShowing ? Color.clear : Color.black)
        #if VISION_SHELL
        // Simulator harness only (dm/ios/tests/vision): XCUITest on the visionOS simulator delivers taps aimed at an ornament to the window
        // behind it, so the UI test drives this in-window copy of the same tray. The app itself never compiles this. It gets its own strip
        // under the picture, so neither the flat view nor the curved screen sits over it.
        .safeAreaInset(edge: .bottom) {
            if model.gameRunning { ModeOrnament(model: model, idPrefix: "inwindow.").padding(12) }
        }
        #endif
        // The anchor is the window's left edge (x = 0) moved right by the curve's dx, so the whole ornament frame moves, unclipped; dz and the
        // standoff are the tray's depth: forward with the curve's edge, back by the distance visionOS floats an ornament in front of its anchor.
        .ornament(visibility: model.gameRunning ? .visible : .hidden,
                  attachmentAnchor: .scene(UnitPoint(x: contentSize.width > 0 ? trayFollow.dx / contentSize.width : 0, y: 0.5)),
                  contentAlignment: .trailing) {
            ModeOrnament(model: model).padding(.trailing, PlayLayout.trayGap)
                .offset(z: trayZ)
        }
        .preferredSurroundingsEffect(model.dimming.effect)
        .onChange(of: curvedShowing, initial: true) { _, _ in Engine.showScreen(curved: curvedShowing, stereo: stereoShowing) }
        .onChange(of: stereoShowing, initial: true) { _, _ in Engine.showScreen(curved: curvedShowing, stereo: stereoShowing) }
        .onChange(of: model.stereoDepth, initial: true) { _, depth in Engine.setStereoDepth(Float(depth)) }
        .onChange(of: model.flatHud, initial: true) { _, on in
            Engine.setFlatHud(on)
            Engine.log("stereo portal: flat HUD \(on ? "on" : "off")")
        }
        // Logged in 10 % steps: logging every 1 % wrote a line per step while the slider was dragged.
        .onChange(of: Int((model.stereoDepth * 10).rounded()) * 10) { _, bucket in Engine.log("stereo portal: depth \(bucket) %") }
        .onChange(of: (model.curveAmount * 100).rounded()) { _, percent in Engine.log("curved: curvature \(Int(percent)) %") }
        .onChange(of: model.pictureAspect) { _, aspect in shaper.shape(aspect: aspect) }
        .onChange(of: scenePhase) { _, phase in
            Engine.log("play window: \(phase)")
            Engine.focus(phase)
            // Closing Play backgrounds its scene rather than removing it, so this also logs a plain close and the later reopen.
        }
        .onReceive(NotificationCenter.default.publisher(for: EngineNote.play)) { _ in
            model.gameStarted()
            shaper.shape(aspect: model.pictureAspect)
        }
        .onReceive(NotificationCenter.default.publisher(for: EngineNote.picture)) { note in
            let w = (note.userInfo?["w"] as? NSNumber)?.doubleValue ?? 0
            let h = (note.userInfo?["h"] as? NSNumber)?.doubleValue ?? 0
            model.notePicture(width: w, height: h)
        }
        .onReceive(NotificationCenter.default.publisher(for: EngineNote.progress)) { note in
            let next: ShaderProgress?
            if let title = note.userInfo?["title"] as? String {
                let done = (note.userInfo?["done"] as? NSNumber)?.intValue ?? 0
                let total = (note.userInfo?["total"] as? NSNumber)?.intValue ?? 0
                let budgetPct = (note.userInfo?["budgetPct"] as? NSNumber)?.intValue
                next = ShaderProgress(title: title, done: done, total: total, budgetPct: budgetPct)
            } else {
                next = nil
            }
            if (model.progress == nil) != (next == nil) {
                withAnimation(.easeInOut(duration: 0.2)) { model.noteProgress(next) }
            } else {
                model.noteProgress(next)
            }
        }
        .onReceive(NotificationCenter.default.publisher(for: EngineNote.scene)) { note in
            if let scene = note.userInfo?["scene"] as? UIWindowScene { shaper.attach(scene, aspect: model.pictureAspect) }
            else { Engine.log("window shape: the host view appeared with no window scene; the aspect is locked when one is known") }
        }
        .onReceive(NotificationCenter.default.publisher(for: EngineNote.hdr)) { _ in model.frameFormatChanged() }
        .onReceive(NotificationCenter.default.publisher(for: EngineNote.screenshot)) { note in
            let text = note.userInfo?["text"] as? String
            let flash = ((note.userInfo?["flash"] as? NSNumber)?.intValue ?? 0) != 0
            model.noteScreenshot(text: text, flash: flash)
        }
        .onReceive(NotificationCenter.default.publisher(for: EngineNote.fps)) { _ in let counter = Engine.fpsState(); model.noteFPS(shown: counter.shown, fps: counter.fps) }
        .onReceive(NotificationCenter.default.publisher(for: EngineNote.fpsShown)) { _ in let counter = Engine.fpsState(); model.noteFPS(shown: counter.shown, fps: counter.fps) }
        // Settings: a sheet in this window (SettingsView), shown by the tray's Settings button (model.mode).
        .sheet(isPresented: Binding(get: { model.mode == .settings }, set: { if !$0 { model.settingsClosed() } })) {
            SettingsView(model: model)
        }
        .onAppear {
            // The counter's setting may have been posted before this window listened.
            let counter = Engine.fpsState()
            model.noteFPS(shown: counter.shown, fps: counter.fps)
        }
    }
}

// The shader / pipeline prepare's progress screen over the picture: a dim panel, the title, a bar and "done of total" (as the UIKit view it replaces).
struct ProgressPanel: View {
    let progress: ShaderProgress

    var body: some View {
        ZStack {
            Color(white: 0.06, opacity: 0.94)
            VStack(spacing: 14) {
                Text(progress.title)
                    .font(.system(size: 20, weight: .semibold))
                    .foregroundStyle(.white)
                ProgressView(value: progress.fraction)
                    .tint(.white)
                    .frame(width: 280)
                Text(progress.budgetPct.map { "Memory Budget \($0)%, \(progress.done.formatted())/\(progress.total.formatted()) shaders" }
                    ?? "\(progress.done.formatted()) of \(progress.total.formatted())")
                    .font(.system(size: 13).monospacedDigit())
                    .foregroundStyle(.white.opacity(0.72))
            }
        }
    }
}

// Keeps the Play window at the picture's shape and lets it resize only uniformly, so the picture never letterboxes.
// It needs the window scene. The scene is handed over by attach (the host controller's viewDidAppear note, and the representable's update), and shaping runs when
// the scene arrives and again on the play and picture events. Every outcome, including a skip, is logged, so a headset run shows what happened.
@MainActor
final class WindowShaper {
    private(set) weak var scene: UIWindowScene?
    private var shapedAspect: Double = 0

    // The scene is known (again). A new scene starts from scratch; the current picture aspect is applied at once.
    func attach(_ scene: UIWindowScene, aspect: Double) {
        guard scene !== self.scene else { return }
        self.scene = scene
        shapedAspect = 0
        Engine.log("window shape: window scene known")
        shape(aspect: aspect)
    }

    func shape(aspect: Double) {
        guard aspect > 0.2 else {
            Engine.log(String(format: "window shape: skipped, picture aspect %.3f is not usable", aspect))
            return
        }
        guard let scene else {
            Engine.log(String(format: "window shape: skipped for aspect %.3f, the window scene is not known yet; it is shaped when the scene arrives", aspect))
            return
        }
        guard abs(aspect - shapedAspect) > 0.001 else { return }   // already asked for this shape
        shapedAspect = aspect
        let width = max(scene.effectiveGeometry.coordinateSpace.bounds.width, 400)
        let size = CGSize(width: width, height: width / aspect)
        let prefs = UIWindowScene.GeometryPreferences.Vision(size: size,
                                                             minimumSize: CGSize(width: 400, height: 400 / aspect),
                                                             maximumSize: CGSize(width: 4000, height: 4000 / aspect),
                                                             resizingRestrictions: .uniform)
        // requestGeometryUpdate reports only failure (its handler), never success: the line below says what was asked for.
        Engine.log(String(format: "window shape: uniform %.0fx%.0f aspect %.3f requested", size.width, size.height, aspect))
        scene.requestGeometryUpdate(prefs) { error in Engine.log("window shape: refused: \(error.localizedDescription)") }
    }
}

// The screenshot shutter flash, as the UIKit view it replaces: white at 55 %, fading out over 0.35 s. Each new count starts it again.
private struct ScreenshotFlash: View {
    let count: Int
    @State private var opacity = 0.0

    var body: some View {
        Color.white
            .opacity(opacity)
            .onChange(of: count, initial: true) { _, new in
                guard new > 0 else { return }
                var instant = Transaction()
                instant.disablesAnimations = true
                withTransaction(instant) { opacity = 0.55 }
                withAnimation(.linear(duration: 0.35)) { opacity = 0 }
            }
    }
}

// The screenshot toast, as the UIKit pill it replaces: white semibold 15 pt text on black at 70 %, rounded, fading in over 0.2 s, staying 2.2 s,
// then fading out over 0.3 s. The wait is one task per toast (task(id:)), cancelled when a newer toast replaces it; no polling.
private struct ScreenshotToast: View {
    let text: String
    let count: Int
    let expired: (Int) -> Void
    @State private var shown = false

    var body: some View {
        Text(text)
            .font(.system(size: 15, weight: .semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, 16)
            .padding(.vertical, 8)
            .background(Color.black.opacity(0.7), in: RoundedRectangle(cornerRadius: 20))
            .opacity(shown ? 1 : 0)
            .onAppear { withAnimation(.easeInOut(duration: 0.2)) { shown = true } }
            .task(id: count) {
                let mine = count
                try? await Task.sleep(for: .seconds(2.2))
                guard !Task.isCancelled else { return }
                withAnimation(.easeInOut(duration: 0.3)) { shown = false }
                try? await Task.sleep(for: .seconds(0.3))
                guard !Task.isCancelled else { return }
                expired(mine)
            }
    }
}
