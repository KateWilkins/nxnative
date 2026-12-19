// The visionOS player's state, owned once by the App (DmVisionApp.swift).
// Mode is the Settings sheet: the tray's Settings button and the sheet's appearance mean Settings; its disappearance (Done, or any other route) means Play.
// The Play button toggles the pause: the guest is paused exactly once on the way in and resumed exactly once on the way out, through GuestControl (EngineBridge.swift
// in the app, a counting fake in the tests). Settings does not pause: the game runs behind it, and opening or closing it never changes a pause the person chose.
// Nothing here calls the engine directly, so the transitions run in unit tests without a game.
import Foundation
import Observation

enum PlayerMode: String, Sendable {
    case play
    case settings
}

// How dark the room around the windows gets (preferredSurroundingsEffect). Off leaves passthrough alone.
enum Dimming: String, CaseIterable, Identifiable, Sendable {
    case off
    case semiDark
    case dark

    var id: String { rawValue }

    var title: String {
        switch self {
        case .off: return "Off"
        case .semiDark: return "Dim"
        case .dark: return "Dark"
        }
    }
}

// The shader / pipeline prepare before the first frame (front_vision.m front_progress, dm.vision.progress): what it is doing and how far it has got.
struct ShaderProgress: Equatable, Sendable {
    var title: String
    var done: Int
    var total: Int
    // The prewarm memory budget used, 0...100 (front_vision.m mtl_warm_budget_pct); nil when no memory budget is active.
    var budgetPct: Int? = nil
    var fraction: Double {
        let shaders = total > 0 ? min(max(Double(done) / Double(total), 0), 1) : 0
        // With a memory budget, the bar follows whichever is further on: a small game finishes its list, a large one stops at the budget.
        guard let pct = budgetPct else { return shaders }
        return max(shaders, min(max(Double(pct) / 100.0, 0), 1))
    }
}

@MainActor
protocol GuestControl: AnyObject {
    // On: the guest clock and its sound park (front_vision.m vision_pause, DM_CLOCK_VISION_UI). Off: they run again.
    func setPaused(_ on: Bool)
    // The Settings sheet is open or closed (front_vision.m vision_settings_open): the game keeps its focus while Play sits inactive behind it.
    func setSettingsOpen(_ on: Bool)
}

@MainActor
@Observable
final class PlayerModel {
    // Settings while the Settings sheet is on screen, Play otherwise.
    private(set) var mode: PlayerMode = .play
    // True once the game view exists and the guest is starting (front_vision.m startGame posts dm.vision.play). The ornament shows only then.
    private(set) var gameRunning = false
    // The person paused with the Play button. Only the button changes it, so Settings opening or closing cannot undo it.
    private(set) var userPaused = false
    // Whether this model has parked the guest. Changes only through syncPause, so each direction calls the guest once.
    private(set) var paused = false
    // Whether the guest was told Settings is open. Changes only through syncSettings, for the same once-per-transition rule.
    @ObservationIgnored private var settingsReported = false
    // The presented picture's width / height (front_picture_shape), for the window's shape and the curved mesh.
    var pictureAspect: Double = 16.0 / 9.0
    // Bumped when the presented frame's format changes (HDR on or off), so the curved mesh makes a matching texture.
    private(set) var frameGeneration = 0
    // The frame-rate counter (DM_SHOW_FPS): shown or not, and its latest rate in whole frames a second, nil before the first second is counted
    // (front_vision.m vision_fps_state, dm.vision.fps / dm.vision.fpsShown).
    private(set) var fpsShown = false
    private(set) var fps: Int?
    // The prepare's progress while it runs, nil otherwise (dm.vision.progress). The Play window draws it in front of the picture, flat or curved.
    private(set) var progress: ShaderProgress?
    // The screenshot toast (dm.vision.screenshot): its text while shown, nil otherwise, and a count that changes with every toast so a repeated
    // text still restarts the time it stays up. The flash count goes up for each shutter flash.
    private(set) var screenshotToast: String?
    private(set) var screenshotToastCount = 0
    private(set) var screenshotFlashCount = 0

    func noteProgress(_ value: ShaderProgress?) {
        if value != progress { progress = value }
    }

    func noteScreenshot(text: String?, flash: Bool) {
        if let text, !text.isEmpty {
            screenshotToast = text
            screenshotToastCount += 1
        }
        if flash { screenshotFlashCount += 1 }
    }

    // The toast's time is up. Only the toast that started this wait goes: a newer one stays for its own time.
    func screenshotToastExpired(_ count: Int) {
        if count == screenshotToastCount { screenshotToast = nil }
    }

    func noteFPS(shown: Bool, fps: Int?) {
        if shown != fpsShown { fpsShown = shown }
        if fps != self.fps { self.fps = fps }
    }

    var dimming: Dimming { didSet { if dimming != oldValue { save() } } }
    var curved: Bool { didSet { if curved != oldValue { save() } } }
    // 0 is flat, 1 the strongest wrap the window allows (curve_geom.c dm_curve_radius_for).
    var curveAmount: Double {
        didSet {
            let clamped = Self.clamp(curveAmount, fallback: Self.defaultCurveAmount)
            if clamped != curveAmount { curveAmount = clamped; return }
            if curveAmount != oldValue { save() }
        }
    }

    static let defaultCurved = true
    static let defaultCurveAmount = 0.5
    static let defaultDimming = Dimming.semiDark
    var stereo: Bool { didSet { if stereo != oldValue { save() } } }
    // 0 is subtle, 1 is deep behind-the-glass portal depth.
    var stereoDepth: Double {
        didSet {
            let clamped = Self.clamp(stereoDepth, fallback: Self.defaultStereoDepth)
            if clamped != stereoDepth { stereoDepth = clamped; return }
            if stereoDepth != oldValue { save() }
        }
    }

    /// Keeps the 2D HUD flat on the glass in the 3D portal.
    var flatHud: Bool { didSet { if flatHud != oldValue { save() } } }

    static let defaultStereo = false
    static let defaultStereoDepth = 0.5
    static let defaultFlatHud = false

    @ObservationIgnored private let guest: GuestControl
    @ObservationIgnored private let defaults: UserDefaults

    init(guest: GuestControl, defaults: UserDefaults = .standard) {
        self.guest = guest
        self.defaults = defaults
        dimming = defaults.string(forKey: Keys.dimming).flatMap(Dimming.init(rawValue:)) ?? Self.defaultDimming
        curved = defaults.object(forKey: Keys.curved) == nil ? Self.defaultCurved : defaults.bool(forKey: Keys.curved)
        curveAmount = defaults.object(forKey: Keys.curveAmount) == nil ? Self.defaultCurveAmount : Self.clamp(defaults.double(forKey: Keys.curveAmount), fallback: Self.defaultCurveAmount)
        let envStereo = ProcessInfo.processInfo.environment["DM_STEREO"] == "1"
        stereo = defaults.object(forKey: Keys.stereo) == nil ? (envStereo || Self.defaultStereo) : defaults.bool(forKey: Keys.stereo)
        stereoDepth = defaults.object(forKey: Keys.stereoDepth) == nil ? Self.defaultStereoDepth : Self.clamp(defaults.double(forKey: Keys.stereoDepth), fallback: Self.defaultStereoDepth)
        flatHud = defaults.object(forKey: Keys.flatHud) == nil ? Self.defaultFlatHud : defaults.bool(forKey: Keys.flatHud)
    }

    // The game presented its first frame.
    func gameStarted() {
        guard !gameRunning else { return }
        gameRunning = true
    }

    // The Play button: pause the running game, or let a paused one run. Before the game exists there is nothing to pause.
    func togglePause() {
        guard gameRunning else { return }
        userPaused.toggle()
        syncPause()
    }

    // The Settings sheet appeared (or the tray's Settings button asked for it). Idempotent: a second call tells the guest nothing new.
    func settingsOpened() {
        mode = .settings
        syncSettings()
    }

    // The Settings sheet went away, by Done or any other route. Idempotent.
    func settingsClosed() {
        mode = .play
        syncSettings()
    }

    func notePicture(width: Double, height: Double) {
        guard width > 1, height > 1 else { return }
        pictureAspect = width / height
    }

    func frameFormatChanged() { frameGeneration += 1 }

    private func syncPause() {
        let want = userPaused && gameRunning
        guard want != paused else { return }
        paused = want
        guest.setPaused(want)
    }

    private func syncSettings() {
        let open = mode == .settings
        guard open != settingsReported else { return }
        settingsReported = open
        guest.setSettingsOpen(open)
    }

    private func save() {
        defaults.set(dimming.rawValue, forKey: Keys.dimming)
        defaults.set(curved, forKey: Keys.curved)
        defaults.set(curveAmount, forKey: Keys.curveAmount)
        defaults.set(stereo, forKey: Keys.stereo)
        defaults.set(stereoDepth, forKey: Keys.stereoDepth)
        defaults.set(flatHud, forKey: Keys.flatHud)
    }

    private static func clamp(_ value: Double, fallback: Double) -> Double {
        guard value.isFinite else { return fallback }
        return min(max(value, 0), 1)
    }

    private enum Keys {
        static let dimming = "vision.dimming"
        static let curved = "vision.curved"
        static let curveAmount = "vision.curveAmount"
        static let stereo = "vision.stereo"
        static let stereoDepth = "vision.stereoDepth"
        static let flatHud = "vision.flatHud"
    }
}
