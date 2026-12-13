// PlayerModel's transitions and the exact number of guest pause and resume calls they make. No engine: a counting GuestControl stands in.
import XCTest
@testable import VisionShell

@MainActor
private final class CountingGuest: GuestControl {
    var calls: [Bool] = []
    var settings: [Bool] = []
    var pauses: Int { calls.filter { $0 }.count }
    var resumes: Int { calls.filter { !$0 }.count }
    func setPaused(_ on: Bool) { calls.append(on) }
    func setSettingsOpen(_ on: Bool) { settings.append(on) }
}

@MainActor
final class PlayerModelTests: XCTestCase {
    private var defaults: UserDefaults!
    private var suite: String!

    override func setUp() {
        super.setUp()
        suite = "PlayerModelTests.\(UUID().uuidString)"
        defaults = UserDefaults(suiteName: suite)
    }

    override func tearDown() {
        defaults.removePersistentDomain(forName: suite)
        super.tearDown()
    }

    private func running() -> (PlayerModel, CountingGuest) {
        let guest = CountingGuest()
        let model = PlayerModel(guest: guest, defaults: defaults)
        model.gameStarted()
        return (model, guest)
    }

    func testStartsInPlayUnpaused() {
        let (model, guest) = running()
        XCTAssertEqual(model.mode, .play)
        XCTAssertFalse(model.paused)
        XCTAssertFalse(model.userPaused)
        XCTAssertEqual(guest.calls, [])
        XCTAssertEqual(guest.settings, [])
    }

    // Settings never parks the guest: it runs behind the window. The guest only hears that Settings is open, once per transition.
    func testSettingsDoesNotPauseTheGuest() {
        let (model, guest) = running()
        model.settingsOpened()
        XCTAssertEqual(model.mode, .settings)
        XCTAssertFalse(model.paused)
        model.settingsClosed()
        XCTAssertEqual(model.mode, .play)
        XCTAssertEqual(guest.calls, [])
        XCTAssertEqual(guest.settings, [true, false])
    }

    // Regression: the old tray only worked for the first click. Every round trip must work and stay balanced.
    func testRepeatedRoundTripsStayBalanced() {
        let (model, guest) = running()
        for _ in 0..<5 {
            model.settingsOpened()
            XCTAssertEqual(model.mode, .settings)
            model.settingsClosed()
            XCTAssertEqual(model.mode, .play)
        }
        XCTAssertEqual(guest.calls, [])
        XCTAssertEqual(guest.settings, Array(repeating: [true, false], count: 5).flatMap { $0 })
    }

    // Done calls settingsClosed, and the sheet's onDisappear calls it again: still one close.
    func testDuplicateCallsDoNotDoubleCount() {
        let (model, guest) = running()
        model.settingsOpened()
        model.settingsOpened()
        model.settingsClosed()
        model.settingsClosed()
        XCTAssertEqual(guest.settings, [true, false])
    }

    // The Play button: each click is one pause or one resume.
    func testPlayButtonTogglesPauseOncePerClick() {
        let (model, guest) = running()
        model.togglePause()
        XCTAssertTrue(model.userPaused)
        XCTAssertTrue(model.paused)
        XCTAssertEqual(guest.calls, [true])
        model.togglePause()
        XCTAssertFalse(model.userPaused)
        XCTAssertFalse(model.paused)
        XCTAssertEqual(guest.calls, [true, false])
    }

    // A pause the person chose survives Settings opening and closing, by any route.
    func testSettingsNeverChangesAChosenPause() {
        let (model, guest) = running()
        model.togglePause()
        model.settingsOpened()
        model.settingsClosed()
        model.settingsClosed()
        XCTAssertTrue(model.paused)
        XCTAssertEqual(guest.calls, [true])
        model.togglePause()
        XCTAssertEqual(guest.calls, [true, false])
    }

    // No game yet: the button has nothing to pause.
    func testToggleBeforeGameStartDoesNothing() {
        let guest = CountingGuest()
        let model = PlayerModel(guest: guest, defaults: defaults)
        model.togglePause()
        XCTAssertFalse(model.userPaused)
        XCTAssertEqual(guest.calls, [])
    }

    // Settings opened before the game started is reported to the guest at once and pauses nothing.
    func testSettingsBeforeGameStartPausesNothing() {
        let guest = CountingGuest()
        let model = PlayerModel(guest: guest, defaults: defaults)
        model.settingsOpened()
        model.gameStarted()
        XCTAssertEqual(guest.calls, [])
        XCTAssertEqual(guest.settings, [true])
        model.settingsClosed()
        XCTAssertEqual(guest.settings, [true, false])
    }

    func testSettingsPersistAndClamp() {
        let (model, _) = running()
        model.dimming = .dark
        model.curved = true
        model.curveAmount = 3
        XCTAssertEqual(model.curveAmount, 1)
        model.curveAmount = -1
        XCTAssertEqual(model.curveAmount, 0)
        model.curveAmount = 0.25
        let again = PlayerModel(guest: CountingGuest(), defaults: defaults)
        XCTAssertEqual(again.dimming, .dark)
        XCTAssertTrue(again.curved)
        XCTAssertEqual(again.curveAmount, 0.25, accuracy: 1e-9)
    }

    func testDefaults() {
        let model = PlayerModel(guest: CountingGuest(), defaults: defaults)
        XCTAssertEqual(model.dimming, PlayerModel.defaultDimming)
        XCTAssertTrue(model.curved)
        XCTAssertEqual(model.curveAmount, PlayerModel.defaultCurveAmount, accuracy: 1e-9)
        XCTAssertEqual(model.curveAmount, 0.5, accuracy: 1e-9)
    }

    func testCurveSettingsDoNotTouchThePause() {
        let (model, guest) = running()
        model.curved = true
        model.curveAmount = 0.8
        model.dimming = .off
        XCTAssertEqual(guest.calls, [])
    }
}
