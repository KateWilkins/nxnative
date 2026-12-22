// Settings: a sheet inside the Play window (DmVisionApp.swift PlayWindow). It opens over the picture and the game keeps running behind it; Done, or any
// other close, only closes it (PlayerModel.settingsOpened / settingsClosed). Pausing is the Play button's job. Every control applies at once: the Play
// window reads the same model. Quit Game (with a confirmation) lets an exit-locked game save, flushes the cloud save and ends the app, so the next open starts at the select screen.
// Layout: a navigation bar with the game title and Done, over a grouped Form; all spacing, insets and row backgrounds are the system's.
import SwiftUI

struct SettingsView: View {
    @Bindable var model: PlayerModel
    @State private var confirmQuit = false
    @State private var showHudInfo = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Picker("Dimming", selection: $model.dimming) {
                        ForEach(Dimming.allCases) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.segmented)
                    .accessibilityIdentifier("settings.dimming")
                } footer: {
                    Text("Darkens the room around the windows.")
                }

                Section {
                    Toggle("Curved screen", isOn: $model.curved)
                        .accessibilityIdentifier("settings.curved")
                    VStack(alignment: .leading) {
                        Text("Curvature")
                        Slider(value: $model.curveAmount, in: 0...1) {
                            Text("Curvature")
                        } minimumValueLabel: {
                            Text("Gentle").font(.footnote).foregroundStyle(.secondary).lineLimit(1).fixedSize()
                        } maximumValueLabel: {
                            Text("Strong").font(.footnote).foregroundStyle(.secondary).lineLimit(1).fixedSize()
                        }
                        .labelsHidden()
                        .disabled(!model.curved)
                        .accessibilityIdentifier("settings.curveAmount")
                    }
                } footer: {
                    Text("Bends the picture inside the game window, edges toward you. Curvature runs from gentle to the strongest wrap the window has room for.")
                }

                Section {
                    Toggle("3D Portal", isOn: $model.stereo)
                        .accessibilityIdentifier("settings.stereo")
                    if model.stereo {
                        VStack(alignment: .leading) {
                            Text("Depth")
                            Slider(value: $model.stereoDepth, in: 0...1) {
                                Text("Depth")
                            } minimumValueLabel: {
                                Text("Subtle").font(.footnote).foregroundStyle(.secondary).lineLimit(1).fixedSize()
                            } maximumValueLabel: {
                                Text("Deep").font(.footnote).foregroundStyle(.secondary).lineLimit(1).fixedSize()
                            }
                            .labelsHidden()
                            .accessibilityIdentifier("settings.stereoDepth")
                        }
                        Toggle(isOn: $model.flatHud) {
                            HStack(spacing: 6) {
                                Text("Keep HUD in 2D")
                                Button {
                                    showHudInfo.toggle()
                                } label: {
                                    Image(systemName: "info.circle")
                                        .foregroundStyle(.secondary)
                                }
                                .buttonStyle(.plain)
                                .accessibilityLabel("About Keep HUD in 2D")
                                .accessibilityIdentifier("settings.flatHud.info")
                                .popover(isPresented: $showHudInfo) {
                                    Text("Keeps on-screen HUD elements like hearts, maps, and button prompts flat on the glass while the 3D world sits behind them. Because overlays are detected automatically, large HUD elements can sometimes show mild edge smearing at higher depth — turn this off if you'd rather they move with the scene.")
                                        .font(.callout)
                                        .fixedSize(horizontal: false, vertical: true)
                                        .frame(width: 320)
                                        .padding()
                                }
                            }
                        }
                        .accessibilityIdentifier("settings.flatHud")
                    }
                } footer: {
                    Text("Renders 3D scenes behind the game window as a stereo portal. Menus and 2D screens stay flat.")
                }

                Section {
                    Button(role: .destructive) {
                        Engine.log("settings: Quit Game asked")
                        confirmQuit = true
                    } label: {
                        Label("Quit Game", systemImage: "rectangle.portrait.and.arrow.right")
                    }
                    .accessibilityIdentifier("settings.quit")
                    .alert("Quit the game?", isPresented: $confirmQuit) {
                        Button("Quit Game", role: .destructive) {
                            Engine.log("settings: Quit Game confirmed")
                            Engine.quit()
                        }
                        Button("Cancel", role: .cancel) {}
                    } message: {
                        Text("Saves are flushed before the app closes. Open it again to return to the select screen.")
                    }
                }
            }
            // Same gap above the first section and below the last one.
            .contentMargins(.vertical, 20, for: .scrollContent)
            .navigationTitle(Self.gameName)
            .toolbarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") {
                        Engine.log("settings: Done")
                        model.settingsClosed()
                    }
                    .accessibilityIdentifier("settings.run")   // not "Run": closing Settings no longer starts anything
                }
            }
        }
        // Fixed size: fitting the height to a Form collapses the sheet. Tune sheetHeight if there is a band under Quit Game or the last row is cut off.
        // 3D portal on: 860, the height that showed the title and Done with their normal top margin (930 was taller than the sheet,
        // which centres an oversized frame, so the top of the navigation bar was cut off). Off: 760.
        .frame(width: Self.sheetWidth, height: model.stereo ? Self.sheetHeight : Self.sheetHeight - 100)
        .preferredSurroundingsEffect(model.dimming.effect)
        .onAppear {
            Engine.log("settings: sheet appeared")
            model.settingsOpened()
        }
        .onDisappear {
            Engine.log("settings: sheet closed")
            model.settingsClosed()
        }
    }

    private static let sheetWidth: CGFloat = 560
    private static let sheetHeight: CGFloat = 860

    private static var gameName: String {
        (Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String)
            ?? (Bundle.main.object(forInfoDictionaryKey: "CFBundleName") as? String) ?? "Game"
    }
}
