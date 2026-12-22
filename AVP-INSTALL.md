# Installing nxnative on Apple Vision Pro

nxnative turns a Switch or Switch 2 game you own into its own native Apple Vision Pro app. This fork of [seedds/nxnative](https://github.com/seedds/nxnative) adds the Vision Pro build: the game plays in a window you can curve, with an optional stereo 3D Portal. You build one app per game.

## Requirements

- An Apple silicon Mac on macOS 26.6 or later
- Xcode 27.0 or later (27.2 recommended) with both the iOS and visionOS platforms installed (Xcode > Settings > Components)
- Apple Vision Pro with an M2 chip or later, on visionOS 27 or later
- An Apple developer account added to Xcode. The app asks for the Increased Memory Limit capability, which bigger games need
- [Homebrew](https://brew.sh) and an arm64 build of Python 3.12 or later
- A Bluetooth game controller or PlayStation VR2 Sense controllers
- Free disk space of about twice the game's size plus 10 GB, and room for one more uncompressed copy for the first Xcode build
- Your own copy of the game, and its game files (see Game files)

## Game files

You need to supply your own game files, legally obtained from a copy you own. This repository contains none.

- **Switch games:** `.nsp`, `.xci`, `.nsz` or `.xcz` files, plus the `prod.keys` file from your own console. Any updates and DLC you want go in the same folder.
- **Switch 2 games:** one `.nup` file, or a game folder in the layout the [README](README.md#switch-2-games) describes. No `prod.keys` needed.
- Put each game in a folder of its own outside this repository, for example `~/Games/MarioWonder/`.
- Check your game in the [tested games table](dm/games/README.md#games) first. Most games there were tested on a Mac or iPhone, not on Vision Pro. A game that isn't in it gets a trial build that may not start.

## Build

Start from a checkout of this repository and run these in Terminal from its root.

1. Select Xcode and install the tools (once):

   ```
   sudo xcode-select -s /Applications/Xcode.app
   xcodebuild -downloadComponent MetalToolchain
   brew install xcodegen zstd glslang
   python3 -m pip install lz4 "capstone>=5,<6" fonttools nsz zbic "backports.zstd; python_version < '3.14'"
   ```

2. Prepare the game's Xcode project. For a Switch game, with your own paths:

   ```
   python3 scripts/build_ipa_from_nsp.py ~/Games/MarioWonder -k ~/keys/prod.keys --platform visionos --prepare-xcode
   ```

   For a Switch 2 game, give the `.nup` file or the folder and leave out `-k`:

   ```
   python3 scripts/build_ipa_from_nsp.py ~/Games/DonkeyKongBananza/DonkeyKongBananza.nup --platform visionos --prepare-xcode
   ```

   On an M2 Vision Pro, add `--gpu g14g`. The script prepares graphics pipelines for the M5 headset by default.

   The first build of a game takes 30 to 60 minutes. Later ones are much faster.

3. Open `NxNative.xcworkspace`, which the script creates beside the game's folder (in `~/Games/` for the examples above).
4. In the project's **Signing & Capabilities** tab, select the **DmVision** target, turn on **Automatically manage signing** and choose your team. If Xcode says the bundle identifier is unavailable, enter one of your own.

## Install on Apple Vision Pro

1. On the headset, turn on Developer Mode in **Settings > Privacy & Security**, and pair it with Xcode if you haven't already.
2. In Xcode, pick the scheme named after your game and its title ID, and your Vision Pro as the run destination.
3. Press **Run**. Xcode signs the app and installs it. The installed app holds the game's files and runs without the Mac.

Repeat from step 2 of Build for each game. Every game is its own app with its own saves.

## Controls and known issues

- Pair your controller with the headset before you start the game. Looking and pinching, or touching the window, works as the game's touchscreen.
- The tray on the left edge of the window holds Play/Pause, 3D Enable, Screenshot and Settings. Settings has room dimming, the curved screen and the 3D Portal, which has a depth slider and a **Keep HUD in 2D** switch.
- Turn the curved screen off if you want the lowest latency.
- The window's size when the game starts sets its resolution for that session. Resizing later only scales the picture.
- The game plays in a window. There is no VR view.
- Results vary from game to game. Report Vision Pro problems on this fork, not upstream.
