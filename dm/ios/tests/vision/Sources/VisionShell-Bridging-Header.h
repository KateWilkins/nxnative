// The harness exposes only the visionOS front's interface to Swift, as the app's bridging header does for those sources.
#import "vision_front.h"
// VisionMirrorTests reads the colour-ring tokens the stub released (VisionShellFront.m).
extern uint64_t g_shell_released_color[4096];
extern int g_shell_released_color_n;
