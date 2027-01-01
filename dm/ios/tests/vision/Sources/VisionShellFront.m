// A stub of the visionOS front (vision_front.h) for the simulator harness. In place of the game it draws a test picture into a CAMetalLayer at 60 Hz,
// copies each frame into the stereo colour ring for the curved mesh when the stereo consumer is on, and counts the pause calls the model makes.
// It presents the way nvn_mtl.m present_now does on the headset: a 2560x1440 BGRA8Unorm drawable, a shared event signalled after the frame's GPU
// work, and the mirror called straight after the commit with that event, before the frame is drawn.
// The counts are on screen and in the "guest.state" accessibility label, which the UI test reads.
#import <UIKit/UIKit.h>
#import <QuartzCore/CAMetalLayer.h>
#import <Metal/Metal.h>
#import "vision_front.h"

void vision_present_stereo(void *texture, void *event, uint64_t value, void *depth_texture, void *depth_event, uint64_t depth_value, int reversed_z, void *hud_mask, uint64_t depth_token, uint64_t color_token, int depth_external);   // EngineBridge.swift
long vision_mirror_copied(void);   // EngineBridge.swift

static int g_pauses, g_resumes, g_paused, g_mirror, g_touches;
static CAMetalLayer *g_layer;
static UIView *g_game;
static UILabel *g_state;

// Every engine call is also appended to Documents/shell.log, which a test run can read back (simctl get_app_container ... data).
static void shell_log(NSString *line) {
    NSLog(@"shell: %@", line);
    static NSFileHandle *file;
    if (!file) {
        NSString *path = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject stringByAppendingPathComponent:@"shell.log"];
        [NSFileManager.defaultManager createFileAtPath:path contents:nil attributes:nil];
        file = [NSFileHandle fileHandleForWritingAtPath:path];
    }
    [file writeData:[[NSString stringWithFormat:@"%.3f %@\n", CACurrentMediaTime(), line] dataUsingEncoding:NSUTF8StringEncoding]];
}

static void state_refresh(void) {
    g_state.text = [NSString stringWithFormat:@"%@ · pauses %d · resumes %d · touches %d%@", g_paused ? @"paused" : @"running", g_pauses, g_resumes, g_touches,
                    g_mirror ? [NSString stringWithFormat:@" · curved · mirrored %ld", vision_mirror_copied()] : @""];
    g_state.accessibilityLabel = g_state.text;
}

@interface ShellGameView : UIView
@end
@implementation ShellGameView
+ (Class)layerClass { return CAMetalLayer.class; }
- (void)touchesBegan:(NSSet<UITouch *> *)t withEvent:(UIEvent *)e { (void)t; (void)e; g_touches++; shell_log(@"flat touch"); state_refresh(); }
@end

@interface ShellVC : UIViewController
@end
@implementation ShellVC {
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    id<MTLTexture> _art;
    id<MTLSharedEvent> _presented;
    uint64_t _presents;
    CADisplayLink *_link;
    NSUInteger _frame;
}
- (void)viewDidLoad {
    [super viewDidLoad];
    self.view.backgroundColor = UIColor.blackColor;
    _device = MTLCreateSystemDefaultDevice();
    _queue = [_device newCommandQueue];
    ShellGameView *game = [[ShellGameView alloc] initWithFrame:self.view.bounds];
    game.autoresizingMask = UIViewAutoresizingFlexibleWidth | UIViewAutoresizingFlexibleHeight;
    g_layer = (CAMetalLayer *)game.layer;
    g_layer.device = _device;
    g_layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
    g_layer.framebufferOnly = NO;
    g_layer.drawableSize = CGSizeMake(2560, 1440);   // locked at the window's pixel size, as vision_lock_drawable does for the game on the headset
    _presented = [_device newSharedEvent];
    [self.view addSubview:game];
    g_game = game;
    g_state = [[UILabel alloc] initWithFrame:CGRectMake(24, 24, 900, 44)];
    g_state.font = [UIFont monospacedSystemFontOfSize:22 weight:UIFontWeightSemibold];
    g_state.textColor = UIColor.whiteColor;
    g_state.accessibilityIdentifier = @"guest.state";
    [self.view addSubview:g_state];
    state_refresh();
}
- (void)viewDidAppear:(BOOL)animated {
    [super viewDidAppear:animated];
    if (_link) return;
    _link = [self.view.window.windowScene displayLinkWithTarget:self selector:@selector(tick:)];
    [_link addToRunLoop:NSRunLoop.mainRunLoop forMode:NSRunLoopCommonModes];
    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(0.5 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
        [NSNotificationCenter.defaultCenter postNotificationName:@"dm.vision.play" object:nil];
        [NSNotificationCenter.defaultCenter postNotificationName:@"dm.vision.picture" object:nil userInfo:@{@"w": @1280, @"h": @720}];
    });
}
// The test picture: a grid, a frame counter and the guest state, so a still frame shows the pause and the curved copy shows the same picture.
- (void)paint {
    const int w = 2560, h = 1440;
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(NULL, w, h, 8, w * 4, cs, (CGBitmapInfo)kCGImageAlphaPremultipliedFirst | kCGBitmapByteOrder32Little);
    CGColorSpaceRelease(cs);
    CGContextScaleCTM(ctx, 2, 2);   // drawn in 1280x720 units
    CGContextSetRGBFillColor(ctx, 0.05, 0.12, 0.25, 1); CGContextFillRect(ctx, CGRectMake(0, 0, 1280, 720));
    CGContextSetRGBStrokeColor(ctx, 0.3, 0.6, 1, 1); CGContextSetLineWidth(ctx, 2);
    for (int x = 0; x <= 1280; x += 80) { CGContextMoveToPoint(ctx, x, 0); CGContextAddLineToPoint(ctx, x, 720); }
    for (int y = 0; y <= 720; y += 80) { CGContextMoveToPoint(ctx, 0, y); CGContextAddLineToPoint(ctx, 1280, y); }
    CGContextStrokePath(ctx);
    CGFloat sweep = (CGFloat)(_frame % 240) / 240.0 * 1280;
    CGContextSetRGBFillColor(ctx, 1, 0.55, 0.1, 1); CGContextFillRect(ctx, CGRectMake(sweep, 300, 120, 120));
    UIGraphicsPushContext(ctx);
    CGContextTranslateCTM(ctx, 0, 720); CGContextScaleCTM(ctx, 1, -1);
    NSString *title = [NSString stringWithFormat:@"nxnative stub engine · frame %lu", (unsigned long)_frame];
    [title drawAtPoint:CGPointMake(40, 560) withAttributes:@{NSFontAttributeName: [UIFont boldSystemFontOfSize:48], NSForegroundColorAttributeName: UIColor.whiteColor}];
    UIGraphicsPopContext();
    if (!_art) {
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:w height:h mipmapped:NO];
        _art = [_device newTextureWithDescriptor:d];
    }
    [_art replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:CGBitmapContextGetData(ctx) bytesPerRow:w * 4];
    CGContextRelease(ctx);
}
- (void)tick:(CADisplayLink *)link {
    (void)link;
    if (!g_paused) _frame++;   // a paused guest presents its last frame again
    if (!_art || _frame % 4 == 0) [self paint];
    id<CAMetalDrawable> drawable = [g_layer nextDrawable];
    if (!drawable) return;
    id<MTLCommandBuffer> cb = [_queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromTexture:_art toTexture:drawable.texture];
    [blit endEncoding];
    id<MTLTexture> presented = drawable.texture;
    uint64_t n = ++_presents;
    [cb encodeSignalEvent:_presented value:n];
    [cb presentDrawable:drawable];
    [cb commit];
    if (g_mirror) {
        // Like present_now's stereo-direct path on the headset: render the frame into a texture of our own (a fresh one each frame, so a
        // frame the curved screen has not copied yet is never drawn over) and hand it to the stereo hook straight after the commit.
        MTLTextureDescriptor *kd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:presented.pixelFormat width:presented.width height:presented.height mipmapped:NO];
        kd.usage = MTLTextureUsageShaderRead;
        kd.storageMode = MTLStorageModePrivate;
        id<MTLTexture> kept = [_device newTextureWithDescriptor:kd];
        id<MTLCommandBuffer> kc = [_queue commandBuffer];
        [kc encodeWaitForEvent:_presented value:n];
        id<MTLBlitCommandEncoder> kb = [kc blitCommandEncoder];
        [kb copyFromTexture:presented toTexture:kept];
        [kb endEncoding];
        [kc commit];
        [kc waitUntilCompleted];
        vision_present_stereo((__bridge void *)kept, NULL, 0, NULL, NULL, 0, 0, NULL, 0, 0, 0);
    }
    if (g_mirror && n % 30 == 0) state_refresh();
}
@end

// UI tests launch with --reset-settings so a run that stopped half way (curve left on) cannot change the next run's starting state.
int front_player_prepare(void) {
    if ([NSProcessInfo.processInfo.arguments containsObject:@"--reset-settings"])
        for (NSString *key in @[@"vision.dimming", @"vision.curved", @"vision.curveAmount"]) [NSUserDefaults.standardUserDefaults removeObjectForKey:key];
    return 1;
}
UIViewController *vision_root_controller(void) { return [ShellVC new]; }
void vision_focus(int ev) { shell_log([NSString stringWithFormat:@"focus %d", ev]); }
void vision_set_scene_id(const char *ident) { (void)ident; }
void vision_lock_drawable(void) {}
void vision_present_mode_set(int mode) {
    shell_log([NSString stringWithFormat:@"present mode %d", mode]);
    g_mirror = (mode == VISION_PRESENT_CURVED);
    state_refresh();
}
void vision_stereo_hud_set(int on) { shell_log([NSString stringWithFormat:@"stereo hud %d", on]); }
void vision_stereo_release_depth(uint64_t token) { (void)token; }
// Colour-ring tokens released so far, for VisionMirrorTests (the curved screen must release every slot exactly once).
uint64_t g_shell_released_color[4096];
int g_shell_released_color_n;
void vision_stereo_release_color(uint64_t token) {
    if (g_shell_released_color_n < 4096) g_shell_released_color[g_shell_released_color_n++] = token;
}
void vision_picture_hidden(int hidden) {
    g_game.alpha = hidden ? 0 : 1;
    g_game.superview.backgroundColor = hidden ? UIColor.clearColor : UIColor.blackColor;
}
int vision_controller_connected(void) { return 0; }
int vision_frame_desc(int *w, int *h, int *hdr) {
    if (!g_layer) return 0;
    if (w) *w = (int)g_layer.drawableSize.width;
    if (h) *h = (int)g_layer.drawableSize.height;
    if (hdr) *hdr = 0;
    return 1;
}
void vision_touch_replace(const uint32_t *ids, const float *x, const float *y, int n) { (void)ids; (void)x; (void)y; if (n > 0) g_touches++; state_refresh(); }
void vision_log(const char *line) { shell_log(@(line)); }
void front_ios_quit(void) { shell_log(@"quit"); }   // Settings' Quit Game; the harness does not exit
int vision_fps_state(int *fps) { if (fps) *fps = -1; return 0; }   // the harness has no counter
void vision_settings_open(int on) { shell_log(on ? @"settings open" : @"settings closed"); }
void vision_pause(int on) {
    shell_log(on ? @"pause" : @"resume");
    if (on) g_pauses++; else g_resumes++;
    g_paused = on;
    state_refresh();
}
