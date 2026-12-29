// Optional copy of a frame that has just been presented (nvn_mtl.m present_now). The visionOS curved window samples it onto a RealityKit mesh.
// Mac and iOS never call dm_present_mirror_set, so their present path does not call the hook. texture is the presented id<MTLTexture>, valid only for
// the call unless the hook retains it. present_now draws the frame on a Metal 4 queue the hook's own queue does not follow: event is an
// id<MTLSharedEvent> that queue signals with value once the frame is drawn, and the hook's GPU work must wait for it before reading texture.
// NULL clears the hook. The setter and the call live in nvn_mtl.m; this header is the contract.
#pragma once
#include <stdint.h>

typedef void (*dm_present_mirror_fn)(void *texture, void *event, uint64_t value);
void dm_present_mirror_set(dm_present_mirror_fn fn);

// Optional observer of each present (nvn_mtl.m present_now, once per present, on the present thread). The visionOS front counts presents with it for its
// frame-rate counter, so the count needs no timer. NULL clears it. Mac and iOS never call dm_present_observer_set, so their present path only tests a NULL pointer.
typedef void (*dm_present_observer_fn)(void);
void dm_present_observer_set(dm_present_observer_fn fn);

// Optional 3D portal stereo hook (visionOS only). When enabled via dm_stereo_set(1), nvn_mtl.m picks the frame's main scene
// depth texture generically, snapshots it on the main GPU queue before the next frame overwrites it, and passes it alongside the
// presented color texture to the stereo hook in present_now. depth is NULL on 2D frames (title/menus).
typedef struct {
    void *depth_texture;    // id<MTLTexture> snapshot of main scene depth (valid only for the call unless retained)
    void *depth_event;      // id<MTLSharedEvent> signaled when depth_texture copy finishes (NULL if none)
    uint64_t depth_value;   // shared event value for depth_event
    int reversed_z;         // 1 if reversed-Z (near=1, far=0), 0 if forward-Z (near=0, far=1)
    void *hud_mask;         // id<MTLTexture> R8Unorm mask of the flat 2D HUD pixels (same ring slot and event as the depth snapshot); NULL if none
    uint64_t depth_token;   // consumer-sync release token for the depth/HUD ring slot (0 if none; release once via dm_stereo_release_depth)
    uint64_t color_token;   // consumer-sync release token for the stereo color ring slot (0 if none; release once via dm_stereo_release_color)
    int depth_external;     // 1 when this frame was presented by an external producer (Vulkan), 0 for NVN frames
} dm_stereo_depth_info;

typedef void (*dm_present_stereo_fn)(void *color_texture, void *color_event, uint64_t color_value, const dm_stereo_depth_info *depth);
void dm_present_stereo_set(dm_present_stereo_fn fn);
void dm_stereo_set(int on);
void dm_stereo_hud_set(int on);   // flat 2D HUD in the 3D portal (Settings "Flat HUD", default off); off skips the HUD copies and frees their textures
void dm_stereo_release_depth(uint64_t token);
void dm_stereo_release_color(uint64_t token);
