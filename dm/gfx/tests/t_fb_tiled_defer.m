// The tiled-feedback barrier flag (g_fb_tiled_bar) across deferred render-target switches (DM_NVN_UNBIND_DEFER).
// A deferred switch ends the old target sequence like an immediate one, so a tiled barrier from the old targets must not
// carry over to the new ones. But a tiled barrier issued after the switch was recorded, before it lands, belongs to the new
// targets and must still apply to them. An empty unbind that is undone by rebinding the same targets keeps the flag.
//
// Each case is one top-level command buffer whose steps sit in a called sub-list: OP_END of a sub-list returns to its caller
// without landing a deferred switch (exec_drain_pending's sub_end). The top-level OP_END then lands it, and the flag is read
// afterwards, on the new targets. g_unb_n counts the deferred switches recorded, which shows each switch really was deferred.
// Self-contained: no fixture directory.
#include "../nvn/nvn_mtl.m"
void *front_metal_layer(void) { return NULL; }
module_t *module_of(const void *p) { (void)p; return NULL; }
module_t *g_mod; int g_nmod;
void svc_thread_dump(void) {}
uint64_t now_ns(void) { return bp_now(); }
static int checks, failed;
#define CHECK(c, label) do { checks++; if (!(c)) { failed++; fprintf(stderr, "FAIL: %s\n", label); } } while (0)

typedef struct { uint8_t p[4096]; size_t n; } chain;
static void emit(chain *c, unsigned op, const void *a, size_t n) {
    size_t size = (8 + n + 7) & ~7ull; if (c->n + size > sizeof c->p) abort();
    op_hdr h = {op, (uint32_t)size}; memcpy(c->p + c->n, &h, 8);
    if (n) memcpy(c->p + c->n + 8, a, n); c->n += size;
}
static void set_rt(chain *c, tex_t *t) { p_set_rt rt = {.n = 1}; rt.color[0] = t; emit(c, OP_SET_RT, &rt, sizeof rt); }
static void set_rt_empty(chain *c) { p_set_rt rt = {.n = 0}; emit(c, OP_SET_RT, &rt, sizeof rt); }
static void barrier(chain *c, int32_t bits) { emit(c, OP_BARRIER, &bits, sizeof bits); }
static void end_list(chain *c) { emit(c, OP_END, NULL, 0); }
static void call(chain *c, const chain *sub) { uint64_t ptr = (uint64_t)(uintptr_t)sub->p; emit(c, OP_CALL, &ptr, 8); }
enum { TILED = NVN_BARRIER_ORDER_FRAGMENTS_TILED_BIT | NVN_BARRIER_INVALIDATE_TEXTURE_BIT };

static void make_target(tex_t *t, uint64_t serial) {
    *t = (tex_t){.magic=MAGIC('T','E','X',0), .serial=serial};
    t->d = (nvn_texdesc){.target=NVN_TEXTURE_TARGET_2D, .format=NVN_FORMAT_RGBA8, .width=4, .height=4, .depth=1, .levels=1, .samples=1};
    MTLTextureDescriptor *d = tex_desc(t, 0); d.storageMode = MTLStorageModeShared;
    id<MTLTexture> texture = [g_dev newTextureWithDescriptor:d];
    CHECK(texture != nil, "render target created");
    res_add(texture); mtl_tex_init(t); serial_put(serial, texture);
}

// Fresh submission with an open pass on 'source' whose target sequence saw a tiled barrier (flag 1)
static void begin_on(tex_t *source) {
    state_reset(); memset(&R, 0, sizeof R); mtl_sub_begin();
    R.has_rt = 1; R.rt.n = 1; R.rt.color[0] = source;
    R.clear_c[0] = 1; R.cc[0] = MTLClearColorMake(0, 0, 0, 1);
    CHECK(rp_begin() != nil, "render pass opens on the source target");
    chain c = {0}; barrier(&c, TILED); end_list(&c);
    mtl_exec(c.p);
    CHECK(g_enc != nil && g_fb_tiled_bar == 1, "tiled barrier set while the pass on the source is open");
}
static void finish(void) { mtl_sub_commit(); mtl_drain(); CHECK(!mtl_last_commit_error(), "submission has no GPU error"); }

int main(void) { @autoreleasepool {
    alarm(120); setvbuf(stdout, NULL, _IONBF, 0); mtl_init();
    tex_t source, other; make_target(&source, 99801); make_target(&other, 99802);
    CHECK(unb_on(), "deferred target switches are on (DM_NVN_UNBIND_DEFER)");
    uint64_t n0;

    // (a) non-empty deferred switch, nothing in between: the old targets' tiled barrier must not leak onto the new targets
    begin_on(&source); n0 = g_unb_n;
    { chain sub = {0}, top = {0};
      set_rt(&sub, &other); end_list(&sub);
      call(&top, &sub); end_list(&top); mtl_exec(top.p); }
    CHECK(g_unb_n == n0 + 1, "(a) the switch to the other target was deferred");
    CHECK(!g_unb, "(a) the deferred switch landed at the end of the command buffer");
    CHECK(g_fb_tiled_bar == 0, "(a) non-empty deferred switch: the old targets' tiled barrier does not leak onto the new targets");
    finish();

    // (b) tiled barrier after the deferred switch was recorded, before it lands: it belongs to the new targets
    begin_on(&source); n0 = g_unb_n;
    { chain sub = {0}, top = {0};
      set_rt(&sub, &other);
      barrier(&sub, TILED); end_list(&sub);
      call(&top, &sub); end_list(&top); mtl_exec(top.p); }
    CHECK(g_unb_n == n0 + 1, "(b) the switch to the other target was deferred");
    CHECK(!g_unb, "(b) the deferred switch landed at the end of the command buffer");
    CHECK(g_fb_tiled_bar == 1, "(b) a tiled barrier issued before the deferred switch lands still applies to the new targets");
    finish();

    // (c) empty deferred unbind undone by rebinding the same target: the flag is kept
    begin_on(&source); n0 = g_unb_n;
    { chain sub = {0}, top = {0};
      set_rt_empty(&sub);
      set_rt(&sub, &source); end_list(&sub);
      call(&top, &sub); end_list(&top); mtl_exec(top.p); }
    CHECK(g_unb_n == n0 + 1, "(c) the empty unbind was deferred");
    CHECK(!g_unb, "(c) no deferred unbind is left at the end of the command buffer");
    CHECK(g_fb_tiled_bar == 1, "(c) empty deferred unbind undone by rebinding the same target keeps the tiled barrier");
    finish();

    printf("tiled barrier across deferred target switches: %d checks, %d failed\n", checks, failed);
    return failed != 0;
} }
