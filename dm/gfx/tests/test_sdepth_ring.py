"""Consumer-to-producer ring-slot synchronization state (dm/gfx/nvn/nvn_sdepth_ring.h):
compiles t_sdepth_ring.c with host clang and runs its regression cases (normal wrap, busy consumer,
producer timeout refusing allocator reset, dropped pending frames, FrameGen dual-owner retain/release,
stale/double-release safety), plus verifies nvn_mtl.m checks waitUntilSignaledValue: return values
and copies dr.texture into the synced stereo color ring before [dr present]. No GPU or game data."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
SRC = TESTS / 't_sdepth_ring.c'


class SdepthRingTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('clang') or shutil.which('cc'), 'requires a C compiler')
    def test_sdepth_ring_regression_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            exe = Path(temporary) / 't_sdepth_ring'
            compiled = subprocess.run(
                [shutil.which('clang') or 'cc', '-O1', '-Wall', '-Wextra', '-Werror', '-std=c11', str(SRC), '-o', str(exe)],
                capture_output=True, text=True,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            self.assertEqual(compiled.stderr, '', 'compiler warnings')
            ran = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
            self.assertIn('0 failed', ran.stdout)

    def test_nvn_mtl_checks_wait_return_and_copies_color_before_present(self):
        nvn = TESTS.parent / 'nvn'   # upstream split nvn_mtl.m: stereo code is nvn_stereo.m, the present hand-off nvn_present.m, draw call sites nvn_compute_copy.inc
        src = ''.join((nvn / n).read_text() for n in ('nvn_stereo.m', 'nvn_present.m', 'nvn_compute_copy.inc'))
        self.assertIn('#include "nvn_sdepth_ring.h"', src)
        self.assertIn('if (![g_sdepth_ev waitUntilSignaledValue:', src)
        self.assertIn('if (![g_sdepth_cons_ev[k] waitUntilSignaledValue:', src)
        self.assertIn('stereo_color_copy_on_cb(', src)
        self.assertNotIn('stereo_fn((__bridge void *)dr.texture', src)
        self.assertIn('if (eff_hd) stereo_diag_draw(', src)


    def test_nvn_mtl_stereo_direct_skips_hidden_present_and_preserves_pacing(self):
        nvn = TESTS.parent / 'nvn'   # upstream split nvn_mtl.m: stereo code is nvn_stereo.m, the present hand-off nvn_present.m, draw call sites nvn_compute_copy.inc
        src = ''.join((nvn / n).read_text() for n in ('nvn_stereo.m', 'nvn_present.m', 'nvn_compute_copy.inc'))
        self.assertIn('stereo_color_acquire(', src)
        self.assertIn('MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget', src)
        self.assertIn('id<MTLTexture> present_dst = stereo_direct ? scolor : dr.texture;', src)
        self.assertIn('if (!stereo_direct)', src)
        self.assertIn('if (dr) [q waitForDrawable:dr];', src)
        self.assertIn('if (dr) [q signalDrawable:dr];', src)
        self.assertIn('if (stereo_direct && !fg_owing_now)', src)
        self.assertIn('pres_seen(ticket, tt);', src)

    @unittest.skipUnless(shutil.which('xcrun'), 'requires macOS Xcode Metal toolchain')
    def test_stereo_direct_gpu_color_equivalence_and_sync(self):
        gpu_src = TESTS / 't_stereo_direct_color.m'
        with tempfile.TemporaryDirectory() as temporary:
            exe = Path(temporary) / 't_stereo_direct_color'
            compiled = subprocess.run(
                ['xcrun', 'clang', '-fobjc-arc', '-O2', '-Wall', '-Wextra', '-Werror',
                 '-framework', 'Metal', '-framework', 'Foundation',
                 f'-I{TESTS.parent / "nvn"}', str(gpu_src), '-o', str(exe)],
                capture_output=True, text=True,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            self.assertEqual(compiled.stderr, '', 'compiler warnings')
            ran = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
            self.assertIn('0 failed', ran.stdout)

if __name__ == '__main__':
    unittest.main()
