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
        src = (TESTS.parent / 'nvn' / 'nvn_mtl.m').read_text()
        self.assertIn('#include "nvn_sdepth_ring.h"', src)
        self.assertIn('if (![g_sdepth_ev waitUntilSignaledValue:', src)
        self.assertIn('if (![g_sdepth_cons_ev[k] waitUntilSignaledValue:', src)
        self.assertIn('stereo_color_copy_on_cb(', src)
        self.assertNotIn('stereo_fn((__bridge void *)dr.texture', src)
        self.assertIn('if (eff_hd) stereo_diag_draw(', src)


if __name__ == '__main__':
    unittest.main()
