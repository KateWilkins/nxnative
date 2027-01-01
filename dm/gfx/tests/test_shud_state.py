"""Flat HUD pre-HUD copy decision state (dm/gfx/nvn/nvn_shud_state.h): compiles t_shud_state.c with the host clang and runs its regression cases
(OoT, Odyssey, BotW clear-then-composite, clear paths, mid-pass split edges, resets). No GPU or game data."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TESTS = Path(__file__).resolve().parent
SRC = TESTS / 't_shud_state.c'


class ShudStateTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('clang') or shutil.which('cc'), 'requires a C compiler')
    def test_flat_hud_state_regression_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            exe = Path(temporary) / 't_shud_state'
            compiled = subprocess.run([shutil.which('clang') or 'cc', '-O1', '-Wall', '-Wextra', '-Werror', '-std=c11', str(SRC), '-o', str(exe)],
                                      capture_output=True, text=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            self.assertEqual(compiled.stderr, '', 'compiler warnings')
            ran = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
            self.assertIn('0 failed', ran.stdout)

    def test_present_2d_mode_source_rule(self):
        # 2D frames (no depth snapshot) pass no mask, and only a 3D frame that learned no HUD pass forgets the learned target
        src = (TESTS.parent / 'nvn' / 'nvn_stereo.m').read_text()   # the stereo/Flat HUD block moved out of nvn_mtl.m
        self.assertIn('if (dsnap && g_shud_began && g_shud_copied && g_shud_target_tex) {', src)
        self.assertIn('else if (dsnap) g_shud_learned = 0;', src)

    def test_clear_only_passes_do_not_enter_the_hud_pass_begin(self):
        src = (TESTS.parent / 'nvn' / 'nvn_mtl.m').read_text()
        self.assertIn('if (!clear_only) stereo_hud_pass_begin(pd, pre_depth);', src)
        self.assertNotIn('shud_pass_wrote', src)
        self.assertNotIn('g_shud_clear_inval', src)


if __name__ == '__main__':
    unittest.main()
