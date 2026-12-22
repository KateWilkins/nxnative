"""Real Metal GPU regression tests for VisionStereoMirror's stereo_warp kernel.
Extracts the exact production MSL shader source from dm/ios/Sources/Vision/EngineBridge.swift,
compiles t_stereo_warp.m against Metal, and runs it on the Mac's GPU. No headset or game files."""
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

IOS = Path(__file__).resolve().parents[1]
BRIDGE = IOS / 'Sources/Vision/EngineBridge.swift'
HARNESS = IOS / 'tests/t_stereo_warp.m'


def extract_stereo_shaders(swift_text: str) -> str:
    m = re.search(r'(?:private\s+)?static\s+let\s+stereoShaders\s*=\s*"""\n(.*?)\n\s*"""', swift_text, re.S)
    if not m:
        raise AssertionError('Could not locate stereoShaders MSL block in EngineBridge.swift')
    return m.group(1)


class StereoWarpGPUTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('xcrun'), 'requires macOS Xcode toolchain with Metal')
    def test_stereo_warp_gpu_regression_cases(self):
        msl = extract_stereo_shaders(BRIDGE.read_text())
        with tempfile.TemporaryDirectory() as temporary:
            tmp = Path(temporary)
            shader_path = tmp / 'stereo_shaders.metal'
            shader_path.write_text(msl)
            exe = tmp / 't_stereo_warp'
            compiled = subprocess.run(
                ['xcrun', 'clang', '-fobjc-arc', '-O2', '-Wall', '-Wextra', '-Werror',
                 '-framework', 'Metal', '-framework', 'Foundation', str(HARNESS), '-o', str(exe)],
                capture_output=True, text=True,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            self.assertEqual(compiled.stderr, '', 'compiler warnings')
            ran = subprocess.run([str(exe), str(shader_path)], capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stdout + '\n' + ran.stderr)
            self.assertIn('0 failed', ran.stdout)


if __name__ == '__main__':
    unittest.main()
