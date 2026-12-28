"""visionOS Vulkan shader libraries: vk_shaders.py --xros, and the visionOS Vulkan flow in build_ipa_from_nsp.py."""
import importlib.util
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
for folder in ('scripts', 'dm/games', 'dm/tools', 'dm/ios/tools', 'dm/gfx/tools'):
    sys.path.insert(0, str(REPO / folder))
import build_ipa_from_nsp as build

VK = REPO / 'dm/gfx/tools/vk_shaders.py'


def load_vk():
    spec = importlib.util.spec_from_file_location('vk_shaders_under_test', VK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeRun:
    """Stands in for subprocess.run inside vk_shaders.metallib: records commands and writes the output file."""
    def __init__(self):
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        out = Path(kw.get('cwd') or '.') / cmd[cmd.index('-o') + 1] if '-o' in cmd else None
        if out is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b'fake')
        class R: returncode = 0; stdout = ''; stderr = ''
        return R()


class VkShadersXrosTests(unittest.TestCase):
    def run_main(self, *args):
        vk = load_vk()
        fake = FakeRun()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src = tmp / 'a.spv'
            src.write_bytes(b'\x03\x02\x23\x07')
            def module_entries(source, t, tess_points=(), has_geom=False):
                m = Path(t) / 'k.metal'
                m.write_text('kernel void k() {}')
                return [(source[0], '', ('k', 'comp:1,1,1', [], [str(m)], source[1]))]
            argv = ['vk_shaders.py', str(src), str(tmp / 'mac'), *[str(tmp / a) if a in ('ios', 'xros') else a for a in args]]
            with patch.object(vk, 'spirv_sources', lambda roots: iter([('k', '/a.spv', b'\x03\x02\x23\x07')])), \
                 patch.object(vk, 'shader_words', lambda source: []), \
                 patch.object(vk, 'shader_entries', lambda words: []), \
                 patch.object(vk, 'module_entries', module_entries), \
                 patch.object(vk.subprocess, 'run', fake), \
                 patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()):
                vk.main()
            compiles = [c for c in fake.calls if 'metal' in c and '-c' in c]
            links = [c for c in fake.calls if 'metallib' in c and 'metal' not in c]
            outputs = {p.relative_to(tmp).as_posix(): p.read_text() if p.suffix == '.tsv' else None for p in tmp.rglob('*') if p.is_file()}
        return compiles, links, outputs

    def by_sdk(self, compiles):
        return {c[c.index('-sdk') + 1]: c for c in compiles}

    def test_without_xros_only_mac_and_ios_are_compiled(self):
        compiles, links, outputs = self.run_main('--ios', 'ios')
        self.assertEqual(sorted(self.by_sdk(compiles)), ['iphoneos', 'macosx'])
        self.assertNotIn('xros/vk/vk_shaders.metallib', outputs)
        self.assertIn('mac/vk/vk_shaders.metallib', outputs)
        self.assertIn('ios/vk/vk_shaders.metallib', outputs)

    def test_xros_compiles_for_the_visionos_target(self):
        compiles, links, outputs = self.run_main('--ios', 'ios', '--xros', 'xros')
        sdk = self.by_sdk(compiles)
        self.assertEqual(sorted(sdk), ['iphoneos', 'macosx', 'xros'])
        x = sdk['xros']
        self.assertEqual(x[:4], ['xcrun', '-sdk', 'xros', 'metal'])
        self.assertIn('-target', x)
        self.assertEqual(x[x.index('-target') + 1], 'air64-apple-xros27.0')
        for flag in ('-fpreserve-invariance', '-fwrapv', '-fmetal-math-mode=relaxed'):
            self.assertIn(flag, x)
        self.assertTrue(any(c[c.index('-sdk') + 1] == 'xros' for c in links))
        self.assertIn('xros/vk/vk_shaders.metallib', outputs)
        self.assertIn('xros/vk/vk_shaders.tsv', outputs)
        self.assertEqual(outputs['xros/vk/vk_shaders.tsv'], outputs['mac/vk/vk_shaders.tsv'])

    def test_xros_leaves_mac_and_ios_commands_unchanged(self):
        base, _, base_out = self.run_main('--ios', 'ios')
        withx, _, with_out = self.run_main('--ios', 'ios', '--xros', 'xros')
        strip = lambda calls, sdk: [[a for a in c] for c in calls if c[c.index('-sdk') + 1] == sdk]
        for sdk in ('macosx', 'iphoneos'):
            a = [Path(x).name for c in strip(base, sdk) for x in c]
            b = [Path(x).name for c in strip(withx, sdk) for x in c]
            self.assertEqual(a, b, sdk)
        self.assertEqual(base_out['mac/vk/vk_shaders.tsv'], with_out['mac/vk/vk_shaders.tsv'])
        self.assertEqual(base_out['ios/vk/vk_shaders.tsv'], with_out['ios/vk/vk_shaders.tsv'])

    def test_xros_before_ios_is_parsed_too(self):
        compiles, _, outputs = self.run_main('--xros', 'xros', '--ios', 'ios')
        self.assertEqual(sorted(self.by_sdk(compiles)), ['iphoneos', 'macosx', 'xros'])
        self.assertIn('xros/vk/vk_shaders.metallib', outputs)


class BuildVisionVulkanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.sh = Path(self.tmp.name) / 'shader'
        self.logs = Path(self.tmp.name) / 'logs'
        self.logs.mkdir()
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def fake_run(self, cmd, log, env=None, **kw):
        cmd = [str(c) for c in cmd]
        self.calls.append(cmd)
        if '--xros' in cmd:
            d = Path(cmd[cmd.index('--xros') + 1]) / 'vk'
        else:
            d = None
        if d is not None:
            d.mkdir(parents=True, exist_ok=True)
            (d / 'vk_shaders.metallib').write_bytes(b'xros')
            (d / 'vk_shaders.tsv').write_text('t\n')
        Path(log).write_text('xros: 3083 shaders\n')
        return 0

    def build_xros(self, roots=('romfs',)):
        with patch.object(build, 'run', self.fake_run), redirect_stdout(io.StringIO()):
            build.build_vk_xros_shaders(sys.executable, REPO, list(roots), self.sh, {'WORK': self.tmp.name}, self.logs)

    def test_builds_xros_library_and_stamp_without_touching_mac_or_ios(self):
        (self.sh / 'vk').mkdir(parents=True)
        (self.sh / 'vk' / 'vk_shaders.metallib').write_bytes(b'mac')
        (self.sh / 'ios' / 'vk').mkdir(parents=True)
        (self.sh / 'ios' / 'vk' / 'vk_shaders.metallib').write_bytes(b'ios')
        self.build_xros()
        self.assertEqual(len(self.calls), 1)
        cmd = self.calls[0]
        self.assertIn('--xros', cmd)
        self.assertEqual(Path(cmd[cmd.index('--xros') + 1]), self.sh / 'xros')
        self.assertNotIn('--ios', cmd)
        self.assertNotIn(str(self.sh), cmd[:-3])
        self.assertTrue((self.sh / 'xros' / 'vk' / 'vk_shaders.metallib').is_file())
        self.assertTrue((self.sh / 'xros' / 'vk.key').is_file())
        self.assertEqual((self.sh / 'vk' / 'vk_shaders.metallib').read_bytes(), b'mac')
        self.assertEqual((self.sh / 'ios' / 'vk' / 'vk_shaders.metallib').read_bytes(), b'ios')

    def test_unchanged_inputs_reuse_the_library(self):
        self.build_xros()
        self.build_xros()
        self.assertEqual(len(self.calls), 1)

    def test_changed_capture_inputs_rebuild(self):
        self.build_xros(['romfs'])
        self.build_xros(['romfs', 'vk_capture'])
        self.assertEqual(len(self.calls), 2)

    def test_changed_xros_sdk_or_target_rebuilds(self):
        self.build_xros()
        real = build.fingerprint
        def sdk_bumped(*items, env=None):
            return real(*items, ('sdk-bump', 1), env=env) if any(isinstance(i, tuple) and i[0] == 'tool' and 'xros' in i[1] for i in items) else real(*items, env=env)
        with patch.object(build, 'fingerprint', sdk_bumped):
            self.build_xros()
        self.assertEqual(len(self.calls), 2)
        with patch.object(build, 'XROS_VK_TARGET', 'air64-apple-xros28.0'):
            self.build_xros()
        self.assertEqual(len(self.calls), 3)

    def test_key_includes_xros_sdk_target_and_tool(self):
        seen = []
        real = build.fingerprint
        def spy(*items, env=None):
            seen.extend(items)
            return real(*items, env=env)
        with patch.object(build, 'fingerprint', spy):
            self.build_xros()
        self.assertIn(('target', 'air64-apple-xros27.0'), seen)
        self.assertTrue(any(isinstance(i, tuple) and i[0] == 'tool' and i[1] == ['xcrun', '-sdk', 'xros', '--show-sdk-build-version'] for i in seen))
        self.assertTrue(any(isinstance(i, tuple) and i[0] == 'files' and any(str(f).endswith('dm/gfx/tools/vk_shaders.py') for f in i[1]) for i in seen))

    def test_missing_output_fails(self):
        def nothing(cmd, log, env=None, **kw):
            Path(log).write_text('')
            return 0
        with patch.object(build, 'run', nothing), redirect_stdout(io.StringIO()):
            with self.assertRaises(build.BuildError):
                build.build_vk_xros_shaders(sys.executable, REPO, ['romfs'], self.sh, {'WORK': self.tmp.name}, self.logs)
        self.assertFalse((self.sh / 'xros' / 'vk.key').exists())

    def retarget(self, gfx):
        calls = []
        def fake(cmd, log, env=None, **kw):
            calls.append([str(c) for c in cmd])
            return 0
        with patch.object(build, 'run', fake), redirect_stdout(io.StringIO()):
            out = build.retarget_xros(sys.executable, REPO, self.sh, gfx, False, {}, self.logs)
        return out, calls

    def test_retarget_returns_xros_for_a_built_vulkan_library(self):
        self.build_xros()
        out, calls = self.retarget('vulkan')
        self.assertEqual(out, self.sh / 'xros')
        self.assertEqual(calls, [])

    def test_retarget_still_runs_xros_shaders_without_a_vulkan_xros_library(self):
        out, calls = self.retarget('vulkan')
        self.assertEqual(len(calls), 1)
        self.assertTrue(calls[0][1].endswith('xros_shaders.py'))

    def test_retarget_nvn_is_unchanged_even_with_a_vulkan_xros_library(self):
        self.build_xros()
        out, calls = self.retarget('nvn')
        self.assertTrue(calls)
        self.assertTrue(all(c[1].endswith('xros_shaders.py') for c in calls))

    def test_only_visionos_vulkan_builds_call_the_xros_build(self):
        src = (REPO / 'scripts/build_ipa_from_nsp.py').read_text()
        self.assertEqual(src.count('            build_vk_xros_shaders(py'), 1)
        i = src.index('            build_vk_xros_shaders(py')
        self.assertIn("if platform == 'visionos' and not mac:", src[i - 80:i])


if __name__ == '__main__':
    unittest.main()
