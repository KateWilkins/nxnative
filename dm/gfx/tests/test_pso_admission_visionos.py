"""The host's Metal 4 archive admission check (arch_os_match in dm/gfx/nvn/nvn_arch_file.m) must accept the visionOS pipeline archives the offline
prewarm bundles. metal-tt -xros-version-min writes LC_BUILD_VERSION platform 11 (PLATFORM_VISIONOS) and minos <major>.0 into them. visionOS defines
TARGET_OS_IPHONE, so a check that picks its platform with TARGET_OS_IPHONE expects PLATFORM_IOS and rejects every bundled visionOS archive: upstream
783a8ad20 (merged in 9056707c7) did that, and Ocarina of Time on visionOS 27.3.1 logged "archive admission: 0 files ... (42 incompatible with this OS)".

The check is compiled from the repository's own source for the visionOS simulator and run there, and preprocessed for the visionOS device, so the
platform macros are the ones the headset build sees. The visionOS simulator is split from the device as the iOS simulator is: it expects
PLATFORM_VISIONOSSIMULATOR (12), the platform its own archives carry, and refuses the device's platform 11. iOS and macOS builds are checked to keep
their own platforms."""
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[3]
SOURCE = REPO / 'dm/gfx/nvn/nvn_arch_file.m'   # arch_os_match moved here when upstream split nvn_mtl.m
PREFERRED_SIM = '013260AE-8B77-40C8-83B8-301C37261F3F'

HARNESS = r'''
#import <Foundation/Foundation.h>
#include <TargetConditionals.h>
#include <mach-o/loader.h>
#include <stdint.h>
#include <stdio.h>
@ARCH_OS_MATCH@
static uint32_t pack(long a, long b, long c) { return ((uint32_t)a << 16) | ((uint32_t)b << 8) | (uint32_t)c; }
int main(void) { @autoreleasepool {
    NSOperatingSystemVersion os = NSProcessInfo.processInfo.operatingSystemVersion;
    printf("os %ld.%ld.%ld vision %d simulator %d iphone %d\n", (long)os.majorVersion, (long)os.minorVersion, (long)os.patchVersion, TARGET_OS_VISION, TARGET_OS_SIMULATOR, TARGET_OS_IPHONE);
    printf("visionos-27.0 %d\n", arch_os_match(PLATFORM_VISIONOS, pack(os.majorVersion, 0, 0)));
    printf("visionos-exact %d\n", arch_os_match(PLATFORM_VISIONOS, pack(os.majorVersion, os.minorVersion, os.patchVersion)));
    printf("visionos-older-major %d\n", arch_os_match(PLATFORM_VISIONOS, pack(os.majorVersion - 1, 0, 0)));
    printf("visionos-newer-major %d\n", arch_os_match(PLATFORM_VISIONOS, pack(os.majorVersion + 1, 0, 0)));
    printf("visionos-newer-minor %d\n", arch_os_match(PLATFORM_VISIONOS, pack(os.majorVersion, os.minorVersion + 1, 0)));
    printf("visionos-newer-patch %d\n", arch_os_match(PLATFORM_VISIONOS, pack(os.majorVersion, os.minorVersion, os.patchVersion + 1)));
    printf("xrsim-27.0 %d\n", arch_os_match(PLATFORM_VISIONOSSIMULATOR, pack(os.majorVersion, 0, 0)));
    printf("xrsim-exact %d\n", arch_os_match(PLATFORM_VISIONOSSIMULATOR, pack(os.majorVersion, os.minorVersion, os.patchVersion)));
    printf("xrsim-older-major %d\n", arch_os_match(PLATFORM_VISIONOSSIMULATOR, pack(os.majorVersion - 1, 0, 0)));
    printf("xrsim-newer-major %d\n", arch_os_match(PLATFORM_VISIONOSSIMULATOR, pack(os.majorVersion + 1, 0, 0)));
    printf("xrsim-newer-minor %d\n", arch_os_match(PLATFORM_VISIONOSSIMULATOR, pack(os.majorVersion, os.minorVersion + 1, 0)));
    printf("xrsim-newer-patch %d\n", arch_os_match(PLATFORM_VISIONOSSIMULATOR, pack(os.majorVersion, os.minorVersion, os.patchVersion + 1)));
    printf("ios-27.0 %d\n", arch_os_match(PLATFORM_IOS, pack(os.majorVersion, 0, 0)));
    printf("macos-27.0 %d\n", arch_os_match(PLATFORM_MACOS, pack(os.majorVersion, 0, 0)));
    printf("macos-exact %d\n", arch_os_match(PLATFORM_MACOS, pack(os.majorVersion, os.minorVersion, os.patchVersion)));
    printf("macos-newer-minor %d\n", arch_os_match(PLATFORM_MACOS, pack(os.majorVersion, os.minorVersion + 1, 0)));
    printf("macos-newer-patch %d\n", arch_os_match(PLATFORM_MACOS, pack(os.majorVersion, os.minorVersion, os.patchVersion + 1)));
    printf("no-build-version %d\n", arch_os_match(0, 0));
} return 0; }
'''
ERROR_HARNESS = r'''
#import <Foundation/Foundation.h>
#include <TargetConditionals.h>
#include <mach-o/loader.h>
#include <stdint.h>
#include <stdio.h>
@ARCH_READS@
@ARCH_OS_ERROR@
static void show(const char *label, uint32_t plat) {
    arch_reads rd = {0};
    rd.bad_plat = plat;
    rd.bad_minos = (27u << 16);
    printf("%s %s\n", label, arch_os_error(&rd).localizedDescription.UTF8String);
}
int main(void) { @autoreleasepool {
    show("visionos", PLATFORM_VISIONOS);
    show("xrsim", PLATFORM_VISIONOSSIMULATOR);
    show("ios", PLATFORM_IOS);
    show("macos", PLATFORM_MACOS);
} return 0; }
'''
PREFIX = '#import <Foundation/Foundation.h>\n#include <TargetConditionals.h>\n#include <mach-o/loader.h>\n#include <stdint.h>\n'


def extract_arch_os_match(text):
    start = text.index('\nstatic int arch_os_match(') + 1
    end = text.index('\n}\n', start) + 3
    return text[start:end]


def extract_arch_os_error(text):
    """The arch_reads declaration (which holds bad_plat and bad_minos) followed by arch_os_error itself"""
    decl_text = (SOURCE.parent / 'nvn_arch_file.h').read_text()   # arch_reads is declared in the header since upstream split nvn_mtl.m
    decl_end = decl_text.index('} arch_reads;') + len('} arch_reads;')
    text_decl = decl_text
    decl = text_decl[text_decl.rindex('typedef struct', 0, decl_end):decl_end]
    start = text.index('\nNSError *arch_os_error(') + 1
    end = text.index('\n}\n', start) + 3
    return decl, text[start:end]


def have_xcode():
    return shutil.which('xcrun') is not None and subprocess.run(['xcrun', '--sdk', 'xrsimulator', '--show-sdk-path'], capture_output=True).returncode == 0


def host_platform(work, name, sdk, target, source_text):
    """The platform constant arch_os_match compares against when compiled for this SDK, read from the preprocessed source"""
    src = work / f'{name}.m'
    src.write_text(PREFIX + extract_arch_os_match(source_text))
    r = subprocess.run(['xcrun', '--sdk', sdk, 'clang', '-E', '-target', target, str(src)], capture_output=True, text=True)
    if r.returncode: raise AssertionError(f'{name}: preprocess failed\n{r.stderr}')
    body = r.stdout[r.stdout.rindex('arch_os_match(uint32_t platform'):]
    found = re.findall(r'const uint32_t host_plat =\s*(\d+)\s*;', body)
    if len(found) != 1: raise AssertionError(f'{name}: expected one host_plat, found {found}\n{body}')
    return int(found[0])


def booted_vision_simulator():
    r = subprocess.run(['xcrun', 'simctl', 'list', 'devices', 'booted'], capture_output=True, text=True)
    runtime = None
    for line in r.stdout.splitlines():
        if line.startswith('--'): runtime = line
        elif runtime and 'visionOS' in runtime:
            m = re.search(r'\(([0-9A-F-]{36})\) \(Booted\)', line)
            if m: return m.group(1)
    return None


def parse(out):
    return dict(line.partition(' ')[::2] for line in out.splitlines() if ' ' in line)


@unittest.skipUnless(have_xcode(), 'needs Xcode with the visionOS SDK')
class VisionOSArchiveAdmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='pso-admission-visionos-')
        cls.work = Path(cls.tmp.name)
        cls.source = SOURCE.read_text()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_harness(self, name, sdk, target, command):
        src = self.work / f'{name}.m'
        src.write_text(HARNESS.replace('@ARCH_OS_MATCH@', extract_arch_os_match(self.source)))
        exe = self.work / name
        r = subprocess.run(['xcrun', '--sdk', sdk, 'clang', '-fobjc-arc', '-target', target, '-o', str(exe), str(src), '-framework', 'Foundation'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, f'{name}: compile failed\n{r.stderr}')
        r = subprocess.run(command(exe), capture_output=True, text=True, timeout=180)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        return parse(r.stdout), r.stdout

    def test_visionos_simulator_admits_its_own_simulator_archives(self):
        dev, booted_here = booted_vision_simulator(), False
        if not dev:
            if subprocess.run(['xcrun', 'simctl', 'boot', PREFERRED_SIM], capture_output=True).returncode:
                self.skipTest('no visionOS simulator available')
            dev, booted_here = PREFERRED_SIM, True
        try:
            d, out = self.run_harness('admission_xrsim', 'xrsimulator', 'arm64-apple-xros27.0-simulator', lambda exe: ['xcrun', 'simctl', 'spawn', dev, str(exe)])
        finally:
            if booted_here: subprocess.run(['xcrun', 'simctl', 'shutdown', dev], capture_output=True)
        self.assertIn('vision 1 simulator 1 iphone 1', d['os'], out)
        self.assertEqual(d['xrsim-27.0'], '1', 'a visionOS simulator archive (platform 12, minos <major>.0) must be admitted on the visionOS simulator\n' + out)
        self.assertEqual(d['xrsim-exact'], '1', out)
        self.assertEqual(d['xrsim-older-major'], '0', out)
        self.assertEqual(d['xrsim-newer-major'], '0', out)
        self.assertEqual(d['xrsim-newer-minor'], '0', 'same major, higher minor must be refused\n' + out)
        self.assertEqual(d['xrsim-newer-patch'], '0', 'same major and minor, higher patch must be refused\n' + out)
        self.assertEqual(d['visionos-27.0'], '0', 'a device visionOS archive (platform 11) is not a visionOS simulator archive\n' + out)
        self.assertEqual(d['visionos-exact'], '0', out)
        self.assertEqual(d['ios-27.0'], '0', 'an iOS archive is not a visionOS archive\n' + out)
        self.assertEqual(d['macos-27.0'], '0', out)
        self.assertEqual(d['no-build-version'], '1', out)

    def test_visionos_device_build_expects_the_visionos_platform(self):
        self.assertEqual(host_platform(self.work, 'device', 'xros', 'arm64-apple-xros27.0', self.source), 11,
                         'the visionOS device build must compare archives against PLATFORM_VISIONOS (11), not PLATFORM_IOS (2)')
        self.assertEqual(host_platform(self.work, 'xrsim', 'xrsimulator', 'arm64-apple-xros27.0-simulator', self.source), 12,
                         'the visionOS simulator build must compare archives against PLATFORM_VISIONOSSIMULATOR (12), as the iOS simulator uses PLATFORM_IOSSIMULATOR (7)')

    def test_macos_admission_unchanged(self):
        d, out = self.run_harness('admission_mac', 'macosx', 'arm64-apple-macos14.0', lambda exe: [str(exe)])
        self.assertEqual(d['macos-27.0'], '1', out)
        self.assertEqual(d['macos-exact'], '1', out)
        self.assertEqual(d['macos-newer-minor'], '0', 'same major, higher minor must be refused\n' + out)
        self.assertEqual(d['macos-newer-patch'], '0', 'same major and minor, higher patch must be refused\n' + out)
        self.assertEqual(d['visionos-27.0'], '0', 'macOS must keep refusing visionOS archives\n' + out)
        self.assertEqual(d['xrsim-27.0'], '0', 'macOS must keep refusing visionOS simulator archives\n' + out)
        self.assertEqual(d['ios-27.0'], '0', out)

    def test_ios_admission_unchanged(self):
        self.assertEqual(host_platform(self.work, 'ios', 'iphoneos', 'arm64-apple-ios17.0', self.source), 2, 'iOS device keeps PLATFORM_IOS (2)')
        self.assertEqual(host_platform(self.work, 'iossim', 'iphonesimulator', 'arm64-apple-ios17.0-simulator', self.source), 7, 'iOS simulator keeps PLATFORM_IOSSIMULATOR (7)')

    def test_os_error_names_the_visionos_platforms(self):
        decl, fn = extract_arch_os_error(self.source)
        src = self.work / 'os_error.m'
        src.write_text(ERROR_HARNESS.replace('@ARCH_READS@', decl).replace('@ARCH_OS_ERROR@', fn))
        exe = self.work / 'os_error'
        r = subprocess.run(['xcrun', '--sdk', 'macosx', 'clang', '-fobjc-arc', '-target', 'arm64-apple-macos14.0', '-o', str(exe), str(src), '-framework', 'Foundation'], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, 'os_error: compile failed\n' + r.stderr)
        r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        d = parse(r.stdout)
        self.assertTrue(d['visionos'].startswith('deployment target visionOS 27.0.0 '), 'platform 11 must be named visionOS, not "platform"\n' + r.stdout)
        self.assertTrue(d['xrsim'].startswith('deployment target visionOS Simulator 27.0.0 '), 'platform 12 must be named visionOS Simulator\n' + r.stdout)
        self.assertTrue(d['ios'].startswith('deployment target iOS 27.0.0 '), r.stdout)
        self.assertTrue(d['macos'].startswith('deployment target macOS 27.0.0 '), r.stdout)


if __name__ == '__main__':
    unittest.main()
