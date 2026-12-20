#!/usr/bin/env python3
# Retarget a Mac shader library to visionOS metallibs. Not part of the shader chain: it decides no chain output and does not call ios_metal.compile.
# Walks the Mac library (a folder, or the shader_lib image beside it) for .metal sources, compiles each for visionOS, and writes a metallib whose stem matches the source.
# Copies inputs.tsv and the other .tsv and .json tables the host reads (not *_b_build.json). Does not copy a Mac .metallib or the .metal source: a Mac or iOS metallib does not load on visionOS.
# A library with no .metal sources fails. NVN libraries ship the translated source beside each variant. A Vulkan or GL library is often one metallib with no source, and this pack stops rather than ship that file.
# Usage: xros_shaders.py <mac-lib> <out-dir>
#   mac-lib  sh/cache/b-<chain>, sh/vk, or sh/gl (the folder, or the path whose .img shader_lib.view reads)
#   out-dir  sh/xros/b-<chain>, sh/xros/vk, or sh/xros/gl
import json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '../../tools'))
sys.path.insert(0, os.path.join(HERE, '../../gfx/tools'))
import threading
import ios_metal
import shader_lib
import dmsh_pull, dmsh_side, dmsh_vin

XROS_TARGET = 'air64-apple-xros27.0'
FLAGS = [f for f in ios_metal.IOS_FLAGS if f != ios_metal.IOS_MIN_FLAG] + ['-O1', '-fpreserve-invariance', '-fwrapv', *ios_metal.DEPTH]


def metal_names(lib):
    """File names of the .metal sources. shader_lib.view reads a folder or the image beside it the same way. Bytes stay on disk until that one source is compiled."""
    return sorted(p.name for p in shader_lib.view(lib).glob('*.metal'))


def tables(lib):
    """Host tables to copy: every .tsv, and every .json except the build report."""
    view = shader_lib.view(lib)
    out = []
    for path in view.iterdir():
        name = path.name
        if name.endswith('.tsv') or (name.endswith('.json') and not name.endswith('_b_build.json')):
            out.append((name, path.read_bytes()))
    return out


def compile_one(name, data, out_dir):
    """One .metal source → out_dir/<stem>.metallib. Returns an error string, or None."""
    stem = name[:-6] if name.endswith('.metal') else name
    flags = list(FLAGS)
    if ios_metal.METAL4 in data: flags.append(ios_metal.METAL4_FLAG)
    with tempfile.TemporaryDirectory(prefix='xros-') as td:
        src = os.path.join(td, name)
        air = os.path.join(td, stem + '.air')
        with open(src, 'wb') as f: f.write(data)
        cmd = ['xcrun', '-sdk', 'xros', 'metal', '-c', '-target', XROS_TARGET, *flags, '-o', air, src]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            return f'{name} did not compile ({" ".join(cmd)})\n{r.stderr.strip()}'
        lib = os.path.join(out_dir, stem + '.metallib')
        link = ['xcrun', '-sdk', 'xros', 'metallib', '-o', lib, air]
        r = subprocess.run(link, capture_output=True, text=True)
        if r.returncode:
            return f'{name} did not link ({" ".join(link)})\n{r.stderr.strip()}'
    return None


# A vertex shader's libraries, as dmsh_build.py vs_libraries makes the Mac and iOS ones: the vertex source with its pulling entry points (dmsh_pull.py), its shadow-input entry points
# (dmsh_vin.py) and its bias-clamp depth entry points (dm_bc_out, main0_bc) in one unit (dmsh_side.vs_unit, with_bias=True), compiled once for visionOS and cut (dmsh_side.cut) into
# <key>_b, the pulling library <key>_bp, the shadow-input library <key>_bv and the bias-clamp depth library <key>_bd, each only where the unit has its entry points. A shader with layer
# entry points keeps its shadow-input library a compile of its own, from dmsh_vin.variant's source, as on the Mac. Only for a shader whose reflection (the Mac's, copied here) names
# them, with the names it gives. DMSH_IOS_PULL=0 (the NSP script's ios_wants_pulling) leaves <key>_bp out, as for the iPhone; the unit is then built without the pulling entry points,
# and <key>_bv and <key>_bd are still made. A shader whose unit does not build gets <key>_b from the plain source and, as on the Mac, no <key>_bd, with a red line.
PULL = os.environ.get('DMSH_IOS_PULL') != '0'
VS_STATS, VS_LOCK = {'bp': 0, 'bv': 0, 'bd': 0, 'plain': 0}, threading.Lock()
LAYER = re.compile(r'^vertex \S+ main0_l\(', re.M)   # dmsh_build.py vs_libraries leaves such a shader's shadow-input library a compile of its own


def _count(what):
    with VS_LOCK: VS_STATS[what] += 1


def _shadow_alone(stem, full, refl, out_dir):
    """The shadow-input library <key>_bv compiled from its own source (a layer shader, or a unit that did not build), when the reflection names 'vin'"""
    if not isinstance(refl.get('vin'), dict): return
    v, shadows = dmsh_vin.variant(full)
    if not v:
        if shadows != 'no integer input': print(f'[RED] xros_shaders: {stem}: no shadow-input library ({shadows}): its integer inputs keep the CPU conversion', file=sys.stderr)
        return
    err = compile_one(stem[:-2] + '_bv.metal', v.encode(), out_dir)
    if err:
        print(f'[RED] xros_shaders: {stem}: the shadow-input library does not compile ({err.splitlines()[-1][:120]}): its integer inputs keep the CPU conversion', file=sys.stderr)
        return
    _count('bv')


def compile_vertex(name, data, refl, out_dir):
    """A vertex shader's <stem>.metal → its libraries in out_dir. Returns None when <stem>.metallib was written, else False: the caller compiles the plain source"""
    if refl.get('stage') != 'vs': return False
    stem = name[:-6]
    key = stem[:-2]
    try: full = data.decode()
    except UnicodeDecodeError: return False
    pv, pinfo = dmsh_pull.variant(full)
    has_pull = bool(pv and isinstance(pinfo, dict))
    layer = bool(LAYER.search(full))
    made = {}
    if has_pull or pinfo == 'no stage input':
        vv, _ = dmsh_vin.variant(full)
        vu = None if layer else vv
        try:
            whole = dmsh_side.vs_unit(full, pv if has_pull else None, vu, with_bias=True)
            rest = dmsh_side.vs_unit(full, None, vu, with_bias=True) if has_pull and (vu or whole[3]) else None   # rest: without the pulling entry points
            src, pn, vn, bn = whole if PULL or not has_pull else rest or (None, None, None, None)
            if src and (pn or vn or bn):
                pull = refl.get('pull')
                want = {v for k, v in pull.items() if k.startswith('entry') and isinstance(v, str)} if isinstance(pull, dict) else set()
                if pn and not want <= set(pn.values()): raise ValueError(f'the unit names {sorted(pn.values())}, the reflection {sorted(want)}')
                if not pn: want = set()
                bd = refl.get('bias_depth')
                want_bd = {v for v in bd.values() if isinstance(v, str)} if isinstance(bd, dict) else set()
                if bn and want_bd and not want_bd <= set(bn.values()): raise ValueError(f'the unit names {sorted(bn.values())}, the reflection {sorted(want_bd)}')
                suffixes = ['_b'] + (['_bp'] if pn else []) + (['_bv'] if vn else []) + (['_bd'] if bn else [])
                groups = [set(n.values()) for n in (pn, vn, bn) if n]
                with tempfile.TemporaryDirectory(prefix='xros-u-') as td:
                    err = compile_one(name, src.encode(), td)
                    if err: raise ValueError(err.splitlines()[-1][:160])
                    parts = dmsh_side.cut(Path(td, stem + '.metallib').read_bytes(), *groups)
                for suffix, blob in zip(suffixes, parts):
                    made[suffix] = blob
        except ValueError as e:
            made = {}
            print(f'[RED] xros_shaders: {stem}: its libraries do not build from one compile ({str(e)[:160]}): the plain source is compiled, without its bias-clamp depth library', file=sys.stderr)
    if not made:
        _count('plain')
        err = compile_one(name, data, out_dir)
        if err: return err
        if PULL and isinstance(refl.get('pull'), dict) and has_pull:
            perr = compile_one(key + '_bp.metal', pv.encode(), out_dir)
            if perr: print(f'[RED] xros_shaders: {stem}: the pulling library does not compile ({perr.splitlines()[-1][:120]}): the headset builds its pipelines for the draw\'s vertex layout', file=sys.stderr)
            else: _count('bp')
        _shadow_alone(stem, full, refl, out_dir)
        return None
    for suffix, blob in made.items(): Path(out_dir, key + suffix + '.metallib').write_bytes(blob)
    for suffix in ('_bp', '_bv', '_bd'):
        if suffix in made: _count(suffix[1:])
    if '_bv' not in made: _shadow_alone(stem, full, refl, out_dir)
    if isinstance(refl.get('bias_depth'), dict) and '_bd' not in made:
        print(f'[RED] xros_shaders: {stem}: the reflection names a bias-clamp depth library, the unit has none', file=sys.stderr)
    return None


def no_source(lib):
    return (f'xros_shaders: {lib} has no .metal sources to retarget. visionOS cannot load a Mac or iOS metallib. '
            'An NVN library ships a .metal source beside each variant; a Vulkan or GL library is often one metallib without those sources, so this pack stops')


def retarget(lib, out_dir):
    names = metal_names(lib)
    if not names: raise SystemExit(no_source(lib))
    if os.path.isdir(out_dir): shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    jobs = os.cpu_count() or 4
    errors = []
    done = 0

    def one(name):
        data = (shader_lib.view(lib) / name).read_bytes()
        if name.endswith('_b.metal'):
            try: refl = json.loads((shader_lib.view(lib) / (name[:-6] + '.json')).read_bytes())
            except (OSError, ValueError): refl = {}
            done_vs = compile_vertex(name, data, refl, out_dir)
            if done_vs is not False: return done_vs
        return compile_one(name, data, out_dir)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for fut in as_completed(pool.submit(one, name) for name in names):
            err = fut.result()
            done += 1
            if err: errors.append(err)
            if done == len(names) or done % 100 == 0:
                print(f'xros_shaders: {done}/{len(names)} {os.path.basename(out_dir)}', file=sys.stderr)
    if errors:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise SystemExit('xros_shaders: ' + errors[0])
    for name, data in tables(lib):
        with open(os.path.join(out_dir, name), 'wb') as f: f.write(data)
    print(f'xros_shaders: {len(names)} libraries in {out_dir}; vertex libraries: pulling (_bp) {VS_STATS["bp"]}, shadow-input (_bv) {VS_STATS["bv"]}, bias-clamp depth (_bd) {VS_STATS["bd"]}; '
          f'{VS_STATS["plain"]} vertex shaders compiled from the plain source' + ('' if PULL else ' (DMSH_IOS_PULL=0: no _bp)'), file=sys.stderr)


def main(argv):
    if len(argv) != 2: raise SystemExit('usage: xros_shaders.py <mac-lib> <out-dir>')
    retarget(argv[0], argv[1])


if __name__ == '__main__': main(sys.argv[1:])
