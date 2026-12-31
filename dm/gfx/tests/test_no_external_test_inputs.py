"""Committed tests must be self-contained in the repo: no test may read a hard-coded path outside it.

On 29 Dec 2026 dm/gfx/tests/test_vk_stereo_visionos.py was committed (db7c44e69) with
    harness = Path('/tmp/galaxy1-fix3/searly_harness.m').read_text()
It passed only while that scratch file existed, and failed once /tmp was cleaned up.

This check parses every Python file under dm/gfx/tests, dm/tools/tests and dm/ios/tests and reports a read
(open, Path.read_text/read_bytes/open, os.stat/listdir/..., shutil.copy, filecmp, a subprocess argument)
whose path is a hard-coded absolute path outside the repository: /tmp/..., /private/tmp/..., /Users/...,
/var/folders/..., /private/var/folders/..., ~/..., $HOME/... . Paths built from __file__, from the repo
root, or from tempfile (TemporaryDirectory, mkdtemp, mkstemp, NamedTemporaryFile, gettempdir) are fine, and
so are hard-coded paths that are only data: strings compared in assertions, passed to the code under test,
or written into fixture scripts. A hard-coded path that the same file creates (mkdir, write, touch) is the
test's own scratch and is not reported when read back.

The C, Objective-C and Swift test sources in the same folders are checked textually: a read call
(fopen with a read mode, contentsOfFile, stringWithContentsOfFile, dataWithContentsOfFile, NSData/NSString
initialisers, ifstream) on a hard-coded external path is reported unless the path is an mkdtemp/mkstemp
XXXXXX template or the file creates it.

No game files, compiler or network needed.
"""
import ast
from pathlib import Path
import re
import unittest

REPO = Path(__file__).resolve().parents[3]
TEST_DIRS = ('dm/gfx/tests', 'dm/tools/tests', 'dm/ios/tests')
EXTERNAL = re.compile(r'^(?:/private)?(?:/tmp(?:/|$)|/Users/|/var/folders/)|^(?:~|\$HOME|\$\{HOME\})(?:/|$)')
TEMP_FACTORIES = {'mkdtemp', 'mkstemp', 'TemporaryDirectory', 'NamedTemporaryFile', 'TemporaryFile',
                  'SpooledTemporaryFile', 'gettempdir'}
READ_METHODS = {'read_text', 'read_bytes', 'open', 'stat', 'lstat', 'iterdir', 'glob', 'rglob', 'exists',
                'is_file', 'is_dir', 'samefile', 'readlink'}
READ_FUNCS = {  # dotted name -> argument positions that are read
    'open': (0,), 'io.open': (0,), 'codecs.open': (0,), 'os.open': (0,), 'os.stat': (0,), 'os.lstat': (0,),
    'os.listdir': (0,), 'os.scandir': (0,), 'os.walk': (0,), 'os.readlink': (0,),
    'os.path.exists': (0,), 'os.path.isfile': (0,), 'os.path.isdir': (0,), 'os.path.getsize': (0,),
    'os.path.getmtime': (0,), 'os.path.samefile': (0, 1),
    'shutil.copy': (0,), 'shutil.copy2': (0,), 'shutil.copyfile': (0,), 'shutil.copytree': (0,),
    'filecmp.cmp': (0, 1), 'gzip.open': (0,), 'tarfile.open': (0,), 'zipfile.ZipFile': (0,),
    'np.load': (0,), 'plistlib.load': (0,),
}
WRITE_METHODS = {'write_text', 'write_bytes', 'mkdir', 'touch'}
WRITE_FUNCS = {'os.mkdir', 'os.makedirs', 'shutil.rmtree'}
SUBPROCESS = {'subprocess.run', 'subprocess.check_output', 'subprocess.check_call', 'subprocess.Popen',
              'subprocess.call', 'os.system', 'os.popen'}


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted(node.value)
        return f'{base}.{node.attr}' if base else node.attr
    return ''


class Scope:
    """Name -> ('ext', path) for names bound to a hard-coded external path, ('temp',) for tempfile results."""

    def __init__(self, parent=None):
        self.parent = parent
        self.names = {}

    def get(self, name):
        if name in self.names:
            return self.names[name]
        return self.parent.get(name) if self.parent else None


def literal_text(node):
    """The constant text of a str or of an f-string's leading constant part, else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        head = ''
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                head += v.value
            else:
                break
        return head
    return None


def path_kind(node, scope):
    """('ext', path) if the expression denotes a hard-coded external path, ('temp',) for tempfile output, else None."""
    if node is None:
        return None
    text = literal_text(node)
    if text is not None:
        return ('ext', text) if EXTERNAL.match(text) else None
    if isinstance(node, ast.Name):
        return scope.get(node.id)
    if isinstance(node, ast.Call):
        fn = dotted(node.func)
        if fn.split('.')[-1] in TEMP_FACTORIES:
            return ('temp',)
        if fn in ('Path', 'pathlib.Path', 'PurePath', 'str', 'os.fspath', 'os.fsdecode') and node.args:
            return path_kind(node.args[0], scope)
        if fn in ('os.path.expanduser', 'expanduser', 'os.path.expandvars', 'os.path.abspath',
                  'os.path.realpath', 'os.path.normpath', 'os.path.join') and node.args:
            # expanduser('~/x') and join('/tmp', 'x'): the first argument decides
            return path_kind(node.args[0], scope)
        if isinstance(node.func, ast.Attribute) and node.func.attr in ('resolve', 'absolute', 'expanduser'):
            return path_kind(node.func.value, scope)
        return None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):   # Path('/tmp') / 'x'
        return path_kind(node.left, scope)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):   # '/tmp/' + name
        return path_kind(node.left, scope)
    if isinstance(node, ast.Subscript):
        return None
    return None


def mode_reads(call, pos):
    mode = None
    if len(call.args) > pos + 1:
        mode = literal_text(call.args[pos + 1])
    for kw in call.keywords:
        if kw.arg == 'mode':
            mode = literal_text(kw.value)
    return mode is None or 'r' in mode or '+' in mode


class Scanner(ast.NodeVisitor):
    def __init__(self, filename):
        self.filename = filename
        self.module = Scope()
        self.scope = self.module
        self.reads = []     # (lineno, path)
        self.created = set()

    # bindings
    def bind(self, target, value):
        if isinstance(target, ast.Name):
            kind = path_kind(value, self.scope)
            if kind:
                self.scope.names[target.id] = kind
            else:
                self.scope.names.pop(target.id, None)
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) \
                and len(target.elts) == len(value.elts):
            for t, v in zip(target.elts, value.elts):
                self.bind(t, v)

    def visit_Assign(self, node):
        self.visit(node.value)
        for t in node.targets:
            self.bind(t, node.value)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.visit(node.value)
            self.bind(node.target, node.value)

    def visit_NamedExpr(self, node):
        self.visit(node.value)
        self.bind(node.target, node.value)

    def visit_With(self, node):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self.bind(item.optional_vars, item.context_expr)
        for s in node.body:
            self.visit(s)

    visit_AsyncWith = visit_With

    def _function(self, node):
        outer = self.scope
        self.scope = Scope(outer)
        for d in node.decorator_list:
            self.visit(d)
        for s in node.body:
            self.visit(s)
        self.scope = outer

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function

    def note_read(self, node, arg):
        kind = path_kind(arg, self.scope)
        if kind and kind[0] == 'ext':
            self.reads.append((getattr(arg, 'lineno', node.lineno), kind[1]))

    def note_created(self, arg):
        kind = path_kind(arg, self.scope)
        if kind and kind[0] == 'ext':
            self.created.add(kind[1])

    def visit_Call(self, node):
        fn = dotted(node.func)
        short = fn.split('.')[-1]
        if fn in READ_FUNCS and node.args:
            for pos in READ_FUNCS[fn]:
                if pos < len(node.args) and not (fn in ('open', 'io.open', 'gzip.open') and not mode_reads(node, pos)):
                    self.note_read(node, node.args[pos])
        elif isinstance(node.func, ast.Attribute) and short in READ_METHODS and not node.args[:0]:
            if short != 'open' or mode_reads(node, -1):
                self.note_read(node, node.func.value)
        if fn in SUBPROCESS and node.args:
            args = node.args[0]
            items = args.elts if isinstance(args, (ast.List, ast.Tuple)) else [args]
            for a in items:
                self.note_read(node, a)
            if isinstance(args, ast.Constant) and isinstance(args.value, str):
                for word in args.value.split():
                    if EXTERNAL.match(word):
                        self.reads.append((node.lineno, word))
        # creations
        if isinstance(node.func, ast.Attribute) and short in WRITE_METHODS:
            self.note_created(node.func.value)
        if fn in ('open', 'io.open') and node.args and not mode_reads(node, 0):
            self.note_created(node.args[0])
        if isinstance(node.func, ast.Attribute) and short == 'open' and not mode_reads(node, -1):
            self.note_created(node.func.value)
        if fn in WRITE_FUNCS and node.args:
            self.note_created(node.args[0])
        self.generic_visit(node)


def scan_python(text, filename='<test>'):
    """[(lineno, path)] of reads of hard-coded external paths in one Python test file."""
    tree = ast.parse(text, filename)
    sc = Scanner(filename)
    sc.visit(tree)
    return [(n, p) for n, p in sc.reads if p not in sc.created]


C_READ = re.compile(
    r'(?:fopen|open|freopen)\s*\(\s*@?"((?:/private)?(?:/tmp|/Users|/var/folders)/[^"]*|~/[^"]*)"\s*(?:,\s*@?"([^"]*)")?'
    r'|(?:contentsOfFile|stringWithContentsOfFile|dataWithContentsOfFile|initWithContentsOfFile|contentsOfURL|'
    r'fileURLWithPath|ifstream|NSData\s*\(\s*contentsOf|NSString\s*\(\s*contentsOf)\s*[:\(]?\s*@?"'
    r'((?:/private)?(?:/tmp|/Users|/var/folders)/[^"]*|~/[^"]*)"')
C_CREATE = re.compile(r'mkdtemp|mkstemp|createFileAtPath|writeToFile|serializeAsArchiveAndFlushToURL|mkdir\s*\(|fopen\s*\([^)]*"w')


def scan_native(text):
    """[(lineno, path)] of reads of hard-coded external paths in a C/Objective-C/Swift test source."""
    hits = []
    lines = text.splitlines()
    for n, line in enumerate(lines, 1):
        code = line.split('//', 1)[0]
        for m in C_READ.finditer(code):
            path = m.group(1) or m.group(3)
            mode = m.group(2)
            if 'XXXXXX' in path:
                continue
            if mode is not None and 'r' not in mode and '+' not in mode:
                continue
            stem = path.split('%', 1)[0]
            if any(stem in other and C_CREATE.search(other) for other in lines):
                continue
            hits.append((n, path))
    return hits


def test_files():
    for d in TEST_DIRS:
        root = REPO / d
        for p in sorted(root.rglob('*')):
            if p.is_file() and p.suffix in ('.py', '.c', '.m', '.mm', '.h', '.swift') and '__pycache__' not in p.parts:
                yield p


class NoExternalTestInputs(unittest.TestCase):
    def test_no_test_reads_a_hard_coded_path_outside_the_repo(self):
        files = list(test_files())
        self.assertGreater(len(files), 300, 'the test folders were not found')
        problems = []
        for p in files:
            text = p.read_text(errors='replace')
            hits = scan_python(text, str(p)) if p.suffix == '.py' else scan_native(text)
            problems += [f'{p.relative_to(REPO)}:{n}: reads {path}' for n, path in hits]
        self.assertEqual(problems, [], 'tests must be self-contained in the repo; keep fixtures in the repo and '
                                      'scratch files in tempfile directories:\n' + '\n'.join(problems))

    def test_the_check_catches_the_old_tmp_harness(self):
        old = "from pathlib import Path\nharness = Path('/tmp/galaxy1-fix3/searly_harness.m').read_text()\n"
        self.assertEqual(scan_python(old), [(2, '/tmp/galaxy1-fix3/searly_harness.m')])
        for src in ("import os\np = '/Users/kate/scratch/x.m'\nwith open(p) as f: data = f.read()\n",
                    "from pathlib import Path\nd = Path('~/scratch')\nt = (d / 'h.m').read_text()\n",
                    "import os\nos.listdir('/var/folders/zz/abc/T')\n",
                    "import subprocess\nsubprocess.run(['clang', '/tmp/scratch/h.m'])\n"):
            self.assertTrue(scan_python(src), src)

    def test_tempfile_and_repo_paths_and_data_strings_are_not_flagged(self):
        for src in ("import tempfile\nfrom pathlib import Path\nwith tempfile.TemporaryDirectory() as d:\n"
                    "    (Path(d) / 'a').read_text()\n",
                    "import tempfile\nfd, p = tempfile.mkstemp(prefix='/tmp/x')\nopen(p).read()\n",
                    "from pathlib import Path\nREPO = Path(__file__).resolve().parents[3]\n(REPO / 'a').read_text()\n",
                    "from pathlib import Path\nPath('/tmp/out').write_text('x')\n",
                    "from pathlib import Path\np = Path('/tmp/made')\np.mkdir()\n(p / 'f').write_text('x')\np.read_text()\n",
                    "def f(nsp):\n    nsp.save(keys=Path('/Users/test/.switch/prod.keys'))\n",
                    "x = '/tmp/run/save'\nassert x == '/tmp/run/save'\n"):
            self.assertEqual(scan_python(src), [], src)
        self.assertEqual(scan_native('char t[] = "/tmp/t_x.XXXXXX"; int fd = mkstemp(t); read(fd, b, 1);\n'), [])
        self.assertTrue(scan_native('FILE *f = fopen("/tmp/galaxy1-fix3/searly_harness.m", "r");\n'))


if __name__ == '__main__':
    unittest.main()
