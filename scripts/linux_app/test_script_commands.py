#!/usr/bin/env python3
"""The start scripts of CranOS run in each installed image, so an old image must have their commands.

`guest_tools.py` lays the scripts of the running CranOS over the ones of an image. A script can call a
command that each image has, or one that the guest tools bring. The first test reads the scripts and
names each other command. The last tests run these commands, also in the start of a guest whose image has
only the commands of the first ones.
"""
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import unittest

from build import Image
from guest_tools import COMMANDS, DYNAMIC, SCRIPTS, compile_static, entries

HERE = Path(__file__).resolve().parent
# The commands in the first images with etc/cran-guest (12 December 2026). guest_tools.c takes this file
# as the sign of an image that gets the scripts. Do not add a command here. A new one goes into
# cranos_commands.c.
FIRST_IMAGE = {"Xvfb", "bash", "cat", "chmod", "chown", "cp", "ip", "ln", "mkdir", "mount", "setpriv", "sleep",
               "tail", "xkbcomp"}
# These come with the program of the script, from the first builder that installed the program.
WITH_PROGRAM = {
    "launch.sh": {"mknod"},  # with the NVIDIA modules
    "session.sh": set(),
    "open_again.sh": set(),
    "shared.sh": {"dbus-run-session", "Xwayland", "xfwm4", "xprop"},
    "chrome.sh": {"kiwix-serve"},
}
BUILTINS = set("""
    . : [ break cd command continue declare echo eval exec exit export false kill let local mapfile printf pwd read
    readonly return set shift shopt test trap true type ulimit umask unset wait
""".split())
# The word after one of these is a command again.
BEFORE_COMMAND = {"if", "then", "elif", "else", "while", "until", "do", "!", "{", "time", "exec", "command"}
OTHER_WORDS = {"fi", "done", "esac", "}", "for", "case", "select", "in"}
# These start the program in their arguments. The number tells how many words come before it.
STARTERS = {"setpriv": 0, "dbus-run-session": 0, "chroot": 1}
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(\[[^]]*\])?\+?=")


class Script:
    """Finds the commands of a bash script. It knows the forms that the start scripts use."""

    def __init__(self, text):
        self.text, self.at = text, 0
        self.commands, self.functions = set(), set()
        self.lists, self.used_lists = {}, set()
        self.block(None)
        assert self.at == len(text), text[self.at:self.at + 80]
        # exec "${session[@]}" starts the first word of this list.
        for name in self.used_lists:
            self.commands |= self.lists[name]
        self.commands -= self.functions

    def next_is(self, text):
        return self.text.startswith(text, self.at)

    def skip_to(self, end):
        """Go behind the next `end`. A quote or an expansion on the way can hold it too."""
        while not self.next_is(end):
            assert self.at < len(self.text), f"no {end}"
            self.piece()
        self.at += len(end)

    def piece(self):
        """Read one character or one quoted or expanded part."""
        if self.next_is("\\"):
            self.at += 2
        elif self.next_is("'"):
            self.at = self.text.index("'", self.at + 1) + 1
        elif self.next_is('"'):
            self.at += 1
            while not self.next_is('"'):
                if self.next_is("\\"):
                    self.at += 2
                elif self.next_is("$"):
                    self.piece()
                else:
                    self.at += 1
            self.at += 1
        elif self.next_is("$(("):
            self.at += 3
            self.skip_to("))")
        elif self.next_is("$(") or self.next_is("<(") or self.next_is(">("):
            self.at += 2
            self.block(")")
        elif self.next_is("${"):
            self.at += 2
            self.skip_to("}")
        else:
            self.at += 1

    def word(self):
        start = self.at
        while self.at < len(self.text) and (
                self.text[self.at] not in " \t\n;&|()<>" or self.next_is("<(") or self.next_is(">(")):
            self.piece()
        assert self.at > start, self.text[start:start + 80]
        return self.text[start:self.at]

    def blanks(self):
        while self.next_is(" ") or self.next_is("\t") or self.next_is("\\\n"):
            self.at += 2 if self.next_is("\\\n") else 1

    def redirection(self):
        found = re.compile(r"(\d+|&)?(<<<|<<|<>|>>|<&|>&|>\||<|>)(?!\()").match(self.text, self.at)
        if not found:
            return False
        assert found[2] != "<<", "this test does not read a text inside a script"
        self.at = found.end()
        self.blanks()
        self.word()
        return True

    def block(self, end):
        """Read commands up to `end`. `first` tells that the next word is a command."""
        first, starter, cases = True, None, []
        while True:
            self.blanks()
            if self.at == len(self.text):
                assert end is None, f"no {end}"
                return
            char = self.text[self.at]
            if self.redirection():
                continue
            if char == "#":
                self.at = self.text.index("\n", self.at)
            elif cases and cases[-1] == "pattern" and char != "\n":
                if re.compile(r"esac\b").match(self.text, self.at):
                    self.at += 4
                    cases.pop()
                    first = False
                else:
                    self.skip_to(")")
                    cases[-1] = "commands"
                    first = True
            elif self.next_is(";;"):
                self.at += 2
                cases[-1] = "pattern"
            elif char in "\n;&|":
                self.at += 1
                first, starter = True, None
            elif self.next_is("((") and first:
                self.at += 2
                self.skip_to("))")
                first = False
            elif self.next_is("[[") and first:
                self.skip_to(" ]]")
                first = False
            elif char == "(":
                self.at += 1
                self.block(")")
                first = False
            elif char == ")":
                assert end == ")", self.text[self.at - 80:self.at]
                self.at += 1
                return
            else:
                first, starter = self.next_word(first, starter, cases)

    def next_word(self, first, starter, cases):
        if first and (found := ASSIGNMENT.match(self.text, self.at)):
            self.at = found.end()
            if self.next_is("("):
                self.assign_list(NAME.match(found[0])[0])
            elif self.at < len(self.text) and self.text[self.at] not in " \t\n;&|)":
                self.word()
            return True, None
        word = self.word()
        if starter is not None:
            if word.startswith("-"):
                return False, starter
            if starter > 0:
                return False, starter - 1
        elif not first:
            return False, None
        if self.next_is("()"):
            self.at += 2
            self.functions.add(word)
            return True, None
        if word == "case":
            self.blanks()
            self.word()
            self.blanks()
            assert self.word() == "in"
            cases.append("pattern")
            return False, None
        if word == "for":
            self.blanks()
            if self.next_is("(("):
                self.at += 2
                self.skip_to("))")
            return False, None
        if word in BEFORE_COMMAND:
            return True, None
        if found := re.fullmatch(r'"?\$\{([A-Za-z_]+)\[@\]\}"?', word):
            # An empty list leaves the next word as the command.
            self.used_lists.add(found[1])
            return False, 0
        name = self.name(word)
        # `command -v name` starts nothing.
        if name and not name.startswith("-"):
            self.commands.add(name)
        return False, STARTERS.get(name)

    def assign_list(self, name):
        self.at += 1
        words = []
        while True:
            self.blanks()
            if self.next_is("\n"):
                self.at += 1
            elif self.next_is("#"):
                self.at = self.text.index("\n", self.at)
            elif self.next_is(")"):
                self.at += 1
                break
            else:
                words.append(self.word())
        found = self.name(words[0]) if words else None
        self.lists.setdefault(name, set()).update({found} if found else ())

    @staticmethod
    def name(word):
        """The name of a command of the image. A path below /mnt or /opt comes with its own check."""
        word = word.strip('"')
        if word in OTHER_WORDS or "$" in word or word.startswith(("/mnt/", "/opt/", "/tmp/")):
            return None
        return word.rsplit("/", 1)[-1]


def commands(text):
    return Script(text).commands - BUILTINS


def missing(name, text, has):
    """The commands of a script that an image with the commands `has` cannot start. A script can look for
    a command before it uses it."""
    looks_for = {a or b for a, b in re.findall(r"command -v (\w+)|-x /usr/bin/(\w+)", text)}
    return commands(text) - has - WITH_PROGRAM[name] - looks_for


SCRIPT_TEXTS = {source: (HERE / source).read_text(encoding="utf-8") for source, _ in SCRIPTS.values()}


class TestScriptCommands(unittest.TestCase):
    def test_reads_the_forms_of_the_scripts(self) -> None:
        found = commands(r'''
one arg # no
[[ -n $(two) && $x =~ ^(a|b)$ ]] || three && four | five
if ! six; then seven; elif (( a < 3 )); then eight; else nine; fi
for ((i=0;i<5;i++)); do ten; done
for name in no no; do eleven "$(twelve "$(< /no)")" "a b (c" 'no; no'; done
A=1 B=$(thirteen) exec fourteen >/no 2>&1 <<< "no" 3<>"$no"
C=(no "$(fifteen)") D+=(no)
case $no in
    no|no-*) sixteen ;;
    *) ;;
esac
own() { seventeen; }
own; ( eighteen ) & /usr/bin/nineteen; /mnt/no "$no" "${no[@]}"
setpriv --no --no twenty no
command -v no
chroot . /usr/bin/bash "$0" no
list=(/usr/bin/listed no) unused=(no)
wrap=()
exec "${wrap[@]}" setpriv --no "${list[@]}" 197<>/no
{ last; } 2>/no
while read -r no; do echo "$((1 + 2))" "${no#(no }"; done < <(inner)
''')
        self.assertEqual(found, set("""one two three four five six seven eight nine ten eleven twelve thirteen
            fourteen fifteen sixteen seventeen eighteen nineteen twenty setpriv chroot bash listed last
            inner""".split()))

    def test_each_image_has_the_commands_of_the_scripts(self) -> None:
        for name, text in SCRIPT_TEXTS.items():
            with self.subTest(script=name):
                self.assertEqual(missing(name, text, FIRST_IMAGE | set(COMMANDS)), set())

    def test_an_image_can_start_without_the_guest_tools(self) -> None:
        # An image with etc/cran-own-tools and the package builder get no tools of the running CranOS.
        builder = (HERE / "build.py").read_text(encoding="utf-8")
        listed = re.search(r'for program in \(("bash".*?)\):\n', builder, re.S)
        has = set(re.findall(r'"([^"]+)"', listed[1])) | {"xkbcomp"}
        for name, text in SCRIPT_TEXTS.items():
            with self.subTest(script=name):
                self.assertEqual(missing(name, text, has), set())

    def test_names_each_command_that_an_old_image_lacks(self) -> None:
        for command in COMMANDS:
            with self.subTest(command=command):
                has = FIRST_IMAGE | set(COMMANDS) - {command}
                found = [missing(name, text, has) for name, text in SCRIPT_TEXTS.items()]
                self.assertEqual(set().union(*found), {command})
        text = SCRIPT_TEXTS["session.sh"] + "[[ -z $x ]] || date +%s\n"
        self.assertEqual(missing("session.sh", text, FIRST_IMAGE | set(COMMANDS)), {"date"})

    def test_launch_looks_in_the_image_first(self) -> None:
        launch = SCRIPT_TEXTS["launch.sh"]
        block = launch[launch.index("commands=/mnt/cranos/commands\n"):launch.index("if [[ ${CRANOS_SKIP_BASE_INIT")]
        run = subprocess.run(["bash", "-c", f"set -euo pipefail\n{block}{block}printf '%s\\n' \"$PATH\"\n"],
                             env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, check=True)
        self.assertEqual(run.stdout, "/usr/bin:/bin:/mnt/cranos/commands\n")
        self.assertLess(launch.index(block), launch.index("exec /mnt/cranos_root"))


def as_root():
    """The start of a command that needs root. CI has it, so no test may stay out there."""
    if sys.platform != "linux":
        return None
    prefix = [] if os.geteuid() == 0 else ["sudo", "-n"]
    works = not prefix or subprocess.run([*prefix, "true"], capture_output=True).returncode == 0
    return prefix if works or os.environ.get("CI") else None


ROOT = as_root()


class ToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        cls.temp = Path(cls.folder.name).resolve()
        cls.tools = compile_static(cls.temp)


@unittest.skipUnless(sys.platform == "linux", "The commands need Linux.")
class TestCommands(ToolsTest):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        for name in (*COMMANDS, "other"):
            (cls.temp / name).symlink_to(cls.tools.name)

    def run_one(self, *command, cwd=None):
        return subprocess.run([self.temp / command[0], *command[1:]], cwd=cwd, capture_output=True, text=True, timeout=10)

    def test_has_each_command(self) -> None:
        for name in COMMANDS:
            self.assertEqual(self.run_one(name).returncode, 64, name)
        self.assertEqual(self.run_one("other").returncode, 127)

    def test_rm(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            top = Path(directory)
            (top / "keep").mkdir()
            (top / "keep/file").write_text("1")
            (top / "deep/a/b").mkdir(parents=True)
            (top / "deep/a/b/file").write_text("1")
            (top / "deep/link").symlink_to(top / "keep")
            (top / "link").symlink_to(top / "keep")
            (top / "-odd").write_text("1")
            self.assertEqual(self.run_one("rm", "-f", "none", "link", cwd=top).returncode, 0)
            self.assertEqual(self.run_one("rm", "-rf", "--", "deep", "-odd", "none", cwd=top).returncode, 0)
            self.assertEqual([p.name for p in top.iterdir()], ["keep"])
            for wrong in (("none",), ("keep",), ("-f", "keep"), ("-x", "keep")):
                self.assertNotEqual(self.run_one("rm", *wrong, cwd=top).returncode, 0, wrong)
            self.assertEqual((top / "keep/file").read_text(), "1")

    def test_insmod_gives_the_file_to_the_kernel(self) -> None:
        run = self.run_one("insmod", "/etc/passwd", "index=0", "id=Loopback")
        self.assertEqual(run.returncode, 1)
        self.assertRegex(run.stderr, "insmod: /etc/passwd: (Operation not permitted|Exec format error)")

    @unittest.skipIf(ROOT is None, "The test needs root.")
    def test_umount(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            script = ('set -e; mount -t tmpfs new "$1"; mkdir "$1/inside"; "$2" -n "$1"; ls "$1"; "$2" -n "$1" || echo "$?"')
            run = subprocess.run([*ROOT, "unshare", "--mount", "sh", "-c", script, "sh", directory, self.temp / "umount"],
                                 capture_output=True, text=True, timeout=10)
            self.assertEqual((run.returncode, run.stdout), (0, "1\n"), run.stderr)
            self.assertIn(f"umount: {directory}: Invalid argument", run.stderr)


# The first program of a guest makes these folders and links. The third argument has the size of /tmp, and the
# others are the program with its environment. The folders come from the source of the first program.
FOLDERS = re.findall(r'^    sc2\(SYS_mkdir, \(long\)"/([^"]+)"', (HERE.parent / "cranos_builder_init.c").read_text(), re.M)
GUEST = r"""
set -e
mount --make-rprivate /
mount -t tmpfs root "$1"
cd "$1"
mkdir FOLDERS
mount -t proc proc proc
mount -t tmpfs -o "$3" tmp tmp
: >dev/null
mount --bind /dev/null dev/null
cp -a "$2/tools" tools
mount --bind "$2/image" mnt
mount -o remount,bind,ro mnt
echo hook >render.sh
ln -s /mnt/usr usr
ln -s /mnt/usr/lib lib
ln -s /mnt/usr/lib lib64
ln -s /mnt/usr/bin bin
chroot=$(command -v chroot)
env -i "$chroot" . /tools/guest_tools
program=$4
shift 4
exec env -i PATH=/mnt/rust/bin:/usr/bin:/bin LD_LIBRARY_PATH=/mnt/rust/lib:/mnt/usr/lib "$@" \
    "$chroot" . /usr/bin/bash /mnt/launch.sh "$program"
""".replace("FOLDERS", " ".join(FOLDERS))
# The start of a guest ends with one of these programs. This one tells what it finds.
READY = r"""#!/usr/bin/bash
rm -f /tmp/none
printf '%s\n' "ready=$0 $*" "rm=$(type -P rm)" "cp=$(type -P cp)" "id=$(< /etc/machine-id)" "hook=$(< /render.sh)"
env -0 | while IFS= read -rd '' line; do echo "$line"; done
for path in /* /etc/* /etc/.[!.]* /etc/fonts/* /etc/glib-2.0/settings/* /dev/* /tmp/* /tmp/.X11-unix /tmp/run/* /tmp/run/*/* /var/*; do
    [[ ! -e $path && ! -L $path ]] || stat -c 'path:%n=%A %u %N' "$path"
done
stat -fc 'size:%n=%T %b %S' /tmp /dev/shm /sys /sys/fs/cgroup /dev/pts
echo "lo=$(( $(< /sys/class/net/lo/flags) & 1 ))"
echo "cgroup=$(cat /proc/self/cgroup 2>/dev/null || true)"
echo "memory_max=$(cat /sys/fs/cgroup/container/memory.max 2>/dev/null || true)"
while read -r _ _ _ _ at _; do [[ $at != / ]] || echo root; done </proc/self/mountinfo
"""
OLD_FONTS = "<fontconfig><dir>/usr/share/fonts</dir><cachedir>/tmp/fonts</cachedir></fontconfig>\n"


@unittest.skipIf(ROOT is None, "The test needs root.")
class TestFirstImage(ToolsTest):
    """The start of a guest up to its program, with the real tools and without a virtual machine."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.image = image = Image(cls.temp / "image")
        for name in FIRST_IMAGE - {"Xvfb", "xkbcomp"} | {"env", "stat"}:
            image.binary("/usr/bin/" + name)
        for name, text in (("etc/cran-guest", "1\n"), ("etc/machine-id", "of the image\n"), ("etc/.hidden", "1\n"),
                           ("etc/fonts/conf.d/rule", "1\n"), ("usr/share/zoneinfo/Far/City", "zone\n"),
                           ("apps/calc.sh", "")):
            image.write(name, text)
        for name, text in (("launch.sh", "exit 99\n"), ("cranos_snap_wait", READY), ("cranos_init", READY),
                           ("session.sh", READY)):
            image.write(name, text)
            image.target(name).chmod(0o755)
        # The image has no program for this empty one.
        programs = dict.fromkeys((*DYNAMIC, "init", "keyboard"), b"") | {"cranos_tools": cls.tools.read_bytes()}
        for name, (data, mode) in sorted(entries(programs).items()):
            path = cls.temp / name
            if stat.S_ISDIR(mode):
                path.mkdir()
            elif stat.S_ISLNK(mode):
                path.symlink_to(data.decode())
            else:
                path.write_bytes(data)
                path.chmod(stat.S_IMODE(mode))
        cls.list = (cls.temp / "tools/list").read_text()

    def start(self, *environment, program="base", without=(), tmp="size=50%"):
        """Return the end of the start and the facts of READY."""
        without = ("cranos_snap_wait ", "cranos_init ", "session.sh ", *without)
        lines = [line for line in self.list.splitlines(True) if not line.startswith(without)]
        self.assertEqual(len(lines), len(self.list.splitlines()) - len(without))
        (self.temp / "tools/list").write_text("".join(lines))
        with tempfile.TemporaryDirectory() as directory:
            run = subprocess.run([*ROOT, "unshare", "--mount", "--net", "--pid", "--cgroup", "--fork", "bash", "-c", GUEST,
                                  "bash", directory, self.temp, tmp, program, *environment],
                                 capture_output=True, text=True, timeout=30)
        return run, dict(line.replace("'", "").partition("=")[::2] for line in run.stdout.splitlines())

    def test_starts_with_the_commands_of_the_guest_tools(self) -> None:
        run, found = self.start()
        self.assertEqual((run.returncode, run.stderr), (0, ""))
        self.assertEqual([found[name] for name in ("ready", "rm", "cp")],
                         ["/mnt/cranos_snap_wait --base-template", "/mnt/cranos/commands/rm", "/usr/bin/cp"])

    def test_makes_the_root_folder(self) -> None:
        run, found = self.start("KEEP=a  b", "TZ=Far/City", "TZDIR=/usr/share/zoneinfo")
        self.assertEqual((run.returncode, run.stderr), (0, ""))
        # bwrap needs a root outside the initramfs, a real /usr and relative links to it.
        self.assertEqual(run.stdout.splitlines().count("root"), 1)
        links = {"/bin": "usr/bin", "/sbin": "usr/bin", "/lib": "usr/lib", "/lib64": "usr/lib", "/opt": "/mnt/opt",
                 "/etc/.hidden": "/mnt/etc/.hidden", "/etc/cran-guest": "/mnt/etc/cran-guest", "/etc/fonts": "/mnt/etc/fonts",
                 "/etc/localtime": "/usr/share/zoneinfo/Far/City", "/dev/fd": "/proc/self/fd",
                 "/dev/stdin": "/proc/self/fd/0", "/dev/stdout": "/proc/self/fd/1", "/dev/stderr": "/proc/self/fd/2",
                 "/dev/ptmx": "/dev/pts/ptmx", "/etc/glib-2.0/settings/defaults": "/mnt/cranos/window/gsettings",
                 "/tmp/run/dconf-service/cranos_look": "/mnt/cranos/window/dconf"}
        for path, target in links.items():
            self.assertEqual(found.get(f"path:{path}"), f"lrwxrwxrwx 0 {path} -> {target}")
        self.assertTrue(found["path:/usr"].startswith("d"), found["path:/usr"])
        rights = {"/etc/machine-id": "-rw-r--r-- 0", "/tmp": "drwxrwxrwt 0", "/var/tmp": "drwxrwxrwt 0",
                  "/tmp/.X11-unix": "drwxrwxrwt 0", "/tmp/volume": "drwx------ 0", "/tmp/home": "drwx------ 1000",
                  "/tmp/run": "drwx------ 1000", "/tmp/run/dconf-service": "drwxr-xr-x 1000"}
        for path, wanted in rights.items():
            self.assertTrue(found[f"path:{path}"].startswith(wanted), (path, found[f"path:{path}"]))
        self.assertNotIn("path:/guest_root", found)
        self.assertEqual((found["hook"], found["lo"], found["size:/dev/shm"]), ("hook", "1", "tmpfs 49152 4096"))
        self.assertEqual([found[f"size:{path}"].split()[0] for path in ("/sys", "/sys/fs/cgroup", "/dev/pts")],
                         ["sysfs", "cgroup2fs", "devpts"])
        self.assertRegex(found["id"], "^[0-9a-f]{32}$")
        self.assertNotEqual(found["id"], self.start()[1]["id"])
        # The time zone is a file now. All other words reach the program.
        self.assertFalse({"TZ", "TZDIR", "OLDPWD"} & found.keys())
        self.assertEqual([found[name] for name in ("KEEP", "PWD", "PATH", "XDG_DATA_DIRS", "XDG_CONFIG_DIRS", "DCONF_PROFILE")],
                         ["a  b", "/", "/mnt/cranos/bin:/mnt/rust/bin:/usr/bin:/bin:/mnt/cranos/commands",
                          "/mnt/cranos/share:/usr/share:/usr/local/share:/mnt/cranos/window",
                          "/etc/xdg:/mnt/cranos/window", "/mnt/cranos/window/dconf-profile"])

    def test_the_tmp_folder_grows_with_the_memory(self) -> None:
        half = self.start()[1]["size:/tmp"]
        self.assertEqual(self.start(tmp="size=1m")[1]["size:/tmp"], half)
        larger = self.start(tmp="size=80%")[1]["size:/tmp"]
        self.assertGreater(int(larger.split()[1]), int(half.split()[1]))

    def test_the_memory_limit_caps_tmp_and_cgroup(self) -> None:
        half = self.start("CRANOS_LINUX_FORK=1", program="calc")[1]["size:/tmp"]
        half_bytes = int(half.split()[1]) * int(half.split()[2])
        # A valid CRANOS_MEMORY_MIB smaller than host RAM caps /tmp to half of that limit.
        run, capped = self.start("CRANOS_LINUX_FORK=1", "CRANOS_MEMORY_MIB=256", program="calc")
        self.assertEqual((run.returncode, run.stderr), (0, ""))
        capped_bytes = int(capped["size:/tmp"].split()[1]) * int(capped["size:/tmp"].split()[2])
        if half_bytes > 128 << 20:
            self.assertEqual(capped_bytes, 128 << 20)
        # Invalid or out-of-range values fail closed and leave /tmp uncapped.
        for bad in ("0", "63", "8193", "bad", "-256"):
            run, found = self.start("CRANOS_LINUX_FORK=1", f"CRANOS_MEMORY_MIB={bad}", program="calc")
            self.assertEqual((run.returncode, run.stderr), (0, ""), bad)
            self.assertEqual(found["size:/tmp"], half, bad)
        # When host cgroup v2 exposes the memory controller, verify real kernel memory.max enforcement
        # inside an isolated cgroup namespace for dedicated containers (and no /container for base).
        controllers = Path("/sys/fs/cgroup/cgroup.controllers")
        if not controllers.is_file() or "memory" not in controllers.read_text().split():
            return
        cg_path = f"/sys/fs/cgroup/cranos-test-{os.getpid()}"

        def run_in_cg(*env_vars, program):
            without = ("cranos_snap_wait ", "cranos_init ", "session.sh ")
            lines = [line for line in self.list.splitlines(True) if not line.startswith(without)]
            (self.temp / "tools/list").write_text("".join(lines))
            with tempfile.TemporaryDirectory() as directory:
                outer = (
                    'set -e; cg=$1; shift; '
                    'mkdir -p "$cg"; '
                    'trap \'rmdir "$cg/work/container" "$cg/work" "$cg" 2>/dev/null || true\' EXIT; '
                    'if ! printf "+memory +pids\\n" >"$cg/cgroup.subtree_control" 2>/dev/null; then '
                    'echo "cgroup_skip=1"; exit 0; fi; '
                    'mkdir -p "$cg/work"; '
                    'unshare --mount --net --pid --fork bash -c '
                    '\'echo 0 >"$1/cgroup.procs" && shift && exec unshare --cgroup bash -c "$1" bash "$2" "$3" "$4" "$5" "${@:6}"\' '
                    'bash "$cg/work" "$@"'
                )
                res = subprocess.run(
                    [*ROOT, "bash", "-c", outer, "bash", cg_path, GUEST, directory, str(self.temp),
                     "size=50%", program, *env_vars],
                    capture_output=True, text=True, timeout=30,
                )
            return res, dict(line.replace("'", "").partition("=")[::2] for line in res.stdout.splitlines())

        res, found = run_in_cg("CRANOS_LINUX_FORK=1", "CRANOS_MEMORY_MIB=256", program="calc")
        self.assertEqual((res.returncode, res.stderr), (0, ""))
        if found.get("cgroup_skip") == "1":
            return
        self.assertTrue(found.get("cgroup", "").endswith("/container"), found)
        self.assertEqual(found.get("memory_max"), str(256 << 20), found)

        res, found = run_in_cg("CRANOS_LINUX_FORK=1", program="calc")
        self.assertEqual((res.returncode, res.stderr), (0, ""))
        self.assertTrue(found.get("cgroup", "").endswith("/container"), found)
        self.assertEqual(found.get("memory_max"), "max", found)

        res, found = run_in_cg("CRANOS_MEMORY_MIB=256", program="base")
        self.assertEqual((res.returncode, res.stderr), (0, ""))
        self.assertFalse(found.get("cgroup", "").endswith("/container"), found)

    def test_an_older_image_gets_the_font_rules(self) -> None:
        for text, without, new in ((OLD_FONTS, (), True), (OLD_FONTS, ("cranos/fonts.conf ",), False), ("own\n", (), False)):
            with self.subTest(text=text, without=without):
                self.image.write("etc/fonts/fonts.conf", text)
                found = self.start(without=without)[1]
                self.image.target("etc/fonts/fonts.conf").unlink()
                self.assertEqual(found["path:/etc/fonts"].startswith("d"), new)
                self.assertEqual("-> /mnt/cranos/fonts.conf" in found["path:/etc/fonts/fonts.conf"], new)
                self.assertIn("path:/etc/fonts/conf.d", found)

    def test_goes_on_with_a_shell_only_for_a_session_that_needs_one(self) -> None:
        for environment, ready, count in (([], "/mnt/session.sh /mnt/apps/calc.sh", None),
                                          (["CRANOS_LINUX_FORK=1"], "/mnt/cranos_init calc", "1")):
            with self.subTest(environment=environment):
                run, found = self.start(*environment, program="calc")
                self.assertEqual((run.returncode, found["ready"], found["CRANOS_SKIP_BASE_INIT"]), (0, ready, "1"), run.stderr)
                self.assertEqual(found.get("CRANOS_LINUX_FORK"), count)

    def test_a_failed_step_ends_the_start(self) -> None:
        run, _ = self.start(tmp="size=1m,nr_inodes=1")
        self.assertEqual((run.returncode, run.stdout), (1, ""))
        self.assertIn("cranos_root: folder /tmp/.X11-unix: No space left on device", run.stderr)
        run, _ = self.start(without=("cranos_root ",))
        self.assertEqual((run.returncode, run.stdout), (127, ""))
        self.assertIn("cranos_root: No such file", run.stderr)


if __name__ == "__main__":
    unittest.main()
