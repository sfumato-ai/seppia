"""GPU-free installer integration tests. Real entry points; only release transport is stubbed."""
import io
import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PWSH = shutil.which("pwsh") or shutil.which("powershell")
LINUX = os.name == "posix" and Path("/proc/sys/kernel/ostype").is_file()


class InstallerCases:
    """Each version refuses to start with a sidecar belonging to any other version."""
    windows = False

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="Seppia QA ")
        self.addCleanup(self.tmp.cleanup)
        self.work = Path(self.tmp.name)
        self.prefix = self.work / "user prefix"
        self.store = self.prefix / ".seppia-releases"
        self.fixture = self.work / ("release.zip" if self.windows else "release.tgz")
        self.log = self.work / "requests"
        self.env = dict(os.environ, HOME=str(self.work), SEPPIA_INSTALL_DIR=str(self.prefix),
                        SEPPIA_VERSION="v-test", QA_ARCHIVE=str(self.fixture), QA_LOG=str(self.log))
        shim = self.work / "shims"
        shim.mkdir()
        if self.windows:
            self.env.update(PROCESSOR_ARCHITECTURE="AMD64", QA_INSTALL=str(ROOT / "install.ps1"))
        else:
            curl = shim / "curl"
            curl.write_text("#!/bin/sh\nprintf 'request\\n' >> \"$QA_LOG\"\n"
                            "while [ $# -gt 0 ]; do if [ \"$1\" = -o ]; then /bin/cp \"$QA_ARCHIVE\" \"$2\"; exit $?; fi; shift; done\nexit 22\n")
            curl.chmod(0o755)
            self.env["PATH"] = str(shim) + os.pathsep + self.env["PATH"]

    def files(self, version, windows_layout=None):
        dll = "cublasLt64_12.dll" if self.windows else "../lib/libcublasLt.so.12"
        extras = []
        if windows_layout in ("v0.8.5", "v0.8.6"):
            extras += ["cudart64_12.dll"]
        if windows_layout == "v0.8.6":
            extras += ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"]
        if os.name == "nt":
            csc = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
            src, exe = self.work / "fixture.cs", self.work / "fixture.exe"
            checks = ''.join('if (File.ReadAllText(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "' +
                             sidecar + '")) != v) return 8;' for sidecar in extras)
            src.write_text('using System; using System.IO; class Fixture { static int Main() {'
                           'string v=File.ReadAllText(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "' + dll + '"));'
                           'if (v!="' + version + '" || v=="bad") return 9;' + checks +
                           'Console.WriteLine(v); return 0; }}')
            subprocess.run([str(csc), "/nologo", "/out:" + str(exe), str(src)], check=True)
            binary = exe.read_bytes()
        else:
            checks = ''.join('test "$(/bin/cat "$here/' + sidecar + '")" = "$v" || exit 8\n'
                             for sidecar in extras)
            binary = ('#!/bin/sh\nhere=$(/usr/bin/dirname "$(/usr/bin/readlink -f "$0")")\n'
                      'v=$(/bin/cat "$here/' + dll + '") || exit 8\n'
                      'test "$v" = "' + version + '" && test "$v" != bad || exit 9\n' +
                      checks + 'printf "%s\\n" "$v"\n').encode()
        out = {"bin/seppia.exe" if self.windows else "bin/seppia": binary,
               "LICENSE": b"fixture license", "THIRD_PARTY_NOTICES.txt": b"fixture notices"}
        if self.windows:
            out["bin/cublasLt64_12.dll"] = version.encode()
            for sidecar in extras:
                out["bin/" + sidecar] = version.encode()
        else:
            out["lib/libcublasLt.so.12"] = version.encode()
            out["lib/libcudart.so.12"] = version.encode()
            out["lib/cmake/Seppia/SeppiaConfig.cmake"] = b"official layout fixture"
        return out

    def pack(self, version, omit=None):
        payload = self.files(version)
        if omit:
            del payload[omit]
        if self.windows:
            with zipfile.ZipFile(self.fixture, "w") as z:
                for name, data in payload.items():
                    e = zipfile.ZipInfo(name)
                    e.create_system = 3
                    e.external_attr = (0o100755 if name.endswith(".exe") else 0o100644) << 16
                    z.writestr(e, data)
        else:
            with tarfile.open(self.fixture, "w:gz") as tar:
                for name, data in payload.items():
                    e = tarfile.TarInfo(name)
                    e.mode = 0o755 if name == "bin/seppia" else 0o644
                    e.size = len(data)
                    tar.addfile(e, io.BytesIO(data))

    def run_install(self, rollback=False, expect=True, extra=None, helper=False, modify_path=False):
        env = dict(self.env, **(extra or {}))
        if self.windows:
            ps = ("$ErrorActionPreference='Stop'; function Invoke-WebRequest { "
                  "param($Uri,$OutFile,[switch]$UseBasicParsing); "
                  "[IO.File]::AppendAllText($env:QA_LOG,\"request`n\");"
                  "[IO.File]::Copy($env:QA_ARCHIVE,$OutFile) }; ")
            if helper:
                ps += "& (Join-Path $env:SEPPIA_INSTALL_DIR '.seppia-releases/rollback.ps1')"
            else:
                ps += "& $env:QA_INSTALL " + ("-Rollback" if rollback else "-Cuda cu128" + ("" if modify_path else " -NoModifyPath"))
            cmd = [PWSH, "-NoProfile", "-NonInteractive", "-Command", ps]
        else:
            cmd = ([str(self.store / "rollback")] if helper else
                   ["sh", str(ROOT / "install.sh"), *(["--rollback"] if rollback else ["--cuda", "cu128"])])
        r = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=40)
        self.assertEqual(r.returncode == 0, expect, r.stdout)
        return r.stdout

    def version(self):
        exe = (self.store / "current/bin/seppia.exe" if self.windows else self.prefix / "bin/seppia")
        return subprocess.check_output([str(exe), "--version"], text=True).strip()

    def install(self, version):
        self.pack(version)
        self.run_install()
        self.assertEqual(self.version(), version)

    def test_upgrade_offline_rollback_and_matching_libraries(self):
        self.install("A")
        self.install("B")
        self.fixture.unlink()
        before = self.log.read_bytes()
        self.run_install(helper=True)
        self.assertEqual(self.version(), "A")
        self.run_install(rollback=True)
        self.assertEqual(self.version(), "B")
        self.assertEqual(self.log.read_bytes(), before)

    def current_path(self, relative):
        slot = self.store / ("current" if self.windows else "selected/current")
        return slot / relative

    def test_same_release_keeps_distinct_previous(self):
        self.install("A")
        self.install("B")
        archive = self.fixture.read_bytes()
        self.run_install()
        self.assertEqual(self.fixture.read_bytes(), archive)
        self.assertEqual(self.version(), "B")
        self.run_install(helper=True)
        self.assertEqual(self.version(), "A")

    def test_repair_keeps_last_healthy_previous(self):
        self.install("A")
        self.install("B")
        # The startup fixture does not read LICENSE; content integrity must
        # detect corruption even if --help still runs successfully.
        self.current_path("LICENSE").write_text("unexpected modification")
        self.assertEqual(self.version(), "B")
        self.install("C")
        self.run_install(helper=True)
        self.assertEqual(self.version(), "A")

    def test_reinstall_damaged_same_release_repairs_it(self):
        self.install("A")
        self.install("B")
        relative = "bin/cublasLt64_12.dll" if self.windows else "lib/libcublasLt.so.12"
        self.current_path(relative).unlink()
        self.run_install()
        self.assertEqual(self.version(), "B")
        self.run_install(helper=True)
        self.assertEqual(self.version(), "A")

    def test_rollback_does_not_retain_bad_current(self):
        self.install("A")
        self.install("B")
        self.current_path("LICENSE").write_text("corrupt")
        self.run_install(rollback=True)
        self.assertEqual(self.version(), "A")
        self.run_install(rollback=True, expect=False)
        self.assertEqual(self.version(), "A")

    def previous_path(self):
        return self.store / ("previous" if self.windows else "selected/previous")

    def test_missing_current_release_can_rollback(self):
        self.install("A")
        self.install("B")
        self.current_path("").resolve().rename(self.work / "lost-current")
        self.run_install(rollback=True)
        self.assertEqual(self.version(), "A")
        self.run_install(rollback=True, expect=False)
        self.assertEqual(self.version(), "A")

    def test_missing_current_release_preserves_previous_on_install(self):
        self.install("A")
        self.install("B")
        self.current_path("").resolve().rename(self.work / "lost-current")
        self.install("C")
        self.run_install(helper=True)
        self.assertEqual(self.version(), "A")

    def test_missing_previous_release_allows_install(self):
        self.install("A")
        self.install("B")
        self.previous_path().resolve().rename(self.work / "lost-previous")
        self.install("C")
        self.run_install(helper=True)
        self.assertEqual(self.version(), "B")

    def test_failure_preserves_current_and_previous(self):
        self.install("A")
        self.install("B")
        for problem in ["download", "truncated", "missing", "selfcheck"]:
            with self.subTest(problem=problem):
                self.pack("bad" if problem == "selfcheck" else "C", omit="LICENSE" if problem == "missing" else None)
                if problem == "download":
                    self.fixture.unlink()
                if problem == "truncated":
                    self.fixture.write_bytes(self.fixture.read_bytes()[:64])
                self.run_install(expect=False)
                self.assertEqual(self.version(), "B")
        self.run_install(rollback=True)
        self.assertEqual(self.version(), "A")

    def test_one_prior_generation_and_no_rollback_on_first_install(self):
        self.install("A")
        self.run_install(rollback=True, expect=False)
        self.assertEqual(self.version(), "A")
        self.install("B")
        self.install("C")
        self.run_install(rollback=True)
        self.assertEqual(self.version(), "B")
        if not self.windows:
            self.assertEqual(len(list(self.store.glob("release.*"))), 2)
            self.assertEqual(len(list(self.store.glob("pair.*"))), 1)
        else:
            self.assertFalse((self.store / "upgrade-backup").exists())

    def test_unrecognized_store_is_not_modified(self):
        self.store.mkdir(parents=True)
        sentinel = self.store / "current"
        sentinel.write_text("not an installation")
        self.pack("A")
        self.run_install(expect=False)
        self.assertEqual(sentinel.read_text(), "not an installation")
        self.assertEqual(list(self.store.iterdir()), [sentinel])

    def test_legacy_and_unowned_data_survive(self):
        for name, data in self.files("legacy").items():
            path = self.prefix / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            if name.endswith("seppia") or name.endswith(".exe"):
                path.chmod(0o755)
        unrelated = ["config/user.json", "models/weights", "lib/other.so", "bin/another-tool"]
        for name in unrelated:
            path = self.prefix / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("keep")
        self.install("new")
        self.run_install(helper=True)
        self.assertEqual(self.version(), "legacy")
        for name in unrelated:
            self.assertEqual((self.prefix / name).read_text(), "keep")


@unittest.skipUnless(LINUX, "Linux installer")
class LinuxInstall(InstallerCases, unittest.TestCase):
    def test_failed_activation_keeps_selected_pair(self):
        self.install("A")
        self.install("B")
        self.pack("C")
        # Fail only the final same-filesystem selector rename inside the installer process.
        (self.work / "sitecustomize.py").write_text(
            "import os\norig=os.replace\n"
            "def replace(s,d):\n"
            "    if str(d).endswith('/.seppia-releases/selected'): raise OSError('test: rename failed')\n"
            "    return orig(s,d)\nos.replace=replace\n")
        self.run_install(expect=False, extra={"PYTHONPATH": str(self.work)})
        self.assertEqual(self.version(), "B")
        self.run_install(rollback=True)
        self.assertEqual(self.version(), "A")

    def test_missing_current_and_public_entry_preserve_previous(self):
        self.install("A")
        self.install("B")
        self.current_path("").resolve().rename(self.work / "lost-current")
        (self.prefix / "bin/seppia").unlink()
        self.install("C")
        self.run_install(helper=True)
        self.assertEqual(self.version(), "A")

    def test_unsafe_release_references_are_not_treated_as_missing(self):
        self.install("A")
        self.install("B")
        previous = self.previous_path()
        # A missing but out-of-range path is not a legal unavailable slot.
        saved = os.readlink(previous)
        previous.unlink()
        previous.symlink_to("../../release.outside")
        self.pack("C")
        self.run_install(expect=False)
        self.assertEqual(self.version(), "B")
        previous.unlink()
        previous.symlink_to(saved)
        # A correctly formatted name that resolves through an extra symlink
        # is also invalid, whether or not its destination exists.
        bundle = previous.resolve()
        bundle.rename(self.work / "outside")
        bundle.symlink_to(self.work / "outside", target_is_directory=True)
        self.run_install(expect=False)
        self.run_install(rollback=True, expect=False)
        self.assertEqual(self.version(), "B")
        self.assertTrue((self.work / "outside/bin/seppia").is_file())

    def test_interrupted_legacy_migration_can_retry(self):
        for name, data in self.files("legacy").items():
            path = self.prefix / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            if name == "bin/seppia":
                path.chmod(0o755)
        self.pack("B")
        # Fail after the legacy bundle is selected, before the public link.
        (self.work / "sitecustomize.py").write_text(
            "import os\norig=os.replace\ndef replace(s,d):\n"
            "    if str(d) == os.environ['SEPPIA_INSTALL_DIR'] + '/bin/seppia': raise OSError('rename failed')\n"
            "    return orig(s,d)\nos.replace=replace\n")
        self.run_install(expect=False, extra={"PYTHONPATH": str(self.work)})
        self.assertEqual(self.version(), "legacy")
        self.run_install()
        self.assertEqual(self.version(), "B")
        self.run_install(helper=True)
        self.assertEqual(self.version(), "legacy")

    def test_first_install_interrupted_after_select_can_retry(self):
        self.pack("A")
        (self.work / "sitecustomize.py").write_text(
            "import os\norig=os.replace\ndef replace(s,d):\n"
            "    if str(d) == os.environ['SEPPIA_INSTALL_DIR'] + '/bin/seppia': os._exit(97)\n"
            "    return orig(s,d)\nos.replace=replace\n")
        self.run_install(expect=False, extra={"PYTHONPATH": str(self.work)})
        self.run_install()
        self.assertEqual(self.version(), "A")
        self.run_install(rollback=True, expect=False)

    def test_migration_interrupted_after_public_link_can_retry(self):
        for name, data in self.files("legacy").items():
            path = self.prefix / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            if name == "bin/seppia":
                path.chmod(0o755)
        self.pack("B")
        (self.work / "sitecustomize.py").write_text(
            "import os\norig=os.replace\ndef replace(s,d):\n"
            "    orig(s,d)\n"
            "    if str(d) == os.environ['SEPPIA_INSTALL_DIR'] + '/bin/seppia': os._exit(97)\n"
            "os.replace=replace\n")
        self.run_install(expect=False, extra={"PYTHONPATH": str(self.work)})
        self.assertEqual(self.version(), "legacy")
        self.run_install()
        self.assertEqual(self.version(), "B")
        self.run_install(helper=True)
        self.assertEqual(self.version(), "legacy")


@unittest.skipUnless(PWSH, "PowerShell not installed")
class WindowsInstall(InstallerCases, unittest.TestCase):
    windows = True

    def test_interrupted_activation_recovers_on_next_command(self):
        self.install("A")
        self.install("B")
        # State immediately before promoting the new candidate.
        (self.store / "previous").rename(self.store / "upgrade-backup")
        (self.store / "current").rename(self.store / "previous")
        fallback = self.store / "previous/bin/seppia.exe"
        self.assertEqual(subprocess.check_output([str(fallback)], text=True).strip(), "B")
        self.run_install(rollback=True)
        self.assertEqual(self.version(), "A")

    def test_adopt_historical_windows_runtime_layouts(self):
        for layout in ("v0.8.5", "v0.8.6"):
            with self.subTest(layout=layout):
                self.prefix = self.work / layout
                self.store = self.prefix / ".seppia-releases"
                self.env["SEPPIA_INSTALL_DIR"] = str(self.prefix)
                old = self.files(layout, windows_layout=layout)
                for name, data in old.items():
                    path = self.prefix / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    if name.endswith(".exe"):
                        path.chmod(0o755)
                unrelated = self.prefix / "bin/other-application.dll"
                unrelated.write_text("keep")
                self.install("new")
                self.run_install(helper=True)
                self.assertEqual(self.version(), layout)
                for name, data in old.items():
                    if name.startswith("bin/"):
                        self.assertEqual(self.current_path(name).read_bytes(), data)
                self.assertEqual(unrelated.read_text(), "keep")
                self.assertFalse(self.current_path("bin/other-application.dll").exists())

    def test_interrupted_rollback_retries_target_once(self):
        for stage in ("journal", "old moved", "target moved", "swap finished"):
            with self.subTest(stage=stage):
                self.install("A")
                self.install("B")
                current, previous = self.store / "current", self.store / "previous"
                swapping = self.store / "rollback-backup"
                journal = self.store / "rollback-pending"
                journal.write_text((previous / ".bundle-sha256").read_text())
                if stage != "journal":
                    current.rename(swapping)
                if stage in ("target moved", "swap finished"):
                    previous.rename(current)
                if stage == "swap finished":
                    swapping.rename(previous)
                self.run_install(rollback=True)
                self.assertEqual(self.version(), "A")
                self.assertFalse(journal.exists())
                self.assertFalse(swapping.exists())
                self.run_install(rollback=True)
                self.assertEqual(self.version(), "B")

    def test_pre_journal_interrupted_rollback_can_recover(self):
        self.install("A")
        self.install("B")
        (self.store / "current").rename(self.store / "rollback-backup")
        (self.store / "previous").rename(self.store / "current")
        self.run_install(rollback=True)
        self.assertEqual(self.version(), "A")

    @unittest.skipUnless(
        os.name == "nt" and os.environ.get("GITHUB_ACTIONS") == "true"
        and os.environ.get("SEPPIA_TEST_NATIVE_PATH") == "1",
        "User PATH integration runs only on an opted-in ephemeral Windows CI runner")
    def test_native_windows_path_install_and_rollback(self):
        import winreg

        # Only run on a disposable CI runner; restore registry type and value.
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0,
                            winreg.KEY_QUERY_VALUE | winreg.KEY_SET_VALUE) as key:
            try:
                saved = winreg.QueryValueEx(key, "Path")
            except FileNotFoundError:
                saved = None

            def check_path_version(version):
                user_path = winreg.QueryValueEx(key, "Path")[0]
                primary = str(self.store / "current/bin")
                fallback = str(self.store / "previous/bin")
                entries = user_path.split(";")
                self.assertEqual(os.path.normcase(entries[0]), os.path.normcase(primary))
                self.assertEqual(os.path.normcase(entries[1]), os.path.normcase(fallback))
                get_machine = '[Environment]::GetEnvironmentVariable("Path", "Machine")'
                machine = subprocess.check_output([PWSH, "-NoProfile", "-Command", get_machine], text=True).strip()
                env = dict(self.env)
                # A fresh process with the merged machine/user PATH, as a
                # new Windows session would receive from the registry.
                env["PATH"] = os.path.expandvars(machine + ";" + user_path)
                command = "(Get-Command seppia).Source; seppia --version"
                lines = subprocess.check_output([PWSH, "-NoProfile", "-Command", command],
                                                env=env, text=True).splitlines()
                self.assertEqual(os.path.normcase(lines[0]), os.path.normcase(str(self.store / "current/bin/seppia.exe")))
                self.assertEqual(lines[-1], version)

            try:
                self.pack("A")
                self.run_install(modify_path=True)
                check_path_version("A")
                self.pack("B")
                self.run_install(modify_path=True)
                check_path_version("B")
                self.run_install(helper=True)
                check_path_version("A")
            finally:
                if saved is None:
                    try:
                        winreg.DeleteValue(key, "Path")
                    except FileNotFoundError:
                        pass
                else:
                    winreg.SetValueEx(key, "Path", 0, saved[1], saved[0])

    def test_failed_switch_leaves_current_working(self):
        self.install("A")
        self.pack("B")
        # Simulate a blocked destination (before committing the candidate).
        (self.store / "previous").write_text("busy")
        self.run_install(expect=False)
        self.assertEqual(self.version(), "A")

    def test_lock_refuses_overlapping_activations(self):
        self.install("A")
        self.pack("B")
        cmd = ("$f=[IO.File]::Open((Join-Path $env:SEPPIA_INSTALL_DIR '.seppia-releases/lock'),"
               "'Open','ReadWrite','None'); Write-Output 'ready'; [Console]::ReadLine() | Out-Null; $f.Dispose()")
        with subprocess.Popen([PWSH, "-NoProfile", "-Command", cmd], env=self.env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True) as lock:
            try:
                self.assertEqual(lock.stdout.readline().strip(), "ready")
                self.run_install(expect=False)
                self.assertEqual(self.version(), "A")
            finally:
                lock.communicate("\n", timeout=15)


if __name__ == "__main__":
    unittest.main()
