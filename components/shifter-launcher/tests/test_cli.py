from contextlib import redirect_stdout
from io import BytesIO, StringIO
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from shifter_launcher import cli


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def test_install_lock_serializes_and_releases_after_error(self):
        started = threading.Event()
        acquired = threading.Event()

        def contender():
            started.set()
            with cli.install_lock(self.root):
                acquired.set()

        worker = threading.Thread(target=contender, daemon=True)
        with self.assertRaisesRegex(RuntimeError, "install failed"):
            with cli.install_lock(self.root):
                worker.start()
                self.assertTrue(started.wait(5))
                self.assertFalse(acquired.wait(0.3))
                raise RuntimeError("install failed")
        worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertTrue(acquired.is_set())

    def test_latest_manifest_and_versioned_asset(self):
        wheel = b"wheel content"
        asset = {"name": "engine.whl", "sha256": hashlib.sha256(wheel).hexdigest()}
        manifest = {
            "schema": 1,
            "tag": "v0.2.0",
            "targets": {"linux-x86_64-cuda": {"wheel": asset}},
        }
        with patch.object(cli, "urlopen", side_effect=[BytesIO(json.dumps(manifest).encode()), BytesIO(wheel)]) as open_url:
            tag, entry = cli.release_manifest(None)
            path = cli.fetch_asset(tag, entry["wheel"], self.root)
        self.assertEqual(path.read_bytes(), wheel)
        self.assertEqual(
            [call.args[0] for call in open_url.call_args_list],
            [
                cli.RELEASES + "/latest/download/runtime-manifest.json",
                cli.RELEASES + "/download/v0.2.0/engine.whl",
            ],
        )

    def test_source_build_dispatches_without_initializing(self):
        args = ["serve", "model.gguf"]
        with (
            patch.object(cli, "bundled_engine") as bundled,
            patch.object(cli, "release_manifest") as manifest,
            redirect_stdout(StringIO()),
        ):
            engine = bundled.return_value
            engine.return_value = 0
            self.assertEqual(cli.main(args), 0)
            self.assertEqual(cli.main(["init"]), 0)
        engine.assert_called_once_with(args)
        manifest.assert_not_called()

    def test_first_serve_initializes_and_reuses_runtime(self):
        args = ["serve", "model.gguf", "--port", "9000"]
        python = self.root / "versions/v0.1.0/env/bin/python"

        def install(root, tag, entry):
            python.parent.mkdir(parents=True)
            python.touch()
            return tag

        with (
            patch.object(cli, "bundled_engine", return_value=None),
            patch.object(cli, "runtime_root", return_value=self.root),
            patch.object(cli, "check_platform"),
            patch.object(cli, "release_manifest", return_value=("v0.1.0", {})) as manifest,
            patch.object(cli, "install_runtime", side_effect=install),
            patch.object(cli.os, "execve") as dispatch,
            patch("sys.stdout", new_callable=StringIO),
            patch("sys.stderr", new_callable=StringIO),
        ):
            self.assertEqual(cli.main(["serve", "--help"]), 0)
            manifest.assert_not_called()
            cli.main(args)
            cli.main(args)
        manifest.assert_called_once_with(None)
        self.assertEqual(dispatch.call_count, 2)
        for call in dispatch.call_args_list:
            self.assertEqual(call.args[:2], (str(python), [str(python), "-I", "-m", "shifter.cli", *args]))

    def test_init_update_failed_update_and_rollback(self):
        def stage(root, tag, entry):
            path = root / "versions" / tag
            (path / "env/bin").mkdir(parents=True)
            (path / "env/bin/python").touch()
            (path / "tag").write_text(tag)
            return tag

        releases = [("v0.2.0", {}), ("v0.3.0", {}), ("v0.4.0", {})]
        with patch.object(cli, "check_platform"), patch.object(cli, "release_manifest", side_effect=releases) as manifest:
            with patch.object(cli, "install_runtime", side_effect=stage), redirect_stdout(StringIO()):
                cli.manage(self.root, "init")
                cli.manage(self.root, "init")
                cli.manage(self.root, "update")
            self.assertEqual(manifest.call_count, 2)
            with patch.object(cli, "install_runtime", side_effect=ValueError("checksum mismatch")):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    cli.manage(self.root, "update")
            self.assertEqual(cli.read_state(self.root), {"current": "v0.3.0", "previous": "v0.2.0"})
            with redirect_stdout(StringIO()):
                cli.manage(self.root, "rollback")
        self.assertEqual(cli.read_state(self.root), {"current": "v0.2.0", "previous": "v0.3.0"})


if __name__ == "__main__":
    unittest.main()
