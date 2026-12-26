#!/usr/bin/env python3
"""Offline regression tests for the Nix release updater."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

import update_nix_release as updater

PINNED = {
    "version": "0.8.9",
    "hashes": {"cu128": "1" * 64, "cu134": "2" * 64},
}
NEXT = {
    "version": "0.8.10",
    "hashes": {"cu128": "a" * 64, "cu134": "b" * 64},
}


def release_for(manifest):
    tag = "v" + manifest["version"]
    assets = []
    for variant, digest in manifest["hashes"].items():
        name = f"seppia-linux-x86_64-{variant}.tar.gz"
        assets.append({
            "name": name,
            "state": "uploaded",
            "size": 1024,
            "digest": "sha256:" + digest,
            "browser_download_url": f"{updater.DOWNLOAD_ROOT}/{tag}/{name}",
        })
    # Official releases can include Windows archives, legacy aliases and sums.
    assets.extend([{"name": "SHA256SUMS.txt"}, {"name": "seppia-linux-x86_64.tar.gz"}])
    return {"tag_name": tag, "draft": False, "prerelease": False, "assets": assets}


class UpdateReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "release.json"
        # Noncanonical JSON layout verifies a true no-op does not rewrite bytes.
        self.original = (json.dumps(PINNED) + "\n").encode()
        self.path.write_bytes(self.original)

    def run_update(self, release):
        with (
            patch.object(updater, "MANIFEST", self.path),
            patch.object(updater, "urlopen", return_value=io.BytesIO(json.dumps(release).encode())) as fetch,
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            result = updater.main()
        return result, fetch

    def assert_rejected(self, release):
        result, _ = self.run_update(release)
        self.assertEqual(result, 1)
        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_numeric_upgrade_and_exact_manifest(self):
        release = release_for(NEXT)
        # Ignore order of API assets and unrelated releases.
        release["assets"].reverse()
        result, fetch = self.run_update(release)
        self.assertEqual(result, 0)
        self.assertEqual(self.path.read_text(), json.dumps(NEXT, indent=2) + "\n")
        request = fetch.call_args.args[0]
        self.assertEqual(request.full_url, updater.API_URL)
        self.assertEqual(fetch.call_args.kwargs["timeout"], 30)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_current_release_is_byte_for_byte_noop(self):
        result, _ = self.run_update(release_for(PINNED))
        self.assertEqual(result, 0)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_same_version_changed_hash_rejected(self):
        manifest = copy.deepcopy(PINNED)
        manifest["hashes"]["cu134"] = "3" * 64
        self.assert_rejected(release_for(manifest))

    def test_downgrade_rejected(self):
        self.assert_rejected(release_for({**PINNED, "version": "0.8.8"}))

    def test_invalid_release_metadata(self):
        for fields in (
            {"draft": True}, {"prerelease": True}, {"draft": None},
            {"tag_name": "v0.08.10"}, {"tag_name": "v0.8.10-rc1"},
            {"tag_name": "0.8.10"}, {"tag_name": "v0.8"},
            {"assets": None}, {"assets": [None]},
        ):
            with self.subTest(fields=fields):
                self.assert_rejected({**release_for(NEXT), **fields})
        self.assert_rejected({"message": "API rate limit exceeded"})

    def test_missing_or_duplicate_cuda_asset(self):
        for index in (0, 1):
            with self.subTest(index=index):
                release = release_for(NEXT)
                release["assets"].pop(index)
                self.assert_rejected(release)
                release = release_for(NEXT)
                release["assets"].append(copy.deepcopy(release["assets"][index]))
                self.assert_rejected(release)

    def test_invalid_asset_never_partially_updates(self):
        for fields in (
            {"digest": None}, {"digest": "sha512:" + "a" * 64},
            {"digest": "sha256:" + "g" * 64}, {"digest": "sha256:" + "A" * 64},
            {"digest": "sha256:" + "a" * 63},
            {"state": "new"}, {"size": 0}, {"size": True},
            {"browser_download_url": "https://example.com/seppia.tar.gz"},
            {"browser_download_url": f"{updater.DOWNLOAD_ROOT}/v0.8.9/seppia-linux-x86_64-cu134.tar.gz"},
        ):
            with self.subTest(fields=fields):
                release = release_for(NEXT)
                release["assets"][1].update(fields)
                self.assert_rejected(release)

    def test_invalid_existing_manifest_fails_before_fetching(self):
        for value in (
            "{not json", json.dumps({"version": "0.8.9", "hashes": {"cu128": "1" * 64}}),
            json.dumps({**PINNED, "version": "v0.8.9"}),
            json.dumps({**PINNED, "hashes": {"cu128": "1", "cu134": "2" * 64}}),
        ):
            with self.subTest(value=value):
                self.path.write_text(value)
                result, fetch = self.run_update(release_for(NEXT))
                self.assertEqual(result, 1)
                fetch.assert_not_called()
                self.assertEqual(self.path.read_text(), value)

    def test_network_failure_does_not_modify_pin(self):
        with (
            patch.object(updater, "MANIFEST", self.path),
            patch.object(updater, "urlopen", side_effect=URLError("offline")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(updater.main(), 1)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_replace_failure_cleans_temporary_and_keeps_pin(self):
        with patch.object(updater.os, "replace", side_effect=OSError("write denied")):
            self.assert_rejected(release_for(NEXT))

    def test_checked_in_manifest_uses_same_schema(self):
        updater.validate_manifest(json.loads(updater.MANIFEST.read_text()))


if __name__ == "__main__":
    unittest.main()
