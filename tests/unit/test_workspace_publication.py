"""The preflight manifest remains authoritative until workspace publication."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "core" / "src"))
from PIL import Image

from anima_core.contracts import sha256_json
from anima_core.db import StateDatabase
from anima_core.job_preflight import JobPreparationService, JobPreflightError
from anima_core.workspace import prepare_dataset
from tests.unit import test_job_preflight as fixtures


@contextmanager
def prepared(root: Path, *, copy: bool):
    source = root / "dataset"
    output = root / "destination" if copy else None
    source.mkdir()
    if output:
        output.mkdir()
    Image.new("RGB", (3, 3), "white").save(source / "1.png")
    (source / "1.json").write_bytes(b'{"tags":["smile"]}')
    (source / "1.txt").write_bytes(b"existing, text")
    catalog, _ = fixtures._write_test_resource_library(root, include_ocr=False)
    config = fixtures.JobPreflightTests()._ocr_config(source, enabled=False)
    config["nl"]["enabled"] = False
    if output:
        config.update(workMode="full_copy", outputRoot=str(output))
    with closing(JobPreparationService(root / "state.db", resource_catalog=catalog)) as service:
        job = service.preflight(config).jobId
        yield source, output, service, job


class WorkspacePublicationTests(unittest.TestCase):
    def test_confirm_refuses_inconsistent_frozen_job_before_accessing_resources_or_output(self):
        for mismatch in ("invalid_json", "duplicate", "batch", "schema", "output", "dataset_key"):
            with self.subTest(mismatch=mismatch), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                with prepared(root, copy=True) as (source, output, service, job):
                    with closing(StateDatabase.open(root / "state.db")) as db:
                        row = db.get_job(job)
                        raw = json.loads(row["config_json"])
                        digest = row["config_hash"]
                        schema = row["config_schema_version"]
                        key = row["dataset_root_key"]
                        if mismatch == "batch":
                            raw["moduleBatchSize"]["export"] = 2 if raw["moduleBatchSize"]["export"] == 1 else 1
                        elif mismatch == "output":
                            raw["outputRoot"] = str(root / "other")
                            digest = sha256_json(raw)
                        elif mismatch == "schema":
                            schema = 9
                        elif mismatch == "dataset_key":
                            key += "_other"
                        frozen = "{" if mismatch == "invalid_json" else json.dumps(raw)
                        if mismatch == "duplicate":
                            frozen = '{"schemaVersion":9,' + frozen[1:]
                        db.connection.execute(
                            """UPDATE jobs SET config_json=?,config_hash=?,config_schema_version=?,dataset_root_key=?
                               WHERE job_id=?""", (frozen, digest, schema, key, job),
                        )
                    with patch.object(service.resource_catalog, "scan", wraps=service.resource_catalog.scan) as scan:
                        with self.assertRaisesRegex(JobPreflightError, "JobConfig"):
                            service.confirm_workspace(job, confirmed=True, confirmed_rebuild=False)
                        scan.assert_not_called()
                    self.assertFalse((root / "other").exists())
                    self.assertEqual([], list(output.iterdir()))
                    self.assertEqual({"1.png", "1.txt", "1.json"}, {p.name for p in source.iterdir()})
                    with closing(StateDatabase.open(root / "state.db")) as db:
                        row = db.get_job(job)
                        self.assertEqual((frozen, digest, "ready"), (row["config_json"], row["config_hash"], row["status"]))
                        self.assertEqual(0, db.connection.execute("SELECT COUNT(*) FROM dataset_claims").fetchone()[0])

    def test_preflight_changes_cannot_be_accepted_as_the_new_baseline(self):
        for copy in (True, False):
            for suffix in (".png", ".txt", ".json"):
                with self.subTest(copy=copy, suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    with prepared(root, copy=copy) as (source, output, service, job):
                        path = source / ("1" + suffix)
                        if suffix == ".png":
                            # Even identical metadata must not authorize a replacement file.
                            before = path.stat()
                            replacement = source / "new.png"
                            shutil.copy2(path, replacement)
                            replacement.replace(path)
                            self.assertFalse(os.path.samestat(before, path.stat()))
                        elif suffix == ".txt":
                            path.unlink()
                        else:
                            path.write_bytes(b'{"tags":["other"]}')
                        expected = {p.name: p.read_bytes() for p in source.iterdir()}
                        old_target = output.stat() if output else None
                        with self.assertRaisesRegex(JobPreflightError, r"1\.(png|txt|json)"):
                            service.confirm_workspace(job, confirmed=True, confirmed_rebuild=False)
                        self.assertEqual(expected, {p.name: p.read_bytes() for p in source.iterdir()})
                        if output:
                            self.assertTrue(os.path.samestat(old_target, output.stat()))
                            self.assertEqual([], list(output.iterdir()))
                        with closing(StateDatabase.open(root / "state.db")) as db:
                            row = db.get_job(job)
                            self.assertIsNone(row["overlay_root"])
                            self.assertEqual("failed", row["status"])
                            self.assertEqual(0, db.connection.execute("SELECT COUNT(*) FROM dataset_claims").fetchone()[0])

    def test_copy_is_verified_before_replacing_an_empty_output(self):
        for suffix in (".png", ".json", ".txt"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                with prepared(root, copy=True) as (source, output, service, job):
                    assert output is not None
                    identity = output.stat()
                    real = shutil.copy2

                    def corrupt(src, dst, *args, **kwargs):
                        result = real(src, dst, *args, **kwargs)
                        if Path(src).suffix == suffix:
                            Path(dst).write_bytes(b"truncated")
                        return result

                    with patch("anima_core.workspace.shutil.copy2", side_effect=corrupt):
                        with self.assertRaisesRegex((JobPreflightError, OSError), r"1\.(png|txt|json)"):
                            service.confirm_workspace(job, confirmed=True, confirmed_rebuild=False)
                    self.assertTrue(os.path.samestat(identity, output.stat()))
                    self.assertEqual([], list(output.iterdir()))
                    self.assertFalse(list(root.glob(".destination.anima-copy-*")))
                    self.assertEqual(b"existing, text", (source / "1.txt").read_bytes())

    def test_workspace_reports_verified_files_without_reopening_the_same_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with prepared(root, copy=True) as (source, output, service, job):
                reports, reads = [], []
                original = Path.open

                def observe(path, *args, **kwargs):
                    if path == source / "1.json":
                        reads.append(str(path))
                    return original(path, *args, **kwargs)

                with patch.object(Path, "open", observe):
                    service.confirm_workspace(job, confirmed=True, confirmed_rebuild=False, report=lambda *value: reports.append(value))
                self.assertEqual(1, len(reads))
                self.assertIn(("workspace_check", 1, 1), reports)
                self.assertIn(("workspace_copy", 3, None), reports)
                self.assertIn(("workspace_verify", 1, 1), reports)
                self.assertLess(reports.index(("workspace_check", 1, 1)), reports.index(("workspace_copy", 3, None)))
                self.assertEqual((source / "1.json").read_bytes(), (output / "1.json").read_bytes())

    def test_bounded_copy_reports_on_the_owner_and_preserves_empty_subdirectories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            (source / "empty" / "sub").mkdir(parents=True)
            for index in range(70):
                (source / f"{index:02}.txt").write_bytes(bytes([index]))
            caller, threads, seen = threading.get_ident(), set(), []
            real = shutil.copy2

            def observe(src, dst, *args, **kwargs):
                threads.add(threading.get_ident())
                return real(src, dst, *args, **kwargs)

            def progress(item):
                self.assertEqual(caller, threading.get_ident())
                self.assertEqual(len(seen) + 1, item.files)
                seen.append(item.currentRelativePath)

            with patch("anima_core.workspace.shutil.copy2", side_effect=observe):
                result = prepare_dataset(source, root / "copy", "full_copy", "bounded", progress)
            self.assertNotIn(caller, threads)
            self.assertLessEqual(len(threads), 4)
            self.assertEqual(70, len(set(seen)))
            self.assertEqual((70, 70), (result.files, result.bytes))
            self.assertTrue((result.datasetRoot / "empty" / "sub").is_dir())
            for index in range(70):
                self.assertEqual(bytes([index]), (result.datasetRoot / f"{index:02}.txt").read_bytes())
