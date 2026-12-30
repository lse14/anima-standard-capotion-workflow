"""Serialized core orchestration for the worker modules already wired in core."""
from __future__ import annotations

import os
import threading
from contextlib import closing, nullcontext
from pathlib import Path
from typing import Callable

from .contracts import (
    NL_MOSS_PROMPT_VERSION,
    job_config_supports_ocr_device,
    job_config_supports_token_budget,
    pipeline_module_ids,
)
from .count_review_service import CountReviewService
from .credentials import CredentialStoreError, DpapiCredentialStore
from .db import StateDatabase
from .export_commit import ExportCommitCoordinator, ExportCommitStopped
from .job_config import frozen_config
from .launcher import WorkerLaunchError, WorkerLauncher
from .lifecycle import JobOperationBusy, JobOperations, finish_stopped_cancellation
from .locks import RetainedDatasetLocks
from .nl_profiles import NlApiProfileStore, NlProfileError, NlProfileRollbackError
from .nl_runtime import NlApiCredentials, request_policy
from .overlay import OverlayLayout
from .pipeline_dispatch import PipelineDispatchMixin, PipelineError, _RUNTIMES
from .pipeline_recovery import PipelineRecoveryMixin, _is_unstarted_paused_summary
from .resource_catalog import ResourceCatalog, default_resource_library_root
from .scheduler import FINAL_MODULE_STATUSES, QUEUE_STOP_STATUSES, BoundedScheduler, SchedulerError
from .stdio_transport import StdioJsonlTransportError
from .file_progress import FileProgress
from .gpu_temperature import GpuGuard
from .token_budget_gate import verify_export_budget


def default_install_root() -> Path:
    """Locate only the distributed runtime root, never a Python installation."""
    configured = os.environ.get("ANIMA_INSTALL_ROOT")
    candidates = ([Path(configured)] if configured else []) + list(Path(__file__).resolve().parents)
    for candidate in candidates:
        if (candidate / "manifests" / "runtimes" / "core.json").is_file():
            return candidate
        if (candidate / ".runtime-build" / "manifests" / "runtimes" / "core.json").is_file():
            return candidate / ".runtime-build"
    raise PipelineError("distributed embedded runtime manifests are unavailable")


def _frozen_v10_config(job: object) -> dict[str, object]:
    try:
        return frozen_config(job).to_dict()
    except (ValueError, TypeError) as exc:
        raise PipelineError(str(exc)) from exc


def _require_open(operations: JobOperations) -> None:
    # Called under the same lock used for shutdown's thread snapshot.
    if operations.closing.is_set():
        raise PipelineError("the application is closing")


def _forced_cuda_start_gate(service: "PipelineService", job_id: str, job: object) -> None:
    config = _frozen_v10_config(job)
    if not job_config_supports_ocr_device(config.get("schemaVersion")):
        return
    ocr = config.get("ocr")
    if not isinstance(ocr, dict) or ocr.get("enabled") is not True or ocr.get("device") != "cuda":
        return
    try:
        overlay_root = job["overlay_root"]  # type: ignore[index]
    except (KeyError, TypeError) as exc:
        raise PipelineError("prepared job has no annotation overlay") from exc
    if not isinstance(overlay_root, str) or not overlay_root:
        raise PipelineError("prepared job has no annotation overlay")
    binding_path = OverlayLayout.open_existing(overlay_root, job_id).resource_path("ocr-runtime-binding-v1.json")
    if binding_path.exists():
        return
    try:
        launch, _ = service._resolve_ocr_runtime("ocr-paddle-gpu")
        service._probe_ocr_gpu_runtime(launch, service.install_root)
    except Exception as exc:
        raise PipelineError(
            "The OCR CUDA runtime is unavailable or incompatible with this GPU. Choose Auto or CPU."
        ) from exc


class PipelineService(PipelineRecoveryMixin, PipelineDispatchMixin):
    """Owns background threads, while individual runners own bounded module work."""

    def __init__(
        self,
        database_path: str | Path,
        *,
        install_root: str | Path | None = None,
        profile_store: NlApiProfileStore | None = None,
        credential_store: DpapiCredentialStore | None = None,
        resource_catalog: ResourceCatalog | None = None,
        launcher_factory: Callable[[Path], WorkerLauncher] | None = None,
    ) -> None:
        self.database_path = Path(database_path)
        self.install_root = Path(install_root) if install_root is not None else default_install_root()
        self.resource_catalog = resource_catalog or ResourceCatalog(default_resource_library_root(self.install_root))
        self.resource_root = self.resource_catalog.root
        self.profile_store = profile_store or NlApiProfileStore()
        self.credential_store = credential_store or DpapiCredentialStore()
        self.launcher_factory = launcher_factory or (
            lambda root: WorkerLauncher.from_install_root(root, resource_root=self.resource_root)
        )
        self._lock = threading.Lock()
        self._threads: dict[str, threading.Thread] = {}
        self.file_progress = FileProgress()
        self.gpu_guard = GpuGuard()
        self.job_operations = JobOperations()
        self._recovery_locks = RetainedDatasetLocks()

    def update_nl_api_config(self, job_id: str, payload: dict[str, object]) -> dict[str, object]:
        """Queue a connection-only API revision for the next NL batch.

        The immutable JobConfig remains untouched.  A worker that has already
        started its current batch continues with its existing hello revision;
        the queued revision is exposed to the control plane immediately.
        """
        with self.profile_store.edit():
            database = StateDatabase.open(self.database_path)
            try:
                job = database.get_job(job_id)
                if str(job["status"]) not in {"running", "paused", "reviewing", "preparing_workspace"}:
                    raise PipelineError("NL API settings can only change before or during an active task")
                task_revision = database.get_nl_api_task_revision(job_id)
                expected = payload.get("expectedTaskRevision")
                if type(expected) is not int or expected != task_revision:
                    raise PipelineError("api_task_revision_conflict")
                profile_id = payload.get("profileId")
                profile = next((item for item in self.profile_store.load_all() if item.profileId == profile_id), None)
                if profile is None:
                    raise PipelineError("NL API profile does not exist")
                expected_profile = payload.get("expectedProfileRevision")
                if type(expected_profile) is not int or profile.revision != expected_profile:
                    raise PipelineError("profile_revision_conflict")
                try:
                    request_policy(payload.get("policy", {}), batch_size=1, sample_count=int(job["sample_count"]))
                except ValueError as exc:
                    raise PipelineError(str(exc)) from exc
                profile_snapshot = self.profile_store.snapshot_document()
                updated = None
                try:
                    with database.transaction(immediate=True):
                        if database.get_nl_api_task_revision(job_id) != expected:
                            raise PipelineError("api_task_revision_conflict")
                        if database.get_job(job_id)["status"] not in {"running", "paused", "reviewing", "preparing_workspace"}:
                            raise PipelineError("NL API settings can only change before or during an active task")
                        updated = self.profile_store.save(
                            type(profile)(
                                profile.profileId, str(payload["endpoint"]), str(payload["model"]),
                                payload.get("backupModel") if isinstance(payload.get("backupModel"), str) else None,
                                str(payload["credentialRef"]), "", dict(payload.get("policy", {})),
                                profile.name, str(payload.get("protocol", profile.protocol)),
                                str(payload.get("providerLabel", profile.providerLabel)), str(payload.get("jsonMode", profile.jsonMode)),
                                profile.revision, profile.updatedAt,
                            ),
                            expected_revision=profile.revision,
                        )
                        next_revision = task_revision + 1
                        runtime = {
                            "profileId": updated.profileId, "revision": updated.revision,
                            "protocol": updated.protocol, "providerLabel": updated.providerLabel,
                            "endpoint": updated.endpoint, "model": updated.model, "backupModel": updated.backupModel,
                            "credentialRef": updated.apiCredentialRef, "jsonMode": updated.jsonMode,
                            "policy": updated.policy, "appliedAt": updated.updatedAt,
                        }
                        database.set_nl_api_runtime_override(
                            job_id, {"taskRevision": next_revision, "runtime": runtime},
                        )
                except Exception:
                    if updated is not None:
                        try:
                            self.profile_store.restore_document(profile_snapshot)
                        except Exception as rollback_error:
                            raise NlProfileRollbackError("NL API profile rollback failed") from rollback_error
                    raise
                return {"taskRevision": next_revision, "profileRevision": updated.revision, "apiRuntime": runtime, "effective": "next_batch"}
            except NlProfileError as exc:
                raise PipelineError("NL API profile is invalid or unavailable") from exc
            finally:
                database.close()

    def pending_nl_api_credentials(
        self, job_id: str, *, database: StateDatabase | None = None,
    ) -> NlApiCredentials | None:
        # In the hot path this is the runner's own thread-local connection.
        with (nullcontext(database) if database is not None else closing(StateDatabase.open(self.database_path))) as db:
            pending = db.get_nl_api_runtime_override(job_id)
        if not isinstance(pending, dict) or type(pending.get("taskRevision")) is not int:
            return None
        runtime = pending.get("runtime")
        if not isinstance(runtime, dict):
            return None
        try:
            secret = self.credential_store.load(str(runtime["credentialRef"]))
            return NlApiCredentials.from_runtime(runtime, secret, task_revision=pending["taskRevision"])
        except (CredentialStoreError, KeyError, TypeError, ValueError):
            return None

    def mark_nl_api_runtime_applied(
        self, job_id: str, credentials: NlApiCredentials, *, database: StateDatabase | None = None,
    ) -> None:
        with (nullcontext(database) if database is not None else closing(StateDatabase.open(self.database_path))) as db:
            with db.transaction(immediate=True):
                pending = db.get_nl_api_runtime_override(job_id)
                if (not isinstance(pending, dict) or credentials.taskRevision is None
                        or pending.get("taskRevision") != credentials.taskRevision):
                    return
                runtime = pending.get("runtime")
                if isinstance(runtime, dict) and runtime.get("revision") == credentials.revision:
                    db.apply_nl_api_runtime_override(job_id, runtime)

    def start(self, job_id: str) -> None:
        try:
            with self.job_operations.claim(job_id, starting=True), closing(StateDatabase.open(self.database_path)) as database:
                with self._lock:
                    if job_id in self._threads:
                        raise PipelineError("job pipeline is already running")
                job = database.get_job(job_id)
                if job["status"] != "preparing_workspace":
                    raise PipelineError("only a prepared workspace can start its module pipeline")
                # The GPU probe may take seconds. Hold only this job's claim,
                # without a database transaction or the global control lock.
                _forced_cuda_start_gate(self, job_id, job)
                with self._lock:
                    _require_open(self.job_operations)
                    current = database.get_job(job_id)
                    if job_id in self._threads or any(
                        current[key] != job[key] for key in ("status", "config_hash", "config_json", "overlay_root")
                    ):
                        raise PipelineError("prepared workspace changed during startup")
                    thread = threading.Thread(
                        target=self._thread_main, args=(job_id, False), daemon=True, name=f"anima-{job_id[:12]}",
                    )
                    self._threads[job_id] = thread
                    try:
                        thread.start()
                    except Exception:
                        self._threads.pop(job_id, None)
                        raise
        except JobOperationBusy as exc:
            raise PipelineError(str(exc)) from exc

    def is_running(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._threads

    @staticmethod
    def _active_module_status(module_id: object) -> str:
        if module_id == "export":
            return "exporting"
        if module_id == "count_review" or module_id in _RUNTIMES:
            return "running"
        raise PipelineError("only an active worker module can change pause state")

    def pause(self, job_id: str) -> bool:
        """Persist a cooperative pause for the active worker module."""
        with self._lock:
            database = StateDatabase.open(self.database_path)
            try:
                job = database.get_job(job_id)
                if job_id not in self._threads:
                    raise PipelineError("only a running worker module can pause")
                module_id = job["current_module_id"]
                active_status = self._active_module_status(module_id)
                if job["status"] != active_status:
                    raise PipelineError("only a running worker module can pause")
                try:
                    database.pause_active_module(job_id, str(module_id), active_status=active_status)
                except ValueError as exc:
                    raise PipelineError(str(exc)) from exc
            finally:
                database.close()
            return True

    def pause_module(self, job_id: str, module_id: str) -> str:
        """Pause the active module or persist an enabled later-module pre-pause."""
        with self._lock:
            database = StateDatabase.open(self.database_path)
            try:
                job = database.get_job(job_id)
                try:
                    module_order = pipeline_module_ids(int(job["config_schema_version"]))
                    current_module_id = str(job["current_module_id"])
                    target_index = module_order.index(module_id)
                    current_index = module_order.index(current_module_id)
                except (TypeError, ValueError) as exc:
                    raise PipelineError("task has no controllable current module") from exc
                if target_index < current_index:
                    raise PipelineError("only an unfinished module can be paused")
                if target_index == current_index:
                    if job_id not in self._threads:
                        raise PipelineError("only a running worker module can pause")
                    active_status = self._active_module_status(module_id)
                    if job["status"] != active_status:
                        raise PipelineError("only a running worker module can pause")
                    try:
                        database.pause_active_module(job_id, module_id, active_status=active_status)
                    except ValueError as exc:
                        raise PipelineError(str(exc)) from exc
                    return "paused"
                if job["status"] not in {"running", "exporting"}:
                    raise PipelineError("only a running task can pre-pause a later module")
                try:
                    BoundedScheduler(database).pause_future_module(
                        job_id, module_id, total=database.count_module_samples(job_id, module_id),
                    )
                except (SchedulerError, ValueError) as exc:
                    raise PipelineError(str(exc)) from exc
                return "paused"
            finally:
                database.close()

    def resume_module(self, job_id: str, module_id: str) -> str:
        """Cancel a later pre-pause or resume the exact current module."""
        resume_current = False
        with self._lock:
            database = StateDatabase.open(self.database_path)
            try:
                job = database.get_job(job_id)
                try:
                    module_order = pipeline_module_ids(int(job["config_schema_version"]))
                    current_module_id = str(job["current_module_id"])
                    target_index = module_order.index(module_id)
                    current_index = module_order.index(current_module_id)
                except (TypeError, ValueError) as exc:
                    raise PipelineError("task has no controllable current module") from exc
                if target_index < current_index:
                    raise PipelineError("only an unfinished module can be resumed")
                if target_index > current_index:
                    if job["status"] not in {"running", "exporting", "paused", "reviewing"}:
                        raise PipelineError("only a running task can resume a later module")
                    try:
                        BoundedScheduler(database).cancel_future_pause(job_id, module_id)
                    except (SchedulerError, ValueError) as exc:
                        raise PipelineError(str(exc)) from exc
                    return "pending"
                resume_current = True
            finally:
                database.close()
        if resume_current:
            self.resume(job_id)
            return "running"
        raise AssertionError("module resume did not select a control path")

    def resume(self, job_id: str) -> bool:
        """Resume a paused current module, starting a thread only when needed."""
        with self._lock:
            _require_open(self.job_operations)
            if job_id in self._threads:
                raise PipelineError("task pipeline is still settling; retry resume")
            resuming_token_budget_review = False
            resuming_prepaused_module = False
            prepaused_total: int | None = None
            resume_target_status: str | None = None
            database = StateDatabase.open(self.database_path)
            try:
                job = database.get_job(job_id)
                _frozen_v10_config(job)
                module_id = job["current_module_id"]
                if job["status"] == "reviewing" and module_id == "token_budget":
                    resuming_token_budget_review = True
                    config = _frozen_v10_config(job)
                    if not job_config_supports_token_budget(config.get("schemaVersion")):
                        raise PipelineError("only a Token Budget-capable review can continue to Export")
                    if database.count_unresolved_blocking_issues(job_id):
                        return False
                    # The pipeline thread verifies the full working set once before
                    # Export. Never perform dataset IO while holding the service lock.
                    with database.transaction(immediate=True):
                        current = database.get_job(job_id)
                        if current["status"] in {"cancelling", "cancelled_recoverable"}:
                            return False
                        if current["status"] != "reviewing" or current["current_module_id"] != "token_budget":
                            raise PipelineError("Token Budget review state changed before resume")
                        database.set_job_status(job_id, "exporting", current_module_id="export", resume_status=None)
                    thread = threading.Thread(
                        target=self._thread_main, args=(job_id, True), daemon=True, name=f"anima-{job_id[:12]}",
                    )
                    self._threads[job_id] = thread
                else:
                    resume_target_status = self._active_module_status(module_id)
                    if job["status"] != "paused" or job["resume_status"] != resume_target_status:
                        raise PipelineError("only a paused worker module can resume")
                    try:
                        summary = database.module_summary(job_id, str(module_id))
                        if _is_unstarted_paused_summary(summary):
                            prepaused_total = int(summary["total"])
                            database.resume_prepaused_module(
                                job_id, str(module_id), target_status=resume_target_status, total=prepaused_total,
                            )
                            resuming_prepaused_module = True
                        else:
                            database.resume_paused_module(
                                job_id, str(module_id), target_status=resume_target_status
                            )
                    except ValueError as exc:
                        raise PipelineError(str(exc)) from exc
                    thread = threading.Thread(
                        target=self._thread_main, args=(job_id, True), daemon=True, name=f"anima-{job_id[:12]}",
                    )
                    self._threads[job_id] = thread
            finally:
                database.close()
            try:
                thread.start()
            except Exception:
                self._threads.pop(job_id, None)
                database = StateDatabase.open(self.database_path)
                try:
                    if resuming_token_budget_review:
                        with database.transaction(immediate=True):
                            current = database.get_job(job_id)
                            if current["status"] == "exporting" and current["current_module_id"] == "export":
                                database.set_job_status(job_id, "reviewing", current_module_id="token_budget", resume_status=None)
                    elif resuming_prepaused_module:
                        assert resume_target_status is not None and prepaused_total is not None
                        try:
                            database.restore_prepaused_module(
                                job_id, str(module_id), active_status=resume_target_status, total=prepaused_total,
                            )
                        except (KeyError, ValueError):
                            pass
                    else:
                        assert resume_target_status is not None
                        try:
                            database.pause_active_module(
                                job_id, str(module_id), active_status=resume_target_status
                            )
                        except (KeyError, ValueError):
                            pass
                except Exception:
                    # Preserve the thread start failure even if its best-effort
                    # rollback cannot observe a compatible persisted state.
                    pass
                finally:
                    database.close()
                raise
            return True

    def confirm_count_review(self, job_id: str, *, confirmed: bool) -> bool:
        """Open the confirmed application phase and continue from the Core module."""
        with self._lock:
            settling_thread = self._threads.get(job_id)
        if settling_thread is not None:
            database = StateDatabase.open(self.database_path)
            try:
                settling_job = database.get_job(job_id)
            finally:
                database.close()
            if settling_job["status"] == "reviewing" and settling_job["current_module_id"] == "count_review":
                # CountReviewRunner persists the review state before _thread_main
                # unregisters itself.  Wait outside _lock, because the thread's
                # finally block needs the same lock to finish unregistering.
                settling_thread.join(timeout=1.0)
        with self._lock:
            _require_open(self.job_operations)
            database = StateDatabase.open(self.database_path)
            thread: threading.Thread | None = None
            try:
                job = database.get_job(job_id)
                _frozen_v10_config(job)
                if job_id in self._threads:
                    if job["status"] == "running" and job["current_module_id"] == "count_review":
                        return False
                    raise PipelineError("task pipeline is still settling its Count Review state")
                CountReviewService(database, job_id).confirm(
                    confirmed=confirmed,
                    expected_config_hash=str(job["config_hash"]),
                )
                current = database.get_job(job_id)
                if current["status"] != "running" or current["current_module_id"] != "count_review":
                    return False
                thread = threading.Thread(
                    target=self._thread_main,
                    args=(job_id, True),
                    daemon=True,
                    name=f"anima-{job_id[:12]}",
                )
                self._threads[job_id] = thread
            finally:
                database.close()
            assert thread is not None
            try:
                thread.start()
            except Exception:
                self._threads.pop(job_id, None)
                database = StateDatabase.open(self.database_path)
                try:
                    current = database.get_job(job_id)
                    if current["status"] == "running" and current["current_module_id"] == "count_review":
                        database.set_job_status(job_id, "reviewing", current_module_id="count_review")
                finally:
                    database.close()
                raise
            return True

    def close(self) -> None:
        """Wait briefly; persistent locks and recovery state deliberately remain intact."""
        with self._lock:
            threads = tuple(self._threads.values())
        for thread in threads:
            thread.join(timeout=5)
        with self._lock:
            self._recovery_locks.park_stopped(set(self._threads))

    def shutdown(self) -> None:
        """Request recoverable cancellation before the local control plane exits."""
        # A recovery is either abandoned before mutation or has registered
        # its replacement pipeline by the time we snapshot the threads.
        self.job_operations.shutdown()
        with self._lock:
            active = tuple(self._threads.items())
        if not active:
            self._recovery_locks.park_stopped(set())
            return
        database = StateDatabase.open(self.database_path)
        try:
            for job_id, _ in active:
                try:
                    database.begin_cancellation(job_id)
                    if not database.count_in_flight(job_id):
                        database.settle_cancellation(job_id)
                except ValueError:
                    continue
        finally:
            database.close()
        # Do not end the process while an embedded worker is still writing an
        # overlay artifact. The launcher has a bounded wait and never force-kills.
        for _, thread in active:
            thread.join()
        self._recovery_locks.park_stopped(set())

    def _thread_main(self, job_id: str, resume_current: bool = False) -> None:
        try:
            self._run(job_id, resume_current=resume_current)
        finally:
            # Open outside the control lock. Keep the thread registered until
            # the final connection closes so shutdown cannot overtake it.
            try:
                database = StateDatabase.open(self.database_path)
            except Exception:
                with self._lock:
                    self._threads.pop(job_id, None)
                raise
            with self._lock:
                try:
                    with closing(database):
                        if database.get_job(job_id)["status"] == "cancelling":
                            finish_stopped_cancellation(database, job_id)
                except KeyError:
                    pass  # The user already removed the finished job.
                finally:
                    self._threads.pop(job_id, None)

    def _run_module_with_restarts(
        self, database: StateDatabase, scheduler: BoundedScheduler, job_id: str, module_id: str, config: dict[str, object],
    ) -> str:
        """Restart an abnormally exited embedded worker at most twice."""
        while True:
            try:
                return self._run_active_module(database, scheduler, job_id, module_id, config)
            except (StdioJsonlTransportError, WorkerLaunchError):
                if database.module_summary(job_id, module_id)["status"] != "running":
                    raise
                if scheduler.worker_exited(job_id, module_id, abnormal=True):
                    database.return_module_leases(job_id, module_id)
                    continue
                job = database.get_job(job_id)
                if job["status"] in {"paused", "reviewing", "cancelling", "cancelled_recoverable"}:
                    return str(job["status"])
                return str(database.module_summary(job_id, module_id)["status"])

    _token_budget_export_gate = staticmethod(verify_export_budget)

    def _run(self, job_id: str, *, resume_current: bool = False) -> None:
        database = StateDatabase.open(self.database_path)
        try:
            job = database.get_job(job_id)
            config = _frozen_v10_config(job)
            scheduler = BoundedScheduler(database)
            try:
                modules = pipeline_module_ids(int(job["config_schema_version"]))
            except ValueError as exc:
                raise PipelineError(str(exc)) from exc
            if resume_current:
                try:
                    index = modules.index(str(job["current_module_id"]))
                    summaries = {row["module_id"]: row["status"] for row in database.module_summaries(job_id)}
                    # A v10 task may already have committed pages for its
                    # successor. Never restart a settled predecessor or skip
                    # Export, whose directory commit follows queue completion.
                    while index < len(modules) - 1 and summaries.get(modules[index]) in FINAL_MODULE_STATUSES:
                        index += 1
                    modules = modules[index:]
                except ValueError as exc:
                    raise PipelineError("interrupted job has no recoverable current module") from exc
            for module_id in modules:
                if module_id == "export" and database.count_unresolved_blocking_issues(job_id, exclude_module_id="export"):
                    # Export never bypasses unresolved issues from upstream modules.
                    current = database.get_job(job_id)["current_module_id"]
                    database.set_job_status(job_id, "reviewing", current_module_id=str(current or "dropout"))
                    return
                if module_id == "export":
                    with self.file_progress.track(job_id) as report:
                        passed = self._token_budget_export_gate(
                            database, job_id, config, lambda done, total: report("checking_budget", done, total),
                        )
                    if not passed or database.get_job(job_id)["status"] in {
                        "paused", "cancelling", "cancelled_recoverable", "discarded", "interrupted", "failed",
                    }:
                        return
                nl_config = config.get("nl")
                moss_nl = (
                    isinstance(nl_config, dict)
                    and nl_config.get("enabled") is True
                    and nl_config.get("promptVersion") == NL_MOSS_PROMPT_VERSION
                )
                section = config.get("countReview" if module_id == "count_review" else "tokenBudget" if module_id == "token_budget" else module_id)
                if module_id == "export":
                    if not isinstance(section, dict) or section.get("format") not in {"json", "flat_txt", "both"}:
                        raise PipelineError("frozen export configuration is invalid")
                    enabled = True
                else:
                    if not isinstance(section, dict) or type(section.get("enabled")) is not bool:
                        raise PipelineError(f"frozen {module_id} configuration is invalid")
                    enabled = section["enabled"]
                    if module_id == "dropout":
                        children = (section.get("artist"), section.get("quality"), section.get("appearanceNl"))
                        if any(not isinstance(child, dict) or type(child.get("enabled")) is not bool for child in children):
                            raise PipelineError("frozen dropout subfeature configuration is invalid")
                        # MOSS sidecars are standalone captions and must not be changed by NL dropout.
                        enabled = enabled and not moss_nl and any(child["enabled"] for child in children)
                state = scheduler.start_module(job_id, module_id, enabled=enabled)
                if state in {"paused", "cancelled_recoverable"}:
                    return
                if state in FINAL_MODULE_STATUSES:
                    # Resume after a crash that landed between finish_module() and the
                    # next module: this module is already done, so move on instead of
                    # failing the whole task. Export still has to commit its artifacts.
                    finished = state
                elif state == "running":
                    summary = database.module_summary(job_id, module_id)
                    if module_id != "export" and int(summary["total"]) == 0:
                        finished = scheduler.finish_module(job_id, module_id)
                    else:
                        finished = self._run_module_with_restarts(database, scheduler, job_id, module_id, config)
                else:
                    finished = state
                if finished in {"paused", "reviewing", "cancelling", "cancelled_recoverable"}:
                    if finished == "cancelling" and not database.count_in_flight(job_id):
                        database.settle_cancellation(job_id)
                    return
                if module_id == "export":
                    with database.transaction(immediate=True):
                        job = database.get_job(job_id)
                        if job["status"] in QUEUE_STOP_STATUSES:
                            return
                        if finished == "completed_with_issues":
                            database.set_job_status(job_id, "reviewing", current_module_id="export")
                            return
                        if finished != "completed":
                            raise PipelineError(f"Export module did not complete: {finished}")
                        if job["status"] != "exporting":
                            database.set_job_status(job_id, "exporting", current_module_id="export")
                    layout = OverlayLayout.open_existing(str(job["overlay_root"]), job_id)
                    with self.file_progress.track(job_id) as report:
                        ExportCommitCoordinator(database, layout, job_id=job_id, report=report).commit_task()
                    return
        except ExportCommitStopped:
            return  # _thread_main settles only after all work has stopped.
        except Exception:
            job = database.get_job(job_id)
            if job["status"] not in {"interrupted", "cancelled_recoverable", "failed", "succeeded", "succeeded_with_issues"}:
                database.set_job_status(job_id, "failed", current_module_id=str(job["current_module_id"] or "workspace"))
            raise
        finally:
            database.close()
