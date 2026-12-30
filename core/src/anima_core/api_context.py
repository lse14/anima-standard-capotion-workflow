from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from fastapi import HTTPException

from .credentials import DpapiCredentialStore
from .file_progress import FileProgress, Report
from .job_preflight import JobPreparationService
from .lifecycle import JobOperationBusy, JobOperations
from .locks import DatasetLockError
from .overlay import OverlayError
from .nl_profiles import NlApiProfileStore
from .nl_diagnostics import NlDiagnosticClient
from .nl_prompt_presets import NlPromptPresetStore
from .native_path_picker import NativePathPicker
from .pipeline import PipelineService
from .pipeline_dispatch import PipelineError
from .repair import RepairPreparationResult, RepairPreparationService
from .resource_catalog import ResourceCatalog
from .device_recommendation import DeviceRecommendationService


@dataclass(frozen=True)
class ControlPlaneContext:
    database_path: Path
    profile_store: NlApiProfileStore
    credential_store: DpapiCredentialStore
    prompt_preset_store: NlPromptPresetStore
    nl_diagnostic_client: NlDiagnosticClient
    preparation_service: JobPreparationService
    pipeline_service: PipelineService
    repair_service: RepairPreparationService
    resource_catalog: ResourceCatalog
    device_recommendation_service: DeviceRecommendationService
    shutdown_token: str | None
    shutdown_callback: Callable[[], None] | None
    native_path_picker: NativePathPicker

    def start_repair(
        self,
        job_id: str,
        prepare: Callable[[Report], RepairPreparationResult],
    ) -> RepairPreparationResult:
        """Hand off the parent lock once, including failed preparation and startup."""
        pipeline = self.pipeline_service
        operations = getattr(pipeline, "job_operations", None) or JobOperations()
        progress = getattr(pipeline, "file_progress", None) or FileProgress()
        try:
            with operations.claim(job_id), progress.track(job_id) as update:
                def report(phase: str, checked: int, total: int | None) -> None:
                    update(phase, checked, total)
                    if operations.closing.is_set():
                        raise JobOperationBusy("repair preparation stopped because the application is closing")

                report("repair_check", 0, None)
                owner = self.release_lock_for_repair(job_id)
                result = None
                try:
                    result = prepare(report)
                    report("repair_start", 0, None)
                    pipeline.start(result.repairJobId)
                    return result
                except Exception as exc:
                    if result is not None:
                        # A racing start may have taken ownership. Never undo it.
                        with operations.claim(result.repairJobId, cleanup_for=job_id):
                            if pipeline.is_running(result.repairJobId):
                                raise JobOperationBusy("repair pipeline is already running")
                            self.repair_service.rollback_unstarted(result)
                    self.restore_lock_after_repair_failure(job_id, owner)
                    if isinstance(exc, PipelineError) and operations.closing.is_set():
                        raise JobOperationBusy("repair startup stopped because the application is closing") from exc
                    raise
        except (JobOperationBusy, DatasetLockError, OverlayError) as exc:
            raise conflict(exc) from exc
        except OSError as exc:
            raise bad_request(ValueError("repair workspace could not be accessed")) from exc

    def release_lock_for_repair(self, job_id: str) -> str | None:
        if self.repair_service.release_lock_for_repair(job_id):
            return "repair"
        if self.preparation_service.release_lock_for_repair(job_id):
            return "preparation"
        return None

    def restore_lock_after_repair_failure(self, job_id: str, owner: str | None) -> None:
        if owner == "repair":
            self.repair_service.restore_lock_after_repair_failure(job_id)
        elif owner == "preparation":
            self.preparation_service.restore_lock_after_repair_failure(job_id)


def bad_request(error: Exception) -> HTTPException:
    return HTTPException(status_code=400, detail=str(error))


def not_found(error: Exception) -> HTTPException:
    return HTTPException(status_code=404, detail=str(error))


def conflict(error: Exception) -> HTTPException:
    return HTTPException(status_code=409, detail=str(error))
