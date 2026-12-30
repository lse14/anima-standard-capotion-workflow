"""Worker dispatch ownership for the pipeline service."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .caption_overlay import CaptionOverlayWriter
from .caption_runner import CaptionRunner
from .classify_overlay import ClassifyOverlayWriter
from .classify_resource import ClassifyResourceError, load_classify_resource_from_install
from .classify_runner import ClassifyRunner
from .contracts import job_config_supports_ocr_device, local_nl_from_txt
from .count_review_overlay import CountReviewOverlayWriter
from .count_review_runner import CountReviewRunner
from .credentials import CredentialStoreError
from .db import StateDatabase
from .export_runner import ExportRunner
from .file_progress import FileProgress
from .gpu_temperature import GpuGuard, needs_gpu_slot
from .nl_overlay import NlOverlayWriter
from .nl_runner import NlRunner
from .nl_runtime import MOSS_BUDGET_ERROR, NlApiCredentials, moss_budget_confirmed, resolve_credentials
from .ocr_overlay import OcrWorkingSidecarView
from .ocr_runner import OcrRunner
from .ocr_runtime_binding import (
    OcrExecutionError,
    read_execution_request,
    read_runtime_binding,
    write_execution_request,
    write_runtime_binding,
)
from .ocr_cuda_probe import OcrProbeError, probe_cuda
from .overlay import BaselineView, OverlayError, OverlayLayout, WorkingAnnotationView
from .policy_runner import PolicyRunner
from .token_budget_runner import TokenBudgetRunner
from .raw_e621 import RawE621Annotation, parse_raw_e621_annotation
from .replace_overlay import ReplaceOverlayWriter
from .replace_runner import ReplaceRunner
from .resource_catalog import (
    ResourceCatalogError,
    ResourceKind,
    ResourcePackage,
)
from .scheduler import BoundedScheduler
from .stdio_transport import StdioJsonlTransport
from .runtime_manifest import sha256_path


_RUNTIMES = {
    "caption": ("caption-e621", "caption"),
    "classify": ("classify-e621", "classify"),
    "replace": ("replace-e621", "replace"),
    "ocr": ("ocr-paddle", "ocr"),
    "nl": ("nl", "nl"),
    "dropout": ("policy", "policy"),
    "token_budget": ("token-budget", "token-budget"),
    "export": ("export", "export"),
}


class PipelineError(RuntimeError):
    pass


@dataclass(frozen=True)
class _OcrRuntimeSelection:
    runtime_id: str
    runtime_fingerprint: str
    total_vram_bytes: int | None
    startup_reason: str | None


class _NoExchangeTransport:
    def exchange(self, _: object) -> object:
        raise PipelineError("NL transport was used while API calls are disabled")


class PipelineDispatchMixin:
    """Runtime selection, resource validation, credentials, and runner dispatch."""

    gpu_guard: GpuGuard
    file_progress: FileProgress

    def _spawn_transport(self, module_id: str) -> StdioJsonlTransport:
        runtime_id, owner = _RUNTIMES[module_id]
        process = self.launcher_factory(self.install_root).spawn(runtime_id, expected_owner=owner)
        return StdioJsonlTransport(process)

    def _spawn_ocr_transport(self, runtime_id: str) -> StdioJsonlTransport:
        process = self.launcher_factory(self.install_root).spawn(runtime_id, expected_owner="ocr")
        return StdioJsonlTransport(process)

    def _ocr_binding_path(self, database: StateDatabase, job_id: str, layout: OverlayLayout) -> Path:
        target = layout.resource_path("ocr-runtime-binding-v1.json")
        parent_job_id = database.repair_parent_job_id(job_id)
        if parent_job_id is None:
            return target
        try:
            parent = database.get_job(parent_job_id)
            parent_overlay_root = parent["overlay_root"]
            if not isinstance(parent_overlay_root, str) or not parent_overlay_root:
                raise OcrExecutionError("repair parent OCR binding is unavailable")
            parent_layout = OverlayLayout.open_existing(parent_overlay_root, parent_job_id)
            parent_binding = read_runtime_binding(parent_layout.resource_path("ocr-runtime-binding-v1.json"))
            parent_binding_path = parent_layout.resource_path("ocr-runtime-binding-v1.json")
            parent_request_path = parent_layout.resource_path("ocr-execution-request-v1.json")
            request_path = layout.resource_path("ocr-execution-request-v1.json")
            if parent_request_path != parent_binding_path and parent_request_path != request_path:
                write_execution_request(request_path, read_execution_request(parent_request_path))
            try:
                _, current_fingerprint = self._resolve_ocr_runtime(parent_binding.runtimeId)
            except PipelineError:
                # Let normal runtime selection report the current install state.
                return target
            if current_fingerprint != parent_binding.runtimeFingerprint:
                # The parent may have been created before the OCR runtime was updated.
                return target
            write_runtime_binding(target, parent_binding)
        except (KeyError, OcrExecutionError, OverlayError) as exc:
            raise PipelineError("repair parent OCR binding is unavailable or invalid") from exc
        return target

    def _resolve_ocr_runtime(self, runtime_id: str) -> tuple[object, str]:
        try:
            launcher = self.launcher_factory(self.install_root)
            launch = launcher.resolve(runtime_id, expected_owner="ocr")
            return launch, sha256_path(launcher.manifest_path(runtime_id))
        except Exception as exc:
            raise PipelineError("OCR runtime is unavailable") from exc

    def _probe_ocr_gpu_runtime(self, launch: object, install_root: Path) -> int | None:
        interpreter = getattr(launch, "interpreter", None)
        environment = getattr(launch, "environment", None)
        if not isinstance(interpreter, Path) or not isinstance(environment, dict):
            raise PipelineError("CUDA OCR runtime is unavailable")
        try:
            return probe_cuda(interpreter, install_root, environment, self.job_operations.closing)
        except OcrProbeError as exc:
            raise PipelineError("CUDA OCR runtime is unavailable") from exc

    def _select_ocr_runtime(
        self,
        database: StateDatabase,
        job_id: str,
        config: dict[str, object],
        binding_path: Path,
    ) -> _OcrRuntimeSelection:
        try:
            if binding_path.exists():
                binding = read_runtime_binding(binding_path)
                return _OcrRuntimeSelection(
                    binding.runtimeId,
                    binding.runtimeFingerprint,
                    binding.totalVramBytes,
                    binding.startupReason,
                )
            ocr = config.get("ocr")
            if not isinstance(ocr, dict) or ocr.get("device") not in {"auto", "cuda", "cpu"}:
                raise OcrExecutionError("frozen OCR device is invalid")
            device = ocr["device"]
            if device in {"auto", "cuda"}:
                try:
                    launch, fingerprint = self._resolve_ocr_runtime("ocr-paddle-gpu")
                    return _OcrRuntimeSelection(
                        "ocr-paddle-gpu",
                        fingerprint,
                        self._probe_ocr_gpu_runtime(launch, self.install_root),
                        None,
                    )
                except PipelineError as exc:
                    if device == "cuda":
                        raise PipelineError(
                            "The OCR CUDA runtime is unavailable or incompatible with this GPU. Choose Auto or CPU."
                        ) from exc
            _, fingerprint = self._resolve_ocr_runtime("ocr-paddle")
            return _OcrRuntimeSelection(
                "ocr-paddle",
                fingerprint,
                None,
                "gpu_runtime_unavailable" if device == "auto" else None,
            )
        except OcrExecutionError as exc:
            raise PipelineError("OCR runtime binding is unavailable or invalid") from exc

    def _selected_resource(
        self,
        config: dict[str, object],
        module_id: str,
    ) -> tuple[str, str]:
        mapping: dict[str, tuple[ResourceKind, str, str]] = {
            "caption": ("tagging-model", "caption", "taggingModel"),
            "classify": ("classification-index", "classify", "classificationIndex"),
            "replace": ("replacement-index", "replace", "replacementIndex"),
            "dropout": ("dropout-model", "dropout", "dropoutModel"),
        }
        if module_id == "ocr":
            raw_section = config.get("ocr")
            if not isinstance(raw_section, dict):
                raise PipelineError("frozen ocr resource selection is invalid")
            try:
                snapshot = self.resource_catalog.scan()
                resource_id = raw_section.get("resourceId")
                if not isinstance(resource_id, str):
                    raise ResourceCatalogError("ocr resourceId is invalid")
                package = snapshot.package("ocr-model", resource_id, verify_hashes=True, profile="shared")
            except ResourceCatalogError as exc:
                raise PipelineError(str(exc)) from exc
            if (
                raw_section.get("resourceManifestRelativePath") != package.manifest_relative_path
                or raw_section.get("resourceFingerprint") != package.fingerprint
            ):
                raise PipelineError("frozen ocr resource no longer matches the resource library")
            return package.manifest_relative_path, package.fingerprint
        kind, section_name, default_key = mapping[module_id]
        raw_section = config.get(section_name)
        if module_id == "dropout" and isinstance(raw_section, dict):
            raw_section = raw_section.get("quality")
        if not isinstance(raw_section, dict):
            raise PipelineError(f"frozen {module_id} resource selection is invalid")
        try:
            snapshot = self.resource_catalog.scan()
            resource_id = raw_section.get("resourceId", snapshot.defaults_for()[default_key])
            if not isinstance(resource_id, str):
                raise ResourceCatalogError(f"{module_id} resourceId is invalid")
            package = snapshot.package(kind, resource_id, verify_hashes=True)
        except ResourceCatalogError as exc:
            raise PipelineError(str(exc)) from exc
        relative = raw_section.get("resourceManifestRelativePath")
        fingerprint = raw_section.get("resourceFingerprint")
        if relative is None and fingerprint is None:
            return package.manifest_relative_path, package.fingerprint
        if relative != package.manifest_relative_path or fingerprint != package.fingerprint:
            raise PipelineError(f"frozen {module_id} resource no longer matches the resource library")
        return package.manifest_relative_path, package.fingerprint

    def _selected_catalog_package(self, config: dict[str, object], module_id: str) -> ResourcePackage:
        mapping: dict[str, tuple[ResourceKind, str, str]] = {
            "caption": ("tagging-model", "caption", "taggingModel"),
            "classify": ("classification-index", "classify", "classificationIndex"),
            "replace": ("replacement-index", "replace", "replacementIndex"),
            "dropout": ("dropout-model", "dropout", "dropoutModel"),
        }
        try:
            kind, section_name, default_key = mapping[module_id]
        except KeyError as exc:
            raise PipelineError(f"bundled resource selection is unsupported: {module_id}") from exc
        section = config.get(section_name)
        if module_id == "dropout" and isinstance(section, dict):
            section = section.get("quality")
        if not isinstance(section, dict):
            raise PipelineError(f"frozen {module_id} resource selection is invalid")
        resource_id = section.get("resourceId")
        if not isinstance(resource_id, str):
            resource_id = self.resource_catalog.scan().defaults_for()[default_key]
        try:
            package = self.resource_catalog.scan().package(kind, resource_id, verify_hashes=True)
        except ResourceCatalogError as exc:
            raise PipelineError(str(exc)) from exc
        if (
            section.get("resourceManifestRelativePath") != package.manifest_relative_path
            or section.get("resourceFingerprint") != package.fingerprint
        ):
            raise PipelineError(f"frozen {module_id} resource no longer matches the resource library")
        return package

    def _selected_classify_resource(
        self,
        config: dict[str, object],
        layout: OverlayLayout,
    ) -> tuple[Path, str, str, str]:
        section = config.get("classify")
        if not isinstance(section, dict):
            raise PipelineError("frozen classify resource selection is invalid")
        if section.get("indexMode") == "custom":
            relative = section.get("resourceManifestRelativePath")
            fingerprint = section.get("resourceFingerprint")
            if not isinstance(relative, str) or not isinstance(fingerprint, str):
                raise PipelineError("frozen custom classification resource is incomplete")
            root = Path(layout.root) / "resources"
            try:
                manifest, _ = load_classify_resource_from_install(
                    root, relative, fingerprint, verify_hashes=True,
                )
            except ClassifyResourceError as exc:
                raise PipelineError(f"frozen custom classification resource is invalid: {exc}") from exc
            if (
                section.get("resourceId") != manifest.resourceId
                or section.get("resourceProfile") != manifest.profile
                or section.get("dictionaryEntryCount") != manifest.dictionaryEntryCount
                or section.get("wikiDataSourceId") != manifest.wikiDataSourceId
            ):
                raise PipelineError("frozen custom classification metadata does not match the overlay resource")
            return root, relative, fingerprint, manifest.profile
        package = self._selected_catalog_package(config, "classify")
        section_profile = section.get("resourceProfile")
        if section_profile != package.profile:
            raise PipelineError("frozen classification resource metadata does not match the resource library")
        return self.resource_root, package.manifest_relative_path, package.fingerprint, package.profile

    def _nl_credentials(self, config: dict[str, object], database: StateDatabase | None = None, *, job_id: str | None = None) -> NlApiCredentials:
        nl = config.get("nl")
        if not isinstance(nl, dict):
            raise PipelineError("frozen NL configuration is invalid")
        evidence = database.get_runtime_evidence(job_id) if database is not None and job_id is not None else {}
        try:
            return resolve_credentials(nl, evidence, profiles=self.profile_store, store=self.credential_store)
        except (CredentialStoreError, KeyError, TypeError, ValueError) as exc:
            raise PipelineError("NL frozen API runtime or DPAPI credential is unavailable") from exc

    def _run_active_module(self, database: StateDatabase, scheduler: BoundedScheduler, job_id: str, module_id: str, config: dict[str, object]) -> str:
        runner = _RUNNERS.get(module_id)
        if runner is None:
            raise PipelineError(f"unknown module: {module_id}")
        job = database.get_job(job_id)
        overlay_root = job["overlay_root"]
        if not isinstance(overlay_root, str) or not overlay_root:
            raise PipelineError("prepared job has no annotation overlay")
        layout = OverlayLayout.open_existing(overlay_root, job_id)
        view = WorkingAnnotationView(BaselineView(Path(str(job["dataset_root"]))), layout)
        run = _ModuleRun(self, database, scheduler, view, job_id, f"{module_id}-{uuid.uuid4().hex}", config)
        return run.dispatch(module_id, lambda: runner(run))


@dataclass(frozen=True, slots=True)
class _ModuleRun:
    """One dispatch. Each module owns its resources, transport lifetime and result adapter."""

    service: PipelineDispatchMixin
    database: StateDatabase
    scheduler: BoundedScheduler
    view: WorkingAnnotationView
    job_id: str
    worker_instance_id: str
    config: dict[str, object]

    def dispatch(self, module: str, operation: Callable[[], str], *, runtime: str | None = None) -> str:
        guard = getattr(self.service, "gpu_guard", None)
        if guard is None or not needs_gpu_slot(module, self.config.get(module), runtime=runtime):
            return operation()
        return guard.run(self.database, self.scheduler, self.service.file_progress, self.job_id, module, operation)

    def read_raw_e621(self, annotation_key: str) -> RawE621Annotation | None:
        return parse_raw_e621_annotation(self.view.baseline.read(annotation_key, ".json"))

    def caption(self) -> str:
        resource_path, fingerprint = self.service._selected_resource(self.config, "caption")
        caption_package = self.service._selected_catalog_package(self.config, "caption")
        classify_root, classify_resource_path, classify_fingerprint, _ = self.service._selected_classify_resource(
            self.config, self.view.overlay,
        )
        if classify_fingerprint != self.config["classify"]["resourceFingerprint"]:
            raise PipelineError("frozen classification resource fingerprint changed")
        with self.service._spawn_transport("caption") as transport:
            return CaptionRunner(
                self.database, self.scheduler, transport, job_id=self.job_id, worker_instance_id=self.worker_instance_id,
                resource_manifest_relative_path=resource_path, resource_fingerprint=fingerprint,
                resource_profile=caption_package.profile,
                classify_resource_manifest_relative_path=classify_resource_path,
                classify_install_root=classify_root,
                result_consumer=CaptionOverlayWriter.open_for_job(self.database, self.job_id),
                raw_e621_reader=self.read_raw_e621,
                install_root=self.service.resource_root).run().status

    def classify(self) -> str:
        classify_root, resource_path, fingerprint, _ = self.service._selected_classify_resource(self.config, self.view.overlay)
        with self.service._spawn_transport("classify") as transport:
            return ClassifyRunner(
                self.database, self.scheduler, transport, self.view, ClassifyOverlayWriter.open_for_job(self.database, self.job_id),
                job_id=self.job_id, worker_instance_id=self.worker_instance_id, install_root=classify_root,
                resource_manifest_relative_path=resource_path, resource_fingerprint=fingerprint,
                raw_e621_reader=self.read_raw_e621).run().status

    def replace(self) -> str:
        replace = self.config.get("replace")
        if not isinstance(replace, dict):
            raise PipelineError("frozen replace configuration is invalid")
        runner_args: dict[str, object] = {}
        if replace.get("indexMode") == "bundled":
            resource_path, fingerprint = self.service._selected_resource(self.config, "replace")
            runner_args = {"resource_manifest_relative_path": resource_path, "resource_fingerprint": fingerprint}
        elif replace.get("indexMode") == "custom":
            digest, rule_count = replace.get("customIndexSha256"), replace.get("customIndexRuleCount")
            if not isinstance(digest, str) or type(rule_count) is not int:
                raise PipelineError("frozen custom replace index metadata is invalid")
            runner_args = {
                "custom_index_path": str(self.view.overlay.resource_path("replace\\custom-index.csv")),
                "custom_index_overlay_root": str(self.view.overlay.root),
                "custom_index_sha256": digest, "custom_index_rule_count": rule_count,
            }
        else:
            raise PipelineError("frozen replace index mode is invalid")
        with self.service._spawn_transport("replace") as transport:
            return ReplaceRunner(
                self.database, self.scheduler, transport, self.view,
                ReplaceOverlayWriter(self.database, self.view.overlay, self.job_id),
                job_id=self.job_id, worker_instance_id=self.worker_instance_id, install_root=str(self.service.resource_root),
                **runner_args).run()

    def ocr(self) -> str:
        ocr = self.config.get("ocr")
        if not isinstance(ocr, dict):
            raise PipelineError("frozen OCR configuration is invalid")
        ocr_view = OcrWorkingSidecarView(self.view.baseline.dataset_root, self.view.overlay)
        if ocr.get("enabled") is not True:
            return OcrRunner(self.database, self.scheduler, _NoExchangeTransport(), ocr_view, job_id=self.job_id,
                worker_instance_id=self.worker_instance_id,
                resource_manifest_relative_path="",
                resource_fingerprint="").run().status
        resource_path, fingerprint = self.service._selected_resource(self.config, "ocr")
        if not job_config_supports_ocr_device(self.config.get("schemaVersion")):
            with self.service._spawn_transport("ocr") as transport:
                return OcrRunner(self.database, self.scheduler, transport, ocr_view, job_id=self.job_id,
                    worker_instance_id=self.worker_instance_id,
                    resource_manifest_relative_path=resource_path,
                    resource_fingerprint=fingerprint).run().status
        binding_path = self.service._ocr_binding_path(self.database, self.job_id, self.view.overlay)
        selection = self.service._select_ocr_runtime(self.database, self.job_id, self.config, binding_path)
        # Only the frozen runtime selection establishes whether auto actually needs the GPU.
        return self.dispatch("ocr", lambda: self._bound_ocr(
            selection, ocr_view, binding_path, resource_path, fingerprint,
        ), runtime=selection.runtime_id)

    def _bound_ocr(
        self, selection: _OcrRuntimeSelection, ocr_view: OcrWorkingSidecarView, binding_path: Path,
        resource_path: str, fingerprint: str,
    ) -> str:
        with ExitStack() as worker:
            def open_worker() -> StdioJsonlTransport:
                # Release the previous model before allocating the next one.
                worker.close()
                return worker.enter_context(self.service._spawn_ocr_transport(selection.runtime_id))

            return OcrRunner(self.database, self.scheduler, open_worker(), ocr_view, job_id=self.job_id,
                renew_transport=open_worker,
                worker_instance_id=self.worker_instance_id,
                resource_manifest_relative_path=resource_path,
                resource_fingerprint=fingerprint,
                runtime_id=selection.runtime_id,
                runtime_fingerprint=selection.runtime_fingerprint,
                binding_path=binding_path,
                total_vram_bytes=selection.total_vram_bytes,
                startup_reason=selection.startup_reason).run().status

    def nl(self) -> str:
        nl = self.config.get("nl")
        if not isinstance(nl, dict):
            raise PipelineError("frozen NL configuration is invalid")
        writer = NlOverlayWriter(self.database, self.view.overlay, self.view, self.job_id)
        caption = self.config.get("caption")
        input_mode = caption.get("inputTxtMode") if isinstance(caption, dict) else None
        if nl.get("apiEnabled") is not True or local_nl_from_txt(
            self.config.get("schemaVersion"), input_mode, nl.get("promptVersion"),
        ):
            return NlRunner(self.database, self.scheduler, _NoExchangeTransport(), self.view, writer, job_id=self.job_id,
                worker_instance_id=self.worker_instance_id).run()
        if not moss_budget_confirmed(self.database, self.job_id, nl, input_mode):
            raise PipelineError(MOSS_BUDGET_ERROR)
        credentials = self.service._nl_credentials(self.config, self.database, job_id=self.job_id)
        with self.service._spawn_transport("nl") as transport:
            return NlRunner(self.database, self.scheduler, transport, self.view, writer, job_id=self.job_id,
                worker_instance_id=self.worker_instance_id,
                credentials=credentials,
                runtime_revision_provider=lambda: self.service.pending_nl_api_credentials(self.job_id, database=self.database),
                runtime_revision_applied=lambda value: self.service.mark_nl_api_runtime_applied(self.job_id, value, database=self.database),
            ).run()

    def count_review(self) -> str:
        return CountReviewRunner(
            self.database,
            self.scheduler,
            CountReviewOverlayWriter(self.database, self.view.overlay, self.view, self.job_id),
            job_id=self.job_id,
            worker_instance_id=self.worker_instance_id,
        ).run()

    def dropout(self) -> str:
        resource_path, fingerprint = self.service._selected_resource(self.config, "dropout")
        with self.service._spawn_transport("dropout") as transport:
            return PolicyRunner(
                self.database, self.scheduler, transport, self.view, job_id=self.job_id,
                worker_instance_id=self.worker_instance_id, install_root=self.service.resource_root,
                resource_manifest_relative_path=resource_path, resource_fingerprint=fingerprint,
            ).run()

    def token_budget(self) -> str:
        with self.service._spawn_transport("token_budget") as transport:
            return TokenBudgetRunner(self.database, self.scheduler, transport, self.view, job_id=self.job_id,
                worker_instance_id=self.worker_instance_id).run()

    def export(self) -> str:
        with self.service._spawn_transport("export") as transport:
            return ExportRunner(self.database, self.scheduler, transport, self.view, job_id=self.job_id,
                worker_instance_id=self.worker_instance_id).run()


_RUNNERS = {
    "caption": _ModuleRun.caption,
    "classify": _ModuleRun.classify,
    "replace": _ModuleRun.replace,
    "ocr": _ModuleRun.ocr,
    "nl": _ModuleRun.nl,
    "count_review": _ModuleRun.count_review,
    "dropout": _ModuleRun.dropout,
    "token_budget": _ModuleRun.token_budget,
    "export": _ModuleRun.export,
}
