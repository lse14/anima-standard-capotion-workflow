import { isCompletedJob } from "./taskState";

export type FileProgress = { phase: string; checked: number; total: number | null };
type ProgressJob = {
  status: string;
  annotationRestoreState?: string | null;
  fileProgress?: FileProgress | null;
};

const commitPhases = new Set([
  "checking_space", "creating_stage", "writing_annotations", "copying_moss", "copying_unlabeled", "copying_ocr",
  "applying_provenance", "verifying_baseline", "writing_backup", "verifying_backup", "switching_directories", "cleanup",
]);
const workspacePhases = new Set(["workspace_scan", "workspace_check", "workspace_copy", "workspace_verify", "workspace_finalize"]);
const recoveryPhases = new Set(["recovery_scan", "recovery_images", "recovery_settle"]);
const repairPhases = new Set([
  "repair_check", "repair_manifest", "repair_targets", "repair_evidence", "repair_resources",
  "repair_annotations", "repair_finalize", "repair_start",
]);
const restorePhases = new Set(["restore_copy", "restore_annotations", "restore_switch", "restore_cleanup"]);

export function progressUnit(phase?: string): string {
  if (phase === "recovery_scan" || phase === "workspace_scan") return "directoryEntries";
  if (phase === "verifying_backup" || phase === "restore_annotations") return "annotationPaths";
  if (["workspace_copy", "creating_stage", "restore_copy", "copying_moss", "copying_ocr"].includes(phase ?? "")) return "recoveryFiles";
  return "progressImages";
}

export function visibleFileProgress(job?: ProgressJob, repairPending = false): FileProgress | null {
  const value = job?.fileProgress ?? (repairPending ? { phase: "repair_check", checked: 0, total: null } : null);
  if (!job || !value || !Number.isSafeInteger(value.checked) || value.checked < 0
    || (value.total !== null && (!Number.isSafeInteger(value.total) || value.total < value.checked))) return null;
  if (["gpu_waiting", "gpu_sensor_lost", "gpu_cooling"].includes(value.phase)) {
    return job.status === "running" && value.total === null ? value : null;
  }
  if (workspacePhases.has(value.phase)) return job.status === "ready" ? value : null;
  if (recoveryPhases.has(value.phase)) {
    return ["interrupted", "cancelled_recoverable"].includes(job.status) ? value : null;
  }
  if (repairPhases.has(value.phase)) {
    return ["reviewing", "failed", "succeeded"].includes(job.status) ? value : null;
  }
  if (isCompletedJob(job.status)) {
    return job.annotationRestoreState === "pending" && (restorePhases.has(value.phase) || value.phase === "cleanup")
      ? value : null;
  }
  if (value.phase === "checking_budget") return ["running", "exporting"].includes(job.status) ? value : null;
  return ["committing", "exporting"].includes(job.status) && commitPhases.has(value.phase) ? value : null;
}

type ModuleCounts = { completed: number; failed: number; skipped: number; total: number };

// A module can settle samples by skipping them or recording an issue.
// Never round an unfinished module up to 100%, even with six-digit totals.
export function moduleProgress({ completed, failed, skipped, total }: ModuleCounts) {
  const settled = completed + failed + skipped;
  const remaining = Math.max(0, total - settled);
  const percent = total > 0 ? Math.min(100, Math.floor(settled * 10_000 / total) / 100) : 0;
  return { settled, remaining, percent };
}
