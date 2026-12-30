import type { JobSnapshot, PreflightProgress } from "./api";

const pendingKey = "anima.ui.checkingJob.v1";

// A reload can occur before the first preflight has selected its result.
// Remember just the ID for this tab. The server supplies every decision.
export function pendingCheck(): string | null {
  try { return window.sessionStorage.getItem(pendingKey); }
  catch { return null; }
}

export function rememberCheck(jobId: string | null) {
  try {
    if (jobId) window.sessionStorage.setItem(pendingKey, jobId);
    else window.sessionStorage.removeItem(pendingKey);
  } catch { /* The user can still select the task from history. */ }
}

type Job = JobSnapshot["job"];
export type SavedSubmission = {
  phase: "checking" | "ready" | "prepared" | "starting";
  destination: string;
  rebuild: boolean;
  progress?: PreflightProgress;
  httpBudget?: number;
  blocked?: "mismatch" | "collision" | "images" | "budget";
};

export function submissionFor(job: Job | undefined): SavedSubmission | null {
  const submission = job?.submission;
  if (!job || !submission || job.configSchemaVersion !== 10 || job.fileProgress) return null;
  const { phase } = submission;
  const config = job.frozenConfig;
  const path = config?.workMode === "full_copy" ? config.outputRoot : config?.sourceRoot;
  const destination = typeof path === "string" ? path.trim() : "";
  const nl = config?.nl as { enabled?: boolean; promptVersion?: string; apiPolicy?: { maxHttpAttempts?: number } } | undefined;
  const input = config?.caption as { inputTxtMode?: string } | undefined;
  const mossTxt = input?.inputTxtMode === "nl" && nl?.enabled && nl.promptVersion === "nl-default-prompt-moss-v1";
  const limit = nl?.apiPolicy?.maxHttpAttempts;
  const frozen = Number.isSafeInteger(limit) && limit! > 0 ? limit : undefined;
  const saved = { phase, destination, rebuild: config?.overwriteMode === "rebuild" };
  const validConfig = destination && (config?.workMode === "in_place" || config?.workMode === "full_copy")
    && (saved.rebuild || config.overwriteMode === "incremental");
  if (!("progress" in submission)) {
    if (job.status !== "preparing_workspace" || job.currentModuleId !== "workspace") return null;
    if (mossTxt && !frozen) return { ...saved, blocked: "budget" };
    return validConfig ? { ...saved, httpBudget: frozen } : { ...saved, blocked: "mismatch" };
  }
  const { progress } = submission;
  if (progress.jobId !== job.jobId) return null;
  if (phase === "checking") {
    return job.status === "preflighting" && ["queued", "preflighting"].includes(progress.status)
      ? { ...saved, progress } : null;
  }
  if (job.status !== "ready") return null;
  const { summary } = progress;
  const decode = config?.imageDecode as { invalidImageAction?: unknown } | undefined;
  if (!validConfig || progress.status !== "completed" || !summary || summary.jobId !== job.jobId ||
      !job.configHash || summary.configHash !== job.configHash || summary.sampleCount !== job.sampleCount ||
      !Number.isSafeInteger(summary.imageIssueCount) || summary.imageIssueCount < 0) {
    return { ...saved, blocked: "mismatch" };
  }
  if (summary.annotationKeyCollisionCount !== 0) return { ...saved, progress, blocked: "collision" };
  if (summary.imageIssueCount && decode?.invalidImageAction !== "skip") return { ...saved, progress, blocked: "images" };
  const httpBudget = summary.api?.httpAttemptBudget;
  if (mossTxt && (!frozen || httpBudget !== frozen)) return { ...saved, blocked: "budget" };
  return { ...saved, progress, httpBudget };
}
