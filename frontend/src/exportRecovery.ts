import type { JobSnapshot, RecommitPreview, UnlabeledDraft } from "./api";
import { newOcrExecution } from "./draft";
import { isDraft, isOcrExecutionRequest } from "./draftPersistence";

const stagingPhases = new Set([
  "staged", "preparing", "creating_stage", "writing_annotations", "copying_unlabeled",
  "copying_ocr", "copying_moss", "applying_provenance", "verifying_baseline", "writing_backup", "backup_verified",
]);

export function needsRecommit(snapshot: JobSnapshot | null) {
  // During a directory switch the server first distinguishes a rollback
  // from a manual recommit. Never guess based on a partially written journal.
  return snapshot?.job.status === "interrupted" && snapshot.job.currentModuleId === "export"
    && snapshot.modules.some(item => item.module_id === "export" && item.status === "completed")
    && stagingPhases.has(snapshot.exportSummary?.commitStatus ?? "");
}

const pathKey = (path: string) => path.replace(/\//g, "\\").replace(/\\+$/, "").toLowerCase();
const isAbsolute = (path: unknown): path is string => typeof path === "string"
  && /^(?:[a-z]:[\\/]|\\\\[^\\]+\\[^\\]+)/i.test(path) && !/(?:^|[\\/])\.\.?(?:[\\/]|$)/.test(path);

export function partialExport(snapshot: JobSnapshot | null, datasetRoot?: string) {
  const summary = snapshot?.exportSummary;
  if (snapshot?.job.status !== "succeeded_with_issues" || !summary || !Number.isSafeInteger(summary.unlabeled)
    || summary.unlabeled <= 0 || summary.commitStatus !== "committed") return null;
  const jobId = snapshot.job.jobId;
  const config = snapshot.job.frozenConfig;
  const frozenRoot = config?.workMode === "full_copy" ? config.outputRoot : config?.sourceRoot;
  const root = datasetRoot ?? frozenRoot;
  const folder = summary.unlabeledFolder;
  const token = jobId.replace(/-/g, "").slice(0, 24);
  const valid = isAbsolute(root) && (!frozenRoot || (isAbsolute(frozenRoot) && pathKey(frozenRoot) === pathKey(root)))
    && /^[a-z0-9]+$/i.test(token) && typeof folder === "string" && folder === "_unlabeled\\" + token;
  return {
    jobId, count: summary.unlabeled, exported: summary.exported,
    source: valid ? root.replace(/[\\/]+$/, "") + "\\" + folder : null,
  };
}

export type PartialExport = NonNullable<ReturnType<typeof partialExport>>;

export function validateRetry(row: UnlabeledDraft, result: PartialExport) {
  const draft = row?.config;
  if (!result.source || !isDraft(draft) || row.jobId !== result.jobId || row.unlabeled !== result.count
    || !isAbsolute(draft.sourceRoot) || pathKey(draft.sourceRoot) !== pathKey(result.source)
    || draft.nl.apiPolicy.maxHttpAttempts !== undefined || !Array.isArray(row.setupSections)
    || row.requiresSetup !== (row.setupSections.length > 0)
    || row.setupSections.some(name => !["setup", "classify", "replace", "ocr"].includes(name))) return null;
  if (draft.workMode === "full_copy") {
    const expected = result.source.replace(/\\_unlabeled\\([^\\]+)$/, ".retry-$1");
    if (draft.outputRoot ? pathKey(draft.outputRoot) !== pathKey(expected) : !row.setupSections.includes("setup")) return null;
  } else if (draft.outputRoot) return null;
  if (draft.classify.indexMode === "custom" && !row.setupSections.includes("classify")) return null;
  if (draft.replace.indexMode === "custom" && !draft.replace.customIndexPath && !row.setupSections.includes("replace")) return null;
  if (row.ocrExecution !== undefined && !isOcrExecutionRequest(row.ocrExecution)) return null;
  if (draft.ocr.enabled && !row.ocrExecution && !row.setupSections.includes("ocr")) return null;
  return { draft, ocrExecution: row.ocrExecution ?? newOcrExecution(), sourceJobId: result.jobId, count: result.count };
}

export function canRecommit(row: RecommitPreview, jobId: string) {
  const { stage, backup, dataset, overlay, rollback } = row;
  return row.safeToRecommit === true && row.jobId === jobId && row.recoveryKind === "export_recommit"
    && typeof row.inventoryFingerprint === "string" && /^[a-f0-9]{64}$/i.test(row.inventoryFingerprint)
    && [1, 2].includes(row.journalSchemaVersion) && ["prepared", "declared", "staging", "staged", "backup_verified"].includes(row.journalState)
    && [stage.path, dataset.path, overlay.path, rollback.path, backup.path, backup.partialPath].every(isAbsolute)
    && ((stage.type === "directory" && stage.exists === true) || (stage.type === "missing" && stage.exists === false))
    && [stage.directoryCount, stage.fileCount, stage.apparentBytes, overlay.artifactCount].every(n => Number.isSafeInteger(n) && n >= 0)
    && stage.errorCount === 0 && stage.skippedCount === 0 && stage.truncated === false && stage.exitCode === 0
    && dataset.baselineMatches === true && overlay.artifactsValid === true && rollback.exists === false
    && backup.cleanupSafe === true && ["valid", "valid_with_partial", "missing", "partial", "invalid"].includes(backup.state)
    && typeof backup.partialExists === "boolean" && (backup.state === "invalid" ||
      backup.partialExists === ["valid_with_partial", "partial"].includes(backup.state));
}
