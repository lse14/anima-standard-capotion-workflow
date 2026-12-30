import type { JobSnapshot } from "./api";
import { translate, type UiLanguage } from "./i18n";
import { canWriteManualNl } from "./taskState";

// Project only the current issue page. Task-wide repair counts come from the snapshot.
export function issueView(language: UiLanguage, snapshot: JobSnapshot) {
  const t = (key: string, values?: Record<string, string | number>) => translate(language, key, values);
  const count = snapshot.repairPreview?.eligibleTargetCount ?? 0;
  const requests = snapshot.repairPreview?.estimatedApiRequests ?? 0;
  const retriableCount = count.toLocaleString(language);
  const scope = t(count === 1 ? "repairScopeSingle" : "repairScope", { count: retriableCount });
  const api = requests > 0 ? t(requests === 1 ? "repairApiSingle" : "repairApi", {
    requests: requests.toLocaleString(language),
  }) : "";
  const labels = {
    issues: t("issues"),
    shownIssues: t("shownIssues"),
    manualReview: t("manualIssueReview"),
    confirmRepair: t("confirmTaskRepair"),
    retriableCount,
    repairScope: api ? scope + " " + api : scope,
    attempt: (attempt: number) => t("attempt", { attempt }),
    retryFrom: (module: string) => t("retryFrom", { module }),
    notRetriable: t("notRetriable"),
    firstPage: t("firstPage"),
    nextPage: t("nextPage"),
    previousPage: t("previousPage"),
    retry: t("retryTask"),
    loading: t("loadingTask"),
    pageSearch: t("pageSearch"),
    issueResolved: t("issueResolved"),
    onePerSample: t("onePerSample"),
    jumpToId: t("jumpToId"),
    jumpSubmit: t("jumpSubmit"),
    jumpMissing: (target: number, next?: number) => next === undefined
      ? t("jumpEmpty", { target }) : t("jumpNext", { target, next }),
    pageSearchHelp: t("pageSearchHelp"),
    noIssueMatches: t("noIssueMatches"),
    clearFilters: t("clearFilters"),
    restoreOriginal: t("restoreOriginal"),
    reprocess: t("reprocess"),
    nlRetry: t("nlManualRetry"),
    nlBatchRetry: t("nlManualBatchRetry"),
    selectNlPage: t("selectNlPage"),
    selectedNlCount: (selected: number) => t("selectedNlCount", { selected }),
    nlWrite: t("nlManualWrite"),
    nlWritePlaceholder: t("nlManualWritePlaceholder"),
    workbenchTitle: t("failureWorkbench"),
    workbenchHelp: t("failureWorkbenchHelp"),
    moduleFilter: t("moduleFilter"),
    filterAll: t("filterAll"),
    noIssues: t("noFailures"),
    samplePath: t("samplePath"),
    retriable: t("retriableIssues"),
  };
  return {
    labels,
    partial: snapshot.job.status === "succeeded_with_issues",
    estimatedApiRequests: requests,
    nextCursor: { sampleId: snapshot.nextIssueAfterSampleId, issueId: snapshot.nextIssueAfterIssueId },
    hasMoreIssues: snapshot.hasMoreIssues,
    canReprocess: count > 0 && ["reviewing", "failed"].includes(snapshot.job.status),
    canManualNl: canWriteManualNl(snapshot.job.status),
    issues: snapshot.issues.map((item) => ({
      issueId: item.issue_id,
      sampleId: item.sample_id,
      relativeImagePath: item.relative_image_path,
      moduleId: item.module_id,
      code: item.code,
      message: item.message,
      // OCR oversize failures from before automatic downscaling also qualify for repair.
      retriable: Boolean(item.retriable) || (item.module_id === "ocr" && item.code === "ocr_image_too_large"
        && item.repair_start_module === "ocr" && ["error", "warning"].includes(item.severity)),
      resolved: item.resolved_at != null,
      attempt: item.attempt,
      repairStartModule: item.repair_start_module ?? null,
    })),
  };
}
