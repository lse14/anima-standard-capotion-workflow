import type { JobSnapshot, PipelineModuleId } from "./api";
import { progressUnit, visibleFileProgress } from "./taskProgress";
import { text } from "./appCopy";
import { moduleLabel, statusLabel, translate, type UiLanguage } from "./i18n";

export function taskView(language: UiLanguage, snapshot: JobSnapshot | null, repairPending = false) {
  const t = (key: string, values?: Record<string, string | number>) => translate(language, key, values);
  const copy = text[language];
  const orderedModules = snapshot?.moduleOrder.map((id) => snapshot.modules.find((module) => module.module_id === id) ?? {
    module_id: id, status: "pending", completed: 0, failed: 0, skipped: 0, total: 0, issue_count: 0,
  }) ?? [];
  const numberedModuleLabel = (moduleId: string) => {
    const index = snapshot?.moduleOrder.indexOf(moduleId as PipelineModuleId) ?? -1;
    const label = moduleLabel(language, moduleId);
    return index >= 0 ? `${t("moduleNumber", { number: index + 1 })} ${label}` : label;
  };
  const fileProgress = visibleFileProgress(snapshot?.job, repairPending);
  const taskMonitorLabels = {
    progressUnit: t(progressUnit(fileProgress?.phase)),
    commitHint: t("commitHint"),
    verifyingExport: t("verifyingExport"),
    gpuWait: fileProgress?.phase === "gpu_cooling"
      ? { label: t("gpuCoolingStatus"), hint: t("gpuCooling", { degrees: fileProgress.checked }) }
      : fileProgress?.phase === "gpu_sensor_lost" ? { label: t("gpuSensorStatus"), hint: t("gpuSensorLost") }
      : fileProgress?.phase === "gpu_waiting" ? { label: t("gpuQueueStatus"), hint: t("gpuWaiting") } : null,
    draftOverview: t("draftOverview"),
    taskProgress: t("taskProgress"),
    currentModule: t("currentModule"),
    openReview: t("openReview"),
    moduleProgress: t("moduleProgress"),
    remaining: (count: string) => t("taskRemaining", { count }),
    issues: (count: string) => t("taskIssues", { count }),
    waitingForHumanReview: t("waitingForHumanReview"),
    taskActions: copy.taskActions,
    pauseTask: t("pauseTask"),
    pausingHint: t("pausingHint"),
    resumeTask: t("resumeTask"),
    terminateTask: t("terminateTask"),
    recoverTask: t("recoverTask"),
    discardTask: t("discardTask"),
    deleteCompletedHistory: t("deleteCompletedHistory"),
    repairDeleteBlocked: t("repairDeleteBlocked"),
    repairTask: t("repairTask"),
    backToParentTask: t("backToParentTask"),
    additionalAttempts: t("additionalAttempts"),
    addBudget: copy.addBudget,
    pendingApiDecisions: t("pendingApiDecisions"),
    confirmUnknown: t("confirmUnknown"),
    loadingTask: t("loadingTask"),
    retryTask: t("retryTask"),
    ocrRuntime: copy.ocrRuntime,
    ocrAvailability: copy.ocrAvailability,
    ocrGpu: copy.ocrGpu,
    ocrRequestedDevice: copy.ocrRequestedDevice,
    ocrObservedDevice: copy.ocrObservedDevice,
    ocrRecommended: copy.ocrRecommended,
    ocrEffective: copy.ocrEffective,
    ocrStartupReason: copy.ocrStartupReason,
    apiSettings: t("apiSettings"), apiRevision: t("apiRevision"), apiProvider: t("apiProvider"), apiModel: t("apiModel"), apiJsonMode: t("apiJsonMode"), apiPending: t("apiRevision"),
  };
  const taskMonitorModules = orderedModules.map((module) => ({
    moduleId: module.module_id,
    label: numberedModuleLabel(module.module_id),
    status: module.status,
    statusLabel: statusLabel(language, module.status),
    completed: module.completed,
    failed: module.failed,
    skipped: module.skipped,
    total: module.total,
    issueCount: module.issue_count,
    isCurrent: module.module_id === snapshot?.job.currentModuleId,
  }));

  const restoring = fileProgress?.phase.startsWith("restore_");
  const currentModuleLabel = restoring ? t("backupRestore")
    : fileProgress?.phase.startsWith("repair_") ? t("status_preparing_repair")
    : fileProgress?.phase.startsWith("workspace_") ? t("status_preparing_workspace")
    : snapshot?.job.status === "preparing_workspace" && snapshot.job.submission?.phase === "prepared" ? t("status_workspace_ready")
    : snapshot?.job.status === "preparing_workspace" ? t(snapshot.job.submission?.phase === "starting" ? "status_starting" : "status_preparing_workspace")
    : snapshot?.job.status === "preflighting" ? t("status_preflighting")
    : snapshot?.job.status === "ready" ? t("preflightReady")
    : snapshot?.job.currentModuleId ? numberedModuleLabel(snapshot.job.currentModuleId) : t("notStarted");
  const failureCount = taskMonitorModules.reduce((total, module) => total + module.issueCount, 0);
  const filePhase = fileProgress?.phase === "checking_budget" || taskMonitorLabels.gpuWait ? undefined : fileProgress?.phase;
  const stage = filePhase ?? snapshot?.exportSummary?.commitStatus;
  const committing = !!filePhase || snapshot?.job.status === "committing" ||
    (snapshot?.job.status === "exporting" && stage === "staging");
  const commitPhase = committing ? statusLabel(language, stage && stage !== "not_started" ? stage : "committing") : null;
  return { taskMonitorLabels, taskMonitorModules, currentModuleLabel, failureCount, commitPhase, fileProgress };
}
