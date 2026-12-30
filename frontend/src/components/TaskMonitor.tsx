import type { ReactNode } from "react";
import { FileProgressBar } from "./FileProgressBar";
import { moduleProgress, type FileProgress } from "../taskProgress";
import { canDiscardJob, canRecoverJob, canTerminateJob, isCompletedJob } from "../taskState";
import { Icon } from "./Icon";

export type TaskMonitorSnapshot = {
  status: string;
  currentModuleId: string | null;
  fileProgress?: FileProgress | null;
  pausePending?: boolean;
  apiRuntime?: { revision: number; providerLabel: string; endpoint: string; model: string; jsonMode: string } | null;
  apiRuntimePending?: { revision: number; providerLabel: string; endpoint: string; model: string; jsonMode: string } | null;
  ocrRuntime: {
    availability: "pending" | "available" | "unavailable";
    runtimeId: "ocr-paddle" | "ocr-paddle-gpu" | null;
    gpuName: string | null;
    totalVramBytes: number | null;
    requestedDevice: "auto" | "cuda" | "cpu" | null;
    observedDevice: "cpu" | "cuda" | null;
    recommended: { textDetLimitSideLen: number; textBatchSize: number } | null;
    effective: { textDetLimitSideLen: number; textBatchSize: number } | null;
    startupReason: "gpu_runtime_unavailable" | "binding_invalid" | null;
  } | null;
};

export type TaskMonitorModule = {
  moduleId: string;
  label: string;
  status: string;
  statusLabel: string;
  completed: number;
  failed: number;
  skipped: number;
  total: number;
  issueCount: number;
  isCurrent: boolean;
};

export type TaskMonitorProps = {
  snapshot: TaskMonitorSnapshot | null;
  isRepairTask: boolean;
  hasRepairChildren: boolean;
  loading: boolean;
  error: string | null;
  statusLabel: string;
  currentModuleLabel: string;
  commitPhase: string | null;
  draft: ReactNode;
  partialResult: ReactNode;
  reviewLabel: string | null;
  recoveryProgress: ReactNode;
  busy: boolean;
  issueCount: number;
  onOpenFailures: () => void;
  onOpenReview: () => void;
  onModule: (moduleId: string) => void;
  rawE621ConvertedMessage: string | null;
  captionGpuFallbackMessage: string | null;
  modules: TaskMonitorModule[];
  labels: {
    taskProgress: string; draftOverview: string; currentModule: string; openReview: string; moduleProgress: string;
    remaining: (count: string) => string; issues: (count: string) => string;
    waitingForHumanReview: string; commitHint: string; verifyingExport: string; progressUnit: string;
    gpuWait: { label: string; hint: string } | null;
    taskActions: string; pausingHint: string; pauseTask: string; resumeTask: string; terminateTask: string; recoverTask: string;
    discardTask: string; deleteCompletedHistory: string; repairDeleteBlocked: string; repairTask: string; backToParentTask: string;
    additionalAttempts: string; addBudget: string; pendingApiDecisions: string; confirmUnknown: string;
    loadingTask: string; retryTask: string;
    ocrRuntime: string; ocrAvailability: string; ocrGpu: string; ocrRequestedDevice: string; ocrObservedDevice: string;
    ocrRecommended: string; ocrEffective: string; ocrStartupReason: string;
    apiSettings: string; apiRevision: string; apiProvider: string; apiModel: string; apiJsonMode: string; apiPending: string;
  };
  budget: string;
  pendingApiDecisions: number;
  nlAwaitsDecision: boolean;
  pendingActions: ReadonlySet<string>;
  onPause: () => void;
  onResume: () => void;
  onTerminate: () => void;
  onRecover: () => void;
  onDiscard: () => void;
  onDeleteHistory: () => void;
  onBackToParent: () => void;
  onBudgetChange: (value: string) => void;
  onAddBudget: () => void;
  onConfirmUnknown: () => void;
  onRetry: () => void;
};

const count = new Intl.NumberFormat("en-US").format;

function formatGiB(bytes: number): string {
  return `${(bytes / (1024 ** 3)).toFixed(bytes % (1024 ** 3) ? 1 : 0)} GiB`;
}

export function TaskMonitor({
  snapshot, isRepairTask, hasRepairChildren, loading, error, statusLabel, currentModuleLabel, rawE621ConvertedMessage, captionGpuFallbackMessage, modules, labels,
  commitPhase, budget, pendingApiDecisions, nlAwaitsDecision, pendingActions, onPause, onResume, onTerminate, onRecover, onDiscard, onDeleteHistory, onBackToParent,
  draft, partialResult, reviewLabel, recoveryProgress, busy, issueCount, onOpenFailures, onOpenReview, onModule,
  onBudgetChange, onAddBudget, onConfirmUnknown, onRetry,
}: TaskMonitorProps) {
  const isPending = (action: string) => pendingActions.has(action);
  const status = snapshot?.status ?? "idle";
  const gpuWait = snapshot?.pausePending ? null : labels.gpuWait;
  const canRecover = canRecoverJob(status);
  const canTerminate = canTerminateJob(status) && !commitPhase;
  const mayRemove = isCompletedJob(status) || (!reviewLabel && canDiscardJob(status));
  const verifying = snapshot?.fileProgress?.phase === "checking_budget" ? snapshot.fileProgress : null;
  const canPause = !verifying && !commitPhase && ["running", "exporting"].includes(status);

  const current = modules.find(module => module.isCurrent);
  const active = verifying ? {
    completed: verifying.checked, total: verifying.total ?? 0, skipped: 0, failed: 0, label: labels.verifyingExport,
  } : current;
  const progress = active ? moduleProgress(active) : null;
  const reviewable = snapshot?.status === "reviewing" && ["token_budget", "count_review"].includes(snapshot.currentModuleId ?? "");
  const showBudget = nlAwaitsDecision || (status === "paused" && snapshot?.currentModuleId === "nl");

  return <aside className="task-monitor" aria-busy={(!snapshot && loading) || busy}>
    <div className="monitor-heading">
      <h2><Icon name="progress" size={20} />{isRepairTask ? labels.repairTask : snapshot ? labels.taskProgress : labels.draftOverview}</h2>
      <span className={`status ${gpuWait ? "gpu-wait" : status}`} aria-live="polite" aria-atomic="true">
        {gpuWait?.label ?? statusLabel}
      </span>
      {isRepairTask && <button className="secondary" type="button" disabled={busy} onClick={onBackToParent}>{labels.backToParentTask}</button>}
    </div>
    {!snapshot && loading && <p className="monitor-state" role="status">{labels.loadingTask}</p>}
    {error && <div className="monitor-error"><p role="alert">{error}</p><button className="secondary" type="button" onClick={onRetry}>{labels.retryTask}</button></div>}
    {snapshot ? <>
      <section className="active-progress" data-active-progress aria-label={labels.currentModule}>
        {recoveryProgress || partialResult || <>
        <div className="active-progress-title">
          <strong>{verifying ? labels.verifyingExport : currentModuleLabel}</strong>
          {!commitPhase && progress && active?.total ? <strong>{progress.percent}%</strong> : null}
        </div>
        {commitPhase ? <div className="commit-phase" role="status">
          <strong>{commitPhase}</strong>
          <FileProgressBar progress={snapshot?.fileProgress} label={commitPhase} unit={labels.progressUnit} />
          <p>{labels.commitHint}</p>
        </div> : active && progress && active.total > 0 && <>
          <progress aria-label={active.label} value={progress.settled} max={active.total} />
          <div className="progress-counts">
            <span>{count(progress.settled)} / {count(active.total)}</span>
            <span>{labels.remaining(count(progress.remaining))}</span>
          </div>
        </>}
        {gpuWait && <p className="gpu-wait-hint" role="status">{gpuWait.hint}</p>}
        {snapshot.pausePending && <p className="hint" role="status">{labels.pausingHint}</p>}
        {issueCount > 0 && <button className="issue-link" type="button" onClick={onOpenFailures}>
          <Icon name="failures" size={15} />{labels.issues(count(issueCount))}<Icon name="next" size={15} />
        </button>}
        {reviewable && <button className="review-link" type="button" onClick={onOpenReview}>
          {labels.openReview}<Icon name="next" size={16} />
        </button>}
        </>}
      </section>
      {(canTerminate || canRecover || mayRemove) && <section className="task-actions" aria-label={labels.taskActions}>
        {(canTerminate || canRecover) && <div className="action-grid">
          {status === "paused" && <button type="button" disabled={busy || nlAwaitsDecision} aria-busy={isPending("resume")} onClick={onResume}>
            <Icon name="resume" size={15} />{labels.resumeTask}
          </button>}
          {canPause && <button type="button" disabled={busy} aria-busy={isPending("pause")} onClick={onPause}>
            <Icon name="pause" size={15} />{labels.pauseTask}
          </button>}
          {canTerminate && <button className="secondary stop-action" type="button" disabled={busy} aria-busy={isPending("terminate")} onClick={onTerminate}>
            <Icon name="stop" size={15} />{labels.terminateTask}
          </button>}
          {canRecover && <button type="button" disabled={busy || nlAwaitsDecision} aria-busy={isPending("recover") || isPending("recommit_preview")} onClick={onRecover}>
            {reviewLabel ?? labels.recoverTask}
          </button>}
        </div>}
        {mayRemove && (isCompletedJob(status)
          ? <button className="danger-action" type="button" disabled={busy || hasRepairChildren} aria-busy={isPending("delete_history")} onClick={onDeleteHistory}>{labels.deleteCompletedHistory}</button>
          : <button className="danger-action" type="button" disabled={busy || hasRepairChildren} aria-busy={isPending("discard")} onClick={onDiscard}>{labels.discardTask}</button>)}
        {mayRemove && hasRepairChildren && <p className="hint">{labels.repairDeleteBlocked}</p>}
      </section>}
      {showBudget && <section className="task-actions">
        <div className="inline-control">
          <input inputMode="numeric" disabled={busy} value={budget} onChange={(event) => onBudgetChange(event.target.value)} aria-label={labels.additionalAttempts} />
          <button type="button" disabled={busy || !/^\d+$/.test(budget) || Number(budget) < 1 || Number(budget) > 1_000_000 || isPending("nl_budget")} aria-busy={isPending("nl_budget")} onClick={onAddBudget}>{labels.addBudget}</button>
        </div>
        {pendingApiDecisions > 0 && <div className="inline-control">
          <span>{labels.pendingApiDecisions}: {pendingApiDecisions}</span>
          <button className="warning-action" type="button" disabled={busy || !nlAwaitsDecision || isPending("nl_confirm_outcomes")} aria-busy={isPending("nl_confirm_outcomes")} onClick={onConfirmUnknown}>{labels.confirmUnknown}</button>
        </div>}
      </section>}
      {snapshot.apiRuntime ? <section className="ocr-runtime" aria-label={labels.apiSettings}>
        <h3>{labels.apiSettings}</h3>
        <dl className="facts">
          <div><dt>{labels.apiProvider}</dt><dd>{snapshot.apiRuntime.providerLabel}</dd></div>
          <div><dt>{labels.apiModel}</dt><dd>{snapshot.apiRuntime.model}</dd></div>
          <div><dt>{labels.apiRevision}</dt><dd>{snapshot.apiRuntime.revision}</dd></div>
          <div><dt>{labels.apiJsonMode}</dt><dd>{snapshot.apiRuntime.jsonMode}</dd></div>
        </dl>
        {snapshot.apiRuntimePending ? <p className="hint" role="status">{labels.apiPending}: rev {snapshot.apiRuntimePending.revision}</p> : null}
      </section> : null}
      {snapshot.ocrRuntime ? <section className="ocr-runtime" aria-label={labels.ocrRuntime}>
        <h3>{labels.ocrRuntime}</h3>
        <dl className="facts">
          <div><dt>{labels.ocrAvailability}</dt><dd>{snapshot.ocrRuntime.availability}{snapshot.ocrRuntime.runtimeId ? ` / ${snapshot.ocrRuntime.runtimeId}` : ""}</dd></div>
          {snapshot.ocrRuntime.gpuName ? <div><dt>{labels.ocrGpu}</dt><dd>{snapshot.ocrRuntime.gpuName}{snapshot.ocrRuntime.totalVramBytes === null ? "" : ` ${formatGiB(snapshot.ocrRuntime.totalVramBytes)}`}</dd></div> : null}
          <div><dt>{labels.ocrRequestedDevice}</dt><dd>{snapshot.ocrRuntime.requestedDevice ?? "-"}</dd></div>
          <div><dt>{labels.ocrObservedDevice}</dt><dd>{snapshot.ocrRuntime.observedDevice ?? "-"}</dd></div>
          {snapshot.ocrRuntime.recommended ? <div><dt>{labels.ocrRecommended}</dt><dd>{snapshot.ocrRuntime.recommended.textDetLimitSideLen} / {snapshot.ocrRuntime.recommended.textBatchSize}</dd></div> : null}
          {snapshot.ocrRuntime.effective ? <div><dt>{labels.ocrEffective}</dt><dd>{snapshot.ocrRuntime.effective.textDetLimitSideLen} / {snapshot.ocrRuntime.effective.textBatchSize}</dd></div> : null}
          {snapshot.ocrRuntime.startupReason ? <div><dt>{labels.ocrStartupReason}</dt><dd>{snapshot.ocrRuntime.startupReason}</dd></div> : null}
        </dl>
      </section> : null}
      {captionGpuFallbackMessage ? <p className="hint">{captionGpuFallbackMessage}</p> : null}
      {rawE621ConvertedMessage ? <p className="hint">{rawE621ConvertedMessage}</p> : null}
      <div className="module-progress">
        <h3>{labels.moduleProgress}</h3>
        {modules.map((module) => {
          const { settled, percent } = moduleProgress(module);
          const awaitingHumanReview = module.isCurrent && snapshot.status === "reviewing";
          const waitingForGpu = module.isCurrent && gpuWait;
          return <div className={"module-row" + (module.isCurrent ? " current" : "")} key={module.moduleId}>
            <div className="module-row-heading">
              <button type="button" className="module-link" onClick={() => onModule(module.moduleId)}>{module.label}</button>
              <span className={"status " + (waitingForGpu ? "gpu-wait" : awaitingHumanReview ? "reviewing" : module.status)}>
                {waitingForGpu ? waitingForGpu.label : awaitingHumanReview ? labels.waitingForHumanReview
                  : snapshot.pausePending && module.isCurrent ? statusLabel : module.statusLabel}
              </span>
            </div>
            {awaitingHumanReview ? <small>{labels.waitingForHumanReview}</small> : module.total > 0 && <div className="module-stats">
              <progress aria-label={module.label} value={settled} max={module.total} />
              <small>{count(settled)} / {count(module.total)} ({percent}%)</small>
            </div>}
          </div>;
        })}
      </div>
    </> : !loading && !error && <div className="empty-state">{draft}</div>}
  </aside>;
}
