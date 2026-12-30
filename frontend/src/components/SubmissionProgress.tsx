import type { PreflightProgress, PreflightSummary } from "../api";
import type { Translate } from "../hooks/useTaskActions";
import type { SavedSubmission } from "../submission";

const number = (value: number) => value.toLocaleString("en-US");

export function formatApiEstimate(api: PreflightSummary["api"]): string {
  return `${number(api.candidateCount ?? api.minRequests ?? 0)} / ${number(api.maxWithBackupRequests ?? 0)}`;
}

export function PreflightMeter({ progress, t }: { progress: PreflightProgress; t: Translate }) {
  const { checkedFiles, totalFiles, status, error } = progress;
  const counting = totalFiles === 0 && (status === "queued" || status === "preflighting");
  return <section className="preflight-progress" aria-live="polite" data-preflight-progress>
    <div className="preflight-progress-heading">
      <strong>{t("preflightImageProgress")}</strong>
      <span className={'status status-' + status}>{t('preflightStatus_' + status)}</span>
    </div>
    <progress aria-label={t("preflightImageProgress")} max={Math.max(1, totalFiles)}
      value={counting ? undefined : Math.min(checkedFiles, totalFiles)} />
    <div className="preflight-progress-count">{counting ? t("countingImages") : number(checkedFiles) + " / " + number(totalFiles)}</div>
    {error && <p className="resource-warning" role="alert">{error}</p>}
  </section>;
}

type SubmissionProps = {
  saved: SavedSubmission;
  busy: boolean;
  t: Translate;
  onAction: () => void;
};

export function SavedSubmissionActions({ saved, busy, t, onAction }: SubmissionProps) {
  const { phase, blocked, progress } = saved;
  const summary = progress?.summary;
  const message = blocked === "budget" ? t("nlBudgetUnconfirmed")
    : blocked === "mismatch" ? t("taskMismatch")
    : blocked === "collision" ? t("preflightKeyCollisions", { count: summary?.annotationKeyCollisionCount ?? 0 })
    : blocked === "images" ? t("preflightBlockingImages", { count: summary?.imageIssueCount ?? 0 })
    : t(phase === "ready" ? "checkedTaskHint" : phase === "starting" ? "startingHint"
      : phase === "checking" ? "checkingHint" : "preparedHint");
  const budget = saved.httpBudget ? <span>{t("httpBudget")} <strong>{number(saved.httpBudget)}</strong></span> : null;
  return <section data-saved-submission className="saved-submission">
    {phase === "checking" && progress && <PreflightMeter progress={progress} t={t} />}
    {phase === "ready" && summary ? <div className="saved-check-results">
      <span>{t("inScope")} <strong>{number(summary.inScopeCount)}</strong></span>
      {budget}
      {!!summary.api?.maxWithBackupRequests && <span>{t("apiRequests")} <strong>{formatApiEstimate(summary.api)}</strong></span>}
      {!!summary.imageIssueCount && !blocked && <span>{t("preflightSkippedImages", { count: summary.imageIssueCount })}</span>}
    </div> : budget}
    {phase === "ready" && !!summary?.api?.maxWithBackupRequests && <p className="hint">{t("apiEstimateHint")}</p>}
    <p role={blocked ? "alert" : "status"}>{message}</p>
    {!blocked && phase !== "starting" && <button type="button" className={phase === "checking" ? "secondary" : ""}
      disabled={busy} aria-busy={busy} onClick={onAction}>
      {t(phase === "checking" ? "cancelPreflight" : phase === "ready" ? "continueCheck" : "startPrepared")}
    </button>}
  </section>;
}
