import type { PreflightProgress, PreflightSummary } from "../../api";
import type { Draft } from "../../draft";
import { formatApiEstimate, PreflightMeter } from "../SubmissionProgress";

type Translate = (key: string, values?: Record<string, string | number>) => string;

function formatBytes(value: number): string {
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let size = Math.max(0, value), unit = 0;
  while (size >= 1024 && unit < units.length - 1) { size /= 1024; unit += 1; }
  return `${size < 10 && unit ? size.toFixed(1) : Math.round(size)} ${units[unit]}`;
}

export type PrecheckStepProps = {
  draft: Pick<Draft, "sourceRoot" | "outputRoot" | "workMode" | "overwriteMode" | "imageDecode" | "export">;
  preflightPending: boolean;
  preflightCancelPending: boolean;
  startPending: boolean;
  preflightProgress: PreflightProgress | null;
  preflight: PreflightSummary | null;
  preflightStale: boolean;
  actionError: string | null;
  profileResourcesReady: boolean;
  missingResources: { module: string; label: string }[];
  onOpenResource: (module: string) => void;
  resourcesLoading: boolean;
  canStart: boolean;
  locked: boolean;
  enabledModules: string;
  t: Translate;
  onRunPreflight: () => void;
  onCancelPreflight: () => void;
  onStartPipeline: () => void;
};

export function PrecheckStep({
  draft, preflightPending, preflightCancelPending, startPending, preflightProgress, preflight, preflightStale,
  actionError, profileResourcesReady, missingResources, onOpenResource, resourcesLoading, canStart, locked, enabledModules, t, onRunPreflight,
  onCancelPreflight, onStartPipeline,
}: PrecheckStepProps) {
  const missingProfile = actionError?.startsWith("nl_profile_unavailable:");
  const feedback = missingProfile ? t("nlProfileUnavailable")
    : actionError?.startsWith("nl_budget_unconfirmed:") ? t("nlBudgetUnconfirmed") : actionError;
  const running = preflightProgress?.status === "queued" || preflightProgress?.status === "preflighting";
  const blockingImageIssues = Boolean(preflight && draft.imageDecode.invalidImageAction === "block" && preflight.imageIssueCount > 0);
  const fullCopy = draft.workMode === "full_copy";
  const missing = !draft.sourceRoot.trim() ? t("missingCheckSource")
    : fullCopy && !draft.outputRoot?.trim() ? t("missingCheckDestination")
    : !resourcesLoading && !profileResourcesReady ? t("unavailableResources") : null;
  const preflightButtonDisabled = locked || preflightPending || resourcesLoading || Boolean(missing);
  const blocked = blockingImageIssues || Boolean(preflight?.annotationKeyCollisionCount);
  const startButtonDisabled = startPending || preflightPending || !canStart || blocked;
  const format = preflight?.projection.format ?? draft.export.format;
  const formatText = format === "both" ? t("both") : format === "json" ? t("jsonOnly") : t("flatTxtOnly");

  return <>
    <div className="step-intro">
      <p>{t("precheckPageHelp")}</p>
      <span className={`status ${preflightStale || blocked ? "failed" : preflight ? "available" : "pending"}`}>
        {preflightStale ? t("preflightStale") : blocked ? t("checkBlocked") : preflight ? t("preflightReady") : t("preflightRequired")}
      </span>
    </div>
    <dl className="check-summary" data-check-summary>
      <div><dt>{t("sourceDataset")}</dt><dd>{draft.sourceRoot.trim() || t("missingFolder")}</dd></div>
      <div><dt>{t("checkDestination")}</dt><dd>{fullCopy ? draft.outputRoot?.trim() || t("missingFolder") : t("inPlace")}</dd></div>
      <div><dt>{t("overwriteMode")}</dt><dd>{t(draft.overwriteMode === "rebuild" ? "rebuild" : "incremental")}</dd></div>
      {!preflight && <div><dt>{t("enabledModules")}</dt><dd>{enabledModules}</dd></div>}
    </dl>
    {missing && !locked && <p className="resource-warning" role="status">{missing}</p>}
    {!resourcesLoading && !locked && missingResources.length > 0 && <div className="step-actions" data-missing-resources>
      {missingResources.map(item => <button className="secondary" key={item.module} type="button"
        onClick={() => onOpenResource(item.module)}>{item.label}</button>)}
    </div>}
    <div className="step-actions precheck-actions" aria-busy={preflightPending || startPending}>
      <button type="button" disabled={preflightButtonDisabled} aria-busy={preflightPending} onClick={onRunPreflight}>
        {t("preflight")}
      </button>
      {running && <button className="secondary" type="button" disabled={preflightCancelPending} aria-busy={preflightCancelPending} onClick={onCancelPreflight}>
        {t("cancelPreflight")}
      </button>}
      <button type="button" disabled={startButtonDisabled} aria-busy={startPending} onClick={onStartPipeline}>
        {t("startPipeline")}
      </button>
    </div>
    {feedback && <div className="action-feedback" aria-live="assertive">
      <p role="alert">{feedback}</p>
      {missingProfile && !locked && <button type="button" className="secondary" onClick={() => onOpenResource("nl")}>
        {t("openNlSettings")}
      </button>}
    </div>}
    {preflightProgress && <PreflightMeter progress={preflightProgress} t={t} />}
    {preflight && <>
      <section className="preflight-diagnostics" aria-labelledby="preflight-diagnostics-heading" data-preflight-diagnostics>
        <div className="subsection-heading"><h3 id="preflight-diagnostics-heading">{t("preflightDiagnostics")}</h3></div>
        {preflightStale && <p className="resource-warning" role="status">{t("preflightStaleHelp")}</p>}
        {blockingImageIssues && <p className="action-feedback" role="alert">{t("preflightBlockingImages", { count: preflight.imageIssueCount })}</p>}
        {!blockingImageIssues && preflight.imageIssueCount > 0 && <p className="resource-warning" role="status">{t("preflightSkippedImages", { count: preflight.imageIssueCount })}</p>}
        {preflight.annotationKeyCollisionCount > 0 && <p className="action-feedback" role="alert">{t("preflightKeyCollisions", { count: preflight.annotationKeyCollisionCount })}</p>}
        {!preflightStale && preflight.imageIssueCount === 0 && preflight.annotationKeyCollisionCount === 0 && <p className="hint">{t("preflightNoIssues")}</p>}
      </section>
      <dl className="facts preflight">
        <div><dt>{t("samples")}</dt><dd>{preflight.sampleCount}</dd></div>
        <div><dt>{t("inScope")}</dt><dd>{preflight.inScopeCount}</dd></div>
        <div><dt>{t("existingTxtJson")}</dt><dd>{preflight.nonblankTxtCount} / {preflight.nonblankJsonCount}</dd></div>
        <div><dt>{t("blankTxtJson")}</dt><dd>{preflight.blankTxtCount} / {preflight.blankJsonCount}</dd></div>
        <div><dt>{t("plannedJson")}</dt><dd>{preflight.projection.jsonCreate ?? 0} / {preflight.projection.jsonOverwrite ?? 0} / {preflight.projection.jsonDelete ?? 0}</dd></div>
        <div><dt>{t("plannedTxt")}</dt><dd>{preflight.projection.txtCreate ?? 0} / {preflight.projection.txtOverwrite ?? 0} / {preflight.projection.txtDelete ?? 0}</dd></div>
        <div><dt>{t("retainedSamples")}</dt><dd>{preflight.projection.retainedSamples ?? 0}</dd></div>
        <div><dt>{t("keyCollisions")}</dt><dd>{preflight.annotationKeyCollisionCount}</dd></div>
        <div><dt>{t("imageIssues")}</dt><dd>{preflight.imageIssueCount}</dd></div>
        <div><dt>{t("spaceEstimate")}</dt><dd>{formatBytes(preflight.estimate.incrementalWriteBytes ?? 0)} / {formatBytes(preflight.estimate.backupUpperBoundBytes ?? 0)}</dd></div>
        <div><dt>{t("apiRequests")}</dt><dd>{formatApiEstimate(preflight.api)}</dd></div>
        <div><dt>{t("httpBudget")}</dt><dd>{(preflight.api.httpAttemptBudget ?? 0).toLocaleString("en-US")}</dd></div>
        <div><dt>{t("uploadEstimate")}</dt><dd>{formatBytes(preflight.api.estimatedUploadBytes ?? 0)}</dd></div>
        <div><dt>{t("format")}</dt><dd>{formatText}</dd></div>
        <div><dt>{t("enabledModules")}</dt><dd>{enabledModules}</dd></div>
      </dl>
      {!!preflight.api.maxWithBackupRequests && <p className="hint">{t("apiEstimateHint")}</p>}
    </>}
  </>;
}
