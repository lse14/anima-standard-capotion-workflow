import { useEffect, useRef, useState } from "react";
import type { RecommitPreview } from "../api";
import { canRecommit, type PartialExport } from "../exportRecovery";
import { statusLabel, translate, type UiLanguage } from "../i18n";
import { Icon } from "./Icon";

const count = new Intl.NumberFormat("en-US").format;

export function PartialResult({ result, language, busy, loading, onRetry }: {
  result: PartialExport; language: UiLanguage; busy: boolean; loading: boolean; onRetry: () => void;
}) {
  const t = (key: string) => translate(language, key);
  return <div className="partial-result" data-partial-result>
    <dl>
      <div><dt>{t("resultExported")}</dt><dd>{count(result.exported)}</dd></div>
      <div><dt>{t("resultUnlabeled")}</dt><dd>{count(result.count)}</dd></div>
    </dl>
    <code>{result.source ?? t("retryMismatch")}</code>
    <p>{t("independentRetry")}</p>
    <button type="button" disabled={!result.source || busy || loading} aria-busy={loading} onClick={onRetry}>
      <Icon name="setup" size={17} />{t(loading ? "retryLoading" : "retryUnlabeled")}
    </button>
  </div>;
}

export function RecommitDialog({ row, language, jobId, busy, onClose, onSubmit }: {
  row: RecommitPreview; language: UiLanguage; jobId: string;
  busy: boolean; onClose: () => void; onSubmit: () => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [checked, setChecked] = useState(false);
  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    element.querySelector("h2")?.focus({ preventScroll: true });
    element.scrollTop = 0;
    return () => element.close();
  }, []);
  const t = (key: string, values?: Record<string, string | number>) => translate(language, key, values);
  const { stage, dataset, overlay, rollback, backup } = row;
  const safe = canRecommit(row, jobId);
  const check = (valid: boolean) => t(valid ? "recoveryChecked" : "recoveryBlocked");
  const present = (exists: boolean) => t(exists ? "recoveryFound" : "recoveryMissing");
  const cleanup = (exists: boolean) => t(exists ? "recoveryRemove" : "recoveryMissing");
  const backupStatus = backup.state === "invalid" ? cleanup(true) :
    ["valid", "valid_with_partial"].includes(backup.state) ? check(true) :
      ["partial", "missing"].includes(backup.state) ? present(false) : check(false);
  const rows = [
    ["recoveryDataset", dataset.path, check(dataset.baselineMatches), !dataset.baselineMatches],
    ["recoveryOverlay", overlay.path, count(overlay.artifactCount) + " · " + check(overlay.artifactsValid), !overlay.artifactsValid],
    ["recoveryRollback", rollback.path, present(rollback.exists), rollback.exists],
    ["recoveryBackup", backup.path, backupStatus, backup.state === "invalid" || !backup.cleanupSafe],
    ["recoveryPartial", backup.partialPath, cleanup(backup.partialExists), backup.partialExists],
  ] as const;
  return <dialog ref={dialog} className="recommit-dialog" aria-labelledby="recommit-title" onCancel={onClose}>
    <h2 id="recommit-title" tabIndex={-1}>{t("reviewRecommit")}</h2>
    <p className="recovery-meta">
      {row.journalPhase ? statusLabel(language, row.journalPhase) : row.journalState} · {row.journalState} · {row.journalUpdatedAt}
    </p>
    <div className="recovery-stage">
      <h3>{t("recoveryStage")} · {present(stage.exists)} ({stage.type})</h3>
      <code>{stage.path}</code>
      <dl>
        <div><dt>{t("recoveryFiles")}</dt><dd>{count(stage.fileCount)}</dd></div>
        <div><dt>{t("recoveryDirectories")}</dt><dd>{count(stage.directoryCount)}</dd></div>
        <div><dt>{t("recoverySize")}</dt><dd>{count(stage.apparentBytes)} B</dd></div>
      </dl>
      <p>{t("recoveryScan", { errors: stage.errorCount, skipped: stage.skippedCount, exit: stage.exitCode })}
        {stage.truncated && " · " + t("recoveryTruncated")}</p>
    </div>
    <dl className="recovery-paths">
      {rows.map(([key, path, label, warning]) => <div key={key}>
        <dt>{t(key)}<strong className={warning ? "check-warning" : ""}>{label}</strong></dt>
        <dd><code>{path}</code></dd>
      </div>)}
      <div><dt>{t("recoveryFingerprint")}</dt><dd><code>{row.inventoryFingerprint}</code></dd></div>
    </dl>
    {safe ? <>
      <p>{t("recoverySummary")}</p>
      <label className="recovery-accept">
        <input type="checkbox" checked={checked} onChange={event => setChecked(event.target.checked)} />
        {t("recoveryAccept")}
      </label>
    </> : <p role="alert" className="action-feedback">{t("recoveryUnsafe")}</p>}
    <div className="recovery-actions">
      <button className="secondary" type="button" onClick={onClose}>{t("cancel")}</button>
      <button className="warning-action" type="button" disabled={!safe || !checked || busy} onClick={onSubmit}>{t("recoveryConfirm")}</button>
    </div>
  </dialog>;
}
