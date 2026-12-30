import type { ReactNode } from "react";
import type { JobSnapshot, PipelineModuleId } from "../api";
import type { AnnotationRestore } from "../hooks/useAnnotationRestore";
import { moduleLabel, translate, type UiLanguage } from "../i18n";
import { FileProgressBar } from "./FileProgressBar";
import { Icon } from "./Icon";

type SelectedDatasetProps = {
  language: UiLanguage;
  snapshot: JobSnapshot;
  samples?: number;
  submission?: ReactNode;
  restoration: AnnotationRestore;
  busy: boolean;
  onReturn: () => void;
};

export function usesMoss(snapshot: JobSnapshot) {
  const nl = snapshot.job.frozenConfig?.nl as { promptVersion?: unknown; captionPreset?: unknown } | undefined;
  return nl?.promptVersion === "nl-default-prompt-moss-v1"
    || (typeof nl?.captionPreset === "string" && nl.captionPreset.startsWith("moss-"));
}

function savedBatch(snapshot: JobSnapshot, module: PipelineModuleId) {
  const sizes = snapshot.job.frozenConfig?.moduleBatchSize;
  const key = module === "count_review" ? "countReview" : module === "token_budget" ? "tokenBudget" : module;
  const value = sizes && typeof sizes === "object" ? (sizes as Record<string, unknown>)[key] : null;
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0 ? value : undefined;
}

type ModuleScopeProps = Pick<SelectedDatasetProps, "language" | "snapshot" | "busy" | "onReturn"> & {
  module: PipelineModuleId;
  editableApi: boolean;
};

export function ModuleScope({ language, snapshot, module, busy, editableApi, onReturn }: ModuleScopeProps) {
  const size = savedBatch(snapshot, module);
  return <section data-module-scope className="module-scope">
    <div>
      <strong>{translate(language, "localSettings")}</strong>
      {size !== undefined && <span>{translate(language, "savedBatchSize", { count: size })}</span>}
      <p>{translate(language, editableApi ? "runtimeScope" : "moduleScope")}</p>
    </div>
    <button className="secondary" type="button" disabled={busy} onClick={onReturn}>{translate(language, "returnDraft")}</button>
  </section>;
}

export function RestoreNotice({ state }: { state: AnnotationRestore }) {
  if (!state.message) return null;
  return <div data-restore-state role="status" className="restore-notice">
    <span>{state.message}</span>
    {state.destination && <code>{state.destination}</code>}
    {state.restoring && <FileProgressBar progress={state.progress} label={state.message} unit={state.unit} />}
  </div>;
}

export function SelectedDataset({ language, snapshot, samples, submission, restoration, busy, onReturn }: SelectedDatasetProps) {
  const t = (key: string) => translate(language, key);
  const { job, moduleOrder } = snapshot;
  const config = job.frozenConfig;
  const source = typeof config?.sourceRoot === "string" ? config.sourceRoot
    : config?.workMode !== "full_copy" ? restoration.destination : undefined;
  const destination = config?.workMode === "full_copy" && typeof config.outputRoot === "string"
    && ["ready", "preflighting"].includes(job.status) ? config.outputRoot : restoration.destination;
  const count = job.sampleCount ?? samples;
  const batches = moduleOrder.flatMap(id => {
    const value = savedBatch(snapshot, id);
    return value === undefined ? [] : [{ id, value }];
  });
  return <section data-selected-dataset className="selected-dataset">
    <div className="selected-heading">
      <h3><Icon name="setup" />{t("selectedDataset")}<code title={job.jobId}>{job.jobId.slice(0, 8)}</code></h3>
      <button className="secondary" disabled={busy} type="button" onClick={onReturn}>{t("returnDraft")}</button>
    </div>
    <p>{t("lockedDraft")}</p>
    <dl>
      <div><dt><label htmlFor="setup-source-dataset">{t("sourceDataset")}</label></dt>
        <dd><textarea id="setup-source-dataset" disabled rows={1} value={source || "—"} /></dd>
      </div>
      {destination && <div><dt>{t("checkDestination")}</dt><dd>{destination}</dd></div>}
      {count !== undefined && job.status !== "preflighting" && <div><dt>{t("samples")}</dt><dd>{count.toLocaleString("en-US")}</dd></div>}
      {(config?.workMode === "full_copy" || config?.workMode === "in_place") &&
        <div><dt>{t("workMode")}</dt><dd>{t(config.workMode === "full_copy" ? "fullCopy" : "inPlace")}</dd></div>}
      {(config?.overwriteMode === "rebuild" || config?.overwriteMode === "incremental") &&
        <div><dt>{t("overwriteMode")}</dt><dd>{t(config.overwriteMode)}</dd></div>}
      {snapshot.exportSummary && <div><dt>{t("format")}</dt>
        <dd>{({ both: "JSON + TXT", flat_txt: "TXT", json: "JSON" })[snapshot.exportSummary.format]}</dd></div>}
    </dl>
    {submission}
    {batches.length > 0 && <section className="frozen-batches">
      <h3>{t("frozenBatch")}</h3>
      <ul>{batches.map(({ id, value }) => <li key={id} className={job.currentModuleId === id ? "current" : ""}>
        <span>{moduleLabel(language, id)}</span><strong>{value}</strong>
      </li>)}</ul>
    </section>}
    {restoration.completed && <section className="restore-tools">
      <RestoreNotice state={restoration} />
      <button className="warning-action" type="button" disabled={busy || !restoration.available}
        aria-busy={restoration.restoring} onClick={restoration.restore}>{t("restoreOriginal")}</button>
    </section>}
  </section>;
}
