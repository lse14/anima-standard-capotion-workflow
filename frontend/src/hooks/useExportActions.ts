import { useEffect, useRef, useState } from "react";
import { confirmRecommit, getRecommitPreview, getUnlabeledDraft, recoverJob, type RecommitPreview } from "../api";
import { canRecommit, needsRecommit, partialExport, validateRetry } from "../exportRecovery";
import type { JobMonitorState } from "./useJobMonitor";
import type { TaskActions, Translate } from "./useTaskActions";
import type { IndependentRetry } from "./usePreflight";

export function useExportActions(
  { jobId, jobs, snapshot, snapshotError, refreshJobs, refreshSnapshot }: JobMonitorState,
  { runAction, lifecycleControl, isActionPending, taskBusy }: TaskActions,
  t: Translate,
  applyRetry: (retry: IndependentRetry, sections: string[]) => void,
) {
  const [preview, setPreview] = useState<RecommitPreview | null>(null);
  const [manualJob, setManualJob] = useState<string | null>(null);
  const selectedJob = useRef(jobId);
  selectedJob.current = jobId;
  const scan = useRef<AbortController | null>(null);
  const partial = partialExport(snapshot, snapshot?.job.datasetRoot ?? jobs.find(item => item.jobId === jobId)?.datasetRoot);
  const manual = needsRecommit(snapshot) || (manualJob === jobId && snapshot?.job.status === "interrupted");
  const scanning = isActionPending("recommit_preview");
  const submitting = isActionPending("recommit");

  useEffect(() => {
    setPreview(null);
    setManualJob(null);
    return () => scan.current?.abort();
  }, [jobId]);

  const review = async () => {
    if (selectedJob.current !== jobId) return;
    await runAction("recommit_preview", async () => {
      const controller = new AbortController();
      scan.current = controller;
      try {
        const row = await getRecommitPreview(jobId, controller.signal);
        if (controller.signal.aborted || selectedJob.current !== jobId) return;
        if (row?.jobId !== jobId || row.recoveryKind !== "export_recommit" || !row.stage || !row.backup
          || !row.dataset || !row.overlay || !row.rollback) throw new Error(t("taskMismatch"));
        setPreview(row);
      } finally {
        if (scan.current === controller) scan.current = null;
      }
    });
  };
  const recover = async () => {
    if (taskBusy || snapshotError) return;
    if (manual) return review();
    if (!window.confirm(t("confirmRecover"))) return;
    const result = await lifecycleControl("recover", () => recoverJob(jobId));
    if (result?.jobId === jobId && selectedJob.current === jobId && result.recoveryKind === "export_recommit") {
      setManualJob(jobId);
      await review();
    }
  };
  const submit = async () => {
    if (!manual || taskBusy || snapshotError || !preview || !canRecommit(preview, jobId)) return;
    setPreview(null);
    await runAction("recommit", async () => {
      try {
        const result = await confirmRecommit(jobId, preview.inventoryFingerprint);
        if (result?.jobId !== jobId) throw new Error(t("taskMismatch"));
      } finally {
        await Promise.all([refreshJobs(), refreshSnapshot(jobId, true)]);
      }
    });
  };
  const retry = async () => {
    if (taskBusy || snapshotError || !partial?.source) return;
    const accepted = await runAction("unlabeled_draft", async () => {
      const row = await getUnlabeledDraft(jobId);
      const input = validateRetry(row, partial);
      if (!input) throw new Error(t("retryMismatch"));
      if (selectedJob.current !== jobId) return;
      const { draft } = input;
      const message = [
        t(row.requiresSetup ? "retryPreparePrompt" : "retryStartPrompt", { count: input.count.toLocaleString("en-US") }),
        draft.sourceRoot,
        draft.workMode === "full_copy" ? t("checkDestination") + " · " + (draft.outputRoot || t("missingFolder")) : t("inPlace"),
        draft.overwriteMode === "rebuild" ? t("retryRebuild") : t("incremental"),
        draft.nl.enabled && draft.nl.apiEnabled ? t("retryApiNotice", { profile: draft.nl.apiProfileId }) : "",
        t("independentRetry"),
      ].filter(Boolean).join("\n");
      return window.confirm(message) ? { input, sections: row.setupSections } : undefined;
    });
    if (accepted && selectedJob.current === jobId) applyRetry(accepted.input, accepted.sections);
  };
  return {
    partial, retry, manual, recover, scanning, submitting, submit,
    preview: manual && preview?.jobId === jobId ? preview : null,
    cancelScan: () => scan.current?.abort(), close: () => setPreview(null),
  };
}
