import { useEffect, useState } from "react";
import { restoreOriginalAnnotations } from "../api";
import { progressUnit, visibleFileProgress } from "../taskProgress";
import { isCompletedJob } from "../taskState";
import type { JobMonitorState } from "./useJobMonitor";
import type { TaskActions, Translate } from "./useTaskActions";

export function useAnnotationRestore(
  { snapshot, jobId, jobs, snapshotError, refreshSnapshot }: JobMonitorState,
  { runAction, isActionPending, taskBusy }: TaskActions, t: Translate,
) {
  const [receipt, setReceipt] = useState<{ jobId: string; count: number } | null>(null);
  useEffect(() => setReceipt(null), [jobId]);
  const job = snapshot?.job;
  const frozen = job?.frozenConfig;
  const configured = frozen?.workMode === "full_copy" ? frozen.outputRoot : frozen?.sourceRoot;
  const destination = job?.datasetRoot || (typeof configured === "string" ? configured : "")
    || jobs.find(item => item.jobId === jobId)?.datasetRoot;
  const completed = !!job && isCompletedJob(job.status);
  const operation = visibleFileProgress(job);
  const progress = operation?.phase.startsWith("restore_") ? operation : null;
  const restoring = isActionPending("restore") || !!progress;
  const pending = job?.annotationRestoreState === "pending";
  const missing = job?.annotationRestoreState === "missing";
  const available = Boolean(completed && destination && !missing && !pending && !snapshotError);
  const message = !completed ? null
    : progress ? t(`status_${progress.phase}`)
    : restoring ? t("restoring")
    : pending ? t("restorePending")
    : missing ? t("restoreMissing")
    : !destination ? t("restoreUnknown")
    : receipt?.jobId === jobId ? t("restoredCount", { count: receipt.count.toLocaleString("en-US") }) : null;

  const restore = () => {
    if (!available || !destination || taskBusy || !window.confirm(t("confirmRestore") + "\n\n" + destination)) return;
    setReceipt(null);
    void runAction("restore", async () => {
      try {
        const result = await restoreOriginalAnnotations(jobId);
        if (result.jobId !== jobId || !Number.isSafeInteger(result.restored) || result.restored < 0)
          throw new Error(t("taskMismatch"));
        setReceipt({ jobId, count: result.restored });
      } finally {
        await refreshSnapshot(jobId, true);
      }
    });
  };
  return { restore, available, restoring, pending, message, destination, completed, progress, unit: t(progressUnit(progress?.phase)) };
}

export type AnnotationRestore = ReturnType<typeof useAnnotationRestore>;
