import { useCallback, useEffect, useRef, useState } from "react";
import {
  cancelPreflight, confirmWorkspace, getPreflightProgress, startPipeline, startPreflight,
  type OcrExecutionRequest, type PreflightProgress, type PreflightSummary, type ResourceCatalogResponse,
} from "../api";
import type { Draft } from "../draft";
import { missingResources } from "../resourceChecks";
import { pendingCheck, rememberCheck, submissionFor } from "../submission";
import type { JobMonitorState } from "./useJobMonitor";
import type { TaskActions, Translate } from "./useTaskActions";

export type IndependentRetry = {
  draft: Draft; ocrExecution: OcrExecutionRequest; sourceJobId: string; count: number;
};

function blocked(summary: PreflightSummary, input: Draft) {
  return summary.annotationKeyCollisionCount !== 0 ||
    (input.imageDecode.invalidImageAction === "block" && summary.imageIssueCount !== 0);
}

export function usePreflight(
  draft: Draft, ocrExecution: OcrExecutionRequest,
  { jobId, selectJob, snapshot, snapshotError, refreshJobs, refreshSnapshot }: JobMonitorState,
  { runAction, taskBusy, setActionError }: TaskActions, t: Translate,
) {
  const [preflight, setPreflight] = useState<PreflightSummary | null>(null);
  const [inputChanged, setInputChanged] = useState(false);
  const [preflightProgress, setPreflightProgress] = useState<PreflightProgress | null>(null);
  const preflightGenerationRef = useRef(0);
  const preflightAbortRef = useRef<AbortController | null>(null);
  const cancelledGeneration = useRef<number | null>(null);
  const invalidatePreflight = useCallback(() => {
    preflightGenerationRef.current += 1;
    preflightAbortRef.current?.abort();
    preflightAbortRef.current = null;
    setInputChanged(Boolean(preflight));
    setPreflightProgress(null);
  }, [preflight]);

  useEffect(() => () => {
    preflightGenerationRef.current += 1;
    preflightAbortRef.current?.abort();
  }, []);
  useEffect(() => {
    if (preflight && preflight.jobId !== jobId) {
      setPreflight(null);
      setInputChanged(false);
    }
    if (!preflightAbortRef.current) {
      setPreflightProgress(current => current?.jobId === jobId ? current : null);
    }
  }, [jobId, preflight]);

  const launch = async (target: string, rebuild: boolean, prepared: boolean) => {
    if (!prepared) {
      const workspace = await confirmWorkspace(target, rebuild);
      if (workspace.jobId !== target) throw new Error(t("taskMismatch"));
    }
    const started = await startPipeline(target);
    if (started.jobId !== target) throw new Error(t("taskMismatch"));
    if (!started.started) throw new Error(t("startPipelineFailed"));
  };

  const runPreflight = async (resourceCatalog: ResourceCatalogResponse | null, retry?: IndependentRetry) => {
    const input = retry?.draft ?? draft;
    if (taskBusy || !input.sourceRoot.trim() || (input.workMode === "full_copy" && !input.outputRoot?.trim())) return;
    if (!resourceCatalog || missingResources(input, resourceCatalog).length) {
      setActionError(t("unavailableResources"));
      return;
    }
    const distribution = input.nl.lengthDistribution;
    const distributionValues = Object.values(distribution);
    if (!distributionValues.every((value) => Number.isInteger(value) && value >= 0 && value <= 100)
      || distributionValues.reduce((total, value) => total + value, 0) !== 100) {
      setActionError(t("lengthDistributionInvalid"));
      return;
    }
    if (input.tokenBudget.enabled) {
      const tokenizer = resourceCatalog?.resources.find((item) => item.kind === "tokenizer" && item.resourceId === input.tokenBudget.resourceId);
      if (!tokenizer?.available || !Number.isInteger(tokenizer.contextLimit)
        || tokenizer.contextLimit! < 1 || !Number.isInteger(input.tokenBudget.maxTokens)
        || input.tokenBudget.maxTokens < 1 || input.tokenBudget.maxTokens > tokenizer.contextLimit!) {
        setActionError(t("tokenizerPreflightRequired"));
        return;
      }
    }
    invalidatePreflight();
    const generation = preflightGenerationRef.current;
    const abortController = new AbortController();
    preflightAbortRef.current?.abort();
    preflightAbortRef.current = abortController;
    const wait = (milliseconds: number) => new Promise<void>((resolve, reject) => {
      const cancel = () => {
        window.clearTimeout(timer);
        reject(new DOMException("preflight cancelled", "AbortError"));
      };
      const timer = window.setTimeout(() => {
        abortController.signal.removeEventListener("abort", cancel);
        resolve();
      }, milliseconds);
      abortController.signal.addEventListener("abort", cancel, { once: true });
    });
    let checkingId: string | null = null;
    const runAsyncPreflight = async (): Promise<PreflightSummary> => {
      const request = {
        config: input,
        ...(input.ocr.enabled ? { ocrExecution: retry?.ocrExecution ?? ocrExecution } : {}),
      };
      let current = await startPreflight(request);
      const target = current.jobId;
      if (!target || retry?.sourceJobId === target) throw new Error(t("taskMismatch"));
      if (generation !== preflightGenerationRef.current) return Promise.reject(new DOMException("stale preflight", "AbortError"));
      checkingId = target;
      if (!retry) rememberCheck(target);
      setPreflightProgress(current);
      let pollDelay = 100;
      while (current.status !== "completed" && current.status !== "failed" && current.status !== "cancelled") {
        await wait(pollDelay);
        pollDelay = 500;
        current = await getPreflightProgress(target, abortController.signal);
        if (current.jobId !== target) throw new Error(t("taskMismatch"));
        if (generation !== preflightGenerationRef.current) return Promise.reject(new DOMException("stale preflight", "AbortError"));
        setPreflightProgress(current);
      }
      if (current.status !== "completed") {
        throw new Error(current.error || (current.status === "cancelled" ? t("preflightCancelled") : t("preflightProgressFailed")));
      }
      if (!current.summary) throw new Error(t("preflightSummaryMissing"));
      if (current.summary.jobId !== target) throw new Error(t("taskMismatch"));
      return current.summary;
    };
    const result = await runAction("preflight", runAsyncPreflight, t("preflightFailed"));
    if (checkingId && pendingCheck() === checkingId) rememberCheck(null);
    if (preflightAbortRef.current === abortController) preflightAbortRef.current = null;
    if (!result) return;
    if (generation !== preflightGenerationRef.current) return;
    const changed = retry && (result.sampleCount !== retry.count || result.inScopeCount !== retry.count);
    if (changed) setActionError(t("retryMismatch"));
    else if (retry && cancelledGeneration.current === generation) setActionError(t("preflightCancelled"));
    else if (retry && !blocked(result, input)) {
      await runAction("start", () => launch(result.jobId, input.overwriteMode === "rebuild", false), t("startPipelineFailed"));
    }
    if (generation !== preflightGenerationRef.current) return;
    setPreflight(result);
    setInputChanged(Boolean(changed));
    selectJob(result.jobId);
    void refreshJobs();
  };
  const cancelRunningPreflight = async () => {
    const current = preflightProgress;
    if (!current || (current.status !== "queued" && current.status !== "preflighting")) return;
    cancelledGeneration.current = preflightGenerationRef.current;
    await runAction("preflight_cancel", () => cancelPreflight(current.jobId), t("preflightCancelFailed"));
  };
  // Confirmation may have succeeded before /start failed. Only retry the
  // outstanding operation, and only for the selected, unchanged preflight.
  const prepared = snapshot?.job.status === "preparing_workspace";
  const selected = snapshot?.job;
  const preflightStale = inputChanged || Boolean(
    preflight && selected?.status === "ready" && preflight.jobId === selected.jobId &&
    (!selected.configHash || selected.configHash !== preflight.configHash ||
      (selected.sampleCount !== undefined && selected.sampleCount !== preflight.sampleCount)),
  );
  const canStart = Boolean(
    preflight && !preflightStale && preflight.jobId === jobId && jobId === snapshot?.job.jobId &&
    (snapshot.job.status === "ready" || prepared) && snapshot.job.submission?.phase !== "starting"
    && !snapshot.job.fileProgress && !snapshotError && !taskBusy &&
    !blocked(preflight, draft),
  );
  const startSelected = (target: string, rebuild: boolean, hasWorkspace: boolean) =>
    runAction("start", async () => {
      try {
        await launch(target, rebuild, hasWorkspace);
        return true;
      } finally {
        await Promise.all([refreshJobs(), refreshSnapshot(target, true)]);
      }
    }, t("startPipelineFailed"));
  const confirmLaunch = (prompt: string, destination: string, budget?: number) => window.confirm([
    prompt, t("checkDestination") + "\n" + destination,
    budget ? t("confirmHttpBudget", { count: budget.toLocaleString("en-US") }) : "",
  ].filter(Boolean).join("\n\n"));
  const startPipelineFromPrecheck = async () => {
    if (!canStart || !preflight || snapshot?.job.submission?.phase === "starting") return;
    const rebuild = draft.overwriteMode === "rebuild";
    const destination = draft.workMode === "full_copy" ? draft.outputRoot : draft.sourceRoot;
    if (!prepared && !confirmLaunch(rebuild ? t("confirmRebuild") : t("confirmWorkspacePrompt"),
      destination?.trim() ?? "", preflight.api?.httpAttemptBudget)) return;
    return startSelected(preflight.jobId, rebuild, prepared);
  };

  // A saved check is a separate, read-only task, never a replacement draft.
  const saved = !preflight && !preflightProgress && snapshot?.job.jobId === jobId
    ? submissionFor(snapshot.job) : null;
  const continueSaved = async () => {
    if (!saved || saved.blocked || taskBusy || snapshotError) return;
    if (saved.phase === "checking") {
      await runAction("preflight_cancel", async () => {
        await cancelPreflight(jobId);
        await refreshSnapshot(jobId, true);
      }, t("preflightCancelFailed"));
      return;
    }
    if (saved.phase !== "prepared" && saved.phase !== "ready") return;
    const hasWorkspace = saved.phase === "prepared";
    const prompt = hasWorkspace ? t("confirmPrepared") : t(saved.rebuild ? "confirmRebuild" : "confirmWorkspacePrompt");
    if (!confirmLaunch(prompt, saved.destination, saved.httpBudget)) return;
    return startSelected(jobId, saved.rebuild, hasWorkspace);
  };

  return {
    preflight, preflightStale, preflightProgress, invalidatePreflight, canStart,
    runPreflight, cancelRunningPreflight, startPipelineFromPrecheck, saved, continueSaved,
  };
}
