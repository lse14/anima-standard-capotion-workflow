import { useRef, useState } from "react";
import { deleteCompletedHistory, discardJob, manualNlRetry, manualNlRetryBatch, manualNlWrite, repairJob } from "../api";
import type { JobMonitorState } from "./useJobMonitor";

export type Translate = (key: string, values?: Record<string, string | number>) => string;

type PendingAction =
  | "preflight" | "preflight_cancel" | "confirm_workspace" | "start" | "repair" | "recover"
  | "terminate" | "discard" | "delete_history" | "restore" | "nl_manual_retry" | "nl_manual_retry_batch" | "nl_manual_write"
  | "nl_budget" | "nl_confirm_outcomes" | "pause" | "resume"
  | "unlabeled_draft" | "recommit_preview" | "recommit"
  | "profile_save" | "credential_delete"
  | "profile_default" | "profile_copy" | "profile_delete" | "runtime_api_update"
  | null;
type ActionName = Exclude<PendingAction, null>;

// These operations allow task switches. Their buttons stay locked only
// for the originating task, including a switch back before the reply.
const taskControls = new Set<ActionName>(["pause", "resume", "terminate", "recover"]);
const repairActions = new Set<ActionName>(["repair", "nl_manual_retry", "nl_manual_retry_batch", "nl_manual_write"]);
type ActiveAction = { name: ActionName; origin: string };

function visibleActions(actions: ReadonlySet<ActiveAction>, jobId: string): ReadonlySet<ActionName> {
  const result = new Set<ActionName>();
  for (const action of actions) {
    if (!taskControls.has(action.name) || action.origin === jobId) result.add(action.name);
  }
  return result;
}

function isJobAction(name: ActionName) {
  return !name.startsWith("profile_") && name !== "credential_delete" && name !== "preflight_cancel";
}

function hasJobAction(actions: ReadonlySet<ActionName>) {
  return Array.from(actions).some(isJobAction);
}

export function useTaskActions(
  { jobId, selectJob, refreshJobs, refreshSnapshot }: JobMonitorState,
  t: Translate,
) {
  const [actionError, setActionError] = useState<string | null>(null);
  const selectedJob = useRef(jobId);
  selectedJob.current = jobId;
  const pendingActionRef = useRef(new Set<ActiveAction>());
  const [active, setActive] = useState<ReadonlySet<ActiveAction>>(() => new Set());
  const pendingActions = visibleActions(active, jobId);
  const isActionPending = (name: ActionName) => pendingActions.has(name);
  const runAction = async <T,>(name: ActionName, operation: () => Promise<T>, failureMessage = t("controlRequestFailed")): Promise<T | undefined> => {
    // The ref guards both keyboard and pointer events before React re-renders.
    const pending = visibleActions(pendingActionRef.current, jobId);
    if (pending.has(name) || (isJobAction(name) && hasJobAction(pending))) return undefined;
    const action = { name, origin: jobId };
    if (taskControls.has(name) && jobId !== selectedJob.current) return undefined;
    pendingActionRef.current.add(action);
    setActive(new Set(pendingActionRef.current));
    setActionError(null);
    try {
      return await operation();
    } catch (cause) {
      if (selectedJob.current === jobId && !(cause instanceof DOMException && cause.name === "AbortError")) {
        setActionError(cause instanceof Error ? cause.message : failureMessage);
      }
      return undefined;
    } finally {
      pendingActionRef.current.delete(action);
      setActive(new Set(pendingActionRef.current));
    }
  };
  const control = <T,>(name: ActionName, operation: () => Promise<T>) => runAction(name, async () => {
    const result = await operation();
    await refreshSnapshot(undefined, true);
    return result;
  });
  const lifecycleControl = <T,>(name: ActionName, operation: () => Promise<T>) => runAction(name, async () => {
    const result = await operation();
    // Refresh the current view after an action settles. A reply for a
    // different job must not abort that view's outstanding snapshot.
    await Promise.all([refreshJobs(), refreshSnapshot(undefined, selectedJob.current === jobId)]);
    return result;
  });
  const removeTask = (name: "discard" | "delete_history", targetJobId: string, parent: string | null) => {
    const history = name === "delete_history";
    if (!window.confirm(t(history ? "confirmDeleteCompletedHistory" : "confirmDiscard"))) return;
    void runAction(name, async () => {
      await (history ? deleteCompletedHistory : discardJob)(targetJobId);
      selectJob(parent ?? "");
      await Promise.all([refreshJobs(), parent && refreshSnapshot(parent, true)]);
    });
  };
  const discardSelectedTask = (id: string, parent: string | null) => removeTask("discard", id, parent);
  const deleteCompletedHistoryForTask = (id: string, parent: string | null) => removeTask("delete_history", id, parent);
  const startRepair = async () => {
    const result = await runAction("repair", () => repairJob(jobId), t("repairStartFailed"));
    if (!result) return;
    selectJob(result.jobId);
    void refreshJobs();
  };
  const startManualNlRetry = (issue: { issueId: string; sampleId: number }) => {
    if (!window.confirm(t("confirmNlManualRetry"))) return;
    void control("nl_manual_retry", async () => {
      const result = await manualNlRetry(jobId, { issueId: issue.issueId });
      selectJob(result.jobId);
      await refreshJobs();
      return result;
    });
  };
  const startManualNlBatchRetry = (issues: Array<{ issueId: string; sampleId: number }>) => {
    if (!window.confirm(t("confirmNlManualBatchRetry", { count: issues.length }))) return;
    void control("nl_manual_retry_batch", async () => {
      const result = await manualNlRetryBatch(jobId, issues.map((issue) => issue.issueId));
      selectJob(result.jobId);
      await refreshJobs();
      return result;
    });
  };
  const startManualNlWrite = (issue: { issueId: string; sampleId: number }, nl: string) => {
    if (!window.confirm(t("confirmNlManualWrite"))) return;
    void control("nl_manual_write", async () => {
      const result = await manualNlWrite(jobId, { issueId: issue.issueId, nl });
      selectJob(result.jobId);
      await refreshJobs();
      return result;
    });
  };

  return {
    runAction, control, lifecycleControl, isActionPending, pendingActions,
    selectionLocked: Array.from(pendingActions).some(name =>
      isJobAction(name) && !taskControls.has(name)),
    repairPending: Array.from(active).some(action => action.origin === jobId && repairActions.has(action.name)),
    taskBusy: hasJobAction(pendingActions), actionError, setActionError,
    discardSelectedTask, deleteCompletedHistoryForTask, startRepair,
    startManualNlRetry, startManualNlBatchRetry, startManualNlWrite,
  };
}

export type TaskActions = ReturnType<typeof useTaskActions>;
