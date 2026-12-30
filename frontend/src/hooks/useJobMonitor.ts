import { useCallback, useEffect, useRef, useState } from "react";
import { listJobs, pollJob, type JobListEntry, type JobSnapshot } from "../api";

import { pendingCheck, rememberCheck } from "../submission";

export type JobListCursor = { createdAt: string; jobId: string } | null;
export type IssueCursor = { sampleId: number; issueId: string | null; target?: number };

export type JobMonitorState = {
  jobId: string;
  jobs: JobListEntry[];
  jobsLoaded: boolean;
  jobsCursor: JobListCursor;
  jobsLoading: boolean;
  jobsError: string | null;
  snapshot: JobSnapshot | null;
  snapshotLoading: boolean;
  snapshotError: string | null;
  issueCursor: IssueCursor;
  issuePageChanging: boolean;
  hasPreviousIssuePage: boolean;
  selectJob: (jobId: string) => void;
  refreshJobs: () => Promise<void>;
  loadMoreJobs: () => Promise<void>;
  refreshSnapshot: (requestedJobId?: string, force?: boolean) => Promise<void>;
  firstIssuePage: () => void;
  previousIssuePage: () => void;
  nextIssuePage: () => void;
  jumpToIssue: (sampleId: number) => void;
};

type UseJobMonitorOptions = {
  jobListFailureMessage: string;
  jobRequestFailureMessage: string;
};

const activeJobStatuses = new Set(["running", "exporting", "committing", "cancelling"]);
const initialIssueCursor: IssueCursor = { sampleId: 0, issueId: null };
const jobStorageKey = "anima.ui.jobId.v1";

export function isActiveJobStatus(status: string): boolean {
  return activeJobStatuses.has(status);
}

function loadStoredJobId(): string {
  try {
    return pendingCheck() ?? window.localStorage.getItem(jobStorageKey) ?? "";
  } catch {
    return "";
  }
}

// Keep one polling timer even when a request starts work on an otherwise idle parent.
export function useJobPolling({ jobId, jobsLoaded, snapshot, refreshSnapshot }: JobMonitorState, awaitingProgress: boolean) {
  const activelyProcessing = awaitingProgress || isActiveJobStatus(snapshot?.job.status ?? "")
    || snapshot?.job.status === "preflighting" || snapshot?.job.status === "preparing_workspace"
    || snapshot?.job.pausePending === true || Boolean(snapshot?.job.fileProgress);
  useEffect(() => {
    if (!jobsLoaded || !jobId) return;
    const timer = window.setInterval(() => { void refreshSnapshot(); }, activelyProcessing ? 1000 : 5000);
    return () => window.clearInterval(timer);
  }, [jobId, jobsLoaded, refreshSnapshot, activelyProcessing]);
}

export function useJobMonitor({
  jobListFailureMessage,
  jobRequestFailureMessage,
}: UseJobMonitorOptions): JobMonitorState {
  const [jobId, setJobId] = useState(loadStoredJobId);
  const [jobs, setJobs] = useState<JobListEntry[]>([]);
  const [jobsLoaded, setJobsLoaded] = useState(false);
  const [jobsCursor, setJobsCursor] = useState<JobListCursor>(null);
  const [jobsLoading, setJobsLoading] = useState(false);
  const [jobsError, setJobsError] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<JobSnapshot | null>(null);
  const [snapshotLoading, setSnapshotLoading] = useState(false);
  const [snapshotError, setSnapshotError] = useState<string | null>(null);
  const [issueCursor, setIssueCursor] = useState<IssueCursor>(initialIssueCursor);
  const [loadedCursor, setLoadedCursor] = useState<IssueCursor>(initialIssueCursor);
  const [issueHistory, setIssueHistory] = useState<IssueCursor[]>([]);
  const cursorRef = useRef(initialIssueCursor);
  const mountedRef = useRef(true);
  const selectedJobIdRef = useRef(jobId);
  const validateInitialSelectionRef = useRef(true);
  const eventCursorRef = useRef(0);
  const snapshotInFlightRequestIdRef = useRef<number | null>(null);
  const snapshotSettledRef = useRef<Promise<void> | null>(null);
  const snapshotAbortControllerRef = useRef<AbortController | null>(null);
  const jobsRequestIdRef = useRef(0);
  const snapshotRequestIdRef = useRef(0);
  const jobListFailureMessageRef = useRef(jobListFailureMessage);
  const jobRequestFailureMessageRef = useRef(jobRequestFailureMessage);

  jobListFailureMessageRef.current = jobListFailureMessage;
  jobRequestFailureMessageRef.current = jobRequestFailureMessage;
  selectedJobIdRef.current = jobId;

  const loadJobsPage = useCallback(async (cursor: JobListCursor, append: boolean) => {
    const requestId = jobsRequestIdRef.current + 1;
    jobsRequestIdRef.current = requestId;
    if (mountedRef.current) setJobsLoading(true);
    try {
      const page = await listJobs(cursor?.createdAt ?? null, cursor?.jobId ?? null);
      if (!mountedRef.current || requestId !== jobsRequestIdRef.current) return;
      setJobs((current) => append ? [...current, ...page.jobs] : page.jobs);
      if (!append) setJobsLoaded(true);
      setJobsCursor(page.nextAfterCreatedAt && page.nextAfterJobId
        ? { createdAt: page.nextAfterCreatedAt, jobId: page.nextAfterJobId }
        : null);
      setJobsError(null);
    } catch (cause) {
      if (!mountedRef.current || requestId !== jobsRequestIdRef.current) return;
      const message = cause instanceof Error ? cause.message : jobListFailureMessageRef.current;
      setJobsError(message);
    } finally {
      if (mountedRef.current && requestId === jobsRequestIdRef.current) setJobsLoading(false);
    }
  }, []);

  const refreshJobs = useCallback(() => loadJobsPage(null, false), [loadJobsPage]);
  const loadMoreJobs = useCallback(() => jobsCursor ? loadJobsPage(jobsCursor, true) : Promise.resolve(), [jobsCursor, loadJobsPage]);

  const invalidateSnapshotRequest = useCallback(() => {
    snapshotRequestIdRef.current += 1;
    snapshotAbortControllerRef.current?.abort();
    snapshotAbortControllerRef.current = null;
    snapshotInFlightRequestIdRef.current = null;
  }, []);

  const refreshSnapshot = useCallback(async (requestedJobId = selectedJobIdRef.current, force = false) => {
    if (!requestedJobId || requestedJobId !== selectedJobIdRef.current) return;
    if (snapshotInFlightRequestIdRef.current !== null) {
      if (!force) return;
      invalidateSnapshotRequest();
    }
    const requestId = snapshotRequestIdRef.current + 1;
    snapshotRequestIdRef.current = requestId;
    snapshotInFlightRequestIdRef.current = requestId;
    const abortController = new AbortController();
    snapshotAbortControllerRef.current = abortController;
    // abort() signals a fetch synchronously, but fetch itself settles asynchronously.
    // A rapid page switch must wait for the previous reader to leave the transport.
    const previous = snapshotSettledRef.current;
    let finish!: () => void;
    const settled = new Promise<void>(resolve => { finish = resolve; });
    snapshotSettledRef.current = settled;
    if (mountedRef.current) setSnapshotLoading(true);
    try {
      if (previous) await previous;
      if (abortController.signal.aborted || !mountedRef.current) return;
      const requestedCursor = cursorRef.current;
      const value = await pollJob(requestedJobId, eventCursorRef.current, requestedCursor.sampleId, requestedCursor.issueId, abortController.signal);
      if (!mountedRef.current || requestId !== snapshotRequestIdRef.current || requestedJobId !== selectedJobIdRef.current) return;
      if (value.job.jobId !== requestedJobId) throw new Error(jobRequestFailureMessageRef.current);
      eventCursorRef.current = value.snapshotRequired ? value.job.lastEventId : value.nextAfterEventId;
      setLoadedCursor(requestedCursor);
      setSnapshot(value);
      setSnapshotError(null);
    } catch (cause) {
      if (!mountedRef.current || requestId !== snapshotRequestIdRef.current) return;
      const message = cause instanceof Error ? cause.message : jobRequestFailureMessageRef.current;
      setSnapshotError(message);
    } finally {
      finish();
      if (snapshotSettledRef.current === settled) snapshotSettledRef.current = null;
      if (snapshotInFlightRequestIdRef.current === requestId) snapshotInFlightRequestIdRef.current = null;
      if (snapshotAbortControllerRef.current === abortController) snapshotAbortControllerRef.current = null;
      if (mountedRef.current && requestId === snapshotRequestIdRef.current) setSnapshotLoading(false);
    }
  }, [invalidateSnapshotRequest]);

  const selectJob = useCallback((nextJobId: string) => {
    if (nextJobId === selectedJobIdRef.current) return;
    invalidateSnapshotRequest();
    validateInitialSelectionRef.current = false;
    selectedJobIdRef.current = nextJobId;
    eventCursorRef.current = 0;
    cursorRef.current = initialIssueCursor;
    setLoadedCursor(initialIssueCursor);
    setIssueHistory([]);
    setIssueCursor(initialIssueCursor);
    setJobId(nextJobId);
    setSnapshot(null);
    setSnapshotLoading(false);
    setSnapshotError(null);
  }, [invalidateSnapshotRequest]);

  useEffect(() => {
    if (!jobsLoaded || !validateInitialSelectionRef.current || !jobId) return;
    validateInitialSelectionRef.current = false;
    // A partial first page does not prove a previously selected job was deleted.
    if (!jobsCursor && !jobs.some((item) => item.jobId === jobId)) selectJob("");
  }, [jobId, jobs, jobsCursor, jobsLoaded, selectJob]);

  const changeIssuePage = useCallback((cursor: IssueCursor) => {
    invalidateSnapshotRequest();
    cursorRef.current = cursor;
    setIssueCursor(cursor);
    setSnapshotError(null);
  }, [invalidateSnapshotRequest]);
  const firstIssuePage = useCallback(() => {
    setIssueHistory([]);
    changeIssuePage(initialIssueCursor);
  }, [changeIssuePage]);
  const previousIssuePage = useCallback(() => {
    const previous = issueHistory[issueHistory.length - 1];
    if (!previous) return;
    setIssueHistory((history) => history.slice(0, -1));
    changeIssuePage(previous);
  }, [changeIssuePage, issueHistory]);
  const visitIssuePage = useCallback((cursor: IssueCursor) => {
    if (loadedCursor !== cursorRef.current) return;
    // Keep only the most recent cursors, never full pages of issues.
    setIssueHistory((history) => [...history.slice(-31), loadedCursor]);
    changeIssuePage(cursor);
  }, [changeIssuePage, loadedCursor]);
  const nextIssuePage = useCallback(() => {
    if (!snapshot || snapshot.hasMoreIssues === false) return;
    visitIssuePage({ sampleId: snapshot.nextIssueAfterSampleId, issueId: snapshot.nextIssueAfterIssueId });
  }, [visitIssuePage, snapshot]);
  const jumpToIssue = useCallback((target: number) => {
    if (!snapshot || !Number.isSafeInteger(target) || target < 1 || loadedCursor.target === target) return;
    // This endpoint is strictly after the cursor. Include every issue on the target image.
    visitIssuePage({ sampleId: target - 1, issueId: null, target });
  }, [visitIssuePage, loadedCursor.target, snapshot]);

  useEffect(() => {
    mountedRef.current = true;
    void refreshJobs();
    return () => {
      mountedRef.current = false;
      invalidateSnapshotRequest();
      jobsRequestIdRef.current += 1;
    };
  }, [invalidateSnapshotRequest, refreshJobs]);

  useEffect(() => {
    if (!jobsLoaded || !jobId) return;
    void refreshSnapshot();
  }, [issueCursor, jobId, jobsLoaded, refreshSnapshot]);

  useEffect(() => {
    try {
      if (jobId && pendingCheck() === jobId) rememberCheck(null);
      if (jobId) window.localStorage.setItem(jobStorageKey, jobId);
      else window.localStorage.removeItem(jobStorageKey);
    } catch {
      // Presentation preference is optional.
    }
  }, [jobId]);

  return {
    jobId,
    jobs,
    jobsLoaded,
    jobsCursor,
    jobsLoading,
    jobsError,
    snapshot,
    snapshotLoading,
    snapshotError,
    issueCursor,
    issuePageChanging: issueCursor !== loadedCursor,
    hasPreviousIssuePage: issueHistory.length > 0,
    selectJob,
    refreshJobs,
    loadMoreJobs,
    refreshSnapshot,
    firstIssuePage,
    previousIssuePage,
    nextIssuePage,
    jumpToIssue,
  };
}
