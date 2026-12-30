import { type ReactNode, useState } from "react";
import { Icon } from "./Icon";

export type IssuePanelIssue = {
  issueId: string;
  sampleId: number;
  relativeImagePath?: string;
  moduleId: string;
  code: string;
  message: string;
  retriable: boolean;
  resolved: boolean;
  attempt: number;
  repairStartModule: string | null;
};

export type IssuePanelProps = {
  issues: IssuePanelIssue[];
  estimatedApiRequests: number;
  cursor: { sampleId: number; issueId: string | null; target?: number };
  nextCursor: { sampleId: number; issueId: string | null };
  hasMoreIssues?: boolean;
  hasPreviousPage: boolean;
  busy: boolean;
  changing: boolean;
  error: string | null;
  labels: {
    issues: string;
    shownIssues: string;
    manualReview: string;
    confirmRepair: string;
    retriableCount: string;
    repairScope: string;
    attempt: (attempt: number) => string;
    retryFrom: (module: string) => string;
    notRetriable: string;
    firstPage: string;
    nextPage: string;
    previousPage: string;
    loading: string;
    retry: string;
    issueResolved: string;
    onePerSample: string;
    jumpToId: string;
    jumpSubmit: string;
    jumpMissing: (target: number, next?: number) => string;
    pageSearch: string;
    pageSearchHelp: string;
    noIssueMatches: string;
    clearFilters: string;
    restoreOriginal: string;
    reprocess: string;
    nlRetry: string;
    nlBatchRetry: string;
    selectNlPage: string;
    selectedNlCount: (selected: number) => string;
    nlWrite: string;
    nlWritePlaceholder: string;
    workbenchTitle: string;
    workbenchHelp: string;
    moduleFilter: string;
    filterAll: string;
    noIssues: string;
    samplePath: string;
    retriable: string;
  };
  canRestore: boolean;
  restoreNotice: ReactNode;
  partial: boolean;
  canReprocess: boolean;
  pendingActions: ReadonlySet<string>;
  onRetry: () => void;
  onPreviousPage: () => void;
  onFirstPage: () => void;
  onNextPage: () => void;
  onJump: (sampleId: number) => void;
  onRestore: () => void;
  onReprocess: () => void;
  canManualNl: boolean;
  onManualNlRetry: (issue: IssuePanelIssue) => void;
  onManualNlBatchRetry: (issues: IssuePanelIssue[]) => void;
  onManualNlWrite: (issue: IssuePanelIssue, nl: string) => void;
};

function SampleLocator({ labels, onJump, disabled, current }: {
  labels: IssuePanelProps["labels"];
  onJump: IssuePanelProps["onJump"];
  disabled: boolean;
  current?: number;
}) {
  const [value, setValue] = useState(current?.toString() ?? "");
  const target = Number(value.trim());
  const valid = /^\d+$/.test(value.trim()) && Number.isSafeInteger(target) && target > 0 && target !== current;
  return <form className="sample-locator" onSubmit={(event) => {
    event.preventDefault();
    if (valid && !disabled) onJump(target);
  }}>
    <input inputMode="numeric" autoComplete="off" value={value} disabled={disabled}
      aria-label={labels.jumpToId} placeholder={labels.jumpToId} onChange={(event) => setValue(event.target.value)} />
    <button type="submit" className="secondary" disabled={!valid || disabled}>{labels.jumpSubmit}</button>
  </form>;
}

export function IssuePanel({
  issues, estimatedApiRequests, cursor, nextCursor, hasMoreIssues, labels, canRestore, restoreNotice, canReprocess, pendingActions, onFirstPage, onNextPage, onRestore, onReprocess,
  busy, changing, error, onRetry, hasPreviousPage, onPreviousPage, onJump,
  partial, canManualNl, onManualNlRetry, onManualNlBatchRetry, onManualNlWrite,
}: IssuePanelProps) {
  const atFirstPage = cursor.sampleId === 0 && cursor.issueId === null;
  const atLastPage = hasMoreIssues === false || issues.length < 1 || (nextCursor.sampleId === cursor.sampleId && nextCursor.issueId === cursor.issueId);
  const restoring = pendingActions.has("restore");
  const repairing = pendingActions.has("repair");
  const manualNlBatchRetrying = pendingActions.has("nl_manual_retry_batch");
  const [nlDrafts, setNlDrafts] = useState<Record<string, string>>({});
  const [selection, setSelection] = useState<Map<number, string>>(new Map());
  const [moduleFilter, setModuleFilter] = useState("");
  const [query, setQuery] = useState("");
  const modules = Array.from(new Set(issues.map((item) => item.moduleId))).sort();
  const search = query.trim().toLowerCase();
  const activeModule = modules.includes(moduleFilter) ? moduleFilter : "";
  const visibleIssues = changing ? [] : issues.filter((item) =>
    (!activeModule || item.moduleId === activeModule) && (!search ||
      [item.relativeImagePath, "#" + item.sampleId, item.moduleId, item.code, item.message]
        .some((value) => value?.toLowerCase().includes(search))));
  const filtered = Boolean(search || activeModule);
  const resetFilters = () => { setModuleFilter(""); setQuery(""); setSelection(new Map()); };
  const isManual = (item: IssuePanelIssue) => canManualNl && !item.resolved && item.moduleId === "nl" && !item.retriable;
  const selectableNlIssues = visibleIssues.filter(isManual);
  const firstPerSample = new Map<number, string>();
  for (const item of selectableNlIssues) {
    if (!firstPerSample.has(item.sampleId)) firstPerSample.set(item.sampleId, item.issueId);
  }
  const selectedNlIssues = selectableNlIssues.filter((item) => selection.get(item.sampleId) === item.issueId);
  const allNlPageSelected = firstPerSample.size > 0 && selectedNlIssues.length === firstPerSample.size;
  const toggleNlPage = () => setSelection(allNlPageSelected ? new Map() : firstPerSample);
  const toggleIssue = (item: IssuePanelIssue, checked: boolean) => {
    setSelection((previous) => {
      const next = new Map(previous);
      if (checked) next.set(item.sampleId, item.issueId);
      else next.delete(item.sampleId);
      return next;
    });
  };
  const taskScope = labels.repairScope;
  const reprocessTask = () => {
    const needsConfirmation = estimatedApiRequests > 0 || filtered || !atFirstPage || hasMoreIssues
      || cursor.target !== undefined || selectedNlIssues.length > 0;
    if (needsConfirmation && !window.confirm(taskScope + "\n\n" + labels.confirmRepair)) return;
    onReprocess();
  };
  const missedTarget = !changing && !error && cursor.target !== undefined && issues[0]?.sampleId !== cursor.target;

  return <section className="issues-panel failure-issues" aria-busy={busy || changing}>
    <div className="panel-heading">
      <div><p className="eyebrow">{labels.issues}</p><h2>{labels.workbenchTitle}</h2>{!partial && <p className="panel-help">{labels.workbenchHelp}</p>}</div>
    </div>
    <div className="failure-toolbar">
      <label>{labels.moduleFilter}
        <select disabled={changing} value={activeModule} onChange={(event) => { setModuleFilter(event.target.value); setSelection(new Map()); }}>
          <option value="">{labels.filterAll}</option>
          {modules.map((module) => <option key={module} value={module}>{module}</option>)}
        </select>
      </label>
      <label className="issue-search">{labels.pageSearch}
        <span><Icon name="search" size={16} /><input type="search" value={query} placeholder={labels.pageSearchHelp}
          disabled={changing} onChange={(event) => { setQuery(event.target.value); setSelection(new Map()); }} /></span>
      </label>
      {filtered && <button className="secondary" type="button" onClick={resetFilters}>{labels.clearFilters}</button>}
      <dl className="failure-facts">
        <div><dt>{labels.shownIssues}</dt><dd>{visibleIssues.length}</dd></div>
        {!partial && <div><dt>{labels.retriable}</dt><dd>{labels.retriableCount}</dd></div>}
      </dl>
    </div>
    {selectableNlIssues.length > 0 && <div className="issue-batch-bar">
      <label className="checkbox"><input type="checkbox" checked={allNlPageSelected} disabled={busy} onChange={toggleNlPage} />{labels.selectNlPage}</label>
      {firstPerSample.size < selectableNlIssues.length && <span>{labels.onePerSample}</span>}
      <span>{labels.selectedNlCount(selectedNlIssues.length)}</span>
      <button className="secondary" type="button" disabled={selectedNlIssues.length === 0 || busy} aria-busy={manualNlBatchRetrying} onClick={() => onManualNlBatchRetry(selectedNlIssues)}>{labels.nlBatchRetry}</button>
    </div>}
    <div className="step-actions issue-pagination">
      <button className="secondary" type="button" disabled={busy || atFirstPage} onClick={onFirstPage}>{labels.firstPage}</button>
      <button className="secondary" type="button" disabled={busy || !hasPreviousPage} onClick={onPreviousPage}>{labels.previousPage}</button>
      <button className="secondary" type="button" disabled={busy || changing || atLastPage} onClick={onNextPage}>{labels.nextPage}</button>
      <SampleLocator labels={labels} onJump={onJump} current={cursor.target} disabled={busy || changing} />
    </div>
    {missedTarget && cursor.target !== undefined && <p className="issue-jump-note" role="status">
      {labels.jumpMissing(cursor.target, issues[0]?.sampleId)}
    </p>}
    {error && <div className="monitor-error"><p role="alert">{error}</p><button className="secondary" type="button" onClick={onRetry}>{labels.retry}</button></div>}
    {!error && (!missedTarget || filtered) && visibleIssues.length === 0 && <p className="review-empty" role="status">
      {changing ? labels.loading : filtered ? labels.noIssueMatches : labels.noIssues}
    </p>}
    <ul className="issue-list">{visibleIssues.map((item) => {
      const isNlManual = isManual(item);
      const draft = nlDrafts[item.issueId] ?? "";
      return <li key={item.issueId} className={item.resolved ? "issue-resolved" : undefined}>
        <div className="issue-row-selection">
          {isNlManual && <label className="checkbox"><input type="checkbox" checked={selection.get(item.sampleId) === item.issueId} disabled={busy} onChange={(event) => toggleIssue(item, event.target.checked)} /><span>#{item.sampleId}</span></label>}
          <div className="issue-primary">{!isNlManual && <strong className="sample-number">#{item.sampleId}</strong>}<code>{item.moduleId}:{item.code}</code>{item.relativeImagePath && <span className="issue-path"><strong>{labels.samplePath}</strong> {item.relativeImagePath}</span>}<span>{item.message}</span></div>
        </div>
        <small>{labels.attempt(item.attempt)}{item.resolved
          ? <> · <strong>{labels.issueResolved}</strong></>
          : !partial && <> · {item.retriable ? labels.retryFrom(item.repairStartModule ?? "-") : isNlManual ? labels.manualReview : labels.notRetriable}</>}</small>
        {isNlManual && <div className="issue-manual-nl">
          <button className="secondary" type="button" disabled={busy} onClick={() => onManualNlRetry(item)}>{labels.nlRetry}</button>
          <input value={draft} aria-label={labels.nlWritePlaceholder + " #" + item.sampleId} placeholder={labels.nlWritePlaceholder} disabled={busy} onChange={(event) => setNlDrafts((current) => ({ ...current, [item.issueId]: event.target.value }))} />
          <button className="secondary" type="button" disabled={!draft.trim() || busy} onClick={() => onManualNlWrite(item, draft)}>{labels.nlWrite}</button>
        </div>}
      </li>;
    })}</ul>
    {restoreNotice}
    {canReprocess && <p id="task-repair-scope" className="task-repair-scope"><Icon name="info" size={16} />{taskScope}</p>}
    <div className="step-actions">
      <button className="warning-action" type="button" disabled={!canRestore || busy || changing || Boolean(error)} aria-busy={restoring} onClick={onRestore}>{labels.restoreOriginal}</button>
      {!partial && <button className="secondary" type="button" disabled={!canReprocess || busy || changing || Boolean(error)} aria-busy={repairing} aria-describedby={canReprocess ? "task-repair-scope" : undefined} onClick={reprocessTask}>{labels.reprocess}</button>}
    </div>
  </section>;
}
