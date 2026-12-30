import { BrandMark, Icon } from "./Icon";
import { statusLabel, translate, type UiLanguage } from "../i18n";

export type WorkspaceView = "workflow" | "count_review" | "failures";

type RecentTask = { jobId: string; createdAt: string; status: string; datasetRoot: string };

type WorkspaceHeaderProps = {
  workspace: WorkspaceView;
  language: UiLanguage;
  reviewEnabled: boolean;
  awaitingReview: boolean;
  failureCount: number;
  jobs: readonly RecentTask[];
  selectedId: string;
  selectedStatus?: string;
  hasMore: boolean;
  loading: boolean;
  error: string | null;
  busy: boolean;
  onSelect: (jobId: string) => void;
  onLoadMore: () => void;
  onRetry: () => void;
  onLanguage: (language: UiLanguage) => void;
  onNavigate: (view: WorkspaceView) => void;
};

const tabs = [
  ["workflow", "workspaceWorkflow"], ["count_review", "workspaceCountReview"], ["failures", "workspaceFailures"],
] as const;

export function WorkspaceHeader({
  workspace, language, reviewEnabled, awaitingReview, failureCount, jobs, selectedId, selectedStatus,
  hasMore, loading, error, busy, onSelect, onLoadMore, onRetry, onLanguage, onNavigate,
}: WorkspaceHeaderProps) {
  const t = (key: string) => translate(language, key);
  const selected = jobs.find(item => item.jobId === selectedId);
  return <header className="topbar">
    <div className="brand"><BrandMark /><h1>Anima <span>Dataset Tool</span></h1></div>
    <nav className="workspace-tabs" aria-label={t("pipelineSubtitle")}>
      {tabs.map(([id, key]) => <button type="button" key={id}
        className={workspace === id ? "active" : ""} aria-current={workspace === id ? "page" : undefined}
        disabled={id === "count_review" && !reviewEnabled} onClick={() => onNavigate(id)}>
        <Icon name={id} /><span>{t(key)}</span>
        {id === "count_review" && awaitingReview && <span aria-hidden="true" className="workspace-badge attention">!</span>}
        {id === "failures" && failureCount > 0 && <span aria-hidden="true" className="workspace-badge" title={String(failureCount)}>{failureCount > 99 ? "99+" : failureCount}</span>}
      </button>)}
    </nav>
    <div className="topbar-controls">
      <div className="recent-task-control">
        <label><Icon name="history" size={16} /><span>{t("recentTasks")}</span>
          <select aria-label={t("recentTasks")} title={selected?.datasetRoot} disabled={loading || busy} value={selectedId}
            onChange={(event) => event.target.value === "__more__" ? onLoadMore() : onSelect(event.target.value)}>
            <option value="">{jobs.length || selectedId ? t("newTask") : t("noRecentTasks")}</option>
            {selectedId && !selected && <option value={selectedId}>{selectedId.slice(0, 8)}</option>}
            {jobs.map((item) => <option key={item.jobId} value={item.jobId}>
              {item.datasetRoot?.split(/[\\/]/).filter(Boolean).pop()} · {statusLabel(language, item.jobId === selectedId && selectedStatus ? selectedStatus : item.status)} · {item.createdAt} · {item.jobId.slice(0, 8)}
            </option>)}
            {hasMore && <option value="__more__">{t("loadMore")}</option>}
          </select>
        </label>
        <div className="recent-task-state" aria-live="polite" aria-atomic="true">
          {loading && <small role="status">{t("loadingTasks")}</small>}
          {error && <><small role="alert">{error}</small><button className="secondary" type="button" onClick={onRetry}>{t("retryTasks")}</button></>}
        </div>
      </div>
      <div className="language-switch" role="group" aria-label={t("language")}>
        {(["zh-CN", "en"] as const).map(code => <button type="button" key={code} aria-pressed={language === code}
          className={language === code ? "selected" : ""} onClick={() => onLanguage(code)}>{code === "en" ? "EN" : "中文"}</button>)}
      </div>
    </div>
  </header>;
}
