import { useCallback, useEffect, useMemo, useState } from "react";
import {
  addNlBudget, cancelJob, confirmNlOutcomes, pauseJob, resumeJob,
  getDeviceRecommendations, type DeviceRecommendationResponse, type OcrExecutionRequest,
  type PipelineModuleId, type ResourceCatalogResponse,
} from "./api";
import { CountReviewPanel } from "./CountReviewPanel";
import { FileProgressBar } from "./components/FileProgressBar";
import { IssuePanel } from "./components/IssuePanel";
import { createStepFields, policyEdits } from "./stepFields";
import { AnnotationSteps, useSelectedTagger } from "./components/AnnotationSteps";
import { BatchRecommendation } from "./components/BatchRecommendation";
import { TaskMonitor } from "./components/TaskMonitor";
import { RepairTasksPanel } from "./components/RepairTasksPanel";
import { WorkflowRail } from "./components/WorkflowRail";
import { CountReviewStep } from "./components/steps/CountReviewStep";
import { ExportStep } from "./components/steps/ExportStep";
import { NlStep } from "./components/steps/NlStep";
import { OcrStep } from "./components/steps/OcrStep";
import { PolicyStep } from "./components/steps/PolicyStep";
import { PrecheckStep } from "./components/steps/PrecheckStep";
import { SetupStep } from "./components/steps/SetupStep";
import { TokenBudgetStep } from "./components/steps/TokenBudgetStep";
import { applyResourceCatalogDefaults, newDraft, type Draft } from "./draft";
import { loadDraftState, type DraftPersistenceState } from "./draftPersistence";
import { useDraftStorage } from "./hooks/useDraftStorage";
import { text } from "./appCopy";
import { isActiveJobStatus, useJobMonitor, useJobPolling } from "./hooks/useJobMonitor";
import { useResourceCatalog } from "./hooks/useResourceCatalog";
import { loadUiLanguage, moduleLabel, saveUiLanguage, statusLabel, translate, type UiLanguage } from "./i18n";
import { TokenBudgetReviewPanel } from "./TokenBudgetReviewPanel";
import { useTaskActions } from "./hooks/useTaskActions";
import { useNlProfiles } from "./hooks/useNlProfiles";
import { usePreflight } from "./hooks/usePreflight";
import { useExportActions } from "./hooks/useExportActions";
import { PartialResult, RecommitDialog } from "./components/ExportRecovery";
import { isCompletedJob } from "./taskState";
import { issueView } from "./issueView";
import { taskView } from "./taskView";
import { missingResources } from "./resourceChecks";
import { DraftOverview } from "./components/DraftOverview";
import { SavedSubmissionActions } from "./components/SubmissionProgress";
import { ModuleScope, RestoreNotice, SelectedDataset, usesMoss } from "./components/SelectedDataset";
import { useAnnotationRestore } from "./hooks/useAnnotationRestore";
import { WorkspaceHeader, type WorkspaceView } from "./components/WorkspaceHeader";
import { WorkflowStep } from "./components/WorkflowStep";
import "./styles.css";

type StepId = "setup" | PipelineModuleId | "precheck";
const draftModuleOrder: readonly PipelineModuleId[] = ["caption", "classify", "replace", "ocr", "nl", "count_review", "dropout", "token_budget", "export"];
export function App() {
  const [language, setLanguage] = useState<UiLanguage>(loadUiLanguage);
  const [initialPersistence] = useState(() => loadDraftState());
  const [draft, setDraft] = useState<Draft>(initialPersistence.draft);
  const draftDefaults = useMemo(newDraft, []);
  const [ocrExecution, setOcrExecution] = useState<OcrExecutionRequest>(initialPersistence.ocrExecution);
  const [budget, setBudget] = useState("100");
  const [triggerInput, setTriggerInput] = useState(() => initialPersistence.draft.captionFormat.triggerTerms.join(", "));
  const [deviceRecommendation, setDeviceRecommendation] = useState<DeviceRecommendationResponse | null>(null);
  const [recommendationPending, setRecommendationPending] = useState(false);
  const [activeStep, setActiveStep] = useState(0);
  const [workspaceView, setWorkspaceView] = useState<WorkspaceView>("workflow");
  const [retrySections, setRetrySections] = useState<string[]>([]);
  const t = (key: string, values?: Record<string, string | number>) => translate(language, key, values);
  const copy = text[language];
  const monitor = useJobMonitor({
    jobListFailureMessage: t("jobListFailed"),
    jobRequestFailureMessage: t("jobRequestFailed"),
  });
  const {
    jobId,
    jobs,
    jobsCursor,
    jobsLoading,
    jobsError,
    snapshot,
    snapshotLoading,
    snapshotError,
    issueCursor,
    selectJob,
    refreshJobs,
    loadMoreJobs,
    refreshSnapshot,
    firstIssuePage,
    nextIssuePage,
  } = monitor;
  const actions = useTaskActions(monitor, t);
  useJobPolling(monitor, actions.repairPending);
  const restoration = useAnnotationRestore(monitor, actions, t);
  const {
    control, lifecycleControl, isActionPending, pendingActions, taskBusy, actionError, setActionError,
    discardSelectedTask, deleteCompletedHistoryForTask, startRepair, startManualNlRetry, startManualNlBatchRetry, startManualNlWrite,
  } = actions;
  const {
    preflight, preflightStale, preflightProgress, invalidatePreflight, canStart,
    runPreflight, cancelRunningPreflight, startPipelineFromPrecheck, saved, continueSaved,
  } = usePreflight(draft, ocrExecution, monitor, actions, t);
  const connections = useNlProfiles(monitor, actions, draft, setDraft, invalidatePreflight, t);
  const applyCatalog = useCallback((catalog: ResourceCatalogResponse, invalidate: boolean) => {
    setDraft((current) => applyResourceCatalogDefaults(current, catalog));
    if (invalidate && preflight) invalidatePreflight();
  }, [invalidatePreflight, preflight]);
  const {
    catalog: resourceCatalog,
    loading: resourcesLoading,
    error: resourceError,
    refresh: refreshResources,
  } = useResourceCatalog({ failureMessage: copy.resourceLoadFailed, onCatalog: applyCatalog });

  useEffect(() => {
    setWorkspaceView("workflow");
    if (jobId) setRetrySections([]);
  }, [jobId]);
  const chooseJob = (id: string) => {
    if (id !== jobId) {
      setActionError(null);
      setActiveStep(0);
    }
    selectJob(id);
  };
  useEffect(() => {
    if (snapshot?.job.jobId === jobId && snapshot.job.status === "reviewing" && snapshot.job.currentModuleId === "count_review") {
      setWorkspaceView("count_review");
    }
  }, [jobId, snapshot?.job.jobId, snapshot?.job.status, snapshot?.job.currentModuleId]);

  const moduleOrder = snapshot?.moduleOrder?.length ? snapshot.moduleOrder : draftModuleOrder;
  const steps = useMemo(() => {
    const guides: Record<PipelineModuleId, readonly string[]> = {
      caption: copy.captionGuide,
      classify: copy.classifyGuide,
      replace: copy.replaceGuide,
      ocr: copy.ocrGuide,
      nl: copy.nlGuide,
      count_review: copy.countReviewGuide,
      dropout: copy.policyGuide,
      token_budget: copy.tokenBudgetGuide,
      export: copy.exportGuide,
    };
    return [
      { id: "setup" as StepId, title: copy.setup, guide: copy.setupGuide },
      ...moduleOrder.map((id) => ({ id: id as StepId, title: moduleLabel(language, id), guide: guides[id] })),
      { id: "precheck" as StepId, title: t("precheckPage"), guide: copy.precheckGuide },
    ];
  }, [copy, language, moduleOrder, t]);

  const recommendModuleBatches = async () => {
    if (configurationLocked || recommendationPending) return;
    setRecommendationPending(true);
    setActionError(null);
    try {
      const rpm = draft.nl.apiPolicy.maxRequestsPerMinute === "unlimited" ? 100_000 : draft.nl.apiPolicy.maxRequestsPerMinute;
      const result = await getDeviceRecommendations(Number(rpm));
      setDeviceRecommendation(result);
      setDraft((current) => ({ ...current, moduleBatchSize: { ...current.moduleBatchSize, ...result.moduleBatchSize } }));
      invalidatePreflight();
    } catch (cause) {
      setActionError(cause instanceof Error ? cause.message : t("recommendationUnavailable"));
    } finally {
      setRecommendationPending(false);
    }
  };
  const selectedTagger = useSelectedTagger(draft, resourceCatalog, setDraft);
  const applyDraft = ({ draft: next, ocrExecution: execution }: DraftPersistenceState) => {
    invalidatePreflight();
    setDraft(next);
    setOcrExecution(execution);
    setTriggerInput(next.captionFormat.triggerTerms.join(", "));
    connections.resetDraft(next.nl);
    setActionError(null);
  };
  const { presetFields, resetPreset } = useDraftStorage({ draft, ocrExecution }, applyDraft, t);

  useEffect(() => { saveUiLanguage(language); document.documentElement.lang = language; }, [language]);
  useEffect(() => {
    if (activeStep >= steps.length) setActiveStep(Math.max(0, steps.length - 1));
  }, [activeStep, steps.length]);
  const enabledModuleIds = draftModuleOrder
    .filter((id) => id === "export" || (id === "count_review" ? Boolean(draft.countReview.enabled)
      : id === "token_budget" ? draft.tokenBudget.enabled : Boolean(draft[id].enabled)));
  const enabledModules = enabledModuleIds.map((id) => moduleLabel(language, id)).join(" / ");
  const { taskMonitorLabels, taskMonitorModules, currentModuleLabel, failureCount, commitPhase, fileProgress } = taskView(language, snapshot, actions.repairPending);
  const preparingRepair = fileProgress?.phase.startsWith("repair_");
  const recovering = fileProgress?.phase.startsWith("recovery_");
  const preparing = fileProgress?.phase.startsWith("workspace_");
  const pausing = snapshot?.job.status === "paused" && snapshot.job.pausePending === true;
  const workspaceReady = snapshot?.job.status === "preparing_workspace" || Boolean(preparing);
  const activeSubmission = workspaceReady && !preparing ? snapshot?.job.submission?.phase : undefined;
  const selectedStatus = restoration.restoring ? "restoring" : recovering ? "recovering"
    : activeSubmission === "prepared" ? "workspace_ready" : activeSubmission === "starting" ? "starting"
    : preparingRepair ? "preparing_repair" : preparing ? "preparing_workspace" : pausing ? "pausing" : snapshot?.job.status;
  const controlsBusy = taskBusy || pausing || !!recovering || !!preparing || !!preparingRepair || restoration.pending || Boolean(snapshotError);
  // F28: the backend accepts the confirmation while paused or interrupted (scheduler.py:335).
  const pendingApiDecisions = snapshot?.nlPendingApiDecisions ?? 0;
  const rawE621Converted = snapshot?.captionDiagnostics.find((item) => item.code === "e621_raw_json_converted")?.count ?? 0;
  const captionGpuFallback = snapshot?.captionDiagnostics.find((item) => item.code === "caption_gpu_fallback")?.count ?? 0;
  const nlAwaitsDecision = snapshot?.job.currentModuleId === "nl" && ["paused", "interrupted"].includes(snapshot.job.status) && pendingApiDecisions > 0;
  const ocrFailureMessage = snapshot?.job.status === "failed" && snapshot.job.currentModuleId === "ocr"
    ? snapshot.job.failureMessage ?? [...snapshot.events].reverse().find((event) => event.module_id === "ocr" && event.status === "failed" && event.message)?.message ?? null
    : null;
  const currentStep = steps[activeStep] ?? steps[steps.length - 1];
  const visibleStepIndex = steps.indexOf(currentStep);
  const currentModuleNumber = currentStep.id === "setup" || currentStep.id === "precheck" ? null : moduleOrder.indexOf(currentStep.id) + 1;
  const outputMissing = draft.workMode === "full_copy" && !draft.outputRoot?.trim();
  const workflowRailSteps = steps.map((step, index) => {
    const summary = step.id === "setup" || step.id === "precheck" ? null : snapshot?.modules.find((module) => module.module_id === step.id);
    const complete = step.id === "setup"
      ? Boolean(draft.sourceRoot.trim()) && !outputMissing
      : step.id === "precheck"
        ? Boolean(preflight && !preflightStale)
      : Boolean(summary && ["completed", "completed_with_issues", "skipped", "skipped_not_available"].includes(summary.status));
    const label = index === visibleStepIndex ? copy.current : complete ? copy.completed : index < visibleStepIndex ? copy.visited : copy.pending;
    return {
      id: step.id,
      title: step.title,
      label,
      complete,
      running: step.id === snapshot?.job.currentModuleId && isActiveJobStatus(snapshot.job.status),
      moduleNumber: step.id === "setup" || step.id === "precheck" ? null : moduleOrder.indexOf(step.id) + 1,
      isSetup: step.id === "setup" || step.id === "precheck",
    };
  });
  const taskLocked = Boolean(saved || workspaceReady || preparingRepair || (snapshot && (isActiveJobStatus(snapshot.job.status) || ["reviewing", "paused"].includes(snapshot.job.status))));
  const configurationLocked = taskLocked || taskBusy || recommendationPending || connections.profileBusy;
  const selectedSetup = (currentStep.id === "setup" || (currentStep.id === "precheck" && saved)) && snapshot &&
    (taskLocked || restoration.completed || ["interrupted", "cancelled_recoverable", "failed"].includes(snapshot.job.status));
  const handleStart = async (start: () => Promise<boolean | undefined>) => {
    if (await start()) {
      // The user may already have navigated away while preparing a large copy.
      setActiveStep(index => steps[index]?.id === "precheck" ? 0 : index);
    }
  };
  const resourceProblems = missingResources(draft, resourceCatalog);
  const profileResourcesReady = Boolean(resourceCatalog) && resourceProblems.length === 0;

  function selectedEditor() {
    const step = currentStep.id;
    if (step === "precheck") return <PrecheckStep
      draft={draft}
      preflightPending={isActionPending("preflight")}
      preflightCancelPending={isActionPending("preflight_cancel")}
      startPending={isActionPending("start")}
      preflightProgress={preflightProgress}
      preflight={preflight}
      preflightStale={preflightStale}
      actionError={actionError}
      profileResourcesReady={profileResourcesReady}
      missingResources={resourceProblems.map(({ module, item, id }) => ({
        module,
        label: moduleLabel(language, module) + " · " + (item?.displayName[language] || item?.officialModelId || id || copy.resourceUnavailable),
      }))}
      onOpenResource={(module) => openModule(module)}
      resourcesLoading={resourcesLoading}
      canStart={canStart}
      locked={taskLocked || taskBusy || recommendationPending}
      enabledModules={enabledModules}
      t={t}
      onRunPreflight={() => void runPreflight(resourceCatalog)}
      onCancelPreflight={() => void cancelRunningPreflight()}
      onStartPipeline={() => void handleStart(startPipelineFromPrecheck)}
    />;
    const fields = createStepFields({
      draft, taskLocked: configurationLocked, language, t, catalog: resourceCatalog, resourcesLoading, resourceError,
      refreshResources, recommendation: deviceRecommendation,
      edit: (change) => { invalidatePreflight(); setDraft(change); },
    });
    const { common, batch, patch, setValue } = fields;
    if (step === "setup") return <SetupStep
      {...common} {...presetFields} draft={draft} defaults={draftDefaults} pathPickerCopy={fields.pathPickerCopy}
      onSourceRootChange={setValue("sourceRoot")} onOutputRootChange={setValue("outputRoot")}
      onOverwriteModeChange={setValue("overwriteMode")} onRecursiveChange={setValue("recursive")}
      onInvalidImageActionChange={(invalidImageAction) => patch("imageDecode")({ invalidImageAction })}
      onWorkModeChange={(workMode) => fields.edit((current) => ({
        ...current, workMode, outputRoot: workMode === "in_place" ? undefined : current.outputRoot,
      }))}
    />;
    if (step === "caption" || step === "classify" || step === "replace") return <AnnotationSteps
      step={step} fields={fields} draft={draft} defaults={draftDefaults} selectedTagger={selectedTagger}
      triggerInput={triggerInput} setTriggerInput={setTriggerInput} replaceIndex={preflight?.replaceIndex ?? null}
    />;
    if (step === "ocr") return <OcrStep
      {...common} {...batch("ocr")} draft={draft} defaults={draftDefaults} copy={copy}
      ocrExecution={ocrExecution} runtime={snapshot?.ocrRuntime ?? null}
      resource={fields.resourceFor("ocr-model", draft.ocr.resourceId)}
      resourcesLoading={resourcesLoading} resourceError={resourceError} onRefreshResources={() => void refreshResources()}
      diagnostics={snapshot?.ocrDiagnostics ?? []} failureMessage={ocrFailureMessage}
      onOcrChange={patch("ocr")} onOcrExecutionChange={(next) => { invalidatePreflight(); setOcrExecution(next); }}
    />;
    if (step === "nl") return <NlStep
      key={jobId} {...connections.bindings} {...common} {...batch("nl")} defaults={draftDefaults}
      profileHelp={copy.profileHelp} onNlChange={patch("nl")}
    />;
    if (step === "count_review") return <CountReviewStep
      {...common} {...batch("countReview")} draft={draft} defaults={draftDefaults}
      onCountReviewChange={patch("countReview")}
      onOpenReview={snapshot?.moduleOrder.includes("count_review") ? () => setWorkspaceView("count_review") : undefined}
    />;
    if (step === "dropout") return <PolicyStep
      {...common} {...batch("dropout")} {...fields.picker("dropout-model")} {...policyEdits(fields.edit)}
      draft={draft} defaults={draftDefaults} copy={copy} capabilities={resourceCatalog?.capabilities}
      onDropoutChange={patch("dropout")}
    />;
    if (step === "token_budget") return <>
      <TokenBudgetStep
        {...common} {...batch("tokenBudget")} {...fields.picker("tokenizer")}
        draft={draft} defaults={draftDefaults} onTokenBudgetChange={patch("tokenBudget")}
      />
      {snapshot?.moduleOrder.includes("token_budget") && <TokenBudgetReviewPanel
        key={jobId}
        moss={usesMoss(snapshot)}
        jobId={jobId}
        jobStatus={snapshot.job.status}
        currentModuleId={snapshot.job.currentModuleId}
        language={language}
        onApplied={refreshSnapshot}
      />}
    </>;
    return <ExportStep
      {...common} {...batch("export")} draft={draft} defaults={draftDefaults}
      exportSummary={snapshot?.exportSummary ?? null}
      onExportChange={patch("export")} onCaptionFormatChange={patch("captionFormat")}
    />;
  }

  const repairTasksPanel = snapshot && !snapshot.job.parentJobId && snapshot.repairChildren.length > 0 ? <RepairTasksPanel
    tasks={snapshot.repairChildren}
    pending={taskBusy || !!preparingRepair}
    labels={{
      title: t("repairTasks"),
      open: t("openRepairTask"),
      delete: t("discardTask"),
      deleteCompletedHistory: t("deleteCompletedHistory"),
      targets: (sampleCount, targetCount) => t("repairTargets", { sampleCount, targetCount }),
      createdAt: (createdAt) => t("repairCreatedAt", { createdAt }),
      status: (status) => statusLabel(language, status),
    }}
    onOpen={selectJob}
    onDelete={(childJobId, status) => isCompletedJob(status)
      ? deleteCompletedHistoryForTask(childJobId, jobId)
      : discardSelectedTask(childJobId, jobId)}
  /> : null;
  const issuePanel = snapshot && workspaceView === "failures" ? <IssuePanel
    {...issueView(language, snapshot)}
    key={JSON.stringify([jobId, issueCursor.sampleId, issueCursor.issueId, issueCursor.target])}
    hasPreviousPage={monitor.hasPreviousIssuePage}
    changing={monitor.issuePageChanging}
    error={snapshotError}
    busy={controlsBusy}
    onPreviousPage={monitor.previousIssuePage}
    onRetry={() => void refreshSnapshot(undefined, true)}
    cursor={issueCursor}
    canRestore={restoration.available}
    restoreNotice={<RestoreNotice state={restoration} />}
    pendingActions={pendingActions}
    onFirstPage={firstIssuePage}
    onNextPage={nextIssuePage}
    onJump={monitor.jumpToIssue}
    onRestore={restoration.restore}
    onReprocess={() => void startRepair()}
    onManualNlRetry={startManualNlRetry}
    onManualNlBatchRetry={startManualNlBatchRetry}
    onManualNlWrite={startManualNlWrite}
  /> : <p className="review-empty">{copy.noTask}</p>;

  function showWorkspace(view: WorkspaceView) {
    setWorkspaceView(view);
    window.scrollTo({ top: 0, behavior: "instant" });
  }
  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "instant" });
  }, [jobId, workspaceView]);

  const showStep = (index: number) => {
    if (!steps[index]) return;
    setActiveStep(index);
    requestAnimationFrame(() => {
      const title = document.getElementById("step-title");
      if (!title) return;
      if (snapshot && window.matchMedia("(max-width: 1060px)").matches) {
        title.closest(".step-panel")?.scrollIntoView({ block: "start", behavior: "instant" });
      } else window.scrollTo({ top: 0, behavior: "instant" });
      title.focus({ preventScroll: true });
    });
  };
  const selectStep = (index: number) => {
    showStep(index);
    if (steps[index]?.id === "count_review" && snapshot?.moduleOrder.includes("count_review")) setWorkspaceView("count_review");
  };
  const openModule = (id: string) => selectStep(steps.findIndex(step => step.id === id));
  const recovery = useExportActions(monitor, actions, t, (retry, sections) => {
    applyDraft(retry);
    resetPreset();
    if (sections.length) chooseJob("");
    setRetrySections(sections);
    setWorkspaceView("workflow");
    openModule(sections.length ? "setup" : "precheck");
    if (!sections.length) void runPreflight(resourceCatalog, retry);
  });
  const draftOverview = <DraftOverview
    checking={currentStep.id === "precheck"}
    language={language} source={draft.sourceRoot.trim()} fullCopy={draft.workMode === "full_copy"} outputMissing={outputMissing}
    format={draft.export.format} enabled={enabledModuleIds.length} total={draftModuleOrder.length}
    onChoose={(target) => {
      if (target === "precheck") { openModule("precheck"); return; }
      openModule("setup");
      requestAnimationFrame(() => document.getElementById("setup-" + target + "-dataset")?.focus());
    }}
  />;

  return <main className="app-shell">
    <WorkspaceHeader
      workspace={workspaceView} language={language}
      reviewEnabled={Boolean(snapshot?.moduleOrder.includes("count_review"))}
      awaitingReview={snapshot?.job.status === "reviewing" && snapshot.job.currentModuleId === "count_review"}
      failureCount={failureCount} jobs={jobs} selectedId={jobId} selectedStatus={selectedStatus}
      hasMore={Boolean(jobsCursor)} loading={jobsLoading} error={jobsError} busy={actions.selectionLocked || connections.profileBusy}
      onSelect={chooseJob} onLoadMore={loadMoreJobs} onRetry={refreshJobs} onLanguage={setLanguage} onNavigate={showWorkspace}
    />
    {workspaceView === "workflow" && <div className="workflow-layout" data-has-task={Boolean(snapshot)}>
      <WorkflowRail flow={copy.flow} visibleStepIndex={visibleStepIndex} steps={workflowRailSteps} onSelect={selectStep} />
      <WorkflowStep
        step={selectedSetup ? { ...currentStep, guide: [t("frozenTaskHelp"), ...currentStep.guide.slice(1)] } : currentStep} copy={copy}
        context={selectedSetup ? t("frozenTask") : currentModuleNumber === null ? (taskLocked ? t("taskScope") : copy.flow) : t("moduleNumber", { number: currentModuleNumber })}
        badge={selectedSetup ? <span className="status available">v{snapshot.job.configSchemaVersion}</span> : currentStep.id === "setup" ?
          <span className={profileResourcesReady ? "status available" : "status failed"}>
            {resourcesLoading ? copy.resourceLoading : profileResourcesReady ? copy.profileReady : copy.profileUnavailable}
          </span> : null}
        error={selectedSetup || currentStep.id !== "precheck" ? actionError : null}
        back={visibleStepIndex ? () => showStep(visibleStepIndex - 1) : undefined}
        next={visibleStepIndex < steps.length - 1 ? () => showStep(visibleStepIndex + 1) : undefined}
      >
        {retrySections.length > 0 && currentStep.id === "setup" && <p role="status" className="resource-warning" data-retry-setup>
          {t("retrySetup", { sections: retrySections.map(name => name === "setup" ? t("checkDestination") : moduleLabel(language, name)).join(" · ") })}
        </p>}
        {snapshot && currentStep.id !== "setup" && currentStep.id !== "precheck" && <ModuleScope
          language={language} snapshot={snapshot} module={currentStep.id} busy={taskBusy || connections.profileBusy}
          editableApi={currentStep.id === "nl" && connections.bindings.runtimeEditable}
          onReturn={() => { selectJob(""); setActionError(null); }}
        />}
        {selectedSetup && snapshot ? <SelectedDataset language={language} snapshot={snapshot}
          samples={jobs.find(item => item.jobId === jobId)?.sampleCount}
          submission={saved && <SavedSubmissionActions saved={saved} t={t}
            busy={controlsBusy || isActionPending("preflight_cancel") || connections.profileBusy}
            onAction={() => void handleStart(continueSaved)} />}
          restoration={restoration} busy={taskBusy || connections.profileBusy} onReturn={() => chooseJob("")}
        /> : selectedEditor()}
      </WorkflowStep>
      <div className="task-sidebar" key={jobId}>
        <TaskMonitor
          snapshot={snapshot ? {
            status: snapshot.job.status,
            currentModuleId: snapshot.job.currentModuleId ?? null,
            fileProgress,
            pausePending: pausing,
            apiRuntime: snapshot.job.apiRuntime ? { revision: snapshot.job.apiRuntime.revision, providerLabel: snapshot.job.apiRuntime.providerLabel, endpoint: snapshot.job.apiRuntime.endpoint, model: snapshot.job.apiRuntime.model, jsonMode: snapshot.job.apiRuntime.jsonMode } : null,
            apiRuntimePending: snapshot.job.apiRuntimePending ? { revision: snapshot.job.apiRuntimePending.revision, providerLabel: snapshot.job.apiRuntimePending.providerLabel, endpoint: snapshot.job.apiRuntimePending.endpoint, model: snapshot.job.apiRuntimePending.model, jsonMode: snapshot.job.apiRuntimePending.jsonMode } : null,
            ocrRuntime: snapshot.ocrRuntime,
          } : null}
          isRepairTask={Boolean(snapshot?.job.parentJobId)}
          hasRepairChildren={Boolean(snapshot?.repairChildren.length)}
          loading={snapshotLoading}
          error={snapshotError}
          statusLabel={statusLabel(language, selectedStatus ?? "idle")}
          currentModuleLabel={currentModuleLabel}
          draft={draftOverview}
          partialResult={!commitPhase && recovery.partial && <PartialResult result={recovery.partial} language={language}
            busy={configurationLocked || resourcesLoading || Boolean(snapshotError)} loading={isActionPending("unlabeled_draft")} onRetry={recovery.retry} />}
          reviewLabel={recovery.manual ? t("reviewRecommit") : null}
          recoveryProgress={commitPhase ? null : recovery.scanning || recovery.submitting ? <div role="status" className="commit-phase">
            <strong>{t(recovery.scanning ? "scanStage" : "submittingRecommit")}</strong>
            <progress />
            {recovery.scanning && <button type="button" className="secondary" onClick={recovery.cancelScan}>{t("cancel")}</button>}
          </div> : recovery.manual && <div className="commit-phase interrupted-export">
            <span>{t("lastCommitStep")}</span>
            <strong>{statusLabel(language, snapshot?.exportSummary?.commitStatus ?? "interrupted")}</strong>
            <p>{t("interruptedExport")}</p>
          </div>}
          issueCount={failureCount}
          busy={controlsBusy}
          onOpenFailures={() => setWorkspaceView("failures")}
          onOpenReview={() => openModule(snapshot?.job.currentModuleId ?? "")}
          onModule={openModule}
          rawE621ConvertedMessage={rawE621Converted > 0 ? t("rawE621Converted", { count: rawE621Converted }) : null}
          captionGpuFallbackMessage={captionGpuFallback > 0 ? t("captionGpuFallback") : null}
          modules={taskMonitorModules}
          labels={taskMonitorLabels}
          commitPhase={commitPhase}
          budget={budget}
          pendingApiDecisions={pendingApiDecisions}
          nlAwaitsDecision={nlAwaitsDecision}
          pendingActions={pendingActions}
          onPause={() => void lifecycleControl("pause", () => pauseJob(jobId))}
          onResume={() => void lifecycleControl("resume", () => resumeJob(jobId))}
          onTerminate={() => { if (window.confirm(t("confirmTerminate"))) void lifecycleControl("terminate", () => cancelJob(jobId)); }}
          onRecover={recovery.recover}
          onDiscard={() => discardSelectedTask(jobId, snapshot?.job.parentJobId ?? null)}
          onDeleteHistory={() => deleteCompletedHistoryForTask(jobId, snapshot?.job.parentJobId ?? null)}
          onBackToParent={() => { if (snapshot?.job.parentJobId) chooseJob(snapshot.job.parentJobId); }}
          onBudgetChange={setBudget}
          onAddBudget={() => void control("nl_budget", () => addNlBudget(jobId, Number(budget)))}
          onConfirmUnknown={() => { if (window.confirm(t("confirmUnknownPrompt", { count: pendingApiDecisions }))) void control("nl_confirm_outcomes", () => confirmNlOutcomes(jobId)); }}
          onRetry={() => void refreshSnapshot()}
        />
        {!snapshot && <BatchRecommendation
          language={language} device={deviceRecommendation} locked={configurationLocked}
          pending={recommendationPending} onRecommend={recommendModuleBatches}
        />}
      </div>
    </div>}
    {workspaceView === "count_review" && <div className="workspace-page count-review-workspace">{actionError && <div className="action-feedback"><p role="alert">{actionError}</p></div>}{snapshot?.moduleOrder.includes("count_review") ? <CountReviewPanel key={jobId} jobId={jobId} jobStatus={snapshot.job.status} currentModuleId={snapshot.job.currentModuleId} language={language} onConfirmed={() => refreshSnapshot(undefined, true)} /> : <p className="review-empty">{t("countReviewUnavailableUntilTask")}</p>}</div>}
    {workspaceView === "failures" && <div className="workspace-page failure-workspace">
      {actionError && <div className="action-feedback"><p role="alert">{actionError}</p></div>}
      {repairTasksPanel}
      {issuePanel}
      {preparingRepair && commitPhase && <div className="commit-phase repair-progress" role="status" data-repair-progress>
        <strong>{commitPhase}</strong>
        <FileProgressBar progress={fileProgress} label={commitPhase} unit={taskMonitorLabels.progressUnit} />
      </div>}
    </div>}
    {recovery.preview && <RecommitDialog row={recovery.preview} language={language} jobId={jobId}
      busy={taskBusy || Boolean(snapshotError)} onClose={recovery.close} onSubmit={recovery.submit} />}
  </main>;
}
