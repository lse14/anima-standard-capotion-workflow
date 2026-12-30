import {
  clearRouteFailure, DEFAULT_JOB_ID, expect, failRoute, holdRoute, makeSnapshot,
  mutationsFor, openApp, openPrecheck, setJobSnapshot, test,
} from "./mockApi";

import { newDraft, newOcrExecution } from "../../src/draft";

const jobPath = `/api/jobs/${DEFAULT_JOB_ID}`;

test("on narrow screens module links reveal the settings and the task tab returns to progress", async ({ page, api }) => {
  setJobSnapshot(api, makeSnapshot({ status: "running", currentModuleId: "ocr" }));
  await page.setViewportSize({ width: 390, height: 720 });
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const progress = page.locator("[data-active-progress]");
  await expect(progress).toBeInViewport();
  await page.locator(".workflow-rail").getByRole("button", { name: /OCR/ }).click();
  await expect(page.locator("#step-title")).toBeInViewport();
  await expect(page.locator("#ocr-enabled")).toBeInViewport();
  await page.locator(".workspace-tabs button").first().click();
  await expect(progress).toBeInViewport();
  await page.setViewportSize({ width: 900, height: 720 });
  await page.locator(".module-row.current .module-link").click();
  await expect(page.locator("#ocr-enabled")).toBeInViewport();
  expect(api.mutations).toHaveLength(0);
});

test("a saved draft with an unavailable OCR package explains the blocker and allows switching OCR off", async ({ page, api }) => {
  api.resources.resources.find(item => item.kind === "ocr-model")!.available = false;
  const draft = newDraft();
  draft.sourceRoot = "E:\\datasets\\saved";
  draft.ocr.enabled = true;
  await page.addInitScript(value => localStorage.setItem("anima.ui.draft.v1", JSON.stringify(value)), {
    schemaVersion: 1, savedAt: new Date().toISOString(), draft, ocrExecution: newOcrExecution(),
  });
  await openApp(page, { language: "en" });
  await openPrecheck(page);
  const run = page.getByRole("button", { name: "Preflight", exact: true });
  await expect(page.locator("[data-missing-resources]")).toContainText("PaddleOCR v5");
  await expect(run).toBeDisabled();
  await page.locator("[data-missing-resources] button").click();
  const toggle = page.getByRole("checkbox", { name: "Enable OCR", exact: true });
  await expect(toggle).toBeEnabled();
  await toggle.uncheck();
  await expect(toggle).toBeDisabled();
  await openPrecheck(page);
  await expect(run).toBeEnabled();
  expect(api.mutations).toHaveLength(0);
});

test("current module totals remain visible without an event and never round unfinished work up to 100%", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "running", currentModuleId: "ocr" });
  snapshot.events = [];
  Object.assign(snapshot.modules.find(item => item.module_id === "ocr")!, {
    completed: 99_975, failed: 4, skipped: 20, total: 100_000, issue_count: 4,
  });
  setJobSnapshot(api, snapshot);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const summary = page.locator("[data-active-progress]");
  await expect(summary).toContainText("99,999");
  await expect(summary).toContainText("100,000");
  await expect(summary).toContainText("99.99%");
  await expect(summary).toContainText("1 remaining");
  await expect(page.locator(".module-row.current")).not.toContainText("100%");
  await expect(page.getByRole("button", { name: "Pause task" })).toBeInViewport();
  await summary.getByRole("button", { name: /issues/i }).click();
  await expect(page.locator(".issues-panel")).toBeVisible();
});

test("a pending pause locks conflicting writes but leaves task navigation available", async ({ page, api }) => {
  setJobSnapshot(api, makeSnapshot({ status: "running", currentModuleId: "caption" }));
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const release = holdRoute(api, "POST " + jobPath + "/pause");
  try {
    await page.getByRole("button", { name: "Pause task" }).click();
    const other = page.getByRole("button", { name: "Terminate task" });
    await expect(other).toBeDisabled();
    await expect(page.getByLabel("Recent tasks")).toBeEnabled();
    page.on("dialog", dialog => dialog.accept());
    await other.dispatchEvent("click");
    expect(mutationsFor(api, "POST", jobPath + "/cancel")).toHaveLength(0);
  } finally {
    release();
  }
  await expect(page.getByRole("button", { name: "Resume task" })).toBeEnabled();
});

test("retry after the worker failed to start never re-confirms or re-copies the workspace", async ({ page, api }) => {
  await openApp(page, { language: "en" });
  await page.getByRole("textbox", { name: "Source dataset", exact: true }).fill("E:\\datasets\\large");
  await openPrecheck(page);
  await page.getByRole("button", { name: "Preflight", exact: true }).click();
  const launch = page.getByRole("button", { name: "Start pipeline", exact: true });
  await expect(launch).toBeEnabled();
  page.on("dialog", dialog => dialog.accept());
  failRoute(api, "POST " + jobPath + "/start", "worker failed to start");
  await launch.click();
  await expect(page.getByRole("alert").filter({ hasText: "worker failed to start" })).toBeVisible();
  clearRouteFailure(api, "POST " + jobPath + "/start");
  await launch.click();
  await expect(page.locator(".monitor-heading > .status")).toHaveText("running");
  expect(mutationsFor(api, "POST", jobPath + "/confirm-workspace")).toHaveLength(1);
  await expect(page.locator("[data-selected-dataset]")).toBeVisible();
  await openPrecheck(page);
  await expect(launch).toBeDisabled();
});

test("a successful preflight for a different job can never be launched by the new selection", async ({ page, api }) => {
  setJobSnapshot(api, makeSnapshot({ jobId: "other-id", status: "ready" }));
  await openApp(page, { language: "en" });
  await page.getByRole("textbox", { name: "Source dataset", exact: true }).fill("E:\\datasets\\large");
  await openPrecheck(page);
  await page.getByRole("button", { name: "Preflight", exact: true }).click();
  const launch = page.getByRole("button", { name: "Start pipeline", exact: true });
  await expect(launch).toBeEnabled();
  await page.getByLabel("Recent tasks").selectOption("other-id");
  await expect(page.getByLabel("Recent tasks")).toHaveValue("other-id");
  await openPrecheck(page);
  await expect(launch).toBeDisabled();
});

test("paused NL accepts budget top-ups without uncertain requests and enforces the API range", async ({ page, api }) => {
  setJobSnapshot(api, makeSnapshot({ status: "paused", currentModuleId: "nl" }));
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const amount = page.getByLabel("Additional HTTP attempts");
  await expect(amount).toBeVisible();
  const apply = page.locator(".task-monitor .inline-control").filter({ has: amount }).getByRole("button");
  await amount.fill("1000001");
  await expect(apply).toBeDisabled();
  await amount.fill("20");
  await expect(apply).toBeEnabled();
  await expect(page.getByText(/Pending API decisions/)).toHaveCount(0);
});

test("review actions are discoverable from task progress and do not navigate on background refresh", async ({ page, api }) => {
  setJobSnapshot(api, makeSnapshot({ status: "reviewing", currentModuleId: "token_budget" }));
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await page.locator(".task-monitor").getByRole("button", { name: "Open review" }).click();
  await expect(page.locator(".token-budget-review-item").first()).toBeVisible();
  await page.locator(".workflow-rail").getByRole("button", { name: /Dataset and configuration/ }).click();
  await expect(page.locator("#setup-source-dataset")).toBeVisible();
  expect(api.mutations).toHaveLength(0);
});

test("a new task presents the source before presets, offers the next action and fits a narrow screen", async ({ page }) => {
  await openApp(page, { language: "en" });
  const source = page.locator("#setup-source-dataset");
  await expect(source).toBeInViewport();
  const checkOrder = async () => {
    const sourceBounds = await source.boundingBox();
    const presets = await page.locator(".annotation-presets").boundingBox();
    expect(sourceBounds!.y).toBeLessThan(presets!.y);
  };
  await checkOrder();
  await page.locator(".task-monitor").getByRole("button", { name: "Choose dataset" }).click();
  await expect(source).toBeFocused();
  await source.fill("E:\\datasets\\large");
  await page.locator(".task-monitor").getByRole("button", { name: "Open submission checks" }).click();
  await expect(page.locator(".precheck-actions")).toBeVisible();
  await page.setViewportSize({ width: 320, height: 720 });
  await page.locator(".workflow-rail").getByRole("button", { name: /Dataset and configuration/ }).click();
  await checkOrder();
  await expect(source).toBeInViewport();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
});

test("issue filters never hide a new page or carry over a draft from another job", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "failed", currentModuleId: "nl" });
  const other = makeSnapshot({ jobId: "second", status: "failed", currentModuleId: "nl" });
  const issue = {
    issue_id: "same-id", sample_id: 50, module_id: "nl", code: "review", severity: "warning",
    relative_image_path: "sub/art-50.png", message: "Manual review", retriable: 0, attempt: 1,
  };
  other.issues = [{ ...issue, message: "Second task" }];
  setJobSnapshot(api, snapshot);
  setJobSnapshot(api, other);
  await page.route("**/api/jobs/" + DEFAULT_JOB_ID + "?*", async (route) => {
    const last = new URL(route.request().url()).searchParams.get("issueAfterIssueId") === issue.issue_id;
    await route.fulfill({ json: {
      ...snapshot, hasMoreIssues: !last, nextIssueAfterSampleId: 50, nextIssueAfterIssueId: last ? "other" : issue.issue_id,
      issues: last ? [{ ...issue, module_id: "ocr", issue_id: "other", message: "OCR only" }] : [issue],
    } });
  });
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await page.getByRole("button", { name: /Failures/ }).click();
  const panel = page.locator(".issues-panel");
  await panel.getByLabel("Module filter").selectOption("nl");
  const search = panel.getByLabel("Search this page");
  await search.fill("unknown");
  await expect(panel.getByText(/No issues match/)).toBeVisible();
  await search.fill("ART-50");
  await expect(panel.locator(".issue-primary").getByText("Manual review", { exact: true })).toBeVisible();
  await panel.getByRole("button", { name: "Next page" }).click();
  await expect(panel.getByText("OCR only")).toBeVisible();
  await expect(search).toHaveValue("");
  await expect(panel.getByLabel("Module filter")).toHaveValue("");
  await panel.getByRole("button", { name: "Previous" }).click();
  await expect(panel.locator(".issue-primary").getByText("Manual review", { exact: true })).toBeVisible();
  await expect(panel.locator(".issue-list li > small")).toContainText("Manual review");
  await panel.locator(".issue-manual-nl input").fill("do not leak");
  await page.getByLabel("Recent tasks").selectOption("second");
  await page.locator(".workspace-tabs").getByRole("button", { name: /Failures/ }).click();
  await expect(panel.getByText("Second task")).toBeVisible();
  await expect(panel.locator(".issue-manual-nl input")).toHaveValue("");
  expect(api.mutations).toHaveLength(0);
});

test("count review never tells the operator all decisions are resolved while two remain", async ({ page, api }) => {
  setJobSnapshot(api, makeSnapshot({ status: "reviewing", currentModuleId: "count_review" }));
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await expect(page.getByText("Resolve 2 pending decisions before continuing.")).toBeVisible();
  await expect(page.locator(".review-command")).not.toContainText("All pending count decisions are resolved");
});

test("an older task outside the first history page keeps its actual frozen source separate from the draft", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "paused", currentModuleId: "ocr" });
  snapshot.job.frozenConfig = { sourceRoot: "D:\\input\\selected", workMode: "full_copy", outputRoot: "D:\\output\\working" };
  setJobSnapshot(api, snapshot);
  setJobSnapshot(api, makeSnapshot({ jobId: "newer", status: "succeeded" }));
  api.jobs.jobs = api.jobs.jobs.slice(0, 1);
  api.jobs.nextAfterCreatedAt = api.jobs.jobs[0].createdAt;
  api.jobs.nextAfterJobId = "newer";
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await expect(page.locator(".monitor-heading > .status")).toHaveText("paused");
  await expect(page.getByLabel("Recent tasks")).toHaveValue(DEFAULT_JOB_ID);
  await expect(page.locator("[data-selected-dataset]")).toContainText("D:\\input\\selected");
  await expect(page.locator("[data-selected-dataset]")).toContainText("D:\\output\\working");
  await expect(page.locator("#setup-source-dataset")).toBeDisabled();
  await page.getByLabel("Recent tasks").selectOption("");
  await expect(page.locator("#setup-source-dataset")).toBeEnabled();
  await expect(page.locator("#setup-source-dataset")).toHaveValue("");
});

test("full-copy submission checks require a destination and always show where the annotations will go", async ({ page, api }) => {
  await openApp(page, { language: "en" });
  await page.locator("#setup-source-dataset").fill("D:\\source");
  await page.locator("#setup-work-mode").selectOption("full_copy");
  await openPrecheck(page);
  await expect(page.getByRole("button", { name: "Preflight", exact: true })).toBeDisabled();
  await page.locator(".task-monitor").getByRole("button", { name: "Choose output folder" }).click();
  const destination = page.locator("#setup-output-dataset");
  await expect(destination).toBeFocused();
  await destination.fill("D:\\target");
  await openPrecheck(page);
  await expect(page.locator("[data-check-summary]")).toContainText("D:\\target");
  await expect(page.locator("[data-check-summary]")).toContainText("D:\\source");
  await expect(page.getByRole("button", { name: "Open submission checks" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Preflight", exact: true })).toBeEnabled();
  expect(api.mutations).toHaveLength(0);
});

test("finalization reports the real commit phase instead of a completed progress bar", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "committing", currentModuleId: "export" });
  Object.assign(snapshot.modules.find(item => item.module_id === "export")!, { status: "completed", completed: 100000, total: 100000 });
  snapshot.exportSummary = {
    format: "both", commitStatus: "writing_annotations", scanned: 100000, valid: 100000, invalid: 0, exported: 0,
    skipped: 0, issueCount: 0, issuesPageEndpoint: "", convertedSamples: 0, conversions: {}, unlabeled: 0, unlabeledFolder: null,
  };
  setJobSnapshot(api, snapshot);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const active = page.locator("[data-active-progress]");
  await expect(active).toContainText("Writing annotations");
  await expect(active).not.toContainText("100%");
  await expect(active.getByRole("progressbar")).not.toHaveAttribute("value");
  Object.assign(snapshot.job, { fileProgress: { phase: "writing_annotations", checked: 32_768, total: 100_000 } });
  await expect(active).toContainText("32,768 / 100,000");
  await expect(active.getByRole("progressbar")).toHaveAttribute("value", "32768");
  await expect(page.getByRole("button", { name: "Terminate task" })).toHaveCount(0);
  await page.getByRole("button", { name: "中文", exact: true }).click();
  await expect(active).toContainText("正在写入标注");
  expect(api.mutations).toHaveLength(0);
});

test("completed tasks with unlabeled images use history deletion and still offer restore", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "succeeded_with_issues", currentModuleId: "export" });
  snapshot.repairPreview = null;
  setJobSnapshot(api, snapshot);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await expect(page.locator(".monitor-heading > .status")).toHaveText("succeeded with issues");
  await expect(page.getByRole("button", { name: "Delete completed history" })).toBeEnabled();
  await expect(page.getByRole("button", { name: /release dataset claim/ })).toHaveCount(0);
  await page.locator(".workspace-tabs").getByRole("button", { name: "Failures" }).click();
  await expect(page.getByRole("button", { name: "Restore original annotations" })).toBeEnabled();
  expect(api.mutations).toHaveLength(0);
});

test("the selected task shows its frozen configuration and leaves the local draft intact", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "running", currentModuleId: "ocr" });
  snapshot.job.frozenConfig = { sourceRoot: "E:\\raw\\set", workMode: "full_copy", outputRoot: "D:\\output\\copy",
    recursive: true, overwriteMode: "rebuild", moduleBatchSize: { ocr: 20 }, export: { format: "both" } };
  setJobSnapshot(api, snapshot);
  await openApp(page, { language: "en" });
  const source = page.locator("#setup-source-dataset");
  await source.fill("D:\\my-draft");
  await page.getByLabel("Recent tasks").selectOption(DEFAULT_JOB_ID);
  const details = page.locator("[data-selected-dataset]");
  await expect(details).toContainText("D:\\output\\copy");
  await expect(source).toHaveValue("E:\\raw\\set");
  await expect(details).toContainText("Rebuild");
  await expect(details).toContainText("20");
  await expect(page.locator("#annotation-preset-name")).toHaveCount(0);
  await details.getByRole("button", { name: "Return to draft" }).click();
  await expect(source).toBeEnabled();
  await expect(source).toHaveValue("D:\\my-draft");
  expect(api.mutations).toHaveLength(0);
});

test("restore identifies the actual copy and prevents double submission until the receipt arrives", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "succeeded", currentModuleId: "export" });
  Object.assign(snapshot.job, { datasetRoot: "D:\\copy\\actual", annotationRestoreState: "available" });
  setJobSnapshot(api, snapshot);
  const path = jobPath + "/restore-original-annotations";
  const prompts: string[] = [];
  page.on("dialog", async dialog => {
    prompts.push(dialog.message());
    if (prompts.length === 1) await dialog.dismiss();
    else await dialog.accept();
  });
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await page.locator(".workspace-tabs").getByRole("button", { name: "Failures" }).click();
  const restore = page.getByRole("button", { name: "Restore original annotations" });
  await restore.click();
  expect(prompts[0]).toContain("D:\\copy\\actual");
  expect(prompts[0]).toContain("remove");
  expect(api.mutations).toHaveLength(0);
  const release = holdRoute(api, "POST " + path);
  try {
    await restore.click();
    await expect(restore).toBeDisabled();
    await expect(page.locator("[data-restore-state]")).toContainText("Restoring");
    await expect(page.getByLabel("Recent tasks")).toBeDisabled();
    await restore.dispatchEvent("click");
    expect(mutationsFor(api, "POST", path)).toHaveLength(1);
  } finally {
    release();
  }
  await expect(page.locator("[data-restore-state]")).toContainText("3");
  await expect(page.locator("[data-restore-state]")).toContainText("D:\\copy\\actual");
  expect(mutationsFor(api, "POST", path)[0].body).toEqual({ confirmed: true });
  expect(prompts).toHaveLength(2);
});

test("completed jobs without backups cannot start a restore", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "succeeded", currentModuleId: "export" });
  Object.assign(snapshot.job, { datasetRoot: "D:\\copy\\actual", annotationRestoreState: "missing" });
  setJobSnapshot(api, snapshot);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "zh-CN" });
  await page.locator(".workspace-tabs button").last().click();
  await expect(page.getByRole("button", { name: "恢复原始标注" })).toBeDisabled();
  await expect(page.locator("[data-restore-state]")).toContainText("未找到");
  expect(api.mutations).toHaveLength(0);
});

test("runtime edits use the selected task and never copy secrets or policy to another task or draft", async ({ page, api }) => {
  const selected = makeSnapshot({ status: "running", currentModuleId: "nl" });
  const active = {
    revision: 7, providerLabel: "provider", endpoint: "https://task.example/v1", model: "active",
    backupModel: null, jsonMode: "json_object", credentialRef: "key-current", appliedAt: "", policy: { maxRequestsPerMinute: 12 },
  };
  selected.job.apiRuntime = active;
  selected.job.apiConfigRevision = 4;
  selected.job.frozenConfig = { ...newDraft(), nl: { ...newDraft().nl, apiProfileId: "current",
    apiPolicy: { maxHttpAttempts: 612, backupEnabled: false, maxRequestsPerMinute: 5 } } };
  api.profiles.push({ ...api.profiles[0], profileId: "current", revision: 7, apiCredentialRef: "key-current", hasCredential: true });
  setJobSnapshot(api, selected);
  await openApp(page, { language: "en" });
  const nl = page.locator(".workflow-rail").getByRole("button", { name: /NL/ });
  await nl.click();
  await expect(page.locator("#nl-endpoint")).toHaveValue(api.profiles[0].endpoint);
  await page.locator("#nl-rpm").fill("17");
  await page.locator("#nl-api-key").fill("draft-only");
  await page.getByLabel("Recent tasks").selectOption(DEFAULT_JOB_ID);
  await expect(page.locator("[data-selected-dataset]")).toBeVisible();
  await nl.click();
  await expect(page.locator("#nl-api-key")).toHaveValue("");
  await expect(page.locator("#nl-endpoint")).toHaveValue(active.endpoint);
  await expect(page.locator("#nl-profile-select")).toHaveValue("current");
  await expect(page.locator("#nl-rpm")).toHaveValue("12");
  await expect(page.locator("#nl-attempt-budget")).toHaveValue("612");
  await page.locator("#nl-rpm").fill("19");
  const submit = page.getByRole("button", { name: "Apply API settings to running task" });
  page.once("dialog", dialog => dialog.dismiss());
  await submit.click();
  expect(api.mutations).toHaveLength(0);
  const path = jobPath + "/nl/api-config";
  const release = holdRoute(api, "PUT " + path);
  try {
    page.once("dialog", dialog => dialog.accept());
    await submit.click();
    await expect.poll(() => mutationsFor(api, "PUT", path).length).toBe(1);
    await expect(submit).toBeDisabled();
    await expect(page.locator("#nl-endpoint")).toBeDisabled();
    expect(mutationsFor(api, "PUT", path)[0].body).toMatchObject({
      profileId: "current", expectedTaskRevision: 4, expectedProfileRevision: 7,
      model: "active", endpoint: active.endpoint, jsonMode: "json_object",
      policy: { maxHttpAttempts: 612, maxRequestsPerMinute: 19 },
    });
  } finally { release(); }
  await expect(page.locator(".nl-api-section")).toContainText("API revision 5 is queued");
  await page.getByLabel("Recent tasks").selectOption("");
  await nl.click();
  await expect(page.locator("#nl-rpm")).toHaveValue("17");
  await expect(page.locator("#nl-profile-select")).toHaveValue("default");
  await expect(page.locator("#nl-attempt-budget")).toHaveValue("");
  await expect(page.locator("#nl-api-key")).toHaveValue("");
  expect(JSON.stringify(api.mutations)).not.toContain("draft-only");
});

test("a selected module identifies the saved batch size and the local draft separately", async ({ page, api }) => {
  const selected = makeSnapshot({ status: "running", currentModuleId: "ocr" });
  selected.job.frozenConfig = { moduleBatchSize: { ocr: 20 } };
  setJobSnapshot(api, selected);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await page.locator(".workflow-rail").getByRole("button", { name: /OCR/ }).click();
  const scope = page.locator("[data-module-scope]");
  await expect(scope).toContainText("20");
  await expect(scope).toContainText("Local draft settings");
  await expect(page.locator("#ocr-enabled")).toBeDisabled();
  await scope.getByRole("button", { name: "Return to draft" }).click();
  await expect(page.locator("#ocr-enabled")).toBeEnabled();
  await expect(page.getByLabel("Recent tasks")).toHaveValue("");
  expect(api.mutations).toHaveLength(0);
});

test("MOSS reviews allow a manual recount without offering a paid text rewrite", async ({ page, api }) => {
  const selected = makeSnapshot({ status: "reviewing", currentModuleId: "token_budget" });
  selected.job.frozenConfig = { nl: { captionPreset: "moss-character", promptVersion: "nl-default-prompt-moss-v1" } };
  setJobSnapshot(api, selected);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await page.locator(".workflow-rail").getByRole("button", { name: /Token Budget/ }).click();
  const item = page.locator(".token-budget-review-item").first();
  await expect(item).toBeVisible();
  await expect(page.getByRole("button", { name: "Rewrite short", exact: true })).toHaveCount(0);
  await expect(page.getByText(/MOSS.*recount/)).toBeVisible();
  await item.getByLabel("NL").fill("Manual caption.");
  await expect.poll(() => mutationsFor(api, "POST", jobPath + "/token-budget/recount").length).toBe(1);
  expect(mutationsFor(api, "POST", jobPath + "/token-budget/rewrite-short")).toHaveLength(0);
});

test("unconfirmed API outcomes block a blind resume and cancellation does not requeue them", async ({ page, api }) => {
  const selected = makeSnapshot({ status: "paused", currentModuleId: "nl" });
  selected.nlPendingApiDecisions = 4;
  setJobSnapshot(api, selected);
  await openApp(page, { language: "en", jobId: DEFAULT_JOB_ID });
  const confirm = page.getByRole("button", { name: "Confirm unknown API outcomes" });
  const resume = page.getByRole("button", { name: "Resume task" });
  await expect(resume).toBeDisabled();
  page.once("dialog", dialog => dialog.dismiss());
  await confirm.click();
  await expect(resume).toBeDisabled();
  expect(api.mutations).toHaveLength(0);
  page.once("dialog", dialog => dialog.accept());
  await confirm.click();
  await expect(resume).toBeEnabled();
  expect(api.mutations).toHaveLength(1);
});

test("runtime profile matching respects the frozen ID even when a copy shares the same key and model", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "running", currentModuleId: "nl" });
  const saved = api.profiles[0];
  api.profiles.push({ ...saved, profileId: "target", revision: 2 });
  snapshot.job.apiRuntime = { revision: 2, providerLabel: "provider", endpoint: saved.endpoint, model: saved.model,
    credentialRef: saved.apiCredentialRef, appliedAt: "", backupModel: null, jsonMode: "prompt_only", policy: {} };
  snapshot.job.frozenConfig = { ...newDraft(), nl: { ...newDraft().nl, apiProfileId: "target" } };
  setJobSnapshot(api, snapshot);
  await openApp(page, { language: "en", jobId: DEFAULT_JOB_ID });
  await page.locator(".workflow-rail").getByRole("button", { name: /NL/ }).click();
  await expect(page.locator("#nl-profile-select")).toHaveValue("target", { timeout: 2500 });
});

test("a pending profile switch cannot fall back to a shared key after deletion or rotation", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "running", currentModuleId: "nl" });
  const saved = api.profiles[0];
  api.profiles.push({ ...saved, profileId: "rotated", revision: 3, apiCredentialRef: "rotated-key" });
  const pending = { profileId: "rotated", revision: 2, providerLabel: "provider", endpoint: saved.endpoint, model: saved.model,
    credentialRef: saved.apiCredentialRef, appliedAt: "", backupModel: null, jsonMode: "prompt_only", policy: {} };
  snapshot.job.apiRuntimePending = pending;
  snapshot.job.apiConfigRevision = 4;
  snapshot.job.frozenConfig = { ...newDraft() };
  setJobSnapshot(api, snapshot);
  await openApp(page, { language: "en", jobId: DEFAULT_JOB_ID });
  await page.locator(".workflow-rail").getByRole("button", { name: /NL/ }).click();
  await expect(page.locator("#nl-profile-select option[value=rotated]")).toHaveCount(1);
  await expect(page.locator("#nl-profile-select")).toHaveValue("", { timeout: 2500 });
  const apply = page.getByRole("button", { name: "Apply API settings to running task" });
  await expect(apply).toBeDisabled();
  await page.locator("#nl-profile-select").selectOption("rotated");
  await expect(apply).toBeEnabled();
  expect(api.mutations).toHaveLength(0);
});

test("conflicting runtime credentials never replace the key already in use", async ({ page, api }) => {
  const selected = makeSnapshot({ status: "running", currentModuleId: "nl" });
  selected.job.apiRuntime = { revision: 1, providerLabel: "provider", endpoint: "https://saved.example/v1", model: "original",
    credentialRef: "anima-test", appliedAt: "", backupModel: null, jsonMode: "prompt_only", policy: {} };
  selected.job.frozenConfig = { ...newDraft() };
  setJobSnapshot(api, selected);
  failRoute(api, "PUT " + jobPath + "/nl/api-config", "api_task_revision_conflict", 409);
  await openApp(page, { language: "en", jobId: DEFAULT_JOB_ID });
  await page.locator(".workflow-rail").getByRole("button", { name: /NL/ }).click();
  await page.locator("#nl-api-key").fill("transient-new-key");
  page.once("dialog", dialog => dialog.accept());
  await page.getByRole("button", { name: "Apply API settings to running task" }).click();
  await expect.poll(() => api.mutations.length).toBe(3);
  const [saved, update, cleanup] = api.mutations;
  expect(saved.path).toMatch(/^\/api\/nl\/credentials\/nl-runtime-/);
  expect(update.body).toMatchObject({ credentialRef: saved.path.split("/").at(-1) });
  expect(JSON.stringify(update.body)).not.toContain("transient-new-key");
  expect(cleanup).toMatchObject({ path: saved.path, method: "DELETE" });
  expect(mutationsFor(api, "PUT", "/api/nl/credentials/anima-test")).toHaveLength(0);
});

for (const [language, expected] of [["en", "GPU cooling"], ["zh-CN", "GPU 降温中"]] as const) {
  test("GPU cooling preserves module progress and task controls in " + language, async ({ page, api }) => {
    const snapshot = makeSnapshot({ status: "running", currentModuleId: "ocr" });
    Object.assign(snapshot.job, { fileProgress: { phase: "gpu_cooling", checked: 73, total: null } });
    Object.assign(snapshot.modules.find(item => item.module_id === "ocr")!, {
      status: "running", completed: 2400, total: 10000, failed: 0, skipped: 0,
    });
    setJobSnapshot(api, snapshot);
    await page.setViewportSize({ width: 390, height: 740 });
    await openApp(page, { jobId: DEFAULT_JOB_ID, language });
    const panel = page.locator("[data-active-progress]");
    await expect(panel).toContainText(expected, { timeout: 3000 });
    await expect(page.locator(".monitor-heading .status")).toHaveText(expected);
    await expect(page.locator(".module-row.current .status")).toHaveText(expected);
    await expect(panel).toContainText("73°C");
    await expect(panel).toContainText("60°C");
    await expect(panel).toContainText("2,400 / 10,000");
    await expect(panel.getByRole("progressbar")).toHaveAttribute("value", "2400");
    await expect(page.getByRole("button", { name: language === "en" ? "Pause task" : "暂停任务", exact: true })).toBeEnabled();
    await expect(page.locator(".task-actions .stop-action")).toBeEnabled();
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  });
}

for (const [language, queue, sensor] of [
  ["en", "Waiting for GPU", "Awaiting sensor"],
  ["zh-CN", "等待 GPU", "等待测温"],
] as const) {
  test("GPU wait badges follow the actual phase and clear without a reload in " + language, async ({ page, api }) => {
    const snapshot = makeSnapshot({ status: "running", currentModuleId: "ocr" });
    Object.assign(snapshot.job, { fileProgress: { phase: "gpu_waiting", checked: 0, total: null } });
    setJobSnapshot(api, snapshot);
    await page.setViewportSize({ width: 320, height: 640 });
    await openApp(page, { jobId: DEFAULT_JOB_ID, language });
    const header = page.locator(".monitor-heading .status");
    const current = page.locator(".module-row.current .status");
    await expect(header).toHaveText(queue);
    await expect(current).toHaveText(queue);
    Object.assign(snapshot.job, { fileProgress: { phase: "gpu_sensor_lost", checked: 0, total: null } });
    setJobSnapshot(api, snapshot);
    await expect(header).toHaveText(sensor);
    await expect(current).toHaveText(sensor);
    expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
    Object.assign(snapshot.job, { fileProgress: null });
    setJobSnapshot(api, snapshot);
    await expect(header).toHaveClass(/\brunning\b/);
    await expect(current).toHaveClass(/\brunning\b/);
    await expect(page.locator("[data-active-progress] [role=status]")).toHaveCount(0);
    expect(api.mutations).toHaveLength(0);
  });
}

test("background export verification replaces a finished stage while keeping cancellation available", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "running", currentModuleId: "token_budget" });
  Object.assign(snapshot.job, { fileProgress: { phase: "checking_budget", checked: 48_700, total: 100_000 } });
  Object.assign(snapshot.modules.find(item => item.module_id === "token_budget")!, {
    status: "completed", completed: 100_000, total: 100_000, failed: 0, skipped: 0,
  });
  setJobSnapshot(api, snapshot);
  await page.setViewportSize({ width: 390, height: 740 });
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const activity = page.locator("[data-active-progress]");
  await expect(activity).toContainText("Checking annotations before export");
  await expect(activity).toContainText("48,700 / 100,000");
  await expect(activity).not.toContainText("100%");
  await expect(activity.getByRole("progressbar")).toHaveAttribute("value", "48700");
  await expect(page.getByRole("button", { name: "Pause task" })).toHaveCount(0);
  await expect(page.locator(".task-actions .stop-action")).toBeEnabled();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
});

test("restore progress survives reload, distinguishes totals and clears after leaving the task", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "succeeded", currentModuleId: "export" });
  Object.assign(snapshot.job, {
    datasetRoot: "D:\\copy\\actual", annotationRestoreState: "pending",
    fileProgress: { phase: "restore_copy", checked: 17_408, total: null },
  });
  setJobSnapshot(api, snapshot);
  await page.setViewportSize({ width: 390, height: 740 });
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const current = page.locator("[data-active-progress]");
  await expect(current).toContainText("Preparing the restore directory");
  await expect(current).toContainText("17,408");
  await expect(current).toContainText("Files");
  await expect(page.getByLabel("Recent tasks").locator("option:checked")).toContainText("Restoring");
  await expect(current.getByRole("progressbar")).not.toHaveAttribute("value");
  await expect(current).not.toContainText("100%");
  await expect(page.getByRole("button", { name: "Delete completed history" })).toBeDisabled();
  Object.assign(snapshot.job, { fileProgress: { phase: "restore_annotations", checked: 123_904, total: 200_000 } });
  await expect(current).toContainText("123,904 / 200,000", { timeout: 3800 });
  await expect(current.getByRole("progressbar")).toHaveAttribute("max", "200000");
  await expect(current).toContainText("JSON / TXT paths");
  await page.locator(".workspace-tabs").getByRole("button", { name: "Failures" }).click();
  await expect(page.locator("[data-restore-state]")).toContainText("123,904 / 200,000");
  await expect(page.getByRole("button", { name: "Restore original annotations" })).toBeDisabled();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  Object.assign(snapshot.job, { fileProgress: null, annotationRestoreState: "available" });
  await expect(page.locator("[data-restore-state]")).toHaveCount(0, { timeout: 3800 });
  await expect(page.getByRole("button", { name: "Restore original annotations" })).toBeEnabled();
  expect(api.mutations).toHaveLength(0);
});

test("the export disk and archive checks show counts and hide completed or unsafe actions", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "exporting", currentModuleId: "export" });
  Object.assign(snapshot.job, { fileProgress: { phase: "checking_space", checked: 51_200, total: null } });
  setJobSnapshot(api, snapshot);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "zh-CN" });
  const active = page.locator("[data-active-progress]");
  await expect(active).toContainText("正在检查磁盘空间");
  await expect(active).toContainText("51,200");
  await expect(active).not.toContainText("100%");
  await expect(page.locator(".task-actions .stop-action")).toHaveCount(0);
  Object.assign(snapshot.job, { status: "committing", fileProgress: { phase: "verifying_backup", checked: 84_000, total: 200_000 } });
  await expect(active).toContainText("正在校验备份");
  await expect(active).toContainText("84,000 / 200,000");
  await expect(active).toContainText("JSON / TXT 路径");
  expect(api.mutations).toHaveLength(0);
});

test("recovery checks survive reload and suppress conflicting task operations", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "interrupted", currentModuleId: "caption" });
  Object.assign(snapshot.job, { fileProgress: { phase: "recovery_scan", checked: 204_800, total: null } });
  setJobSnapshot(api, snapshot);
  await page.setViewportSize({ width: 390, height: 775 });
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const current = page.locator("[data-active-progress]");
  const recover = page.getByRole("button", { name: "Recover task", exact: true });
  const discard = page.getByRole("button", { name: "Delete task and release dataset claim" });
  await expect(current).toContainText("Scanning the dataset", { timeout: 3000 });
  await expect(current).toContainText("204,800");
  await expect(current.getByRole("progressbar")).not.toHaveAttribute("value");
  await expect(recover).toBeDisabled();
  await expect(discard).toBeDisabled();
  await expect(page.getByLabel("Recent tasks").locator("option:checked")).toContainText("Recovering");
  Object.assign(snapshot.job, { fileProgress: { phase: "recovery_images", checked: 67_500, total: 100_000 } });
  await expect(current).toContainText("67,500 / 100,000", { timeout: 3500 });
  await expect(current).toContainText("Checking original images");
  await expect(current.getByRole("progressbar")).toHaveAttribute("value", "67500");
  Object.assign(snapshot.job, { fileProgress: { phase: "recovery_settle", checked: 0, total: null } });
  await expect(current).toContainText("Recovering unfinished work");
  await expect(current).not.toContainText("100%");
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  Object.assign(snapshot.job, { fileProgress: null });
  await expect(recover).toBeEnabled();
  await expect(discard).toBeEnabled();
  expect(api.mutations).toHaveLength(0);
});

test("a pending pause belongs only to its task and survives a return to that task", async ({ page, api }) => {
  const other = "job-second-task";
  setJobSnapshot(api, makeSnapshot({ status: "running", currentModuleId: "caption" }));
  setJobSnapshot(api, makeSnapshot({ jobId: other, status: "running", currentModuleId: "classify" }));
  const first = jobPath + "/pause";
  const second = "/api/jobs/" + other + "/pause";
  const unblock = holdRoute(api, "POST " + first);
  const pause = page.getByRole("button", { name: "Pause task", exact: true });
  const select = page.getByLabel("Recent tasks");
  try {
    await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
    await pause.click();
    await expect(pause).toBeDisabled();
    await expect.poll(() => mutationsFor(api, "POST", first).length).toBe(1);
    await select.selectOption(other);
    await expect(page.locator("[data-active-progress]")).toContainText("Classify");
    await expect(pause).toBeEnabled({ timeout: 2500 });
    await pause.click();
    await expect(page.getByRole("button", { name: "Resume task", exact: true })).toBeEnabled();
    await select.selectOption(DEFAULT_JOB_ID);
    await expect(pause).toBeDisabled();
    await pause.dispatchEvent("click");
    expect(mutationsFor(api, "POST", first)).toHaveLength(1);
    expect(mutationsFor(api, "POST", second)).toHaveLength(1);
  } finally {
    unblock();
  }
  await expect(page.getByRole("button", { name: "Resume task", exact: true })).toBeEnabled();
});

test("OCR failure guidance remains visible even when no new events are returned", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "failed", currentModuleId: "ocr", schemaVersion: 10 });
  snapshot.events = [];
  Object.assign(snapshot.job, { failureMessage: "Choose Auto or CPU." });
  setJobSnapshot(api, snapshot);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await page.locator(".workflow-rail").getByRole("button", { name: /OCR/ }).click();
  await expect(page.locator(".ocr-failure")).toContainText("Choose Auto or CPU.", { timeout: 2500 });
  expect(api.mutations).toHaveLength(0);
});

test("workspace preparation reports confirmed work and guards removal on another tab", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "ready" });
  snapshot.job.currentModuleId = undefined;
  Object.assign(snapshot.job, { fileProgress: { phase: "workspace_check", checked: 58_000, total: 100_000 } });
  setJobSnapshot(api, snapshot);
  await page.setViewportSize({ width: 390, height: 760 });
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const active = page.locator("[data-active-progress]");
  const discard = page.getByRole("button", { name: "Delete task and release dataset claim" });
  await expect(active).toContainText("Checking source files", { timeout: 3000 });
  await expect(active).toContainText("58,000 / 100,000");
  await expect(active).toContainText("Images");
  await expect(discard).toBeDisabled();
  await expect(page.getByLabel("Recent tasks").locator("option:checked")).toContainText("preparing workspace");
  Object.assign(snapshot.job, { fileProgress: { phase: "workspace_copy", checked: 141_824, total: null } });
  await expect(active).toContainText("Copying the dataset");
  await expect(active).toContainText("141,824");
  await expect(active).toContainText("Files");
  await expect(active.getByRole("progressbar")).not.toHaveAttribute("value");
  Object.assign(snapshot.job, { fileProgress: { phase: "workspace_verify", checked: 25_500, total: 100_000 } });
  await expect(active).toContainText("Verifying the copy");
  await expect(active).toContainText("25,500 / 100,000");
  await expect(discard).toBeDisabled();
  Object.assign(snapshot.job, { fileProgress: null });
  await expect(discard).toBeEnabled();
  expect(api.mutations).toHaveLength(0);
});

test("pause waits for the worker to finish even across a reload", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "paused", currentModuleId: "caption" });
  Object.assign(snapshot.job, { pausePending: true });
  setJobSnapshot(api, snapshot);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const resume = page.getByRole("button", { name: "Resume task", exact: true });
  const status = page.locator(".monitor-heading > .status");
  await expect(resume).toBeDisabled({ timeout: 3000 });
  await expect(status).toHaveText("pausing");
  await expect(page.locator("[data-active-progress]")).toContainText("current batch");
  await page.reload();
  await expect(resume).toBeDisabled();
  await resume.dispatchEvent("click");
  expect(mutationsFor(api, "POST", jobPath + "/resume")).toHaveLength(0);
  await expect(page.getByLabel("Recent tasks").locator("option:checked")).toContainText("pausing");
  Object.assign(snapshot.job, { pausePending: false });
  await expect(resume).toBeEnabled({ timeout: 3500 });
  await expect(status).toHaveText("paused");
  await expect(page.locator("[data-active-progress]")).not.toContainText("current batch");
  expect(api.mutations).toHaveLength(0);
});

test("keyboard step navigation puts focus on the new heading at desktop and half-width viewports", async ({ page, api }) => {
  await openApp(page, { language: "en" });
  for (const width of [1440, 720]) {
    await page.setViewportSize({ width, height: width === 1440 ? 900 : 450 });
    const title = page.locator("#step-title");
    const initial = await title.textContent();
    await page.locator(".wizard-controls button").last().press("Enter");
    await expect(title).not.toHaveText(initial!);
    await expect(title).toBeFocused({ timeout: 1500 });
    await expect(title).toBeInViewport({ ratio: 1 });
    expect(await title.evaluate(el => el.getBoundingClientRect().top >=
      document.querySelector(".topbar")!.getBoundingClientRect().bottom)).toBe(true);
    await page.keyboard.press("Tab");
    await expect(page.locator(".step-panel :focus")).toBeInViewport();
    await page.locator(".wizard-controls button").first().press("Space");
    await expect(title).toHaveText(initial!);
    await expect(title).toBeFocused();
    await expect(title).toBeInViewport({ ratio: 1 });
  }
  expect(api.mutations).toHaveLength(0);
});
