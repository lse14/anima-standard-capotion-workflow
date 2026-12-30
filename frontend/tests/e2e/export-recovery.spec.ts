import { newDraft } from "../../src/draft";
import { DEFAULT_JOB_ID, expect, makeSnapshot, mutationsFor, openApp, setJobSnapshot, test, type ApiScenario } from "./mockApi";

const id = "finished123";
const retrySource = "E:\\datasets\\browser-characterization\\_unlabeled\\finished123";
const jobUrl = "/api/jobs/" + id;

function addExport(api: ApiScenario, interrupted = false) {
  const snapshot = makeSnapshot({ jobId: id, status: interrupted ? "interrupted" : "succeeded_with_issues", currentModuleId: "export" });
  Object.assign(snapshot.modules.find(item => item.module_id === "export")!, { status: "completed", completed: 100000, total: 100000 });
  snapshot.exportSummary = {
    format: "both", commitStatus: interrupted ? "writing_annotations" : "committed",
    scanned: 100000, valid: 99997, invalid: 0, exported: interrupted ? 0 : 99997, skipped: 3, issueCount: 0,
    issuesPageEndpoint: "", convertedSamples: 0, conversions: {}, unlabeled: 3, unlabeledFolder: "_unlabeled\\finished123",
  };
  snapshot.repairPreview = null;
  setJobSnapshot(api, snapshot);
}

function inventory() {
  return {
    jobId: id, recoveryKind: "export_recommit", journalSchemaVersion: 2, journalState: "staging", journalPhase: "writing_annotations",
    journalUpdatedAt: "2026-09-16T00:00:00Z",
    stage: { path: "E:\\recovery\\stage", exists: true, type: "directory", fileCount: 104140, directoryCount: 853,
      apparentBytes: 23217280970, errorCount: 0, skippedCount: 0, truncated: false, exitCode: 0 },
    dataset: { path: "E:\\dataset", baselineMatches: true }, overlay: { path: "E:\\overlay", artifactsValid: true, artifactCount: 99997 },
    rollback: { path: "E:\\rollback", exists: false },
    backup: { path: "E:\\backup.zip", state: "valid_with_partial", partialPath: "E:\\backup.zip.partial", partialExists: true, cleanupSafe: true },
    inventoryFingerprint: "a".repeat(64), safeToRecommit: true,
  };
}

test("partial export shows the absolute destination and no repair counts or bulk repair", async ({ page, api }) => {
  addExport(api);
  await openApp(page, { jobId: id, language: "zh-CN" });
  await expect(page.locator(".monitor-heading > .status")).toHaveText("部分成功");
  const result = page.locator("[data-partial-result]");
  await expect(result).toContainText(retrySource);
  await expect(result).toContainText("99,997");
  await expect(result).toContainText("不会自动回填原目录");
  await expect(result.getByRole("button", { name: "以无标注目录新建任务" })).toBeVisible();
  await page.locator(".workspace-tabs button").last().click();
  await expect(page.locator(".failure-workspace")).not.toContainText(/可重试|可修复|重新处理/);
  expect(api.mutations).toHaveLength(0);
});

test("standalone retry uses only the reprojected draft and existing preflight, confirmation and start", async ({ page, api }) => {
  addExport(api);
  const draft = newDraft();
  draft.sourceRoot = retrySource;
  draft.overwriteMode = "rebuild";
  draft.moduleBatchSize.caption = 7;
  await page.route("**" + jobUrl + "/unlabeled-retry-draft", route => route.fulfill({
    json: { jobId: id, config: draft, requiresSetup: false, setupSections: [], unlabeled: api.preflight.sampleCount },
  }));
  await openApp(page, { jobId: id, language: "en" });
  const prompts: string[] = [];
  page.on("dialog", async dialog => { prompts.push(dialog.message()); await dialog.accept(); });
  await page.getByRole("button", { name: "New task from unlabeled images" }).click();
  await expect(page.locator(".monitor-heading > .status")).toHaveText("running");
  expect(prompts).toHaveLength(1);
  expect(prompts[0]).toContain(retrySource);
  const body = mutationsFor(api, "POST", "/api/jobs/preflight/async")[0].body;
  expect(body).toEqual({ config: draft });
  expect(mutationsFor(api, "POST", "/api/jobs/" + DEFAULT_JOB_ID + "/confirm-workspace")[0].body).toEqual({ confirmed: true, confirmedRebuild: true });
  expect(mutationsFor(api, "POST", "/api/jobs/" + DEFAULT_JOB_ID + "/start")).toHaveLength(1);
  expect(api.mutations.filter(item => item.path.startsWith(jobUrl))).toHaveLength(0);
  await expect(page.getByLabel("Recent tasks")).toHaveValue(DEFAULT_JOB_ID);
});

test("an unavailable custom resource leaves the independent draft editable without launching", async ({ page, api }) => {
  addExport(api);
  const draft = newDraft();
  draft.sourceRoot = retrySource;
  draft.classify = { enabled: true, indexMode: "custom", customResourcePath: "", overwriteJson: true, overwriteCount: false };
  await page.route("**" + jobUrl + "/unlabeled-retry-draft", route => route.fulfill({
    json: { jobId: id, config: draft, requiresSetup: true, setupSections: ["classify"], unlabeled: 3 },
  }));
  await openApp(page, { jobId: id, language: "en" });
  page.on("dialog", dialog => dialog.accept());
  await page.getByRole("button", { name: "New task from unlabeled images" }).click();
  await expect(page.locator("#setup-source-dataset")).toHaveValue(retrySource);
  await expect(page.locator("#setup-source-dataset")).toBeEnabled();
  await expect(page.locator("[data-retry-setup]")).toContainText("Classify");
  expect(api.mutations).toHaveLength(0);
});

test("unsafe, incomplete or mismatched recovery previews cannot submit anything on a small screen", async ({ page, api }) => {
  addExport(api, true);
  const row = inventory();
  row.stage.skippedCount = 1;
  let writes = 0;
  await page.route("**" + jobUrl + "/export/recommit", async route => {
    if (route.request().method() !== "GET") writes++;
    await route.fulfill({ json: row });
  });
  await page.setViewportSize({ width: 320, height: 720 });
  await openApp(page, { jobId: id, language: "en" });
  await page.getByRole("button", { name: "Review export recovery" }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByRole("heading", { name: "Review export recovery" })).toBeInViewport();
  await expect(dialog).toContainText("104,140");
  await expect(dialog).toContainText("E:\\recovery\\stage");
  await expect(dialog).toContainText("E:\\backup.zip.partial");
  await expect(dialog.getByRole("button", { name: "Confirm and recommit" })).toBeDisabled();
  expect(await dialog.evaluate(el => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1);
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);
  expect(writes).toBe(0);
  expect(api.mutations).toHaveLength(0);
});

test("recommit submits only a checked server fingerprint, disables repeats and invalidates a conflict", async ({ page, api }) => {
  addExport(api, true);
  const row = inventory();
  const writes: unknown[] = [];
  api.expectedConsoleErrorPatterns.push(/^Failed to load resource: the server responded with a status of 409/);
  await page.route("**" + jobUrl + "/export/recommit", async route => {
    if (route.request().method() === "GET") return route.fulfill({ json: row });
    writes.push(route.request().postDataJSON());
    await route.fulfill({ status: 409, json: { detail: "inventory fingerprint changed" } });
  });
  await openApp(page, { jobId: id, language: "en" });
  await page.getByRole("button", { name: "Review export recovery" }).click();
  const dialog = page.getByRole("dialog");
  const submit = dialog.getByRole("button", { name: "Confirm and recommit" });
  await expect(submit).toBeDisabled();
  await dialog.getByRole("checkbox").check();
  await expect(submit).toBeEnabled();
  await submit.click();
  await expect(page.getByRole("alert").filter({ hasText: "inventory fingerprint changed" })).toBeVisible();
  await expect(dialog).toHaveCount(0);
  expect(writes).toEqual([{ confirmed: true, inventoryFingerprint: row.inventoryFingerprint }]);
  expect(api.mutations).toHaveLength(0);
});

test("a different directory, stale budget or wrong job cannot seed an automatic retry", async ({ page, api }) => {
  addExport(api);
  const draft = newDraft();
  draft.sourceRoot = "E:\\other";
  const row = { jobId: id, config: draft, requiresSetup: false, setupSections: [], unlabeled: 3 };
  await page.route("**" + jobUrl + "/unlabeled-retry-draft", route => route.fulfill({ json: row }));
  await openApp(page, { jobId: id, language: "en" });
  const prompts: string[] = [];
  page.on("dialog", async dialog => { prompts.push(dialog.message()); await dialog.dismiss(); });
  const retry = page.getByRole("button", { name: "New task from unlabeled images" });
  for (const change of [{}, { sourceRoot: retrySource, policy: 100 }, { jobId: "other" }]) {
    if ("sourceRoot" in change && change.sourceRoot) draft.sourceRoot = change.sourceRoot;
    draft.nl.apiPolicy.maxHttpAttempts = change.policy;
    if (change.jobId) row.jobId = change.jobId;
    await retry.click();
    await expect(page.getByRole("alert").filter({ hasText: "check the unlabeled directory" })).toBeVisible();
    await expect(retry).toBeEnabled();
  }
  expect(prompts).toHaveLength(0);
  expect(api.mutations).toHaveLength(0);
});

test("a changed count after preflight stops before workspace confirmation", async ({ page, api }) => {
  addExport(api);
  api.preflight.sampleCount = 4;
  const draft = { ...newDraft(), sourceRoot: retrySource };
  await page.route("**" + jobUrl + "/unlabeled-retry-draft", route => route.fulfill({
    json: { jobId: id, config: draft, requiresSetup: false, setupSections: [], unlabeled: 3 },
  }));
  await openApp(page, { jobId: id, language: "en" });
  page.on("dialog", dialog => dialog.accept());
  await page.getByRole("button", { name: "New task from unlabeled images" }).click();
  await expect(page.getByRole("alert").filter({ hasText: "check the unlabeled directory" })).toBeVisible();
  await expect(page.getByLabel("Recent tasks")).toHaveValue(DEFAULT_JOB_ID);
  expect(api.mutations.filter(row => /\/(confirm-workspace|start)$/.test(row.path))).toHaveLength(0);
  expect(api.mutations.filter(item => item.path.startsWith(jobUrl))).toHaveLength(0);
});

test("an interrupted export explains its last phase and submits only once while waiting", async ({ page, api }) => {
  addExport(api, true);
  const row = inventory();
  const writes: unknown[] = [];
  let release!: () => void;
  const hold = new Promise<void>(resolve => { release = resolve; });
  await page.route("**" + jobUrl + "/export/recommit", async route => {
    if (route.request().method() === "GET") return route.fulfill({ json: row });
    writes.push(route.request().postDataJSON());
    await hold;
    await route.fulfill({ json: { jobId: id, status: "succeeded" } });
  });
  await openApp(page, { jobId: id, language: "en" });
  const active = page.locator("[data-active-progress]");
  await expect(active).not.toContainText("100%");
  await expect(active).toContainText("Writing annotations");
  await expect(active).toContainText("Review");
  const review = page.getByRole("button", { name: "Review export recovery" });
  await review.click();
  const dialog = page.getByRole("dialog");
  await dialog.getByRole("checkbox").check();
  const submit = dialog.getByRole("button", { name: "Confirm and recommit" });
  try {
    await submit.evaluate(button => { (button as HTMLButtonElement).click(); (button as HTMLButtonElement).click(); });
    await expect.poll(() => writes.length).toBe(1);
    await expect(review).toBeDisabled();
    await expect(page.getByLabel("Recent tasks")).toBeDisabled();
    await review.dispatchEvent("click");
    await expect(dialog).toHaveCount(0);
    expect(writes).toEqual([{ confirmed: true, inventoryFingerprint: row.inventoryFingerprint }]);
  } finally {
    release();
  }
  await expect(review).toBeEnabled();
});
