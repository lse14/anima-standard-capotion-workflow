import {
  DEFAULT_JOB_ID, expect, failRoute, holdRoute, makeSnapshot, mutationsFor, openApp, openPrecheck, setJobSnapshot, test,
  type ApiScenario,
} from "./mockApi";

const id = DEFAULT_JOB_ID;
const root = "/api/jobs/" + id;
const frozen = {
  sourceRoot: "D:\\raw\\原图", workMode: "full_copy", outputRoot: "E:\\published\\本次结果",
  overwriteMode: "rebuild", imageDecode: { invalidImageAction: "block" },
};

function selected(api: ApiScenario, phase: "prepared" | "checking" | "ready" | "starting") {
  const checking = phase === "checking";
  const inPreflight = phase === "ready" || checking;
  const snapshot = makeSnapshot({ status: inPreflight ? checking ? "preflighting" : "ready" : "preparing_workspace" });
  snapshot.job.currentModuleId = inPreflight ? undefined : "workspace";
  const progress = {
    jobId: id, status: checking ? "preflighting" : "completed", checkedFiles: checking ? 0 : 100_000,
    totalFiles: checking ? 0 : 100_000, error: null, updatedAt: "", lastEventId: 0,
    summary: checking ? null : { ...api.preflight, sampleCount: 100_000, inScopeCount: 100_000 },
  };
  Object.assign(snapshot.job, {
    frozenConfig: frozen, datasetRoot: inPreflight ? frozen.sourceRoot : frozen.outputRoot, sampleCount: 100_000,
    submission: inPreflight ? { phase, progress } : { phase },
  });
  setJobSnapshot(api, snapshot);
  return { snapshot, progress };
}

test("preflight presents NL candidates separately from the HTTP budget even if incremental reuse skips every request", async ({ page, api }) => {
  Object.assign(api.preflight.api, { minRequests: 65, candidateCount: 65, maxWithBackupRequests: 325, httpAttemptBudget: 69 });
  await openApp(page, { language: "en" });
  await page.getByRole("textbox", { name: "Source dataset", exact: true }).fill("E:\\datasets\\existing");
  await openPrecheck(page);
  await page.getByRole("button", { name: "Preflight", exact: true }).click();
  await expect(page.getByRole("button", { name: "Start pipeline", exact: true })).toBeEnabled();
  const summary = page.locator("dl.preflight");
  await expect(summary).toContainText("NL candidate images / maximum requests", { timeout: 2000 });
  await expect(summary).toContainText("65 / 325");
  await expect(summary).not.toContainText("minimum");
  await expect(summary).toContainText("HTTP attempt limit");
  await expect(summary).toContainText("69");
  await expect(page.getByText(/reusing existing annotations may reduce requests to zero/i)).toBeVisible();
  expect(mutationsFor(api, "POST", root + "/start")).toHaveLength(0);
});

test("reloaded Chinese preflight has a readable NL estimate and separate budget on mobile", async ({ page, api }) => {
  Object.assign(api.preflight.api, { candidateCount: 100000, minRequests: 100000, maxWithBackupRequests: 500000, httpAttemptBudget: 105000 });
  selected(api, "ready");
  await page.setViewportSize({ width: 320, height: 800 });
  await openApp(page, { jobId: id, language: "zh-CN" });
  await page.reload();
  const summary = page.locator("[data-saved-submission]");
  await expect(summary).toContainText("NL 候选图片 / 理论请求上限", { timeout: 2500 });
  await expect(summary).toContainText("100,000 / 500,000");
  await expect(summary).toContainText("HTTP 尝试上限");
  await expect(summary).toContainText("105,000");
  await expect(summary).toContainText("实际请求可能为 0");
  await expect(summary).not.toContainText("最低");
  expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(1);
  expect(api.mutations).toHaveLength(0);
});

test("ready task with NL budget keeps the launch action in the mobile viewport", async ({ page, api }) => {
  Object.assign(api.preflight.api, { candidateCount: 100000, minRequests: 100000, maxWithBackupRequests: 500000, httpAttemptBudget: 105000 });
  const { snapshot } = selected(api, "ready");
  snapshot.job.frozenConfig = { ...frozen, outputRoot: "E:\\datasets\\browser-characterization" };
  await page.setViewportSize({ width: 390, height: 844 });
  await openApp(page, { jobId: id, language: "zh-CN" });
  const summary = page.locator("[data-saved-submission]");
  await expect(summary).toContainText("105,000");
  await expect(summary.getByRole("button")).toBeInViewport({ ratio: 1, timeout: 1600 });
  await expect(summary.getByText(/HTTP 尝试上限/).first()).toBeInViewport({ ratio: 1 });
  expect(api.mutations).toHaveLength(0);
});

test("reload after confirmed copy starts only the prepared task and never copies again", async ({ page, api }) => {
  selected(api, "prepared");
  await openApp(page, { jobId: id, language: "en" });
  const start = page.getByRole("button", { name: "Start prepared task", exact: true });
  await expect(start).toBeEnabled({ timeout: 2500 });
  await page.reload();
  await expect(start).toBeEnabled();
  await expect(page.locator(".monitor-heading > .status")).toHaveText("ready to start");
  expect(api.mutations).toHaveLength(0);
  const dialogs: string[] = [];
  page.on("dialog", async dialog => { dialogs.push(dialog.message()); await dialog.accept(); });
  const allow = holdRoute(api, "POST " + root + "/start");
  try {
    await start.click();
    await expect(start).toBeDisabled();
    await start.dispatchEvent("click");
    await expect.poll(() => mutationsFor(api, "POST", root + "/start").length).toBe(1);
  } finally {
    allow();
  }
  await expect(page.locator(".monitor-heading > .status")).toHaveText("running");
  expect(dialogs).toHaveLength(1);
  expect(dialogs[0]).toContain(frozen.outputRoot);
  expect(api.mutations).toHaveLength(1);
  await expect(start).toHaveCount(0);
});

test("reopens active checks and requests explicit rebuild using the frozen output after reload", async ({ page, api }) => {
  await page.setViewportSize({ width: 390, height: 800 });
  const { progress } = selected(api, "checking");
  await openApp(page, { jobId: id, language: "en" });
  const region = page.locator("[data-saved-submission]");
  const meter = region.getByRole("progressbar");
  await expect(meter).toBeVisible({ timeout: 2500 });
  await expect(meter).not.toHaveAttribute("value");
  await expect(meter).toBeInViewport({ ratio: 1, timeout: 2000 });
  await expect(region.getByRole("button", { name: "Cancel preflight" })).toBeEnabled();
  Object.assign(progress, { totalFiles: 100_000, checkedFiles: 45_612 });
  await expect(meter).toHaveAttribute("value", "45612", { timeout: 3500 });
  await expect(region).toContainText("45,612 / 100,000");
  selected(api, "ready");
  const launch = region.getByRole("button", { name: "Continue from preflight" });
  await expect(launch).toBeEnabled({ timeout: 3500 });
  await expect(launch).toBeInViewport({ ratio: 1, timeout: 2000 });
  await expect(page.locator("[data-selected-dataset]")).toContainText(frozen.outputRoot);
  expect(api.mutations).toHaveLength(0);
  const dialogs: string[] = [];
  page.on("dialog", async dialog => {
    dialogs.push(dialog.message());
    if (dialogs.length === 1) await dialog.dismiss();
    else await dialog.accept();
  });
  await launch.click();
  expect(api.mutations).toHaveLength(0);
  await launch.click();
  await expect(page.locator(".monitor-heading > .status")).toHaveText("running");
  expect(dialogs).toHaveLength(2);
  expect(dialogs[1]).toContain("Rebuild");
  expect(dialogs[1]).toContain(frozen.outputRoot);
  expect(mutationsFor(api, "POST", root + "/confirm-workspace").map(call => call.body))
    .toEqual([{ confirmed: true, confirmedRebuild: true }]);
  expect(mutationsFor(api, "POST", root + "/start")).toHaveLength(1);
  expect(mutationsFor(api, "POST", "/api/jobs/preflight/async")).toHaveLength(0);
});

test("a mismatched or blocked saved preflight and a still-starting task have no launch path", async ({ page, api }) => {
  const { progress } = selected(api, "ready");
  progress.summary!.configHash = "different";
  await openApp(page, { jobId: id, language: "en" });
  const action = page.getByRole("button", { name: /Continue from preflight|Start prepared task/ });
  await expect(page.locator("[data-selected-dataset]")).toBeVisible({ timeout: 2500 });
  await expect(action).toHaveCount(0);
  progress.summary!.configHash = api.preflight.configHash;
  progress.summary!.imageIssueCount = 1;
  await page.reload();
  await expect(page.locator("[data-saved-submission]")).toContainText("unreadable");
  await expect(action).toHaveCount(0);
  selected(api, "starting");
  await page.reload();
  await expect(page.locator(".monitor-heading > .status")).toHaveText("starting");
  await expect(action).toHaveCount(0);
  expect(api.mutations).toHaveLength(0);
});

test("an accepted launch opens the task snapshot and leaves subsequent navigation alone", async ({ page, api }) => {
  await openApp(page, { language: "en" });
  await page.locator("#setup-source-dataset").fill("E:\\datasets\\many");
  await openPrecheck(page);
  await page.getByRole("button", { name: "Preflight", exact: true }).click();
  page.on("dialog", dialog => dialog.accept());
  await page.getByRole("button", { name: "Start pipeline", exact: true }).click();
  await expect(page.locator(".monitor-heading > .status")).toHaveText("running");
  await expect(page.locator("[data-selected-dataset]")).toBeVisible({ timeout: 2500 });
  await expect(page.getByText("Preflight ready", { exact: true })).toHaveCount(0);
  await page.locator(".workflow-rail").getByRole("button", { name: /Caption/ }).click();
  await expect(page.locator("#caption-batch-size")).toBeDisabled();
  expect(mutationsFor(api, "POST", root + "/start")).toHaveLength(1);
});

test("a reload during local preflight keeps its task id without saving settings or starting work", async ({ page, api }) => {
  const release = holdRoute(api, "GET /api/jobs/preflight/" + id + "/progress");
  try {
    await openApp(page, { language: "en" });
    await page.locator("#setup-source-dataset").fill(frozen.sourceRoot);
    await openPrecheck(page);
    await page.getByRole("button", { name: "Preflight", exact: true }).click();
    await expect(page.locator("[data-preflight-progress]")).toBeVisible();
    const { progress } = selected(api, "checking");
    Object.assign(progress, { totalFiles: 100_000, checkedFiles: 89_012 });
    await page.reload();
    await expect(page.locator("[data-saved-submission]")).toContainText("89,012 / 100,000", { timeout: 3000 });
    await expect(page.getByLabel("Recent tasks")).toHaveValue(id);
    await page.getByRole("button", { name: "Cancel preflight" }).click();
    await expect.poll(() => mutationsFor(api, "POST", "/api/jobs/preflight/" + id + "/cancel").length).toBe(1);
    expect(mutationsFor(api, "POST", "/api/jobs/preflight/async")).toHaveLength(1);
    expect(mutationsFor(api, "POST", root + "/confirm-workspace")).toHaveLength(0);
  } finally {
    release();
  }
});

test("a cancelled check never hides another selected task's saved actions", async ({ page, api }) => {
  selected(api, "ready");
  api.preflight.jobId = "other-cancelled";
  api.preflightCancelled = true;
  await openApp(page, { language: "en" });
  await page.locator("#setup-source-dataset").fill("E:\\cancelled");
  await openPrecheck(page);
  await page.getByRole("button", { name: "Preflight", exact: true }).click();
  await expect(page.getByText("preflight cancelled", { exact: false }).first()).toBeVisible();
  await page.getByLabel("Recent tasks").selectOption(id);
  await expect(page.locator("[data-selected-dataset]")).toBeVisible();
  await expect(page.getByRole("button", { name: "Continue from preflight" })).toBeEnabled({ timeout: 2500 });
  expect(mutationsFor(api, "POST", root + "/start")).toHaveLength(0);
});

test("local preflight cannot be launched when the same task's frozen config no longer matches", async ({ page, api }) => {
  api.preflight.configHash = "different";
  await openApp(page, { language: "en" });
  await page.locator("#setup-source-dataset").fill("E:\\datasets\\many");
  await openPrecheck(page);
  await page.getByRole("button", { name: "Preflight", exact: true }).click();
  await expect(page.locator(".monitor-heading > .status")).toHaveText("ready");
  await expect(page.getByRole("button", { name: "Start pipeline", exact: true })).toBeDisabled({ timeout: 2500 });
  await expect(page.getByText("Needs a new preflight", { exact: true })).toBeVisible();
  expect(mutationsFor(api, "POST", root + "/confirm-workspace")).toHaveLength(0);
});

test("missing NL connection explains how to fix preflight and opens the right module", async ({ page, api }) => {
  failRoute(api, "POST /api/jobs/preflight", "nl_profile_unavailable: missing connection");
  await openApp(page, { language: "en" });
  await page.locator("#setup-source-dataset").fill(frozen.sourceRoot);
  await openPrecheck(page);
  await page.getByRole("button", { name: "Preflight", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("Save an NL connection", { timeout: 2000 });
  await page.getByRole("button", { name: "Open NL settings" }).click();
  await expect(page.locator("#nl-output-format")).toBeVisible();
  expect(mutationsFor(api, "POST", root + "/start")).toHaveLength(0);
});

test("a previously zero-budget MOSS task cannot launch after reload", async ({ page, api }) => {
  const { snapshot } = selected(api, "ready");
  snapshot.job.frozenConfig = { ...frozen, caption: { inputTxtMode: "nl" },
    nl: { enabled: true, apiEnabled: true, promptVersion: "nl-default-prompt-moss-v1" } };
  await openApp(page, { language: "zh-CN", jobId: id });
  const visible = page.locator("[data-saved-submission]");
  await expect(visible).toContainText("重新预检", { timeout: 2500 });
  await expect(visible.getByRole("button")).toHaveCount(0);
  expect(api.mutations).toHaveLength(0);
});

test("the frozen HTTP attempt limit is shown before accepting a fresh or saved launch", async ({ page, api }) => {
  Object.assign(api.preflight.api, { minRequests: 100_000, maxWithBackupRequests: 500_000, httpAttemptBudget: 105_000 });
  await openApp(page, { language: "en" });
  await page.locator("#setup-source-dataset").fill(frozen.sourceRoot);
  await openPrecheck(page);
  await page.getByRole("button", { name: "Preflight", exact: true }).click();
  const prompts: string[] = [];
  page.on("dialog", async dialog => { prompts.push(dialog.message()); await dialog.dismiss(); });
  await page.getByRole("button", { name: "Start pipeline", exact: true }).click();
  expect(prompts[0]).toContain("105,000");
  const { snapshot } = selected(api, "ready");
  snapshot.job.frozenConfig = { ...frozen, caption: { inputTxtMode: "nl" }, nl: {
    enabled: true, apiEnabled: true, promptVersion: "nl-default-prompt-moss-v1",
    apiPolicy: { maxHttpAttempts: 105_000 },
  } };
  await page.reload();
  await expect(page.locator("[data-saved-submission]")).toContainText("105,000");
  await page.getByRole("button", { name: "Continue from preflight" }).click();
  expect(prompts[1]).toContain("105,000");
  expect(mutationsFor(api, "POST", root + "/confirm-workspace")).toHaveLength(0);
});
