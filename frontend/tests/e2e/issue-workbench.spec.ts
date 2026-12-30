import {
  DEFAULT_JOB_ID, expect, failRoute, holdRoute, makeSnapshot, mutationsFor, openApp, setJobSnapshot, test,
} from "./mockApi";

function issue(id: string, sampleId: number) {
  return {
    issue_id: id, sample_id: sampleId, relative_image_path: "folder/" + sampleId + ".png",
    module_id: "nl", code: "nl_response_invalid", severity: "error", message: id, retriable: 0, attempt: 1,
  };
}


test("another session sees the repair manifest on the parent and cannot launch conflicting actions", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "failed", currentModuleId: "nl" });
  snapshot.job.sampleCount = 100000;
  snapshot.issues = [issue("manual", 1), { ...issue("repair", 2), retriable: 1, repair_start_module: "nl" }];
  snapshot.repairPreview = { eligibleTargetCount: 1, estimatedApiRequests: 1 };
  Object.assign(snapshot.job, { fileProgress: { phase: "repair_manifest", checked: 1500, total: 100000 } });
  setJobSnapshot(api, snapshot);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const active = page.locator("[data-active-progress]");
  await expect(active).toContainText("Preparing repair", { timeout: 2200 });
  await expect(active.getByRole("progressbar", { name: "Copying the image list" })).toHaveAttribute("value", "1500");
  await expect(active).toContainText("1,500 / 100,000");
  await expect(page.getByRole("button", { name: "Delete task and release dataset claim" })).toBeDisabled();
  await page.getByRole("button", { name: /Failures/ }).click();
  const progress = page.locator("[data-repair-progress]");
  await expect(progress).toContainText("1,500 / 100,000");
  for (const name of ["Reprocess retriable samples", "Retry NL API", "Write NL"]) {
    await expect(page.getByRole("button", { name, exact: true }).first()).toBeDisabled();
  }
  await expect(page.getByPlaceholder("Manual NL text").first()).toBeDisabled();
  Object.assign(snapshot.job, { fileProgress: { phase: "repair_annotations", checked: 1, total: 2 } });
  await expect(progress).toContainText("Copying annotations for repair", { timeout: 3000 });
  await expect(progress).toContainText("1 / 2");
  Object.assign(snapshot.job, { fileProgress: null });
  await expect(progress).toHaveCount(0, { timeout: 3000 });
  await expect(page.getByRole("button", { name: "Reprocess retriable samples" })).toBeEnabled();
  expect(api.mutations).toHaveLength(0);
});

test("a completed parent shows repair evidence without an invented total on a 320px screen", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "succeeded", currentModuleId: "export" });
  snapshot.issues = [issue("manual", 1)];
  Object.assign(snapshot.job, { fileProgress: { phase: "repair_evidence", checked: 2048, total: null } });
  setJobSnapshot(api, snapshot);
  await page.setViewportSize({ width: 320, height: 700 });
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "zh-CN" });
  await page.reload();
  await page.getByRole("button", { name: /失败处理/ }).click();
  const progress = page.locator("[data-repair-progress]");
  await expect(progress).toContainText("正在继承人数复核记录", { timeout: 2200 });
  await expect(progress).toContainText("2,048");
  await expect(progress.getByRole("progressbar")).not.toHaveAttribute("value");
  await page.evaluate(() => window.scrollTo({ top: document.body.scrollHeight, behavior: "instant" }));
  await expect(progress).toBeInViewport({ ratio: 1 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(1);
  expect(api.mutations).toHaveLength(0);
});

test("repair preparation is visible immediately while the NL retry request waits for its first poll", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "succeeded", currentModuleId: "export" });
  snapshot.issues = [issue("manual", 1)];
  setJobSnapshot(api, snapshot);
  const path = "/api/jobs/" + DEFAULT_JOB_ID + "/nl/manual-retry";
  const release = holdRoute(api, "POST " + path);
  try {
    await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
    await page.getByRole("button", { name: /Failures/ }).click();
    page.once("dialog", dialog => dialog.accept());
    await page.getByRole("button", { name: "Retry NL API" }).click();
    await expect.poll(() => mutationsFor(api, "POST", path).length).toBe(1);
    await expect(page.locator("[data-repair-progress]")).toContainText("Checking repair request", { timeout: 1500 });
    await expect(page.getByRole("button", { name: "Retry NL API" })).toBeDisabled();
    Object.assign(snapshot.job, { fileProgress: { phase: "repair_manifest", checked: 2500, total: 100000 } });
    await expect(page.locator("[data-repair-progress]")).toContainText("2,500 / 100,000", { timeout: 3100 });
    expect(mutationsFor(api, "POST", path)).toHaveLength(1);
  } finally {
    release();
  }
});

for (const scope of ["api", "filter", "pages", "selection"]) {
  test("task-wide repair clarifies scope and lets the operator back out for " + scope, async ({ page, api }) => {
    const snapshot = makeSnapshot({ status: "failed", currentModuleId: "nl" });
    snapshot.job.sampleCount = 100000;
    snapshot.issues = [
      { ...issue("alpha", 1), retriable: 1, repair_start_module: "nl" },
      { ...issue("beta", 2), retriable: 1, repair_start_module: "nl" },
      issue("manual", 3),
    ];
    snapshot.repairPreview = { eligibleTargetCount: scope === "pages" ? 100000 : 2, estimatedApiRequests: scope === "api" ? 2 : 0 };
    snapshot.hasMoreIssues = scope === "pages";
    setJobSnapshot(api, snapshot);
    await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
    await page.getByRole("button", { name: /Failures/ }).click();
    const panel = page.locator(".issues-panel");
    if (scope === "filter") await panel.getByRole("searchbox").fill("alpha");
    if (scope === "selection") await panel.getByLabel("Select NL issues on this page").check();
    const action = panel.getByRole("button", { name: "Reprocess retriable samples", exact: true });
    const path = "/api/jobs/" + DEFAULT_JOB_ID + "/repair";
    const prompts: string[] = [];
    page.on("dialog", async (dialog) => {
      prompts.push(dialog.message());
      if (prompts.length === 1) await dialog.dismiss();
      else await dialog.accept();
    });
    await action.click();
    expect(prompts).toHaveLength(1);
    expect(mutationsFor(api, "POST", path)).toHaveLength(0);
    const count = scope === "pages" ? "100,000" : "2";
    expect(prompts[0]).toContain(count + " images across this task");
    await expect(panel.locator(".failure-facts")).toContainText("Issues shown");
    await expect(panel.locator(".failure-facts")).toContainText("Retriable images in task");
    await expect(panel.locator(".failure-facts div").first().locator("dd")).toHaveText(scope === "filter" ? "1" : "3");
    if (scope === "api") expect(prompts[0]).toContain("2 NL API requests");
    if (scope === "selection") await expect(panel.getByLabel("Select NL issues on this page")).toBeChecked();
    await action.click();
    await expect.poll(() => mutationsFor(api, "POST", path).length).toBe(1);
    expect(prompts).toHaveLength(2);
  });
}

test("the mobile repair preview separates manual issues and shows a task-wide API estimate in Chinese", async ({ page, api }) => {
  await page.setViewportSize({ width: 320, height: 700 });
  const snapshot = makeSnapshot({ status: "failed", currentModuleId: "nl" });
  snapshot.issues = [issue("needs user review", 4), {
    ...issue("legacy oversize", 5), module_id: "ocr", code: "ocr_image_too_large", repair_start_module: "ocr",
  }];
  snapshot.job.sampleCount = 100000;
  snapshot.repairPreview = { eligibleTargetCount: 30000, estimatedApiRequests: 22000 };
  snapshot.hasMoreIssues = true;
  setJobSnapshot(api, snapshot);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "zh-CN" });
  await page.getByRole("button", { name: /失败处理/ }).click();
  const panel = page.locator(".issues-panel");
  await expect(panel).toContainText("整个任务中可重试的 30,000 张图片", { timeout: 1500 });
  await expect(panel).toContainText("预计发起 22,000 次 NL API 请求");
  await expect(panel.locator(".issue-list li").first()).toContainText("需人工处理");
  await expect(panel.locator(".issue-list li").last()).toContainText("从 ocr 重试");
  expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(1);
  expect(api.mutations).toHaveLength(0);
});

test("resolved failures keep their history but have no API or manual write actions", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "failed", currentModuleId: "nl" });
  snapshot.issues = [
    { ...issue("already addressed", 1), resolved_at: "2026-12-28T12:00:00Z" },
    { ...issue("fixed by repair", 2), retriable: 1, resolved_at: "2026-12-28T12:00:00Z" },
    issue("still open", 3),
  ];
  setJobSnapshot(api, snapshot);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await page.getByRole("button", { name: /Failures/ }).click();
  const panel = page.locator(".issues-panel");
  await expect(panel.locator(".issue-list li")).toHaveCount(3);
  await expect(panel.locator(".issue-manual-nl")).toHaveCount(1, { timeout: 1500 });
  await expect(panel.getByText("Resolved", { exact: true })).toHaveCount(2);
  await expect(panel.getByText(/retry from/i)).toHaveCount(0);
  await panel.getByLabel("Select NL issues on this page").check();
  await expect(panel.getByText("1 selected", { exact: true })).toBeVisible();
  expect(api.mutations).toHaveLength(0);
});

test("manual NL batches can include only one unresolved issue per sample", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "succeeded", currentModuleId: "export" });
  snapshot.issues = [issue("one", 60), { ...issue("two", 60), code: "nl_api_unavailable" }, issue("three", 62)];
  setJobSnapshot(api, snapshot);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await page.getByRole("button", { name: /Failures/ }).click();
  const panel = page.locator(".issues-panel");
  await panel.getByLabel("Select NL issues on this page").check();
  await expect(panel.getByText("2 selected", { exact: true })).toBeVisible({ timeout: 1500 });
  const choices = panel.locator(".issue-list input[type=checkbox]");
  await expect(choices.nth(0)).toBeChecked();
  await choices.nth(1).check();
  await expect(choices.nth(0)).not.toBeChecked();
  await expect(choices.nth(1)).toBeChecked();
  await expect(choices.nth(2)).toBeChecked();
  const path = "/api/jobs/" + DEFAULT_JOB_ID + "/nl/manual-retry-batch";
  page.once("dialog", (dialog) => dialog.accept());
  await panel.getByRole("button", { name: "Retry selected NL" }).click();
  await expect.poll(() => mutationsFor(api, "POST", path).length).toBe(1);
  expect(mutationsFor(api, "POST", path)[0].body).toEqual({ issueIds: ["two", "three"], confirmed: true });
});

test("losing the snapshot blocks manual requests but keeps the typed NL draft", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "reviewing", currentModuleId: "nl" });
  snapshot.issues = [issue("unresolved", 3)];
  setJobSnapshot(api, snapshot);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await page.getByRole("button", { name: /Failures/ }).click();
  const panel = page.locator(".issues-panel");
  const draft = panel.locator(".issue-manual-nl input");
  await draft.fill("pending draft");
  await panel.getByLabel("Select NL issues on this page").check();
  failRoute(api, "GET /api/jobs/" + DEFAULT_JOB_ID, "Snapshot unavailable");
  await expect(panel.getByText(/Snapshot unavailable/)).toBeVisible({ timeout: 12000 });
  await expect(draft).toHaveValue("pending draft");
  for (const name of ["Retry NL API", "Write NL", "Retry selected NL"]) {
    await expect(panel.getByRole("button", { name, exact: true })).toBeDisabled({ timeout: 1500 });
  }
  expect(api.mutations).toHaveLength(0);
});

test("an empty jump gives a way back and a late jump cannot replace a different task", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "failed", currentModuleId: "ocr" });
  const other = makeSnapshot({ jobId: "other", status: "failed", currentModuleId: "nl" });
  other.issues = [issue("other task", 8)];
  setJobSnapshot(api, snapshot);
  setJobSnapshot(api, other);
  let release!: () => void;
  const held = new Promise<void>(resolve => { release = resolve; });
  await page.route("**/api/jobs/" + DEFAULT_JOB_ID + "?*", async route => {
    const after = Number(new URL(route.request().url()).searchParams.get("issueAfterSampleId"));
    if (after === 199) await held;
    await route.fulfill({ json: { ...snapshot, hasMoreIssues: false,
      issues: after === 99 ? [] : [issue(after === 199 ? "late result" : "initial task", after + 1)] } });
  });
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const panel = page.locator(".issues-panel");
  const failures = page.locator(".workspace-tabs").getByRole("button", { name: /Failures/ });
  await failures.click();
  const search = panel.getByLabel("Jump to sample ID");
  await search.fill("100");
  await search.press("Enter");
  await expect(panel.getByText(/No issues for #100 or any later sample/)).toBeVisible();
  await expect(panel.getByRole("button", { name: "Next page" })).toBeDisabled();
  await panel.getByRole("button", { name: "Previous", exact: true }).click();
  await expect(panel.getByText("initial task")).toBeVisible();
  const pending = page.waitForRequest(request => new URL(request.url()).searchParams.get("issueAfterSampleId") === "199");
  try {
    await search.fill("200");
    await search.press("Enter");
    const fetch = await pending;
    const failed = page.waitForEvent("requestfailed", request => request === fetch);
    await page.getByLabel("Recent tasks").selectOption("other");
    await failed;
    await failures.click();
    await expect(panel.getByText("other task", { exact: true })).toBeVisible();
  } finally {
    release();
  }
  await expect(panel.getByText("late result")).toHaveCount(0);
  await expect(search).toHaveValue("");
  expect(api.mutations).toHaveLength(0);
});

test("jump to sample uses one keyset read, keeps ties and returns to the previous page", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "failed", currentModuleId: "nl" });
  snapshot.job.sampleCount = 100_000;
  setJobSnapshot(api, snapshot);
  const reads: string[] = [];
  await page.route("**/api/jobs/" + DEFAULT_JOB_ID + "?*", async route => {
    const search = new URL(route.request().url()).searchParams;
    const after = Number(search.get("issueAfterSampleId"));
    const issueId = search.get("issueAfterIssueId");
    reads.push(String(after) + "/" + (issueId ?? ""));
    const row = after === 99_999 ? issue("hit-a", 100_000)
      : issueId === "hit-a" ? issue("hit-b", 100_000)
      : after === 79_999 ? issue("next available", 80_002)
      : issue("first", 2);
    await route.fulfill({ json: { ...snapshot, issues: [row], hasMoreIssues: row.issue_id !== "hit-b",
      nextIssueAfterSampleId: row.sample_id, nextIssueAfterIssueId: row.issue_id } });
  });
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await page.getByRole("button", { name: /Failures/ }).click();
  const panel = page.locator(".issues-panel");
  await expect(panel.getByText("first", { exact: true })).toBeVisible();
  const search = panel.getByLabel("Jump to sample ID");
  await expect(search).toBeVisible({ timeout: 1500 });
  const button = panel.getByRole("button", { name: "Go to sample" });
  for (const bad of ["0", "1.2", "-7", "9e5", "9999999999999999"]) {
    await search.fill(bad);
    await expect(button).toBeDisabled();
  }
  await search.fill("100000");
  const before = reads.length;
  await search.press("Enter");
  await expect(panel.getByText("hit-a", { exact: true })).toBeVisible();
  expect(reads.slice(before)).toEqual(["99999/"]);
  await panel.getByRole("button", { name: "Next page" }).click();
  await expect(panel.getByText("hit-b", { exact: true })).toBeVisible();
  expect(reads.at(-1)).toBe("100000/hit-a");
  const previous = panel.getByRole("button", { name: "Previous", exact: true });
  await previous.click();
  await expect(panel.getByText("hit-a", { exact: true })).toBeVisible();
  await previous.click();
  await expect(panel.getByText("first", { exact: true })).toBeVisible();
  await page.setViewportSize({ width: 320, height: 730 });
  await search.fill("80000");
  await button.click();
  await expect(panel.getByText(/No issue for #80000.*#80002/)).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(320);
  expect(api.mutations).toHaveLength(0);
});
