import {
  DEFAULT_JOB_ID, clearRouteFailure, expect, failRoute, holdRoute, makeSnapshot,
  mutationsFor, openApp, openPrecheck, setJobSnapshot, test, type ApiScenario,
} from "./mockApi";

const recountPath = `/api/jobs/${DEFAULT_JOB_ID}/token-budget/recount`;

async function openTokenReview(page: Parameters<typeof openApp>[0], api: ApiScenario) {
  setJobSnapshot(api, makeSnapshot({ schemaVersion: 10, status: "reviewing", currentModuleId: "token_budget" }));
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await page.locator(".workflow-rail").getByRole("button", { name: /Token Budget/ }).click();
  const items = page.locator(".token-budget-review-item");
  await expect(items.first()).toBeVisible();
  return items;
}

test("long preflights release completed waits and throttle progress polling", async ({ page, api }) => {
  api.preflight.sampleCount = 100_000;
  await openApp(page, { language: "en" });
  await page.getByRole("textbox", { name: "Source dataset", exact: true }).fill("E:\\datasets\\large");
  await openPrecheck(page);

  // Measure only listeners attached by the application to the polling signal.
  await page.evaluate(() => {
    const active = new WeakMap<AbortSignal, number>();
    const { addEventListener, removeEventListener } = AbortSignal.prototype;
    AbortSignal.prototype.addEventListener = function (...args: Parameters<typeof addEventListener>) {
      if (args[0] === "abort") active.set(this, (active.get(this) ?? 0) + 1);
      addEventListener.apply(this, args);
    };
    AbortSignal.prototype.removeEventListener = function (...args: Parameters<typeof removeEventListener>) {
      if (args[0] === "abort") active.set(this, (active.get(this) ?? 0) - 1);
      removeEventListener.apply(this, args);
    };
    const request = window.fetch;
    window.fetch = (input, init) => {
      if (String(input).endsWith("/progress") && init?.signal) {
        document.body.dataset.activeWaits = String(active.get(init.signal) ?? 0);
      }
      return request(input, init);
    };
  });
  const polls: number[] = [];
  await page.route(`**/preflight/${DEFAULT_JOB_ID}/progress`, async (route) => {
    polls.push(Date.now());
    if (polls.length === 4) return route.fallback();
    await route.fulfill({ json: {
      jobId: DEFAULT_JOB_ID, status: "preflighting", checkedFiles: polls.length * 10_000,
      totalFiles: 100_000, error: null, summary: null,
    } });
  });
  await page.getByRole("button", { name: "Preflight", exact: true }).click();
  await expect(page.getByText("100,000 / 100,000", { exact: true })).toBeVisible();
  await expect(page.locator("body")).toHaveAttribute("data-active-waits", "0", { timeout: 500 });
  expect(polls[3] - polls[1]).toBeGreaterThanOrEqual(800);
});

test("changing Count Review page size aborts a superseded large query", async ({ page, api }) => {
  setJobSnapshot(api, makeSnapshot({ status: "reviewing", currentModuleId: "count_review" }));
  const path = `/api/jobs/${DEFAULT_JOB_ID}/count-review`;
  const release = holdRoute(api, `GET ${path}`);
  const initial = page.waitForRequest((request) => new URL(request.url()).pathname === path);
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  const blocked = await initial;
  const failures: string[] = [];
  page.on("requestfailed", (request) => { if (request === blocked) failures.push(request.failure()!.errorText); });
  try {
    await page.getByLabel("Items per page").selectOption("100");
    await expect.poll(() => failures.length, { timeout: 1500 }).toBe(1);
  } finally {
    release();
  }
  await expect(page.getByText("sample-a.png")).toBeVisible();
  expect(api.countReviewRequests).toContain(100);
});

test("the last nonempty issue page keeps its cursor and disables Next", async ({ page, api }) => {
  const snapshot = makeSnapshot({ status: "failed", currentModuleId: "nl" });
  setJobSnapshot(api, snapshot);
  await page.route(`**/api/jobs/${DEFAULT_JOB_ID}?*`, async (route) => {
    const query = new URL(route.request().url()).searchParams;
    const last = query.get("issueAfterSampleId") === "100000" && query.get("issueAfterIssueId") === "issue-a";
    const issueId = last ? "issue-b" : "issue-a";
    await route.fulfill({ json: {
      ...snapshot, hasMoreIssues: !last, nextIssueAfterSampleId: 100_000, nextIssueAfterIssueId: issueId,
      issues: [{
        issue_id: issueId, sample_id: 100_000, module_id: "nl", code: "review", severity: "warning",
        message: last ? "Last issue" : "First issue", retriable: 1, attempt: 1,
      }],
    } });
  });
  await openApp(page, { jobId: DEFAULT_JOB_ID, language: "en" });
  await page.getByRole("button", { name: /Failures/ }).click();
  const panel = page.locator(".issues-panel");
  const next = panel.getByRole("button", { name: "Next page", exact: true });
  await expect(panel.getByText("First issue")).toBeVisible();
  await next.click();
  await expect(panel.getByText("Last issue")).toBeVisible();
  await expect(next).toBeDisabled();
  await panel.getByRole("button", { name: "First page", exact: true }).click();
  await expect(panel.getByText("First issue")).toBeVisible();
  await expect(next).toBeEnabled();
});

test("independent samples finish recounting when edited in quick succession", async ({ page, api }) => {
  const items = await openTokenReview(page, api);
  const release = holdRoute(api, `POST ${recountPath}`);
  try {
    await items.nth(0).getByLabel("NL").fill("First edit.");
    await expect.poll(() => mutationsFor(api, "POST", recountPath).length).toBe(1);
    await items.nth(1).getByLabel("NL").fill("Second edit.");
    await expect(items.nth(1).getByRole("button", { name: "Recounting..." })).toBeVisible();
    expect(mutationsFor(api, "POST", recountPath)).toHaveLength(1);
  } finally {
    release();
  }
  for (const item of [items.nth(0), items.nth(1)]) {
    await expect(item.getByRole("button", { name: "Apply", exact: true })).toBeEnabled();
  }
  await expect(page.locator(".token-budget-review-panel")).toHaveAttribute("aria-busy", "false");
  expect(mutationsFor(api, "POST", recountPath)).toHaveLength(2);
});

test("review paging preserves saved proposals and protects unsaved drafts after a failed recount", async ({ page, api }) => {
  const template = api.tokenBudgetReviews.items[0];
  api.tokenBudgetReviews.items = Array.from({ length: 51 }, (_, index) => ({
    ...template, sampleId: index + 1, relativeImagePath: `sample-${index + 1}.png`, review: { ...template.review },
  }));
  api.tokenBudgetReviews.targetCount = 100_000;
  const items = await openTokenReview(page, api);
  await expect(items).toHaveCount(50);
  const nl = items.first().getByLabel("NL");
  const apply = items.first().getByRole("button", { name: "Apply", exact: true });
  const next = page.getByRole("button", { name: "Next page", exact: true });
  await nl.fill("Saved proposal.");
  await expect(apply).toBeEnabled();
  await next.click();
  await expect(page.getByText("sample-51.png", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Previous", exact: true }).click();
  await expect(nl).toHaveValue("Saved proposal.");

  failRoute(api, `POST ${recountPath}`, "Counter unavailable");
  await nl.fill("Unsaved draft.");
  expect(await apply.isDisabled()).toBe(true);
  await expect(page.getByRole("alert")).toHaveText("Counter unavailable");
  await expect(apply).toBeDisabled();
  page.once("dialog", (dialog) => dialog.dismiss());
  await next.click();
  await expect(nl).toHaveValue("Unsaved draft.");
  clearRouteFailure(api, `POST ${recountPath}`);
  await items.first().getByRole("button", { name: "Recount", exact: true }).click();
  await expect(apply).toBeEnabled();
});

test("an overflow result without an annotation cannot be applied", async ({ page, api }) => {
  const first = api.tokenBudgetReviews.items[0];
  first.review.version = 2;
  first.proposal = {
    ...first.review, schemaVersion: 1, sampleId: first.sampleId, status: "overflow",
    annotation: null, flatTextSha256: null,
  };
  const items = await openTokenReview(page, api);
  await expect(items.first().getByRole("button", { name: "Apply", exact: true })).toBeDisabled();
});

test("typing a list of multiword tags keeps separators intact until recount", async ({ page, api }) => {
  const items = await openTokenReview(page, api);
  const tags = items.first().getByLabel("tags", { exact: true });
  await tags.fill("");
  await tags.pressSequentially("red fox, ");
  await expect(items.first().getByRole("button", { name: "Apply", exact: true })).toBeEnabled();
  await expect(tags).toHaveValue("red fox, ");
  await tags.pressSequentially("blue sky");
  await expect(items.first().getByRole("button", { name: "Apply", exact: true })).toBeEnabled();
  const requests = mutationsFor(api, "POST", recountPath);
  expect(requests.at(-1)?.body).toMatchObject({ annotation: { tags: ["red fox", "blue sky"] } });
  await expect(tags).toHaveValue("red fox, blue sky");
});

test("a version conflict refreshes only after the other queued edits are durable", async ({ page, api }) => {
  const items = await openTokenReview(page, api);
  api.tokenBudgetReviews.items[0].review.version += 1;
  api.expectedConsoleErrorPatterns.push(/^Failed to load resource: the server responded with a status of 409 /);
  const refreshedVersions: number[] = [];
  await page.route("**/token-budget/reviews?*", async (route) => {
    refreshedVersions.push(api.tokenBudgetReviews.items[1].review.version);
    await route.fallback();
  });
  const release = holdRoute(api, `POST ${recountPath}`);
  try {
    await items.nth(0).getByLabel("NL").fill("Keep my draft.");
    await expect.poll(() => mutationsFor(api, "POST", recountPath).length).toBe(1);
    await items.nth(1).getByLabel("NL").fill("Saved separately.");
  } finally {
    release();
  }
  await expect.poll(() => refreshedVersions.length).toBe(1);
  expect(refreshedVersions).toEqual([2]);
  await expect(items.nth(0).getByLabel("NL")).toHaveValue("Keep my draft.");
  await expect(items.nth(0).getByRole("button", { name: "Apply", exact: true })).toBeDisabled();
  await expect(items.nth(1).getByLabel("NL")).toHaveValue("Saved separately.");
  await expect(items.nth(1).getByRole("button", { name: "Apply", exact: true })).toBeEnabled();
});
