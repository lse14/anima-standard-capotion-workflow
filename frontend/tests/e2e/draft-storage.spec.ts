import { expect, openApp, test } from "./mockApi";

test("a valid preset replaces an incomplete edit as a unit and keeps the dataset paths", async ({ page, api }) => {
  await openApp(page, { language: "en" });
  await page.locator("#setup-source-dataset").fill("D:\\raw\\a");
  await page.locator("#annotation-preset-name").fill("Validated");
  const save = page.getByRole("button", { name: "Save task preset" });
  await save.click();
  const presets = page.locator("#annotation-preset-select");
  await presets.selectOption("");
  await page.locator("#setup-source-dataset").fill("D:\\raw\\b");
  const token = page.locator(".workflow-rail").getByRole("button", { name: /Token Budget/ });
  await token.click();
  const limit = page.locator("#token-budget-max");
  await expect(limit).toHaveValue("490");
  await limit.fill("0");
  await page.locator(".workflow-rail").getByRole("button", { name: /Dataset and configuration/ }).click();
  await presets.selectOption({ label: "Validated" });
  await expect(page.locator("#setup-source-dataset")).toHaveValue("D:\\raw\\b");
  await token.click();
  await expect(limit).toHaveValue("490");
  expect(api.mutations).toHaveLength(0);
});

test("an invalid edit cannot silently save a preset or claim local storage is unavailable", async ({ page }) => {
  await openApp(page, { language: "en" });
  await page.locator(".workflow-rail").getByRole("button", { name: /Token Budget/ }).click();
  await page.locator("#token-budget-max").fill("0");
  await page.locator(".workflow-rail").getByRole("button", { name: /Dataset and configuration/ }).click();
  await page.locator("#annotation-preset-name").fill("Invalid");
  await page.getByRole("button", { name: "Save task preset" }).click();
  await expect(page.locator("[data-persistence-warning]")).toContainText("Check the draft values");
  await expect(page.getByRole("option", { name: "Invalid", exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "中文", exact: true }).click();
  await expect(page.locator("[data-persistence-warning]")).toContainText("检查草稿");
});

test("saving or deleting a preset preserves another window's changes", async ({ page }) => {
  await openApp(page, { language: "en" });
  const name = page.locator("#annotation-preset-name");
  const save = page.getByRole("button", { name: "Save task preset" });
  await name.fill("One");
  await save.click();
  const addExternal = (id: string) => page.evaluate(label => {
    const key = "anima.ui.annotation-presets.v1";
    const stored = JSON.parse(localStorage.getItem(key)!);
    stored.presets.push({ ...stored.presets[0], name: label, presetId: label });
    localStorage.setItem(key, JSON.stringify(stored));
  }, id);
  await addExternal("External1");
  await name.fill("Two");
  await save.click();
  const saved = () => page.evaluate(() =>
    JSON.parse(localStorage.getItem("anima.ui.annotation-presets.v1")!).presets.map((p: { name: string }) => p.name));
  expect(await saved()).toEqual(["One", "External1", "Two"]);
  await addExternal("External2");
  page.once("dialog", dialog => dialog.accept());
  await page.getByRole("button", { name: "Delete task preset" }).click();
  expect(await saved()).toEqual(["One", "External1", "External2"]);
});

test("an idle window must not overwrite a newer draft when closed", async ({ page }) => {
  await openApp(page, { language: "en" });
  await page.locator("#setup-source-dataset").fill("D:\\old");
  await expect.poll(() => page.evaluate(() =>
    JSON.parse(localStorage.getItem("anima.ui.draft.v1") ?? "{}").draft?.sourceRoot)).toBe("D:\\old");
  const source = await page.evaluate(() => {
    const key = "anima.ui.draft.v1";
    const stored = JSON.parse(localStorage.getItem(key)!);
    stored.draft.sourceRoot = "D:\\newer";
    localStorage.setItem(key, JSON.stringify(stored));
    window.dispatchEvent(new Event("beforeunload"));
    return JSON.parse(localStorage.getItem(key)!).draft.sourceRoot;
  });
  expect(source).toBe("D:\\newer");
});
