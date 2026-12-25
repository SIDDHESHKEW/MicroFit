import { execFileSync } from "node:child_process";
import assert from "node:assert/strict";
import { chromium } from "playwright-core";
const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM || "/usr/bin/chromium",
  args: ["--no-sandbox"],
});
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 990 },
  });
  const errors = [];
  page.on("pageerror", (e) => {
    console.error(e.message);
    errors.push(e.message);
  });
  const base = new URL(process.env.MICROFIT_URL || "http://127.0.0.1:8765");
  assert(
    ["localhost", "127.0.0.1"].includes(base.hostname),
    "Test only a local server",
  );
  page.setDefaultTimeout(120000);
  page.setDefaultNavigationTimeout(90000);
  const external = [];
  await page.route("**/*", (route) => {
    const url = new URL(route.request().url());
    if (url.origin === base.origin || ["data:", "blob:"].includes(url.protocol))
      return route.continue();
    external.push(url.origin);
    return route.abort();
  });
  async function responsive() {
    for (const width of [1440, 768, 390]) {
      await page.setViewportSize({ width, height: 900 });
      assert(
        await page.evaluate(
          () => document.documentElement.scrollWidth <= innerWidth,
        ),
        "Overflow at " + width,
      );
    }
    await page.setViewportSize({ width: 1440, height: 990 });
  }
  await page.goto(base.href);
  const text = (s) => page.getByText(s, { exact: true }).first();
  const click = (s) => text(s).click();
  const btn = (s) => page.getByRole("button", { name: s, exact: true });
  await page.locator(".plot").waitFor();
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: "/tmp/dashboard.png" });
  await responsive();
  await click("Accounted");
  await btn("Playback").click();
  await page.waitForFunction(
    () => Number(document.querySelector("[type=range]").value) > 1,
  );
  await btn("Playback").click();
  await btn("Original").click();
  await page.locator(".canvas g").nth(2).click();
  await page.getByTitle("Zoom in").click();
  await btn("Change theme").click();
  await click("Benchmark lab");
  await click("Performance First");
  await page.locator("tbody tr").nth(4).waitFor();
  assert.equal(await page.locator("tbody tr").count(), 5);
  await responsive();
  await click("Workspace");
  for (const id of await page
    .locator("#model option")
    .evaluateAll((list) => list.map((x) => x.value))) {
    await page.selectOption("#model", id);
    await page.locator(".diagram").waitFor();
    if (id !== "branches") await page.locator(".verified").waitFor();
  }
  await click("Run optimisation");
  await click("Cancel");
  await text("Cancelled").waitFor();
  const upload = page.locator("input[type=file]");
  await upload.setInputFiles({
    name: "bad.onnx",
    mimeType: "application/octet-stream",
    buffer: Buffer.from("garbage"),
  });
  await page.getByRole("alert").waitFor();
  await text("Invalid ONNX file. Could not decode the model.").waitFor();
  const unsupported = execFileSync(process.env.PYTHON || "python", [
    "-c",
    "import sys;sys.path.insert(0,'..');from tests.fixtures.models import make,node;sys.stdout.buffer.write(make([node('Sin',['x'],['y'])]).SerializeToString())",
  ]);
  await upload.setInputFiles({
    name: "unsupported.onnx",
    mimeType: "application/octet-stream",
    buffer: unsupported,
  });
  await page
    .getByRole("alert")
    .filter({ hasText: "Unsupported operator" })
    .waitFor();
  await upload.setInputFiles("../tests/fixtures/branches.onnx");
  await text("Static inspection passed").waitFor();
  await page.getByLabel("Units").selectOption("1");
  await page.fill("#amount", "200");
  await click("Simulate original order");
  await text("Simulation JSON").waitFor();
  assert.match(await page.locator(".simulation").innerText(), /260 B/);
  await click("Run optimisation");
  await page.locator(".verified").waitFor({ timeout: 200000 });
  assert.match(await page.locator(".metrics").innerText(), /72 B/);
  assert.match(await page.locator(".metrics").innerText(), /132 B/);
  await click("Export");
  const download = page.waitForEvent("download");
  await click("Execution plan");
  const file = await download;
  const plan = JSON.parse(
    await (
      await import("node:fs/promises")
    ).readFile(await file.path(), "utf8"),
  );
  assert.equal(plan.budget_bytes, 200);
  assert.equal(plan.fits_estimate, true);
  await page.setViewportSize({ width: 390, height: 830 });
  await page.screenshot({ path: "/tmp/mobile.png", fullPage: true });
  assert(
    await page.evaluate(() => document.documentElement.scrollWidth <= 390),
  );
  await click("Live demo");
  await text("Static inspection passed").waitFor();
  assert.equal(await page.locator("#model option").count(), 5);
  await page.getByLabel("Units").selectOption("1048576");
  await page.fill("#amount", "10");
  await page.locator(".choice").filter({ hasText: "Memory First" }).click();
  await click("Inspect graph");
  await page.locator(".canvas g").first().click();
  await responsive();
  await click("Run optimisation");
  await text("Download report").waitFor({ timeout: 400000 });
  await responsive();
  const full = page.waitForEvent("download");
  await click("Download report");
  const report = JSON.parse(
    await (
      await import("node:fs/promises")
    ).readFile(await (await full).path(), "utf8"),
  );
  assert.equal(report.source, "live");
  assert(report.verified && report.plan.profile === "memory-first");
  for (const run of Object.values(report.runs)) {
    assert(run.passed);
    assert.equal(
      Math.max(...run.trace.map((e) => e.activation_bytes)),
      run.peak_activation_bytes,
    );
    assert.deepEqual(
      run.trace.slice(1, -1).map((e) => e.operation_id),
      run.order,
    );
  }
  console.log(
    "Pretrained demo",
    report.sha256,
    report.runs.original.peak_activation_bytes,
    report.runs.optimized.peak_activation_bytes,
  );
  assert.deepEqual(external, []);
  assert.deepEqual(errors, []);
  console.log("Dashboard smoke passed", plan);
} finally {
  await browser.close();
}
