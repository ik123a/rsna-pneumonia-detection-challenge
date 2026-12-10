// Run against a local, dataset-free dashboard. No training or external requests.
const assert = require("node:assert/strict");
const { chromium } = require("playwright-core");

const origin = process.env.DASHBOARD_ORIGIN || "http://127.0.0.1:8000";
const png = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAMAAAACCAIAAAASFvFNAAAAFUlEQVR4nGPUCKhgYGBgYGBgYoABABDMAPTRO+Z7AAAAAElFTkSuQmCC",
  "base64",
);

async function main() {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE || undefined,
    headless: true,
  });
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.route("**/*", async (route) => {
      const url = route.request().url();
      if (url.startsWith(origin + "/")) return route.continue();
      if (url === "https://cdn.jsdelivr.net/npm/chart.js") {
        return route.fulfill({
          contentType: "text/javascript",
          body: "window.Chart = class { constructor(_context, config) { this.data = config.data } update() {} };",
        });
      }
      return route.abort();
    });

    const response = await page.goto(origin, { waitUntil: "domcontentloaded" });
    assert.equal(response.status(), 200);
    await page.waitForFunction(() => document.querySelector("#backend-status-text").innerText === "Online");
    for (const tab of ["training", "evaluation", "inference"]) {
      await page.locator(`[data-tab="${tab}"]`).click();
      await page.locator(`#${tab}-tab.active`).waitFor({ state: "visible" });
    }

    const messages = [];
    page.on("dialog", async (dialog) => {
      messages.push(dialog.message());
      await dialog.accept();
    });
    const failed = page.waitForResponse((res) => res.url().endsWith("/api/predict"));
    await page.locator("#file-input").setInputFiles({ name: "synthetic.png", mimeType: "image/png", buffer: png });
    assert.equal((await failed).status(), 503);
    await page.locator("#inference-loader").waitFor({ state: "hidden" });
    assert.match(messages[0], /trained RSNA checkpoint/);

    await page.locator('[data-tab="browser"]').click();
    await page.getByText("No cases found.", { exact: true }).waitFor({ state: "visible" });
    assert.deepEqual(errors, []);
    console.log("PASS: four dashboard panels, clean startup, and graceful missing-checkpoint/empty-sample UI.");
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
