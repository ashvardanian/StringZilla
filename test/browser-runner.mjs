/**
 *  @file test/browser-runner.mjs
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief Runs `main.js` in Playwright's browsers over the bundled WASM entries.
 */

import { test, expect } from "@playwright/test";

async function runSuite(page, runtime) {
    await page.goto(`/test/browser.html?runtime=${runtime}`);
    await page.waitForFunction(() => window.testResults);
    return page.evaluate(() => window.testResults);
}

// The module without SIMD runs everywhere too, though no current browser would pick it
for (const runtime of ["wasm", "wasm32-serial"])
    test(`Suite over ${runtime}`, async ({ page }) => {
        const results = await runSuite(page, runtime);
        expect(results.filter(({ error }) => error)).toEqual([]);
        expect(results.length).toBeGreaterThan(20);
    });

test("Suite over wasm-extended", async ({ page }) => {
    // Shared memory exists only in a cross-origin isolated page
    await page.route("**/*", async (route) => {
        const response = await route.fetch();
        const headers = {
            ...response.headers(),
            "cross-origin-opener-policy": "same-origin",
            "cross-origin-embedder-policy": "require-corp",
        };
        await route.fulfill({ response, headers });
    });
    const results = await runSuite(page, "wasm-extended");
    expect(results.filter(({ error }) => error)).toEqual([]);
    expect(results.length).toBeGreaterThan(20);
});

test("Extended entry refuses a page that is not isolated", async ({ page }) => {
    const [{ name, error }] = await runSuite(page, "wasm-extended");
    expect(name).toBe("Load");
    expect(error).toContain("cross-origin isolated");
});
