/**
 *  @file test/playwright.config.ts
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief Playwright configuration for the browser tests.
 */

import { defineConfig } from "@playwright/test";

export default defineConfig({
    testDir: ".",
    testMatch: "browser-runner.mjs",
    timeout: 120000,
    reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
    use: { baseURL: "http://localhost:8890" },
    projects: [
        { name: "chromium", use: { browserName: "chromium" } },
        { name: "webkit", use: { browserName: "webkit" } },
    ],
    webServer: {
        command: "npx http-server .. -p 8890 -c-1 --silent",
        port: 8890,
    },
});
