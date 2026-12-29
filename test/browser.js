/**
 *  @file test/browser.js
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief What `main.js` takes from `node:test` and `node:assert`, for a page without them.
 */

export const results = [];

export function test(name, options, body = options) {
    if (options.skip) return;
    try {
        body();
        results.push({ name });
    } catch (error) {
        results.push({ name, error: `${error?.message}\n${error?.stack}` });
    }
}

function show(value) {
    return JSON.stringify(value, (_, inner) =>
        typeof inner === "bigint" ? `${inner}n` : inner,
    );
}

function equal(actual, expected) {
    if (!Object.is(actual, expected))
        throw new Error(`Expected ${show(expected)}, got ${show(actual)}`);
}

export const strict = {
    equal,
    ok: (value) => equal(Boolean(value), true),
    deepEqual: (actual, expected) => equal(show(actual), show(expected)),
    notEqual(actual, unexpected) {
        if (Object.is(actual, unexpected))
            throw new Error(`Expected anything but ${show(unexpected)}`);
    },
    throws(body, expected = Error) {
        try {
            body();
        } catch (error) {
            if (
                expected instanceof RegExp
                    ? expected.test(error.message)
                    : error instanceof expected
            )
                return;
            throw error;
        }
        throw new Error(
            `Expected ${expected.name ?? expected}, but nothing was thrown`,
        );
    },
};
