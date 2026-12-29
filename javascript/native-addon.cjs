/**
 *  @file javascript/native-addon.cjs
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief Loads the native addon for the ES module and CommonJS builds alike.
 *
 *  A CommonJS file in both builds, as only CommonJS reaches `__dirname` and `require` in every
 *  runtime, and an ES module may import it.
 */
const { join } = require("node:path");

function loadNativeAddon() {
    // A locally built addon only exists in development checkouts and must win over the
    // prebuilt platform package, so fresh native code is what gets exercised by tests.
    try {
        return require("node-gyp-build")(join(__dirname, "..", "..", ".."));
    } catch {}
    try {
        return require(`@stringzilla/${process.platform}-${process.arch}`);
    } catch (cause) {
        throw new Error(
            "StringZilla native addon not found. Install `stringzilla` on a supported platform, build it from source with a C toolchain, or import `stringzilla/wasm` instead.",
            { cause },
        );
    }
}

module.exports = loadNativeAddon();
