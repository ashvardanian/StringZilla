/**
 *  @file javascript/stage-prebuild.cjs
 *  @author Ash Vardanian
 *  @date September 29, 2026
 *  @brief Copies the addon `cmake-js` produced to where the loaders find it.
 *
 *  `prebuilds/<platform>-<arch>/node.napi.node` is where `node-gyp-build` resolves it, and in a
 *  checkout the `@stringzilla/<platform>-<arch>` package the release publishes gets a copy too.
 *  A `.cjs`, since the package's `"type": "module"` would read a `.js` as an ES module.
 *  Usage: `node javascript/stage-prebuild.cjs [build directory] [arch]`.
 */
const { execFileSync } = require("child_process");
const fs = require("fs");
const path = require("path");

const [, , buildDirectory = "build_node", architecture = process.arch] = process.argv;
const source = path.join(buildDirectory, "Release", "stringzilla.node");
const platform = `${process.platform}-${architecture}`;
const targets = [path.join("prebuilds", platform, "node.napi.node")];
const platformPackage = path.join("javascript", `@stringzilla-${platform}`);
if (fs.existsSync(platformPackage)) targets.push(path.join(platformPackage, "stringzilla.node"));

/** The OpenMP runtime the Linux addon loads from beside itself, as no base system carries it. */
const cache = path.join(buildDirectory, "CMakeCache.txt");
const runtime =
    process.platform === "linux" && fs.existsSync(cache)
        ? (fs.readFileSync(cache, "utf8").match(/^OpenMP_(?:omp|gomp)_LIBRARY:FILEPATH=(.+\.so)$/m) || [])[1]
        : undefined;

for (const target of targets) {
    fs.mkdirSync(path.dirname(target), { recursive: true });
    fs.copyFileSync(source, target);
    console.log(`staged ${source} -> ${target}`);
    if (runtime) {
        const resolved = fs.realpathSync(runtime);
        // Copied under the soname the addon links, like `libgomp.so.1` for `libgomp.so.1.0.0`.
        const [soname] = path.basename(resolved).match(/^.+?\.so(\.\d+)?/);
        const copy = path.join(path.dirname(target), soname);
        fs.copyFileSync(resolved, copy);
        console.log(`staged ${resolved} -> ${copy}`);
        execFileSync("patchelf", ["--set-rpath", "$ORIGIN", target]);
    }
}
