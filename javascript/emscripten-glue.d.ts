/**
 *  @file javascript/emscripten-glue.d.ts
 *  @author Ash Vardanian
 *  @date December 29, 2026
 *  @brief Types for the Emscripten glue modules the WASM entries load by package subpath.
 */

declare module "stringzilla/wasm32-*" {
    const factory: () => Promise<any>;
    export default factory;
}

declare module "stringzilla/wasm64-*" {
    const factory: () => Promise<any>;
    export default factory;
}
