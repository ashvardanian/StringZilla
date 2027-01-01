# StringZilla's own checks, behind the settings the shared checks read.
#
# The library is C, CUDA tiers included: every include/stringzilla `.cuh` is C with `extern "C"` linkage.

settings(
    shared_sha256 = "33bd7c1c6f4ba73ff55b495082fa5bc410781c7971e5c98e4d738731d7632e23",
    project_name = "StringZilla",
    project_namespace = "ashvardanian::stringzilla",
    project_include_prefix = "stringzilla",
    sibling_projects = ["numkong", "usearch", "forkunion", "smashtable", "ucall", "ustore", "uform"],
    abbreviations_refused = ["hi", "lo", "bot", "acc", "accum", "tmp", "temp", "res", "bcast", "ext", "idx", "cnt", "buf", "len", "str", "val", "obj", "elem", "iter"],
    # Words a member access may repeat beyond the shared idioms, such as a symmetric link `rival->rival`.
    self_repeat_words_kept = [],
    # Words no library C or C++ name carries as a whole snake_case word; the Vocabulary table in CONTRIBUTING.md
    # names the word that replaces each.
    identifier_words_refused = [],
    # Hand-over words no name carries in any language, split at camelCase too: say who owns a thing and until when.
    ownership_words_refused = [],
    # Names no library record member carries, trailing underscore stripped: say what it holds and when.
    member_names_refused = [],
    # Names the word lists above let pass: spellings of the languages and libraries called, qualified as `fu::pool_t`
    # or ending in `*` for a prefix.
    identifier_words_exempt = [],
    # Retired spellings an SDK still declares because an interface of its language demands the name, as `IndexOf`
    # would be for a C# `IList<T>`; the Shared Vocabulary part of CONTRIBUTING.md names the word for every other.
    sdk_interface_names = [],
    # Patterns that start the names of the third-party APIs the code calls: no vocabulary check judges such a name, nor
    # a member of a value declared with its type.
    third_party_identifier_prefixes = ["vec_", "c_str", "Py_"],
    rustfmt_command = "cargo +stable fmt",
    std_collections_baseline_paths = [],
    # Uppercase non-cache CMake names this project publishes, and the third-party and toolchain inputs it sets.
    cmake_published_variables = [],
    cmake_third_party_variables = ["BUILD_TYPE", "ARMV7_QEMU_CPU", "LOONGARCH_QEMU_CPU", "PPC_QEMU_CPU", "EMSCRIPTEN_SYSTEM_PROCESSOR"],
    codegen_macro_prefix = "",
    # Its macro prefix, the headers that alone read the operating-system predefines, and the predefines beyond
    # the operating systems that its identity also answers.
    macro_prefix = "STRINGZILLA",
    include_root = "include/stringzilla",
    identity_headers = ["c/stringzilla/types.h"],
    platform_predefines_refused = [],
    # The helpers that replace `std::min` and `std::max`, which spell no name `<windows.h>` takes as a macro.
    minmax_helpers = "min_of or max_of from types.hpp",
    # The C helper that steps an address forward by bytes, beside its `const_` twin.
    project_advance_bytes = "sz_advance_bytes_",
    # The one header whose helpers may call the device bit intrinsics, empty where the project has no device code.
    device_bit_helpers_path = "include/stringzilla/types.cuh",
    # The libraries this one builds on, as an alternation of their macro prefixes, whose `_ARCH_` flags and GPU
    # generation targets belong to their own builds.
    library_macro_prefixes = [],
    # What a rejected owning container or string gives way to here.
    owning_replacements = "the caller's buffer or allocator",
    # The short namespace alias a harness may declare, beside the full namespace and the include prefix.
    project_namespace_alias = "sz",
    # The test files that are harness and own stdout, as shell patterns.
    stdout_harness_paths = ["test/harness.*", "test/main.*", "test/main_*.*"],
    # The CUDA and HIP headers written in C, where neither `sqrtf` nor `std::sqrt` exists to choose.
    math_spellings_exempt = ["include/stringzilla/*.cuh"],
    # The directories whose C and C++ sources the three gates and the nesting limit judge.
    gated_source_directories = ["include", "src", "cpp"],
    # The `::types` container headers, as shell patterns, which link nothing but the C ABI; empty without containers.
    types_header_paths = ["include/stringzilla/*.hpp", "include/stringzilla/small_string.h"],
    # Test and bench units waived to include a private header or source, each explained under CONTRIBUTING's
    # "Private Surface Waivers"; adding one is a decision for review, so it lands with the include it waives.
    private_surface_tests = ["test/cross.hpp", "test/parallel.cpp", "bench/cross.hpp"],
    # The Python test files that are scaffolding, the only ones that may skip from inside a function.
    python_test_scaffolding_paths = ["test/conftest.py", "test/base.py", "test/utf8_helpers.py"],
    # The GPU vendors whose `<PREFIX>_ARCH_<VENDOR>_` switches one unit may carry together, empty without GPU code.
    gpu_vendor_switches = ["CUDA", "ROCM", "METAL"],

    # Generations a kernel name ends in, `serial` among them, that no registration mixes with a `_best` export.
    generation_suffixes = ["serial", "westmere", "goldmont", "haswell", "skylake", "icelake", "neon", "neonaes", "neonsha", "sve", "sve2", "sve2aes", "rvv", "rvvcrypto", "v128", "v128relaxed", "powervsx", "loongsonasx", "cuda", "ampere", "hopper", "blackwell", "rocm", "cdna3", "cdna4", "cdna5", "metal"],
    # The files a `Release: vX.Y.Z` commit must carry the version in, checked site by site by commit-msg.
    release_sites = [
        {"kind": "equals", "path": "VERSION", "text": "{version}"},
        {"kind": "line", "path": "Cargo.toml", "text": "version = \"{version}\""},
        {"kind": "stamped", "path": "pixi.toml", "text": "version = \"{version}\"", "prefix": "version = \""},
        {"kind": "stamped", "path": "mojo/pixi.toml", "text": "version = \"{version}\"", "prefix": "version = \""},
        {"kind": "line", "path": "mojo/stringzilla/library.mojo", "text": "comptime BINDING_MAJOR = {major}"},
        {"kind": "contains", "path": "mojo/README.md", "text": "tag = \"v{version}\""},
        {"kind": "after", "path": "Cargo.lock", "anchor": "name = \"stringzilla\"", "text": "version = \"{version}\""},
        {"kind": "line", "path": "package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "contains", "path": "package.json", "text": "\"@stringzilla/darwin-arm64\": \"{version}\"", "label": "package.json:@stringzilla/darwin-arm64"},
        {"kind": "line", "path": "javascript/@stringzilla-darwin-arm64/package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "contains", "path": "package.json", "text": "\"@stringzilla/darwin-x64\": \"{version}\"", "label": "package.json:@stringzilla/darwin-x64"},
        {"kind": "line", "path": "javascript/@stringzilla-darwin-x64/package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "contains", "path": "package.json", "text": "\"@stringzilla/linux-arm64\": \"{version}\"", "label": "package.json:@stringzilla/linux-arm64"},
        {"kind": "line", "path": "javascript/@stringzilla-linux-arm64/package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "contains", "path": "package.json", "text": "\"@stringzilla/linux-x64\": \"{version}\"", "label": "package.json:@stringzilla/linux-x64"},
        {"kind": "line", "path": "javascript/@stringzilla-linux-x64/package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "contains", "path": "package.json", "text": "\"@stringzilla/win32-arm64\": \"{version}\"", "label": "package.json:@stringzilla/win32-arm64"},
        {"kind": "line", "path": "javascript/@stringzilla-win32-arm64/package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "contains", "path": "package.json", "text": "\"@stringzilla/win32-x64\": \"{version}\"", "label": "package.json:@stringzilla/win32-x64"},
        {"kind": "line", "path": "javascript/@stringzilla-win32-x64/package.json", "text": "  \"version\": \"{version}\","},
        {"kind": "line", "path": "StringZilla.csproj", "text": "    <Version>{version}</Version>"},
        {"kind": "line", "path": "c/stringzilla/types.h", "text": "#define STRINGZILLA_VERSION_MAJOR {major}", "label": "c/stringzilla/types.h:MAJOR"},
        {"kind": "line", "path": "c/stringzilla/types.h", "text": "#define STRINGZILLA_VERSION_MINOR {minor}", "label": "c/stringzilla/types.h:MINOR"},
        {"kind": "line", "path": "c/stringzilla/types.h", "text": "#define STRINGZILLA_VERSION_PATCH {patch}", "label": "c/stringzilla/types.h:PATCH"},
        {"kind": "contains", "path": "Package.swift", "text": "/releases/download/v{version}\""},
        {"kind": "count", "path": "Package.swift", "pattern": "^let checksum = \"[0-9a-f]{64}\"$", "exclude": "\"0{64}\"", "count": 1, "label": "Package.swift:checksum"},
    ],
    # Paths no check judges: the selftest carries one violation per check by design.
    judging_exempt = [".githooks/selftest", ".githooks/*.star"],
)

# region StringZilla Rules

def _hit_texts(c, keys, scope = "file"):
    """Each line the keys hit, once, mapped to its text in the check's view."""
    return {hit.line: hit.text for hit in c.hits(keys, scope = scope)}

def _base_name(path):
    return path.split("/")[-1]

def _guarded_source(path, body):
    """An `example()` source: a Haswell tier, or a CUDA header defining kernels, inside its shape's guards unless it opens its own."""
    guards = []
    if re.match("include/stringzilla/.+/haswell\\.h$", path):
        guards = ["STRINGZILLA_ARCH_X8664_", "STRINGZILLA_ARCH_X8664_HASWELL_", "STRINGZILLA_TARGET_HASWELL"]
    elif path == "include/stringzilla/probe.cuh" and "__global__" in body:
        guards = ["STRINGZILLA_ARCH_CUDA_", "STRINGZILLA_TARGET_CUDA"]
    if guards and not re.search("(^|\n)#if STRINGZILLA_(ARCH|TARGET)_", body):
        body = ("".join(["#if %s\n" % guard for guard in guards]) + "\n" + body.rstrip("\n") + "\n\n" +
                "".join(["#endif // %s\n" % guard for guard in reversed(guards)]))
    return source_file(path, body)

def _capability_architectures(t):
    """Every capability c/stringzilla/types.h detects, mapped to the architecture its target's force-off clause names.

    Read from the proposed copy, else the one beside the hooks, as fixtures have none.
    """
    text = t.read("proposed", "c/stringzilla/types.h")
    if text == None:
        text = t.read("hooks", "c/stringzilla/types.h") or ""
    architectures = {}
    for line in text.split("\n"):
        found = re.search(r"STRINGZILLA_TARGET_[A-Z0-9]+ && !\(?STRINGZILLA_ARCH_[A-Z0-9]+_", line)
        if found:
            names = re.split(r" && !\(?STRINGZILLA_ARCH_", found.group(0)[19:-1])
            architectures[names[0].lower()] = names[1] if len(names) > 1 else ""
    return architectures

fact("capability_architectures", _capability_architectures)

def _directive_condition(text):
    text = re.sub(r"^\s*#\s*[a-z]+\s*", "", text, 1)
    return re.sub(r" $", "", re.sub(r"\s+", " ", text), 1)

check("iterator_address_not_laundered", paths = C_SOURCES, patterns = {"laundered": r"&\*"},
      message = "{path} takes &* of an iterator; use .data(), std::to_address or a raw pointer:")
example(rejects = "iterator_address_not_laundered", path = "include/stringzilla/probe.hpp", text = source_file("include/stringzilla/probe.hpp", r"""inline char const *probe(std::string_view text) { return &*text.begin(); }
"""))
example(accepts = "iterator_address_not_laundered", path = "include/stringzilla/probe.hpp", text = source_file("include/stringzilla/probe.hpp", r"""inline char const *probe(std::string_view text) { return text.data(); }
"""))

check("pointer_not_cast_through_integer", paths = C_SOURCES,
      patterns = {"integer": r"\(\s*(sz_size_t|sz_u64_t|uintptr_t|size_t|unsigned long|long)\s*\)\s*[A-Za-z_]",
                  "pointer": r"\)\s*\(\s*(void|[A-Za-z_][A-Za-z_0-9]*)\s*\*"},
      message = "{path} casts a pointer through an integer; cast to the pointer type you mean, once:")
example(rejects = "pointer_not_cast_through_integer", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""static char *probe(char const *text) { return (char *)(void *)(sz_size_t)text; }
"""))
example(accepts = "pointer_not_cast_through_integer", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""static char *probe(char const *text) { return (char *)text; }
"""))

def _call_result_not_indexed(c):
    chains = []
    for text in _hit_texts(c, "indexed", "added").values():
        text = re.sub(r'"(\\.|[^"\\])*"', '""', text)
        if re.search(r"\)\[", text) and not re.search(r"\(&[A-Za-z_][A-Za-z0-9_]*\)\[", text):
            chains.append("+" + text)
    if not chains:
        return []
    return [c.deny(chains, "%s indexes through a call or a cast; index the owning container, or bind a named local:" % c.path())]

check("call_result_not_indexed", _call_result_not_indexed, paths = C_SOURCES, patterns = {"indexed": r"\)\["})
example(rejects = "call_result_not_indexed", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""char probe(owner_t const &owner) { return owner.view()[0]; }
"""))
example(accepts = "call_result_not_indexed", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""char probe(char const (&letters)[4]) { return letters[0]; }
"""))
example(accepts = "call_result_not_indexed", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""char const *probe() { return "/store/text()[5]"; }
"""))

check("binding_call_subscript", paths = BINDING_SOURCES + ["*.md"], exclude = ["test/*", "*test.*", "*_test.go", "python/*.c"], view = "raw",
      patterns = {"chained": r"[A-Za-z0-9_>\]]\(([^()]|\([^()]*\))*\)(\?|\.unwrap\(\))?\[($|[^\]^u]|u[^n])"},
      message = "{path} subscripts a call result; add an accessor taking the position, like strings[index],\n" +
                "            or name the result first:")
example(rejects = "binding_call_subscript", path = "python/probe.py",
        text = source_file("python/probe.py", "\ndef _first(strings):\n    return strings.split(\"#\")[0]\n"))
example(accepts = "binding_call_subscript", path = "python/probe.py",
        text = source_file("python/probe.py", "\ndef _first(strings):\n    first, *_ = strings.split(\"#\")\n    return first, strings[0]\n"))
example(accepts = "binding_call_subscript", path = "README.md",
        text = source_file("README.md", "[Tapes](python/README.md)[^1] read one string as `strings[0]`.\n"))

check("call_value_unwrap", paths = C_SOURCES, patterns = {"unwrap": r"\)\.value\b([^(]|$)"},
      message = "{path} unwraps a call result with .value; bind it as auto [value, status] = call(...),\n" +
                "            and check the status:")
example(rejects = "call_value_unwrap", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""inline int probe(text_t text) { return parse(text).value; }
"""))
example(accepts = "call_value_unwrap", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""inline int probe(text_t text) { auto [value, status] = parse(text); static_assert(std::is_same_v<int, int> && std::is_integral<int>::value, "The parsed value stays an int, so callers read it as one"); return value; }
"""))

check("expected_local_binding", paths = C_SOURCES, unless = ["statement"],
      patterns = {"binding": r"^\s*([A-Za-z_]+::)?expected<[^()]*>(\s+const)?\s+[A-Za-z_][A-Za-z0-9_]*\s*(=|\{)\s*[A-Za-z_]",
                  "statement": r"^\s*(return|using|typedef|template)\b"},
      message = "{path} declares an expected<…> local; bind it as auto [value, status] = call(...):")
example(rejects = "expected_local_binding", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""    util::expected<matrix_t> made = matrix_t::make(2, 3);
"""))
example(rejects = "expected_local_binding", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""    expected<refine_report_t> const healed = heal_(shard_plans_);
"""))
example(rejects = "expected_local_binding", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""    sz::expected<text_t> joined {text_t::make("a")};
"""))
example(accepts = "expected_local_binding", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""    auto [matrix, status] = matrix_t::make(2, 3);
"""))
example(accepts = "expected_local_binding", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""expected<index_t> make(config_t const &config) noexcept;
"""))
example(accepts = "expected_local_binding", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""    expected<cursor_t> cursor_init(std::span<key_t const> starts = {}) const noexcept;
"""))
example(accepts = "expected_local_binding", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""    expected<index_t> built {};
    expected<index_t> assigned = {};
"""))
example(accepts = "expected_local_binding", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""    expected<response_t> response {{}, status_t {status_code_t::would_block_k}};
"""))

check("libc_absent_from_library", unless = ["wrapped"],
      paths = ["c/stringzilla/*.h", "include/stringzilla/*.h", "include/stringzilla/*.cuh", "include/stringzilla/*/*.h",
               "include/stringzilla/*/*.cuh"],
      exclude = ["c/stringzilla/types.h"],
      patterns = {"libc": r"\b(memcmp|strlen|strcpy|strncpy|strcat|strcmp|strncmp|strchr|strrchr|strstr|strcasecmp|strncasecmp)\b",
                  "wrapped": r"__builtin_|sz_(equal|order|hash)|alloc(ator)?->"},
      message = "{path} calls a LibC string function; use sz_equal, sz_order or the find family, or stage through\n" +
                "            a sz_u(128|256|512)_vec_t union's .u8s[] buffer:")
example(rejects = "libc_absent_from_library", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""static int probe(char const *first, char const *second, sz_size_t length) { return memcmp(first, second, length); }
"""))
example(accepts = "libc_absent_from_library", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""/** Fills like memset, without LibC. */
static void probe(char *target, sz_size_t length) { sz_fill(target, length, 0); }
"""))

check("iostreams_absent", paths = C_SOURCES, exclude = ["test/string.cpp"],
      patterns = {"stream": r"#include\s*<(iostream|fstream|sstream)>|std::(cout|cerr|cin|ifstream|ofstream|fstream|stringstream|ostringstream|istringstream|endl)([^A-Za-z0-9_]|$)"},
      message = "{path} uses iostreams; use std::fopen, std::fread, std::fwrite or std::snprintf from <cstdio>:")
example(rejects = "iostreams_absent", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#include <iostream>
"""))
example(accepts = "iostreams_absent", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#include <cstdio>
"""))
example(accepts = "iostreams_absent", path = "test/string.cpp", text = source_file("test/string.cpp", r"""#include <sstream>
"""))

def _bit_scans_per_isa(c):
    base = _base_name(c.path())
    if base in ["westmere.h", "goldmont.h", "haswell.h", "skylake.h", "icelake.h", "neon.h"]:
        scans = c.hit_lines(["wrapper", "builtin"])
    elif base in ["sve.h", "sve2.h"]:
        scans = c.hit_lines("wrapper")
    else:
        return []
    scans = [number for number in scans if c.is_added(number)]
    if not scans:
        return []
    return [c.deny(scans, "%s bit-scans through a portable wrapper; x86 calls _tzcnt_u32, _lzcnt_u32 or\n" % c.path() +
                          "            _mm_popcnt_u32, SVE2 calls __clz or __builtin_popcount, NEON calls sz_u32_ctz_neon_ and kin:")]

check("bit_scans_per_isa", _bit_scans_per_isa,
      paths = ["include/stringzilla/*/*.h", "c/stringzilla/types.h"],
      exclude = ["include/stringzilla/*/serial.h", "include/stringzilla/*/tables.h"],
      patterns = {"wrapper": r"sz_u(32|64)_(ctz|clz|popcount)\(", "builtin": "__builtin_(ctz|clz|popcount)"})
example(rejects = "bit_scans_per_isa", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""static int probe(sz_u32_t mask_u32) { return __builtin_ctz(mask_u32); }
"""))
example(accepts = "bit_scans_per_isa", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""static int probe(sz_u32_t mask_u32) { return _tzcnt_u32(mask_u32); }
"""))

def _bit_masks_use_helpers(c):
    masks = c.hit_lines(["mask", "serial"] if _base_name(c.path()) in ["skylake.h", "icelake.h"] else "mask")
    masks = [number for number in masks if c.is_added(number)]
    if not masks:
        return []
    return [c.deny(masks, "%s builds a bit mask by hand; call sz_u64_mask_until_serial_, or in Skylake and Ice Lake\n" % c.path() +
                          "            tiers sz_u64_mask_until_ and sz_u64_clamp_mask_until_:")]

check("bit_masks_use_helpers", _bit_masks_use_helpers, paths = ["include/stringzilla/*/*.h"],
      patterns = {"mask": r"\(\(sz_u(32|64)_t\)1 << [^()]+\) - 1|~\(sz_u(32|64)_t\)0 *(<<|>>)|~0ull *(<<|>>)|>> \(6[34] - ",
                  "serial": r"sz_u64_mask_until_serial_\("})
example(rejects = "bit_masks_use_helpers", path = "include/stringzilla/probe/serial.h", text = source_file("include/stringzilla/probe/serial.h", r"""static sz_u64_t probe(sz_size_t count) { return ((sz_u64_t)1 << count) - 1; }
"""))
example(rejects = "bit_masks_use_helpers", path = "include/stringzilla/probe/icelake.h", text = source_file("include/stringzilla/probe/icelake.h", r"""#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_ICELAKE_
static sz_u64_t probe(sz_size_t count) { return sz_u64_mask_until_serial_(count); }
#endif // STRINGZILLA_ARCH_X8664_ICELAKE_
#endif // STRINGZILLA_ARCH_X8664_
"""))
example(accepts = "bit_masks_use_helpers", path = "include/stringzilla/probe/serial.h", text = source_file("include/stringzilla/probe/serial.h", r"""/** The low bits, which <tt>((sz_u64_t)1 << count) - 1</tt> would spell without the guard at 64. */
static sz_u64_t probe(sz_size_t count) { return sz_u64_mask_until_serial_(count); }
"""))

REGISTER_RAW_TYPES = r"(__m128i|__m256i|__m512i|__mmask(8|16|32|64)|uint8x16_t|v128_t|sv(uint|int|float)(8|16|32|64)_t|svbool_t|v(uint|int|float)(8|16|32|64)m[1248]_t|vbool[0-9]+_t|__vector_uchar|__vector_uint|__vector_ulonglong)"

def _register_names_carry_dtype_and_width(c):
    misnamed = []
    code = c.lines(view = "code")
    for index in [number - 1 for number in _hit_texts(c, "register", "added")]:
        if c.has("exempt", index + 1):
            continue
        line = code[index].replace("__vector unsigned char", "__vector_uchar")
        line = line.replace("__vector unsigned int", "__vector_uint").replace("__vector unsigned long long", "__vector_ulonglong")
        tokens = re.split(r"\s+", line)
        for position in range(len(tokens)):
            token = tokens[position]
            is_raw = re.fullmatch(REGISTER_RAW_TYPES, token) != None
            is_union = re.fullmatch(r"sz_u(16|32|64|128|256|512)_vec_t", token) != None
            if not is_raw and not is_union:
                continue
            name = tokens[position + 1] if position + 1 < len(tokens) else ""
            if re.fullmatch(r"const,?", name):
                name = tokens[position + 2] if position + 2 < len(tokens) else ""
            if name == "" or "(" in name:
                continue
            name = re.sub(r"[=;,)*\[].*", "", re.sub(r"^\*+", "", name, 1), 1)
            if name == "" or re.search(r"[^A-Za-z0-9_]", name):
                continue
            if is_raw:
                valid = re.search(r"_[a-z]{1,2}[0-9]{1,2}(x[0-9]*|m[0-9])s?$", name) or re.search(r"_m[0-9]+$", name) or re.search(r"_b[0-9]+x?$", name)
            else:
                valid = re.search(r"_vec$", name) or name == "vec"
            if not valid:
                misnamed.append("line %d: %s %s" % (index + 1, token, name))
    if not misnamed:
        return []
    return [c.deny(misnamed, "%s names a SIMD register without its dtype and width, <role>_u8x16, _u8x, _u8m1,\n" % c.path() +
                             "            _m64 or _b8, or a sz_u*_vec_t union without _vec; grandfather a line with // sz-nolint: naming:")]

check("register_names_carry_dtype_and_width", _register_names_carry_dtype_and_width, view = "raw",
      paths = ["include/stringzilla/*/*.h", "c/stringzilla/types.h"],
      exclude = ["include/stringzilla/*/serial.h", "include/stringzilla/*/tables.h"],
      patterns = {"register": REGISTER_RAW_TYPES[1:-1] + r"|sz_u(16|32|64|128|256|512)_vec_t|__vector unsigned (char|int|long long)",
                  "exempt": "sz-nolint: naming"}, unless = ["exempt"])
example(rejects = "register_names_carry_dtype_and_width", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""static void probe(void) {
    __m256i text = _mm256_setzero_si256();
}
"""))
example(accepts = "register_names_carry_dtype_and_width", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""static void probe(void) {
    __m256i text_u8x32 = _mm256_setzero_si256();
    sz_u256_vec_t text_vec;
    __m256i legacy = _mm256_setzero_si256(); // sz-nolint: naming
}
"""))

BACKEND_NAMES = ["serial", "westmere", "goldmont", "haswell", "skylake", "icelake", "neon", "neonaes", "neonsha", "sve", "sve2",
                 "sve2aes", "simt", "metal", "ampere", "blackwell", "rocm", "cdna3", "cdna4", "cdna5", "loongsonasx", "powervsx",
                 "rvv", "rvvcrypto", "v128", "v128relaxed"]

check("copydoc_absent_in_backends", paths = ["include/stringzilla/*/%s.*" % name for name in BACKEND_NAMES], view = "raw",
      patterns = {"copydoc": "@copydoc"},
      message = "{path} repeats @copydoc in a backend; the family header already documents the declaration:")
example(rejects = "copydoc_absent_in_backends", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""/** @copydoc sz_probe */
STRINGZILLA_API void sz_probe_haswell(void);
"""))
example(accepts = "copydoc_absent_in_backends", path = "c/stringzilla/probe.h", text = source_file("c/stringzilla/probe.h", r"""/** @copydoc sz_probe */
STRINGZILLA_API void sz_probe_haswell(void);
"""))

CUDA_HEADERS = ["include/stringzilla/*.cuh", "include/stringzilla/*/*.cuh"]

check("cuda_headers_stay_c", paths = CUDA_HEADERS, unless = ["extern"],
      patterns = {"construct": r"(^|[^A-Za-z0-9_])(template\s*<|class\s+[A-Za-z_]|namespace\s|auto\s+[A-Za-z_*&]|nullptr|new\s+[A-Za-z_]|" +
                               r"delete\s|std::|constexpr\s|noexcept|public:|private:|protected:|operator\s*[^(])|<<<",
                  "extern": r'extern\s+"C"'},
      message = "{path} adds C++, but include/stringzilla .cuh tiers are C with `extern \"C\"` linkage;\n" +
                "            write C, and launch with cudaLaunchKernel and an explicit dim3 instead of <<< >>>:")
example(rejects = "cuda_headers_stay_c", path = "include/stringzilla/probe.cuh", text = _guarded_source("include/stringzilla/probe.cuh", r"""template <typename type_> struct probe;
"""))
example(accepts = "cuda_headers_stay_c", path = "include/stringzilla/probe.cuh", text = _guarded_source("include/stringzilla/probe.cuh", r"""/* No template <typename> or std:: here, and no nullptr either. */
extern "C" void sz_probe_cuda(void);
"""))

check("gpu_runtime_through_helpers", paths = ["include/stringzilla/*/*.cuh", "include/stringzilla/*/metal.h"], view = "raw", unless = ["waiver"],
      patterns = {"runtime": r"(^|[^A-Za-z0-9_])(cuda|hip)(Malloc\w*|Free\w*|HostAlloc|HostMalloc|StreamSynchronize|DeviceSynchronize|EventSynchronize|Memcpy|MemcpyToSymbol\w*)\s*\(|\bwaitUntilCompleted\b",
                  "waiver": r"sz-nolint: runtime"},
      message = "{path} allocates, waits or copies through the runtime directly; call the helpers in\n" +
                "            include/stringzilla/cuda.cuh, rocm.cuh or metal.h, which keep these out of execution:")
example(rejects = "gpu_runtime_through_helpers", path = "include/stringzilla/probe/cuda.cuh", text = source_file("include/stringzilla/probe/cuda.cuh", r"""#if STRINGZILLA_ARCH_CUDA_
void sz_probe_cuda_(void *stream) { cudaStreamSynchronize((cudaStream_t)stream); }
#endif // STRINGZILLA_ARCH_CUDA_
"""))
example(accepts = "gpu_runtime_through_helpers", path = "include/stringzilla/probe/cuda.cuh", text = source_file("include/stringzilla/probe/cuda.cuh", r"""#if STRINGZILLA_ARCH_CUDA_
void sz_probe_cuda_(void *stream) { cudaMemcpyAsync(0, 0, 0, cudaMemcpyDeviceToDevice, (cudaStream_t)stream); }
void sz_probe_join_cuda_(void *stream) { cudaStreamSynchronize((cudaStream_t)stream); } // sz-nolint: runtime
#endif // STRINGZILLA_ARCH_CUDA_
"""))

check("launches_report_status", paths = ["src/*.cu", "src/*.hip"], patterns = {"launch": "<<<"},
      message = "{path} launches with <<< >>>, which loses the launch status; call the vendor's launch API:")
example(rejects = "launches_report_status", path = "src/capabilities/probe.cu", text = source_file("src/capabilities/probe.cu", r"""void probe(void) { sz_probe_simt_kernel_<<<1, 32>>>(); }
"""))
example(accepts = "launches_report_status", path = "src/capabilities/probe.cu", text = source_file("src/capabilities/probe.cu", r"""/* Never <<< >>>, which drops the status. */
void probe(void) { cudaLaunchKernel(kernel, grid, block, arguments, 0, stream); }
"""))

def _kernels_bounded_by_named_widths(c):
    if not c.added() or not c.hit_lines("global"):
        return []
    unbounded = []
    start = 0
    touched = False
    declaration = ""
    for index, line in enumerate(c.lines(view = "code")):
        number = index + 1
        if c.has("global", number):
            start = number
            touched = False
            declaration = ""
        if not start:
            continue
        touched = touched or c.is_added(number)
        declaration = declaration + " " + line
        if not re.search(r"[{;]", line):
            continue
        declaration = re.sub(r"[\s\\]+", " ", declaration)
        if touched and not re.search(r"__launch_bounds__\( *[a-z][a-z0-9_#]*_k *(, *([a-z][a-z0-9_#]*_k|[0-9]+) *)?\)", declaration):
            unbounded.append("%d:%s" % (start, declaration[:160]))
        start = 0
    if not unbounded:
        return []
    return [c.deny(unbounded, "%s declares a kernel without a named launch width; write\n" % c.path() +
                              "            `static __global__ void __launch_bounds__(<family>_threads_<tier>_k)`, the constant its launch passes:")]

check("kernels_bounded_by_named_widths", _kernels_bounded_by_named_widths, paths = CUDA_HEADERS + ["src/*.cu", "src/*.hip"],
      when = "always", patterns = {"global": r"(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)"})
example(rejects = "kernels_bounded_by_named_widths", path = "include/stringzilla/probe.cuh", text = _guarded_source("include/stringzilla/probe.cuh", r"""static __global__ void sz_probe_simt_kernel_(sz_size_t count) {}
"""))
example(rejects = "kernels_bounded_by_named_widths", path = "include/stringzilla/probe.cuh", text = _guarded_source("include/stringzilla/probe.cuh", r"""static __global__ void __launch_bounds__(256) sz_probe_simt_kernel_(sz_size_t count) {}
"""))
example(rejects = "kernels_bounded_by_named_widths", path = "include/stringzilla/probe.cuh", text = _guarded_source("include/stringzilla/probe.cuh", r"""static __global__ void __launch_bounds__(sz_probe_warps_k * 32) sz_probe_simt_kernel_(sz_size_t count) {}
"""))
example(accepts = "kernels_bounded_by_named_widths", path = "include/stringzilla/probe.cuh", text = _guarded_source("include/stringzilla/probe.cuh", r"""static __global__ void __launch_bounds__(sz_probe_threads_simt_k) sz_probe_simt_kernel_(sz_size_t count) {}
/* Every __global__ here declares its width. */
static __global__ void __launch_bounds__(sz_probe_threads_simt_k, sz_probe_blocks_cuda_k)
    sz_probe_resident_cuda_kernel_(sz_size_t count) {}
static __global__ void __launch_bounds__(sz_probe_threads_simt_k, 1) sz_probe_single_cuda_kernel_(void) {}
static __global__
__launch_bounds__(sz_probe_threads_simt_k,
                  sz_probe_blocks_cuda_k) void sz_probe_wrapped_cuda_kernel_(sz_size_t count) {}
"""))

def _vendor_tested_only_in_kernels(c):
    towers = []
    if c.path().endswith("/simt.cuh"):
        towers = ["%d:%s" % (number, text) for number, text in _hit_texts(c, "tower", "added").items()]
    denials = []
    if towers:
        denials = [c.deny(towers, "%s includes a vendor's header; take the vendor's function as an argument instead:" % c.path())]
    tests = ["%d:%s" % (number, text) for number, text in _hit_texts(c, "vendor", "added").items()]
    if not tests:
        return denials
    if c.path().startswith("test/") or c.path().startswith("bench/"):
        return denials + [c.deny(tests, "%s tests the GPU compiler in harness code; use STRINGZILLA_ARCH_CUDA_ or STRINGZILLA_ARCH_ROCM_:" % c.path())]
    return denials + [c.deny(tests, "%s tests the GPU compiler; open with STRINGZILLA_ARCH_CUDA_ or STRINGZILLA_ARCH_ROCM_:" % c.path())]

check("vendor_tested_only_in_kernels", _vendor_tested_only_in_kernels,
      paths = ["c/stringzilla/*.h", "include/stringzilla/*.h", "include/stringzilla/*/*.h", "include/stringzilla/*.cuh",
               "include/stringzilla/*/*.cuh", "src/*.c", "src/*.h", "src/*.cu", "src/*.hip",
               "test/*.h", "test/*.hpp", "test/*.cpp", "test/*.cu", "test/*.cuh", "test/*.hip",
               "bench/*.h", "bench/*.hpp", "bench/*.cpp", "bench/*.cu", "bench/*.cuh", "bench/*.hip"],
      exclude = ["c/stringzilla/types.h"], patterns = {"vendor": "__CUDACC__|__HIPCC__|__HIP__|__HIP_DEVICE_COMPILE__",
                                                 "tower": r"^\s*#\s*include\s*\"stringzilla/([a-z0-9_]+/)?(cuda|rocm)\.cuh\""})
example(rejects = "vendor_tested_only_in_kernels", path = "include/stringzilla/probe/cuda.cuh", text = source_file("include/stringzilla/probe/cuda.cuh", r"""#if STRINGZILLA_ARCH_CUDA_
#if defined(__HIP__)
void probe(void) { hipGetLastError(); }
#endif
#endif // STRINGZILLA_ARCH_CUDA_
"""))
example(rejects = "vendor_tested_only_in_kernels", path = "include/stringzilla/rocm.cuh", text = source_file("include/stringzilla/rocm.cuh", r"""#if STRINGZILLA_ARCH_ROCM_
#if STRINGZILLA_TARGET_ROCM && defined(__HIP__)
void probe(void) { hipFree(0); }
#endif // STRINGZILLA_TARGET_ROCM && defined(__HIP__)
#endif // STRINGZILLA_ARCH_ROCM_
"""))
example(rejects = "vendor_tested_only_in_kernels", path = "include/stringzilla/probe/simt.cuh", text = source_file("include/stringzilla/probe/simt.cuh", r"""#if defined(__HIP__)
void probe(void) { __builtin_amdgcn_s_barrier(); }
#endif
"""))
example(rejects = "vendor_tested_only_in_kernels", path = "include/stringzilla/probe/simt.cuh", text = source_file("include/stringzilla/probe/simt.cuh", r"""#include "stringzilla/probe/rocm.cuh"
"""))
example(accepts = "vendor_tested_only_in_kernels", path = "include/stringzilla/probe/blackwell.cuh", text = source_file("include/stringzilla/probe/blackwell.cuh", r"""#if STRINGZILLA_ARCH_CUDA_
#if STRINGZILLA_ARCH_CUDA_BLACKWELL_
#if STRINGZILLA_TARGET_BLACKWELL
void probe(void) { __nanosleep(64); }
#endif // STRINGZILLA_TARGET_BLACKWELL
#endif // STRINGZILLA_ARCH_CUDA_BLACKWELL_
#endif // STRINGZILLA_ARCH_CUDA_
"""))
example(rejects = "vendor_tested_only_in_kernels", path = "bench/probe.cpp", text = source_file("bench/probe.cpp", r"""#if defined(__CUDACC__)
int probe();
#endif
"""))
example(rejects = "vendor_tested_only_in_kernels", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""#if defined(__HIPCC__) || defined(__HIP__)
int probe();
#endif
"""))
example(rejects = "vendor_tested_only_in_kernels", path = "bench/cuda.cuh", text = source_file("bench/cuda.cuh", r"""namespace @project_namespace@::bench {
#if defined(__CUDACC__)
int probe();
#endif
}
"""))
example(accepts = "vendor_tested_only_in_kernels", path = "bench/probe.cpp", text = source_file("bench/probe.cpp", r"""#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
int probe();
#endif
"""))

check("generations_split_into_tiers", paths = CUDA_HEADERS,
      patterns = {"generation": r"__CUDA_ARCH(_FAMILY_SPECIFIC|_SPECIFIC|_LIST)?__|(^|[^A-Za-z0-9_])__trap\s*\("},
      message = "{path} tests the compute capability in a GPU header; move the instruction into its tier's header\n" +
                "            and unit, like levenshtein/blackwell.cuh and src/capabilities/blackwell.cu:")
example(rejects = "generations_split_into_tiers", path = "include/stringzilla/probe/simt.cuh", text = source_file("include/stringzilla/probe/simt.cuh", r"""#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
void probe(void) { __nanosleep(64); }
#endif
#endif // STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
"""))

GPU_DECLARATION = r"^(STRINGZILLA_[A-Z_]+|static|inline)\s[^(=;]*[^A-Za-z0-9_]sz_[a-z0-9_]+\s*\("

def _gpu_entry_points_under_targets(c):
    if not c.added() or not c.hit_lines("declaration"):
        return []
    architectures = c.fact("capability_architectures")
    gpu_capabilities = "|".join([name for name in architectures if architectures[name] in ["CUDA", "ROCM", "METAL"]])
    lines = c.lines(view = "code")
    guard = {}
    depth = 0
    following = 0
    misguarded = []
    for index in range(len(lines)):
        if index < following:
            continue
        number = index + 1
        text = lines[index]
        following = index + 1
        for _ in range(len(lines)):
            if following >= len(lines) or not re.search(r"^\s*#.*\\\s*$", text):
                break
            text = re.sub(r"\\\s*$", " ", text, 1) + lines[following]
            following += 1
        if re.search(r"^\s*#\s*if", text):
            depth += 1
            guard[depth] = _directive_condition(text)
            continue
        if re.search(r"^\s*#\s*el(if|se)", text):
            guard[depth] = "#else of " + guard.get(depth, "")
            continue
        if re.search(r"^\s*#\s*endif", text):
            depth -= 1
            continue
        if depth <= 0 or re.search(r"^STRINGZILLA_DEVICE\s", text):
            continue
        found = re.search(GPU_DECLARATION, text)
        if not found:
            continue
        name = re.sub(r".*[^a-z0-9_]", "", re.sub(r"\s*\($", "", found.group(0), 1), 1)
        if re.search("allocator|memory_|stream_|sequence_realloc|count_devices|capabilities_", name):
            continue
        innermost = ""
        for level in range(depth, 0, -1):
            if re.search("STRINGZILLA_(TARGET|ARCH)_", guard.get(level, "")):
                innermost = guard[level]
                break
        if re.search("_(" + gpu_capabilities + ")$", name) and re.search("STRINGZILLA_ARCH_(CUDA|ROCM|METAL)_", innermost):
            misguarded.append("line %d: kernel %s under %s" % (number, name, innermost))
    if not misguarded:
        return []
    return [c.deny(misguarded, "%s guards a GPU kernel by its vendor; put it under #if STRINGZILLA_TARGET_<CAPABILITY>, inside the\n" % c.path() +
                               "            vendor's guard:")]

check("gpu_entry_points_under_targets", _gpu_entry_points_under_targets, when = "always",
      paths = ["c/stringzilla/*.h", "include/stringzilla/*.h", "include/stringzilla/*.cuh", "include/stringzilla/*/*.cuh",
               "include/stringzilla/*/metal.h"],
      patterns = {"declaration": GPU_DECLARATION})
example(rejects = "gpu_entry_points_under_targets", path = "include/stringzilla/cuda.cuh", text = source_file("include/stringzilla/cuda.cuh", r"""#if STRINGZILLA_ARCH_CUDA_
STRINGZILLA_API sz_status_t sz_probe_cuda(sz_stream_t stream) { return sz_success_k; }
#endif // STRINGZILLA_ARCH_CUDA_
"""))
example(rejects = "gpu_entry_points_under_targets", path = "include/stringzilla/metal.h", text = source_file("include/stringzilla/metal.h", r"""#if STRINGZILLA_ARCH_METAL_
STRINGZILLA_API sz_status_t sz_probe_metal(sz_stream_t stream) { return sz_success_k; }
#endif // STRINGZILLA_ARCH_METAL_
"""))
example(accepts = "gpu_entry_points_under_targets", path = "include/stringzilla/cuda.cuh", text = source_file("include/stringzilla/cuda.cuh", r"""#if STRINGZILLA_ARCH_CUDA_
STRINGZILLA_INLINE sz_status_t sz_stream_probe_cuda(sz_stream_t stream) { return sz_success_k; }
#if STRINGZILLA_TARGET_CUDA
STRINGZILLA_API sz_status_t sz_probe_cuda(sz_stream_t stream) { return sz_success_k; }
#endif // STRINGZILLA_TARGET_CUDA
#endif // STRINGZILLA_ARCH_CUDA_
"""))

def _warp_reductions_through_ptx(c):
    reductions = ["%d:%s" % (number, text) for number, text in _hit_texts(c, "reduction").items()]
    if not c.added() or not reductions:
        return []
    return [c.deny(reductions, "%s reduces across a warp with a CUDA 8.0 intrinsic; spell it as redux.sync in inline PTX:" % c.path())]

check("warp_reductions_through_ptx", _warp_reductions_through_ptx, paths = CUDA_HEADERS, when = "always",
      patterns = {"reduction": r"(^|[^A-Za-z0-9_])__reduce_[a-z]+_sync\s*\("})
example(rejects = "warp_reductions_through_ptx", path = "include/stringzilla/probe/cuda.cuh", text = source_file("include/stringzilla/probe/cuda.cuh", r"""#if STRINGZILLA_ARCH_CUDA_
STRINGZILLA_DEVICE sz_u32_t sz_probe_cuda_(sz_u32_t value) { return __reduce_add_sync(0xFFFFFFFFu, value); }
#endif // STRINGZILLA_ARCH_CUDA_
"""))
example(accepts = "warp_reductions_through_ptx", path = "include/stringzilla/probe/cuda.cuh", text = source_file("include/stringzilla/probe/cuda.cuh", r"""/* Spelled in PTX, never __reduce_add_sync(mask, value). */
#if STRINGZILLA_ARCH_CUDA_
STRINGZILLA_DEVICE sz_u32_t sz_probe_cuda_(sz_u32_t value) {
    sz_u32_t sum;
    asm volatile("redux.sync.add.u32 %0, %1, 0xFFFFFFFF;" : "=r"(sum) : "r"(value));
    return sum;
}
#endif // STRINGZILLA_ARCH_CUDA_
"""))

GPU_SERVICE = r"sz_(allocator_init_[a-z]+|stream_(init|free|synchronize)|count_devices|capabilities_detected)_(cuda|rocm|metal)\s*\("

def _gpu_services_under_architectures(c):
    guard = {}
    guard_line = {}
    depth = 0
    misguarded = []
    for number, line in _hit_texts(c, ["if", "elif", "endif", "service"]).items():
        if c.has("if", number):
            depth += 1
            guard[depth] = line
            guard_line[depth] = number
            continue
        if c.has("elif", number):
            guard[depth] = line
            guard_line[depth] = number
            continue
        if c.has("endif", number):
            depth -= 1
            continue
        if depth <= 0 or not "STRINGZILLA_TARGET_" in guard.get(depth, ""):
            continue
        if not (re.search(r"^(STRINGZILLA_[A-Z_]+|static|inline)\s", line) or re.search(r"^\s*case\s", line)):
            continue
        found = re.search(GPU_SERVICE, line)
        if found and (c.is_added(number) or c.is_added(guard_line.get(depth, 0))):
            misguarded.append("line %d: %s under %s" % (number, found.group(0)[:-1], guard[depth]))
    if not misguarded:
        return []
    return [c.deny(misguarded, "%s guards a GPU runtime service by a capability; open #if STRINGZILLA_ARCH_<VENDOR>_ instead:" % c.path())]

check("gpu_services_under_architectures", _gpu_services_under_architectures,
      paths = ["c/stringzilla/*.h", "include/stringzilla/*.h", "include/stringzilla/*.cuh", "include/stringzilla/*/*.cuh",
               "include/stringzilla/*/metal.h", "src/*.c", "src/dispatch/*.c"],
      patterns = {"if": r"^\s*#\s*if", "elif": r"^\s*#\s*elif", "endif": r"^\s*#\s*endif", "service": GPU_SERVICE}, unless = ["endif"])
example(rejects = "gpu_services_under_architectures", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""#if STRINGZILLA_TARGET_ROCM
STRINGZILLA_API sz_status_t sz_stream_synchronize_rocm(sz_stream_t stream);
#endif
"""))
example(rejects = "gpu_services_under_architectures", path = "src/dispatch/probe.c", text = source_file("src/dispatch/probe.c", r"""STRINGZILLA_API sz_status_t sz_probe_best(sz_capability_t capabilities, sz_stream_t stream) {
    switch (sz_capability_group_of_(capabilities)) {
#if STRINGZILLA_TARGET_METAL
    case sz_capability_group_metal_k: return sz_stream_synchronize_metal(stream);
#endif
    default: return sz_missing_gpu_k;
    }
}
"""))
example(accepts = "gpu_services_under_architectures", path = "include/stringzilla/metal.h", text = source_file("include/stringzilla/metal.h", r"""#if STRINGZILLA_ARCH_METAL_
STRINGZILLA_API sz_status_t sz_stream_synchronize_metal(sz_stream_t stream);
#if STRINGZILLA_TARGET_METAL
STRINGZILLA_API sz_status_t sz_probe_metal(sz_stream_t stream) { return sz_success_k; }
#endif // STRINGZILLA_TARGET_METAL
#endif // STRINGZILLA_ARCH_METAL_
"""))

check("binding_exports_absent", paths = ["python/*.c", "python/*/*.c", "javascript/*.c"], patterns = {"exported": r"^\s*STRINGZILLA_API\s"},
      message = "{path} exports a binding-internal definition; drop the macro, the module exports only its init:")
example(rejects = "binding_exports_absent", path = "python/probe.c", text = source_file("python/probe.c", r"""STRINGZILLA_API void probe(void) {}
"""))
example(accepts = "binding_exports_absent", path = "python/probe.c", text = source_file("python/probe.c", r"""void probe(void) {}
"""))

check("coverage_verify_pinned", view = "raw", unless = ["pinned"],
      paths = ["test/*.c", "test/*.h", "test/*.cpp", "test/*.hpp", "test/*.cu", "test/*.cuh", "test/*.hip"],
      patterns = {"coverage": r"verify\(\s*(saw|seen|observed)_", "pinned": "sz-nolint: coverage"},
      message = "{path} asserts coverage over a randomized sweep; walk the pool, or pin it with // sz-nolint: coverage:")
example(rejects = "coverage_verify_pinned", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void probe(void) {
    verify(saw_empty);
}
"""))
example(accepts = "coverage_verify_pinned", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void probe(void) {
    verify(saw_empty); // sz-nolint: coverage
}
"""))

check("cuda_memory_through_scaffolding", paths = ["test/*.cu", "test/*.cuh", "bench/*.cu", "bench/*.cuh"], unless = ["primer"],
      patterns = {"memory": r"(^|[^A-Za-z0-9_])cuda(Malloc|MallocHost|MallocManaged|HostAlloc|Free|FreeHost|Memcpy|MemcpyAsync)\s*\(",
                  "primer": r"cudaFree\s*\(\s*(0|NULL|nullptr)\s*\)"},
      message = "{path} manages CUDA memory by hand; use unified_vector, device_vector, pinned_vector or\n" +
                "            unified_memory_allocator() from the harness.hpp beside it:")
example(rejects = "cuda_memory_through_scaffolding", path = "test/probe.cu", text = source_file("test/probe.cu", r"""void probe(void **pointer) { cudaMalloc(pointer, 64); }
"""))
example(accepts = "cuda_memory_through_scaffolding", path = "test/probe.cu", text = source_file("test/probe.cu", r"""void probe(void) { cudaFree(0); }
"""))

CPP_HARNESS_SOURCES = ["test/*.cpp", "test/*.hpp", "test/*.cu", "test/*.cuh", "test/*.hip", "bench/*.cpp", "bench/*.hpp",
                       "bench/*.cu", "bench/*.cuh", "bench/*.hip"]

check("test_destructors_own_nothing", paths = CPP_HARNESS_SOURCES,
      patterns = {"releasing": r"~[A-Za-z_][A-Za-z0-9_]*\s*\(\)[^;]*\{.*(cudaFree|cuMemFree|\sdelete|::free|\sfree)\s*[\(\[]"},
      message = "{path} releases memory in a destructor; hold the storage in a container with its own copy control:")
example(rejects = "test_destructors_own_nothing", path = "bench/probe.cpp", text = source_file("bench/probe.cpp", r"""struct probe_t {
    char *buffer;
    ~probe_t() { std::free(buffer); }
};
"""))
example(accepts = "test_destructors_own_nothing", path = "bench/probe.cpp", text = source_file("bench/probe.cpp", r"""struct probe_t {
    ~probe_t() { fmt::println("done"); }
};
"""))

check("labels_name_public_kernels", paths = ["test/*.cpp", "test/*.hpp", "test/*.cu", "test/*.hip"], view = "raw",
      patterns = {"private": r'"check_\w+_\('},
      message = "{path} logs a private helper; name the family, the tier and the kernel, as find_unit(sz_find_haswell):")
example(rejects = "labels_name_public_kernels", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void register_probes() {
    run_test_case("check_probe_unit_(probe_haswell)", haswell, [&] { check_probe_unit_(probe_haswell); });
}
"""))
example(accepts = "labels_name_public_kernels", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void register_probes() {
    run_test_case("probe_unit(sz_probe_haswell)", haswell, [&] { check_probe_unit_(probe_haswell); });
}
"""))

check("cpp_scaffolding_in_one_header", paths = CPP_HARNESS_SOURCES, exclude = ["test/harness.hpp", "bench/harness.hpp"],
      patterns = {"redefined": r"using\s+(unified|pinned|device)_vector\s*=|using\s+unified_strings_t\s*=|" +
                               r"(unified|pinned|device|policy)_allocator<[^>]*>\s*\{\s*\}\s*\.\s*(allocate|deallocate)"},
      message = "{path} redefines scaffolding its harness.hpp owns; extend that header instead:")
example(rejects = "cpp_scaffolding_in_one_header", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""template <typename value_type_> using unified_vector = std::vector<value_type_>;
"""))
example(accepts = "cpp_scaffolding_in_one_header", path = "test/harness.hpp", text = source_file("test/harness.hpp", r"""namespace ashvardanian::stringzilla::test {
template <typename value_type_> using unified_vector = std::vector<value_type_>;
} // namespace ashvardanian::stringzilla::test
"""))
example(accepts = "cpp_scaffolding_in_one_header", path = "bench/harness.hpp", text = source_file("bench/harness.hpp", r"""namespace ashvardanian::stringzilla::bench {
template <typename value_type_> using unified_vector = std::vector<value_type_>;
} // namespace ashvardanian::stringzilla::bench
"""))

check("python_scaffolding_in_helpers", paths = ["test/*.py"], exclude = ["test/base.py", "test/utf8_helpers.py", "test/conftest.py"], view = "raw",
      patterns = {"redefined": r"^(def (vector_width_bracketing_strings|malformed_utf8_corpus|boundary_strings|differential_bodies|" +
                               r"get_random_string|is_equal_strings|seed_random_generators|scale_iterations|unaligned_views|" +
                               r"run_across_backends|assert_backends_agree|run_across_engines|assert_engines_agree|" +
                               r"device_scope_and_capabilities|generate_string_batches|capability_sweep|forced_capabilities)\(|" +
                               r"(SEED_VALUES|ITERATIONS_MULTIPLIER)\s*=)"},
      message = "{path} redefines shared test scaffolding; import it from test/base.py:")
example(rejects = "python_scaffolding_in_helpers", path = "test/probe.py", text = source_file("test/probe.py", r"""
def scale_iterations(count):
    return count
"""))
example(accepts = "python_scaffolding_in_helpers", path = "test/base.py", text = source_file("test/base.py", r"""
def scale_iterations(count):
    return count
"""))

check("seed_values_parametrized", paths = ["test/*.py"], view = "raw", patterns = {"literal": r"parametrize\(.*\"seed_value\".*,\s*\["},
      message = "{path} parametrizes seed_value over a literal list; use base.SEED_VALUES:")
example(rejects = "seed_values_parametrized", path = "test/probe.py", text = source_file("test/probe.py", r"""import pytest


@pytest.mark.parametrize("seed_value", [42, 0])
def test_probe(seed_value):
    pass
"""))

check("fuzz_loops_scaled", paths = ["test/*.py"], view = "raw", patterns = {"frozen": r"for _ in range\([0-9]"},
      message = "{path} freezes a fuzz-loop count; write for _ in range(scale_iterations(N)):")
example(rejects = "fuzz_loops_scaled", path = "test/probe.py", text = source_file("test/probe.py", r"""
def test_probe():
    for _ in range(100):
        pass
"""))
example(accepts = "fuzz_loops_scaled", path = "test/probe.py", text = source_file("test/probe.py", r"""import pytest
from base import SEED_VALUES, scale_iterations


@pytest.mark.parametrize("seed_value", SEED_VALUES)
def test_probe(seed_value):
    for _ in range(scale_iterations(100)):
        pass
"""))

check("full_prefix", exclude = ["CHANGELOG*"], view = "raw", patterns = {"shortened": r"(^|[^A-Za-z0-9_]|-D)SZ_[A-Z0-9]"},
      message = "{path} spells an all-caps name with SZ_; write STRINGZILLA_ in full:")
example(rejects = "full_prefix", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""static int probe(void) { return SZ_DEBUG; }
"""))
example(accepts = "full_prefix", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""static int probe(void) { return STRINGZILLA_DEBUG + sz_probe_(); }
"""))

check("include_guards_internal", paths = C_SOURCES, patterns = {"guard": r"^#\s*(ifndef|define)\s+STRINGZILLA_[A-Z0-9_]*_(H|HPP|CUH)(\s|$)"},
      message = "{path} names an include guard without its trailing _; write STRINGZILLA_<PATH>_H_:")
example(rejects = "include_guards_internal", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""#ifndef STRINGZILLA_PROBE_H
#define STRINGZILLA_PROBE_H
#endif // STRINGZILLA_PROBE_H
"""))
example(accepts = "include_guards_internal", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""#ifndef STRINGZILLA_PROBE_H_
#define STRINGZILLA_PROBE_H_
#endif // STRINGZILLA_PROBE_H_
"""))

def _literal_ceiling(text):
    """Whether `text` rounds up by a literal one below its divisor, as `(bytes + 15) / 16`, inside a group of its own:
    not a call such as `probe(n + 1) / 2` or `min_of<T>(a, n + 1) / 2`, nor a product such as `n * (n + 1) / 2`."""
    for found in re.finditer(r"\+\s*(\d+)[uUlL]*\s*\)\s*/\s*(\d+)[uUlL]*(?![0-9'.A-Za-z_])", text):
        divisor = int(found.group(2))
        if divisor < 2 or int(found.group(1)) + 1 != divisor:
            continue
        depth, opening = 0, -1
        for index in reversed(range(found.start() + found.group(0).index(")"))):
            if text[index] == ")":
                depth += 1
            elif text[index] == "(":
                if not depth:
                    opening = index
                    break
                depth -= 1
            elif text[index] == "," and not depth:
                break
        called = opening > 0 and (text[opening - 1].isalnum() or text[opening - 1] == "_")
        before = text[:opening].rstrip()
        if opening >= 0 and not called and not (before and before[-1] in "*/%"):
            return True
    return False

_CEILING_PATTERN = r"\(([^()]|\([^()]*\))+\+([^()]|\([^()]*\))+-\s*1[uUlL]*\s*\)\s*/"

def _ceiling_divisions_use_helpers(c):
    """Judges each line with both its strings and its comments blanked: the check's view blanks the one, the code view the
    other, and both keep columns."""
    code = c.lines(view = "code")
    ceilings = []
    helper = False
    for number, line in _hit_texts(c, ["helper", "closer", "ceiling", "literal_ceiling"]).items():
        if c.has("helper", number):
            helper = "}" not in line
            continue
        if helper:
            if c.has("closer", number):
                helper = False
            continue
        if not c.is_added(number) or c.has("enumerator", number):
            continue
        other = code[number - 1]
        both = "".join([line[index] if line[index] == other[index] else " " for index in range(min(len(line), len(other)))])
        if re.search(_CEILING_PATTERN, both) or _literal_ceiling(both):
            ceilings.append("line %d: %s" % (number, line))
    if not ceilings:
        return []
    return [c.deny(ceilings, "%s hand-rolls a ceiling division; write sz_size_divide_round_up(value, divisor) in C,\n" % c.path() +
                             "            divide_round_up(value, divisor) in C++, or sz_size_divide_round_up_metal_(value, divisor) in Metal:")]

# Enumerators stay exempt, because a C constant expression cannot call the helper.
check("ceiling_divisions_use_helpers", _ceiling_divisions_use_helpers, paths = C_SOURCES, view = "prose",
      unless = ["helper", "closer", "enumerator"],
      patterns = {"helper": r"^(STRINGZILLA_CONSTEXPR|constexpr)[^(]*\s(sz_[a-z0-9]+_)?divide_round_up(_[a-z0-9]+)?_?\(", "closer": "^}",
                  "ceiling": _CEILING_PATTERN,
                  "literal_ceiling": r"\+\s*\d+[uUlL]*\s*\)\s*/\s*\d+",
                  "enumerator": r"^\s*(enum\s*\{|[a-z][a-z0-9_]*_k\s*=)"})
example(rejects = "ceiling_divisions_use_helpers", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""static sz_size_t probe(sz_size_t count) { return (count + 16 - 1) / 16; }
"""))
example(rejects = "ceiling_divisions_use_helpers", path = "include/stringzilla/probe.cuh", text = _guarded_source("include/stringzilla/probe.cuh", r"""static sz_u32_t probe(sz_u32_t count, sz_u32_t first) { return (count + (count - first) - 1u) / (count - first); }
"""))
example(rejects = "ceiling_divisions_use_helpers", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""static sz_size_t probe(sz_size_t bytes) { return (bytes + 15) / 16 * 16; }
"""))
example(rejects = "ceiling_divisions_use_helpers", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""static sz_size_t probe(sz_size_t a, sz_size_t b) { return (a + 1) / 3 + (b + 15) / 16; }
"""))
example(accepts = "ceiling_divisions_use_helpers", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""/* Spelled `(number + divisor - 1) / divisor` only inside the helper. */
STRINGZILLA_CONSTEXPR sz_u32_t sz_u32_divide_round_up(sz_u32_t number, sz_u32_t divisor) {
    return (number + divisor - 1) / divisor;
}
static sz_size_t probe(sz_size_t count) { return sz_size_divide_round_up(count, 16); }
"""))
example(accepts = "ceiling_divisions_use_helpers", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""enum {
    sz_probe_words_k = (256 + 63) / 64,
    probe_words_k = (256 + 63) / 64,
};
static char const probe_note[] = "(bytes + 15) / 16"; /* Each of the (bytes + 15) / 16 rows. */
STRINGZILLA_CONSTEXPR sz_size_t sz_probe_divide_round_up(sz_size_t x, sz_size_t divisor) { return (x + divisor - 1) / divisor; }
static sz_size_t probe(sz_size_t bytes) {
    return (bytes + 15) / 8 + (bytes + 7) / 8'192 + (sz_size_t)((bytes + 15) / 16.0f) + bytes * (bytes + 1) / 2 +
           probe(bytes + 1) / 2 + sz_min_of_two<sz_size_t>(bytes, bytes + 1) / 2 + (bytes + 0) / 1;
}
"""))

check("cpython_format_shortcuts_absent", paths = ["python/*.c", "python/*.h"],
      patterns = {"shortcut": r"\b(Py_BuildValue|PyArg_Parse[A-Za-z]*|PyArg_UnpackTuple|PyObject_CallFunction|PyObject_CallMethod)\s*\("},
      message = "{path} calls a format-string shortcut of the CPython API; parse METH_FASTCALL arguments by hand,\n" +
                "            build tuples with PyTuple_Pack and PyLong_From*, and call with PyObject_CallOneArg:")
example(rejects = "cpython_format_shortcuts_absent", path = "python/probe.c", text = source_file("python/probe.c", r"""static PyObject *probe(PyObject *type, Py_ssize_t width) { return PyObject_CallFunction(type, "n", width); }
"""))
example(accepts = "cpython_format_shortcuts_absent", path = "python/probe.c", text = source_file("python/probe.c", r"""/* Built by hand rather than with Py_BuildValue("(nn)", ...). */
static PyObject *probe(PyObject *type, PyObject *width) { return PyObject_CallFunctionObjArgs(type, width, NULL); }
"""))

def _capability_guards_shaped(c):
    prefix = c.setting("macro_prefix")
    base = _base_name(c.path())
    capability = base.rsplit(".", 1)[0] if "." in base else base
    upper = capability.upper()
    opening = []
    inner = ""
    if capability == "serial":
        shape = "serial"
        inner = prefix + "_TARGET_SERIAL"
    elif capability in ["simt", "kernels"]:
        shape = "portable"
    else:
        architecture = c.fact("capability_architectures").get(capability, "")
        if architecture == "":
            return [c.deny([c.path()], "%s is named after no capability c/%s/types.h detects:" %
                                       (c.path(), c.setting("include_root").removeprefix("include/")))]
        elif architecture == upper:
            shape = "floor"
            opening = [prefix + "_ARCH_" + upper + "_"]
            inner = prefix + "_TARGET_" + upper
        else:
            shape = "gpu" if architecture in ["CUDA", "ROCM"] else "capability"
            inner = prefix + "_TARGET_" + upper
            opening = [prefix + "_ARCH_" + architecture + "_", prefix + "_ARCH_" + architecture + "_" + upper + "_"]
    layout = "opens #if " + ", then #if ".join(opening) + " right after its include guard" if opening else "opens no guard"
    if inner != "":
        layout += ", with its public kernels in #if " + inner
    kernel_macros = c.setting("kernel_codegen_macros")
    lines = c.lines(view = "code")
    raws = c.lines()
    violations = []
    kind = {}
    guard = {}
    group = {}
    pushed = {}
    popped = {}
    depth = 0
    outer_depth = 0
    stage = 0
    opened = 0
    open_alive = 0
    groups = 0
    inner_open = False
    inner_code = False
    inner_raw = ""
    inner_count = 0
    targets_seen = False
    push_open = False
    push_in_inner = False
    code_since_push = False
    pushes = 0
    extern_open = False
    outside_reported = False
    after_reported = False
    following = 0
    for index in range(len(lines)):
        if index < following:
            continue
        number = index + 1
        text = lines[index]
        raw = raws[index] if index < len(raws) else ""
        following = index + 1
        for _ in range(len(lines)):
            if following >= len(lines) or not ("\\" in text and re.search(r"^\s*#.*\\\s*$", text)):
                break
            text = re.sub(r"\\\s*$", " ", text, 1) + lines[following]
            following += 1
        if text.strip(" \t\n\r\f\v") == "":
            continue
        directive = ""
        found = "#" in text and re.search(r"^\s*#\s*[a-z]+", text)
        if found:
            directive = re.sub(r"[\s#]", "", found.group(0))
        platform = (directive in ["if", "ifdef", "ifndef", "elif"] and re.search(prefix + "_(ARCH|TARGET)_", text) != None and
                    not re.search(prefix + "_ARCH_(BIG_ENDIAN|64BIT)_", text))
        if stage == 0 and directive == "ifndef" and not platform:
            depth += 1
            kind[depth] = "include"
            outer_depth = depth
            stage = 1
            continue
        if stage == 0 and directive == "pragma" and "once" in text:
            stage = 2
            continue
        if stage == 1 and directive == "define":
            stage = 2
            continue
        stage = 2
        if (directive == "if" and opened < len(opening) and depth == outer_depth + opened and
            _directive_condition(text) == opening[opened]):
            depth += 1
            kind[depth] = "open"
            guard[depth] = opening[opened]
            opened += 1
            open_alive += 1
            groups += 1
            group[depth] = groups
            continue
        if directive in ["if", "ifdef", "ifndef"]:
            depth += 1
            guard[depth] = _directive_condition(text)
            kind[depth] = "plain"
            groups += 1
            group[depth] = groups
            if not platform:
                continue
            if opening:
                directly_inside = open_alive == len(opening) and kind.get(depth - 1, "") == "open"
            else:
                directly_inside = open_alive == 0 and kind.get(depth - 1, "") in ["", "include"]
            if directive == "if" and inner != "" and guard[depth] == inner and directly_inside:
                kind[depth] = "inner"
                inner_open = True
                targets_seen = True
                inner_code = False
                inner_raw = raw
                inner_count += 1
                if inner_count > 1 and shape != "serial":
                    violations.append("line %d: repeats #if %s; group the helpers ahead of one block of kernels" % (number, inner))
                if shape != "serial" and push_open and not push_in_inner and not code_since_push:
                    violations.append("line %d: pushes its pragma over no building block; a header of kernels only pushes it first inside #if %s" % (number, inner))
                continue
            if shape == "portable" and guard[depth] == prefix + "_ARCH_CUDA_ || " + prefix + "_ARCH_ROCM_":
                continue
            compiler_workaround = (not re.search(prefix + "_TARGET_", guard[depth]) and
                                   re.search(r"defined\((__GNUC__|__clang__|_MSC_VER)\)", guard[depth]) != None)
            if shape == "serial" and compiler_workaround:
                continue
            violations.append("line %d: tests %s, which its shape does not allow" % (number, guard[depth]))
            continue
        if directive in ["elif", "else"]:
            if platform:
                violations.append("line %d: tests %s, which its shape does not allow" % (number, _directive_condition(text)))
            elif kind.get(depth, "") in ["open", "inner"]:
                violations.append("line %d: branches its guard %s with #%s" % (number, guard.get(depth, ""), directive))
            continue
        if directive == "endif":
            if kind.get(depth, "") in ["open", "inner"]:
                comment = ""
                marker = re.match(r"[^/]*//\s*", raw)
                if marker:
                    comment = raw[marker.end():]
                comment = re.sub(r" $", "", re.sub(r"\s+", " ", comment), 1)
                condition = guard.get(depth, "")
                if not (comment == condition or (comment.endswith(" ...") and condition.startswith(comment[:-3]))):
                    violations.append("line %d: closes %s without naming it in a // comment" % (number, condition))
                if kind[depth] == "open":
                    open_alive -= 1
                else:
                    inner_open = False
            kind[depth] = ""
            depth -= 1
            continue
        if shape != "serial" and directive == "pragma" and re.search(r"attribute\s+push|GCC\s+push_options", text):
            key = group.get(depth, "")
            if not pushed.get(key, False):
                pushed[key] = True
                push_open = True
                push_in_inner = inner_open
                code_since_push = False
                pushes += 1
                if inner_open and inner_code:
                    violations.append("line %d: pushes its pragma after code in #if %s; a header of kernels only pushes it first" % (number, inner))
                if inner_open and not "//" in inner_raw:
                    violations.append("line %d: opens #if %s over its pragma without the one-line comment saying why" % (number, inner))
        if shape != "serial" and directive == "pragma" and re.search(r"attribute\s+pop|GCC\s+pop_options", text):
            key = group.get(depth, "")
            if not popped.get(key, False):
                popped[key] = True
                if push_in_inner != inner_open:
                    violations.append("line %d: pops its pragma on the other side of #endif %s from its push" % (number, inner))
                push_open = False
        if directive == "" and "extern" in text and re.search(r"^\s*extern\s+\"C\"\s*\{", text):
            extern_open = True
            if open_alive < len(opening):
                violations.append("line %d: opens extern \"C\" outside its guards, which enclose it" % number)
            if targets_seen:
                violations.append("line %d: opens extern \"C\" in or after #if %s, which it encloses" % (number, inner))
            if pushes:
                violations.append("line %d: opens extern \"C\" after its pragma push, which it encloses" % number)
            continue
        if directive == "" and extern_open and re.fullmatch(r"\s*\}\s*", text) and "extern \"C\"" in raw:
            extern_open = False
            if inner_open or push_open:
                violations.append("line %d: closes extern \"C\" before #endif %s and its pragma pop, which it encloses" % (number, inner))
            if open_alive < len(opening):
                violations.append("line %d: closes extern \"C\" outside its guards, which enclose it" % number)
            continue
        if directive == "":
            code_since_push = True
            if inner_open:
                inner_code = True
        if open_alive < len(opening) and directive != "include" and not outside_reported:
            violations.append("line %d: sits outside its guards, which open right after the include guard and hold everything" % number)
            outside_reported = True
        if (shape == "gpu" and targets_seen and not inner_open and directive == "" and not re.fullmatch(r"\s*\}\s*", text) and
            not after_reported):
            violations.append("line %d: follows the kernels; building blocks sit above the first #if %s_TARGET_ region" % (number, prefix))
            after_reported = True
        if inner != "" and not inner_open and (text.startswith(prefix) or "_define_" in text):
            stamped = re.match(r"[a-z]+_define_[A-Za-z0-9_]*\(", text)
            if re.search("^(" + prefix + "_API|" + prefix + "_PUBLIC)\\s", text) or (stamped and stamped.group(0)[:-1] in kernel_macros):
                violations.append("line %d: defines a public kernel outside #if %s" % (number, inner))
    if opened < len(opening):
        violations.append("line %d: never opens #if %s" % (len(lines), opening[opened]))
    if not violations:
        return []
    return [c.deny(violations, ("%s breaks the guards of a %s capability header, which %s;\n" % (c.path(), shape, layout)) +
                               "            extern \"C\" encloses the pragma, which encloses the building blocks and the target region or opens\n" +
                               ("            first inside it; no other condition tests %s_ARCH_ or %s_TARGET_, and each\n" % (prefix, prefix)) +
                               "            guard's #endif names it:")]

check("capability_guards_shaped", _capability_guards_shaped, view = "raw",
      paths = ["include/stringzilla/*/westmere.h", "include/stringzilla/*/goldmont.h", "include/stringzilla/*/haswell.h",
               "include/stringzilla/*/skylake.h", "include/stringzilla/*/icelake.h", "include/stringzilla/*/neon*.h",
               "include/stringzilla/*/sve*.h", "include/stringzilla/*/rvv*.h", "include/stringzilla/*/v128*.h",
               "include/stringzilla/*/loongsonasx.h", "include/stringzilla/*/powervsx.h", "include/stringzilla/*/*.cuh",
               "include/stringzilla/*/metal.h"])
example(accepts = "capability_guards_shaped", path = "include/stringzilla/probe/ampere.cuh", text = source_file("include/stringzilla/probe/ampere.cuh", r"""#if STRINGZILLA_ARCH_CUDA_
#if STRINGZILLA_ARCH_CUDA_AMPERE_

#if defined(__cplusplus)
extern "C" {
#endif

STRINGZILLA_DEVICE int sz_probe_ampere_(int value) { return value; }

#if STRINGZILLA_TARGET_AMPERE
static __global__ void __launch_bounds__(sz_probe_threads_ampere_k, 1) sz_probe_ampere_kernel_(int *value) {
    *value = sz_probe_ampere_(*value);
}
#endif // STRINGZILLA_TARGET_AMPERE

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_CUDA_AMPERE_
#endif // STRINGZILLA_ARCH_CUDA_
"""))
example(accepts = "capability_guards_shaped", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_HASWELL_

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#endif

STRINGZILLA_INLINE int sz_probe_haswell_(int value) { return value; }

#if STRINGZILLA_TARGET_HASWELL
STRINGZILLA_INLINE int sz_probe_twice_haswell_(int value) { return sz_probe_haswell_(value) * 2; }
#endif // STRINGZILLA_TARGET_HASWELL

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_X8664_HASWELL_
#endif // STRINGZILLA_ARCH_X8664_
"""))
example(accepts = "capability_guards_shaped", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_HASWELL_

#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_TARGET_HASWELL // Kernels only: an empty pragma region would fail under -Werror
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#endif

STRINGZILLA_INLINE int sz_probe_haswell_(int value) { return value; }

#if defined(__clang__)
#pragma clang attribute pop
#endif
#endif // STRINGZILLA_TARGET_HASWELL

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_X8664_HASWELL_
#endif // STRINGZILLA_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_HASWELL_

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#endif

#if defined(__cplusplus)
extern "C" {
#endif

STRINGZILLA_INLINE int sz_probe_haswell_(int value) { return value; }

#if STRINGZILLA_TARGET_HASWELL
STRINGZILLA_INLINE int sz_probe_twice_haswell_(int value) { return sz_probe_haswell_(value) * 2; }
#endif // STRINGZILLA_TARGET_HASWELL

#if defined(__cplusplus)
} // extern "C"
#endif

#if defined(__clang__)
#pragma clang attribute pop
#endif

#endif // STRINGZILLA_ARCH_X8664_HASWELL_
#endif // STRINGZILLA_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_HASWELL_

#if defined(__cplusplus)
extern "C" {
#endif

#if defined(__clang__)
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#endif

#if STRINGZILLA_TARGET_HASWELL
STRINGZILLA_INLINE int sz_probe_haswell_(int value) { return value; }
#endif // STRINGZILLA_TARGET_HASWELL

#if defined(__clang__)
#pragma clang attribute pop
#endif

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // STRINGZILLA_ARCH_X8664_HASWELL_
#endif // STRINGZILLA_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""#if defined(__cplusplus)
extern "C" {
#endif

#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_HASWELL_

#if STRINGZILLA_TARGET_HASWELL
STRINGZILLA_INLINE int sz_probe_haswell_(int value) { return value; }
#endif // STRINGZILLA_TARGET_HASWELL

#endif // STRINGZILLA_ARCH_X8664_HASWELL_
#endif // STRINGZILLA_ARCH_X8664_

#if defined(__cplusplus)
} // extern "C"
#endif
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""#if STRINGZILLA_ARCH_X8664_
#include "stringzilla/types.h"
#endif // STRINGZILLA_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_HASWELL_
STRINGZILLA_API int sz_probe_haswell(int value) { return value; }
#endif // STRINGZILLA_ARCH_X8664_HASWELL_
#endif // STRINGZILLA_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/skylake.h", text = source_file("include/stringzilla/probe/skylake.h", r"""#if STRINGZILLA_ARCH_X8664_
#if STRINGZILLA_ARCH_X8664_HASWELL_
STRINGZILLA_INLINE int sz_probe_skylake_(int value) { return value; }
#endif // STRINGZILLA_ARCH_X8664_HASWELL_
#endif // STRINGZILLA_ARCH_X8664_
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/hopper.cuh", text = source_file("include/stringzilla/probe/hopper.cuh", r"""#if STRINGZILLA_ARCH_CUDA_
#if STRINGZILLA_ARCH_CUDA_HOPPER_
#if STRINGZILLA_TARGET_HOPPER
#if STRINGZILLA_TARGET_BLACKWELL
STRINGZILLA_INLINE int sz_probe_hopper_(int value) { return value; }
#endif // STRINGZILLA_TARGET_BLACKWELL
#endif // STRINGZILLA_TARGET_HOPPER
#endif // STRINGZILLA_ARCH_CUDA_HOPPER_
#endif // STRINGZILLA_ARCH_CUDA_
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""#if STRINGZILLA_ARCH_ARM64_
#if STRINGZILLA_ARCH_ARM64_HASWELL_
#if STRINGZILLA_TARGET_HASWELL
STRINGZILLA_INLINE int sz_probe_haswell_(int value) { return value; }
#endif // STRINGZILLA_TARGET_HASWELL
#endif // STRINGZILLA_ARCH_ARM64_HASWELL_
#endif // STRINGZILLA_ARCH_ARM64_
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/ampere.cuh", text = source_file("include/stringzilla/probe/ampere.cuh", r"""#if STRINGZILLA_ARCH_CUDA_
#if STRINGZILLA_ARCH_CUDA_AMPERE_

#if STRINGZILLA_TARGET_AMPERE || STRINGZILLA_TARGET_HOPPER
static __global__ void __launch_bounds__(sz_probe_threads_ampere_k, 1) sz_probe_ampere_kernel_(int *value) {}
#endif // STRINGZILLA_TARGET_AMPERE || STRINGZILLA_TARGET_HOPPER

#endif // STRINGZILLA_ARCH_CUDA_AMPERE_
#endif // STRINGZILLA_ARCH_CUDA_
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/ampere.cuh", text = source_file("include/stringzilla/probe/ampere.cuh", r"""#if STRINGZILLA_ARCH_CUDA_
#if STRINGZILLA_ARCH_CUDA_AMPERE_

#if STRINGZILLA_TARGET_HOPPER
static __global__ void __launch_bounds__(sz_probe_threads_ampere_k, 1) sz_probe_ampere_kernel_(int *value) {}
#endif // STRINGZILLA_TARGET_HOPPER

#endif // STRINGZILLA_ARCH_CUDA_AMPERE_
#endif // STRINGZILLA_ARCH_CUDA_
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/cdna3.cuh", text = source_file("include/stringzilla/probe/cdna3.cuh", r"""#if STRINGZILLA_ARCH_ROCM_
#if STRINGZILLA_ARCH_ROCM_CDNA3_

#if STRINGZILLA_TARGET_CDNA3
static __global__ void __launch_bounds__(sz_probe_threads_cdna3_k, 1) sz_probe_cdna3_kernel_(int *value) {}
#endif // STRINGZILLA_TARGET_CDNA3

STRINGZILLA_DEVICE int sz_probe_cdna3_(int value) { return value; }

#endif // STRINGZILLA_ARCH_ROCM_CDNA3_
#endif // STRINGZILLA_ARCH_ROCM_
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/rocm.cuh", text = source_file("include/stringzilla/probe/rocm.cuh", r"""#if STRINGZILLA_ARCH_ROCM_
#if STRINGZILLA_TARGET_ROCM
static __global__ void __launch_bounds__(sz_probe_threads_rocm_k, 1) sz_probe_rocm_kernel_(int *value) {}
#endif // STRINGZILLA_TARGET_CUDA
#endif
"""))
example(rejects = "capability_guards_shaped", path = "include/stringzilla/probe/simt.cuh", text = source_file("include/stringzilla/probe/simt.cuh", r"""#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
#if STRINGZILLA_TARGET_CUDA
STRINGZILLA_INLINE int sz_probe_simt_(int value) { return value; }
#endif // STRINGZILLA_TARGET_CUDA
#endif // STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
"""))

def _joined_by_raw_continuations(c):
    """The code view as `[number, text]`, each line joined to the ones its raw line continues with a backslash."""
    lines = c.lines(view = "code")
    raws = c.lines()
    joined = []
    following = 0
    for index in range(len(lines)):
        if index < following:
            continue
        text = lines[index]
        raw = raws[index] if index < len(raws) else ""
        following = index + 1
        for _ in range(len(lines)):
            if following >= len(lines) or not re.search(r"\\\s*$", raw):
                break
            raw = raws[following] if following < len(raws) else raw
            text = re.sub(r"\\\s*$", " ", text, 1) + " " + lines[following]
            following += 1
        joined.append([index + 1, text])
    return joined

def _architecture_flags_read_no_target(c):
    prefix = c.setting("macro_prefix")
    guard = {}
    depth = 0
    readers = []
    for number, text in _joined_by_raw_continuations(c):
        if re.search(r"^\s*#\s*if", text):
            depth += 1
            guard[depth] = text
        elif re.search(r"^\s*#\s*el(if|se)", text):
            guard[depth] = guard.get(depth, "") + " " + text
        elif re.search(r"^\s*#\s*endif", text):
            depth -= 1
        elif re.search(r"^\s*#\s*define\s+" + prefix + "_ARCH_", text):
            read = prefix + "_TARGET_" in text or any([prefix + "_TARGET_" in guard.get(level, "") for level in range(1, depth + 1)])
            if read:
                readers.append("line %d: %s" % (number, text))
    if not readers:
        return []
    return [c.deny(readers, "%s defines a %s_ARCH_ flag from a %s_TARGET_; detect it from the unit's\n" % (c.path(), prefix, prefix) +
                            "            flags or its vendor, and raise a base's flag from the flags built on it:")]

check("architecture_flags_read_no_target", _architecture_flags_read_no_target, paths = ["c/stringzilla/types.h"], view = "raw")
example(accepts = "architecture_flags_read_no_target", path = "c/stringzilla/types.h", text = source_file("c/stringzilla/types.h", r"""#if STRINGZILLA_ARCH_X8664_SKYLAKE_
#undef STRINGZILLA_ARCH_X8664_HASWELL_
#define STRINGZILLA_ARCH_X8664_HASWELL_ (1)
#endif
"""))
example(rejects = "architecture_flags_read_no_target", path = "c/stringzilla/types.h", text = source_file("c/stringzilla/types.h", r"""#define STRINGZILLA_ARCH_CUDA_AMPERE_ (STRINGZILLA_TARGET_AMPERE || STRINGZILLA_TARGET_HOPPER)
"""))
example(rejects = "architecture_flags_read_no_target", path = "c/stringzilla/types.h", text = source_file("c/stringzilla/types.h", r"""#if STRINGZILLA_TARGET_SKYLAKE
#undef STRINGZILLA_ARCH_X8664_HASWELL_
#define STRINGZILLA_ARCH_X8664_HASWELL_ 1
#endif
"""))
example(accepts = "architecture_flags_read_no_target", path = "c/stringzilla/types.h", text = source_file("c/stringzilla/types.h", r"""#if STRINGZILLA_ARCH_X8664_SKYLAKE_
#undef STRINGZILLA_ARCH_X8664_HASWELL_
#define STRINGZILLA_ARCH_X8664_HASWELL_ 1
#endif
"""))

def _gpu_kernels_under_their_own_target(c):
    if not c.added() or not c.hit_lines("gpu"):
        return []
    prefix = c.setting("macro_prefix")
    root = c.setting("include_root") + "/"
    own = ""
    if c.path().startswith(root) and "/" in c.path()[len(root):]:
        base = _base_name(c.path())
        own = prefix + "_TARGET_" + (base.rsplit(".", 1)[0] if "." in base else base).upper()
    guard = {}
    depth = 0
    misplaced = []
    for number, text in _joined_by_raw_continuations(c):
        if re.search(r"^\s*#\s*define", text):
            continue
        if re.search(r"^\s*#\s*if", text):
            depth += 1
            guard[depth] = re.sub(r"^\s*#\s*if(n?def)?\s*", "", text, 1)
            continue
        if re.search(r"^\s*#\s*elif", text):
            guard[depth] = re.sub(r"^\s*#\s*elif\s*", "", text, 1)
            continue
        if re.search(r"^\s*#\s*else", text):
            guard[depth] = "!(" + guard.get(depth, "") + ")"
            continue
        if re.search(r"^\s*#\s*endif", text):
            depth -= 1
            continue
        if re.search(r"^\s*#", text):
            continue
        if not (re.search(r"(^|[^A-Za-z0-9_])__global__([^A-Za-z0-9_]|$)", text) or
                (re.search(r"(^|[^A-Za-z0-9_])(__device__|__constant__)([^A-Za-z0-9_]|$)", text) and
                 not re.search(r"__(force|no)inline__", text) and re.search(r"^[^(]*(\[|=)", text))):
            continue
        targets = 0
        target = ""
        for level in range(1, depth + 1):
            if not re.search(prefix + "_TARGET_", guard.get(level, "")):
                continue
            targets += 1
            target = re.sub(r" $", "", re.sub(r"\s+", " ", guard[level]), 1)
        if own != "":
            wrong = targets == 0
        else:
            wrong = targets > 1 or (targets > 0 and not re.search("^" + prefix + "_TARGET_[A-Z0-9]+$", target))
        if wrong:
            misplaced.append("line %d: under %s: %s" % (number, target if targets else "no target", text))
    if not misplaced:
        return []
    return [c.deny(misplaced, "%s defines a GPU kernel or table outside its own #if %s;\n" % (c.path(), own or prefix + "_TARGET_<CAPABILITY>") +
                              "            each generation file wraps the shared device bodies in its own kernels and tables, under its target alone:")]

check("gpu_kernels_under_their_own_target", _gpu_kernels_under_their_own_target, paths = CUDA_HEADERS, when = "always",
      patterns = {"gpu": "__global__|__device__|__constant__"})
example(rejects = "gpu_kernels_under_their_own_target", path = "include/stringzilla/probe/simt.cuh", text = source_file("include/stringzilla/probe/simt.cuh", r"""#if STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
static __global__ void __launch_bounds__(sz_probe_threads_simt_k, 1) sz_probe_simt_kernel_(int *value) {}
#endif // STRINGZILLA_ARCH_CUDA_ || STRINGZILLA_ARCH_ROCM_
"""))
example(rejects = "gpu_kernels_under_their_own_target", path = "include/stringzilla/cuda.cuh", text = source_file("include/stringzilla/cuda.cuh", r"""#if STRINGZILLA_TARGET_CUDA || STRINGZILLA_TARGET_AMPERE
static __global__ void __launch_bounds__(sz_probe_threads_cuda_k, 1) sz_probe_cuda_kernel_(int *value) {}
#endif // STRINGZILLA_TARGET_CUDA || STRINGZILLA_TARGET_AMPERE
"""))
example(rejects = "gpu_kernels_under_their_own_target", path = "include/stringzilla/cuda.cuh", text = source_file("include/stringzilla/cuda.cuh", r"""#if STRINGZILLA_TARGET_CUDA
#if STRINGZILLA_TARGET_AMPERE
static __device__ int sz_probe_table_cuda_[4] = {1, 2, 3, 4};
#endif // STRINGZILLA_TARGET_AMPERE
#endif // STRINGZILLA_TARGET_CUDA
"""))
example(accepts = "gpu_kernels_under_their_own_target", path = "include/stringzilla/cuda.cuh", text = source_file("include/stringzilla/cuda.cuh", r"""#if STRINGZILLA_TARGET_CUDA
static __device__ int sz_probe_table_cuda_[4] = {1, 2, 3, 4};
static __global__ void __launch_bounds__(sz_probe_threads_cuda_k, 1) sz_probe_cuda_kernel_(int *value) {}
#endif // STRINGZILLA_TARGET_CUDA
"""))

def _registration_paths_unmixed(c):
    if not c.added() or not c.hit_lines("opener"):
        return []
    prefix = c.setting("project_namespace_alias")
    generations = "|".join(c.setting("generation_suffixes"))
    mixed = []
    opened = False
    text = ""
    start = 0
    touched = False
    for index, line in enumerate(c.lines(view = "code")):
        if not opened and c.has("opener", index + 1):
            opened = True
            text = ""
            start = index + 1
            touched = False
        if not opened:
            continue
        text = text + " " + line
        if c.is_added(index + 1):
            touched = True
        if not ";" in line:
            continue
        opened = False
        if (touched and re.search("(^|[^A-Za-z0-9_])" + prefix + "_[a-z0-9_]+_best([^A-Za-z0-9_]|$)", text) and
            re.search("(^|[^A-Za-z0-9_])" + prefix + "_[a-z0-9_]+_(" + generations + ")([^A-Za-z0-9_]|$)", text)):
            mixed.append("line %d: %s" % (start, text[:160]))
    if not mixed:
        return []
    return [c.deny(mixed, "%s mixes a dispatch export with a generation kernel in one registration; test each through its own:" % c.path())]

check("registration_paths_unmixed", _registration_paths_unmixed, when = "always",
      paths = ["test/*.c", "test/*.h", "test/*.cpp", "test/*.hpp", "test/*.cu", "test/*.cuh", "test/*.hip", "test/*.mm",
               "bench/*.c", "bench/*.h", "bench/*.cpp", "bench/*.hpp", "bench/*.cu", "bench/*.cuh", "bench/*.hip", "bench/*.mm"],
      patterns = {"opener": r"run_(kernel|test)_case\(|_backend_t const [A-Za-z_0-9]* *\{"})
example(rejects = "registration_paths_unmixed", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void run_probe_cases() {
    run_kernel_case("sz_find_best", test_find, haswell, cpu_best<sz_find_best>,
                    sz_find_haswell);
}
"""))
example(accepts = "registration_paths_unmixed", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void run_probe_cases() {
    run_kernel_case("sz_find_serial", test_find, serial, sz_find_serial);
    run_kernel_case("test_find(cpu_best<sz_find_best>)", test_find, serial, cpu_best<sz_find_best>);
}
"""))

def _materialized_names_suffixed(c):
    if not c.added() or not c.hit_lines("enum"):
        return []
    unsuffixed = []
    in_enum = False
    fresh = True
    for index, line in enumerate(c.lines(view = "code")):
        number = index + 1
        if re.search(r"^\s*#", line):
            continue
        code = re.sub(r'"([^"\\]|\\.)*"', "", line)
        body = None
        if in_enum:
            body = code
            closing = body.find("}")
            if closing >= 0:
                body = body[:closing]
                in_enum = False
        else:
            found = re.search(r"(^|[^A-Za-z0-9_])enum(\s+(class|struct))?(\s+[A-Za-z_][A-Za-z0-9_]*)?(\s*:[^{]*)?\s*\{", code)
            if found:
                body = code[found.end():]
                closing = body.find("}")
                if closing >= 0:
                    body = body[:closing]
                else:
                    in_enum = True
                fresh = True
        if body != None:
            items = body.split(",")
            for item in range(0 if fresh else 1, len(items)):
                name = re.sub(r"[\s{}]", "", re.sub(r"=.*$", "", items[item], 1))
                if name != "" and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) and not name.endswith("_k") and c.is_added(number):
                    unsuffixed.append("line %d: %s" % (number, line))
            # A line not ending in a comma leaves the next one continuing its initializer, not naming an enumerator.
            trimmed = re.sub(r"\s", "", body)
            if trimmed != "":
                fresh = trimmed.endswith(",")
    if not unsuffixed:
        return []
    return [c.deny(unsuffixed, "%s names an enumerator without '_k' - every enumerator ends in '_k':" % c.path())]

check("materialized_names_suffixed", _materialized_names_suffixed, paths = C_SOURCES, when = "always",
      patterns = {"enum": r"(^|[^A-Za-z0-9_])enum"})
example(rejects = "materialized_names_suffixed", path = "include/probe.h", text = source_file("include/probe.h", r"""enum { probe_threads_per_block = 256 };
"""))
example(rejects = "materialized_names_suffixed", path = "include/probe.h", text = source_file("include/probe.h", r"""enum {
    probe_first_k = 1,
    probe_second = 2,
};
"""))
example(accepts = "materialized_names_suffixed", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""struct probe_t {
    int value;
};
template <typename type_>
struct probe_tape {
    type_ value;
};
enum { probe_threads_per_block_k = 256 };
enum class probe_order_t : int { shuffled_k, sorted_k };
enum {
    probe_mask_k = (probe_first_bit_k | probe_second_bit_k) &
                   probe_profile_bits_k
};
"""))

def _tiers_skip_own_family_header(c):
    prefix = c.setting("project_include_prefix")
    own = "^\\s*#\\s*include\\s*[<\"]" + prefix + "/" + c.path().split("/")[2] + "\\.h[>\"]"
    included = ["line %d: %s" % (hit.line, hit.text.rstrip()) for hit in c.hits("include") if re.search(own, hit.text)]
    if not included:
        return []
    return [c.deny(included, "%s includes its family's public header;\n" % c.path() +
                             "            shared constants and types belong in c/%s/types.h:" % prefix)]

check("tiers_skip_own_family_header", _tiers_skip_own_family_header, paths = ["include/stringzilla/*/*.h", "include/stringzilla/*/*.cuh"], patterns = {"include": INCLUDE_LINE})
example(rejects = "tiers_skip_own_family_header", path = "include/@project_include_prefix@/probe/serial.h", text = source_file("include/@project_include_prefix@/probe/serial.h", r"""#include "@project_include_prefix@/probe.h"
"""))
example(accepts = "tiers_skip_own_family_header", path = "include/@project_include_prefix@/probe/serial.h", text = source_file("include/@project_include_prefix@/probe/serial.h", r"""#include "@project_include_prefix@/other.h"
"""))

example(rejects = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void probe(void) { fmt::println("  - testing the probe..."); }
"""))
example(rejects = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""void probe(void) { std::fprintf(stdout, "probe passed\n"); }
"""))
example(accepts = "test_bodies_quiet", path = "test/probe.cpp", text = source_file("test/probe.cpp", r"""/** Reports a failure to stderr, where a bare @c fmt::println would reach stdout. */
void probe(int value) {
    if (value < 0) fmt::println(stderr, "negative value {}", value);
}
"""))
example(rejects = "test_bodies_quiet", path = "test/probe.hip", text = source_file("test/probe.hip", r"""void probe(void) { fmt::println("  - testing the probe..."); }
"""))
example(accepts = "test_bodies_quiet", path = "test/main_cpu.cpp", text = source_file("test/main_cpu.cpp", r"""void print_summary(void) { fmt::println("All tests passed!"); }
"""))
example(rejects = "macro_families", path = "CMakeLists.txt", text = source_file("CMakeLists.txt", r"""option(STRINGZILLA_USE_SANITIZERS "Sanitize Debug builds" ON)
"""))
example(rejects = "type_suffixes", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""template <typename type_> struct probe_t;
"""))
example(rejects = "type_suffixes", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""template <
    typename first_type_,
    typename second_type_>
struct probe2_t;
"""))
example(accepts = "type_suffixes", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""template <typename value_type_> value_type_ probe() { struct local_t {}; return {}; }
"""))
example(accepts = "type_suffixes", path = "include/probe.hpp", text = source_file("include/probe.hpp", r"""template <typename type_> struct probe;
using probe_t = probe<int>;
"""))
example(rejects = "type_suffixes", path = "include/probe.hpp", head = source_file("include/probe.hpp", "template <typename type_>\nstruct probe;\n"),
        text = source_file("include/probe.hpp", "template <typename type_>\nstruct probe_t;\n"))
example(rejects = "type_suffixes", path = "include/probe.hpp", head = source_file("include/probe.hpp", "template <typename type_>\nstruct probe_t;\n"),
        text = source_file("include/probe.hpp", "template <typename value_type_>\nstruct probe_t;\n"))
example(rejects = "tsdoc_file_header", path = "swift/Probe.swift", text = r"""/**
 *  @brief One staged fixture for one rule.
 *  @file swift/Probe.swift
 *  @author Selftest
 *  @date January 1, 2026
 */
public struct Probe {}
""")
example(accepts = "tsdoc_file_header", path = "swift/Probe.swift", text = r"""/**
 *  @file swift/Probe.swift
 *  @author Selftest
 *  @date January 1, 2026
 *  @brief One staged fixture for one rule.
 */
public struct Probe {}
""")
def _release_files(version, stale = None):
    """Every version site a release stamps at one version, with `stale` as `[path, old, new]` editing one site."""
    major, minor, patch = version.split("-")[0].split(".")
    platforms = ["darwin-arm64", "darwin-x64", "linux-arm64", "linux-x64", "win32-arm64", "win32-x64"]
    files = {
        "VERSION": version + "\n",
        "Cargo.toml": "[package]\nname = \"stringzilla\"\nversion = \"%s\"\n" % version,
        "pixi.toml": "[workspace]\nversion = \"%s\"\n\n[package]\nversion = \"%s\"\n" % (version, version),
        "mojo/pixi.toml": "[package]\nversion = \"%s\"\n" % version,
        "mojo/stringzilla/library.mojo": "comptime BINDING_MAJOR = %s\n" % major,
        "mojo/README.md": "tag = \"v%s\"\n" % version,
        "Cargo.lock": "[[package]]\nname = \"stringzilla\"\nversion = \"%s\"\n" % version,
        "package.json": ("{\n  \"name\": \"stringzilla\",\n  \"version\": \"%s\",\n  \"optionalDependencies\": {\n" % version +
                         "".join(["    \"@stringzilla/%s\": \"%s\",\n" % (platform, version) for platform in platforms]) + "  }\n}\n"),
        "StringZilla.csproj": "<Project>\n  <PropertyGroup>\n    <Version>%s</Version>\n  </PropertyGroup>\n</Project>\n" % version,
        "c/stringzilla/types.h": "#define STRINGZILLA_VERSION_MAJOR %s\n#define STRINGZILLA_VERSION_MINOR %s\n#define STRINGZILLA_VERSION_PATCH %s\n" % (major, minor, patch),
        "Package.swift": ("let release = \"https://github.com/ashvardanian/StringZilla/releases/download/v%s\"\n" % version +
                          "let checksum = \"%s\"\n" % ("a" * 64)),
    }
    for platform in platforms:
        files["javascript/@stringzilla-%s/package.json" % platform] = "{\n  \"name\": \"@stringzilla/%s\",\n  \"version\": \"%s\",\n}\n" % (platform, version)
    if stale:
        files[stale[0]] = files[stale[0]].replace(stale[1], stale[2])
    return files

example(accepts = "message_release", files = _release_files("6.1.0-rc.9"), message = "Release: v6.1.0-rc.9\n")
example(rejects = "message_release", files = _release_files("6.1.0-rc.9", ["javascript/@stringzilla-win32-x64/package.json", "6.1.0-rc.9", "6.1.0-rc.8"]), message = "Release: v6.1.0-rc.9\n")
example(rejects = "message_release", files = _release_files("6.1.0", ["Cargo.lock", "6.1.0", "6.0.0"]), message = "Release: v6.1.0\n")
example(rejects = "message_release", files = _release_files("6.1.0", ["c/stringzilla/types.h", "MINOR 1", "MINOR 0"]), message = "Release: v6.1.0\n")
example(rejects = "message_release", files = _release_files("6.1.0", ["Package.swift", "a" * 64, "0" * 64]), message = "Release: v6.1.0\n")
example(rejects = "message_subject", files = _release_files("6.1.0"), message = "Make: Bump the version\n")

KERNEL_HEADERS = ["include/stringzilla/*/*.h", "include/stringzilla/*/*.cuh"]

def _capability(c):
    """The capability a header is named after: its file name without the extension."""
    name = _base_name(c.path())
    dot = name.rfind(".")
    return name[:dot] if dot >= 0 else name

def _target_closures_absent(c):
    closures = ["%d:%s" % (number, text) for number, text in _hit_texts(c, "closure").items()]
    if not c.added() or not closures:
        return []
    return [c.deny(closures, "%s spells a STRINGZILLA_TARGET_<NAME>_ name; test STRINGZILLA_ARCH_<ARCH>_<NAME>_ for a\n" % c.path() +
                             "            capability's building blocks, STRINGZILLA_ARCH_<VENDOR>_ for a GPU vendor's, and\n" +
                             "            STRINGZILLA_TARGET_<NAME> for kernels:")]

check("target_closures_absent", _target_closures_absent, exclude = ["CHANGELOG*"], view = "raw", when = "always",
      patterns = {"closure": r"STRINGZILLA_TARGET_[A-Z0-9]+_([^A-Za-z0-9_]|$)"})
example(rejects = "target_closures_absent", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""#if STRINGZILLA_TARGET_HASWELL_
static int probe(void) { return 1; }
#endif
"""))

def _kernel_documented_at_declaration(c):
    documented = [hit.line for hit in c.hits("api")
                  if c.is_added(hit.line - 1) and c.has("closer", hit.line - 1) and not c.has("copydoc", hit.line - 1)]
    if not documented:
        return []
    return [c.deny(documented, "%s documents a public kernel definition;\n" % c.path() +
                               "            move the docblock to its declaration in c/stringzilla/<family>.h:")]

check("kernel_documented_at_declaration", _kernel_documented_at_declaration, paths = KERNEL_HEADERS, view = "raw",
      patterns = {"api": "^STRINGZILLA_API ", "closer": r"\*/\s*$", "copydoc": "@copydoc"}, unless = ["closer", "copydoc"])
example(rejects = "kernel_documented_at_declaration", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""/** Documented here. */
STRINGZILLA_API void sz_probe_haswell(void) {}
"""))

def _dispatch_masks_list_their_kernels(c):
    """Each capability list names exactly the tiers its kernel array compiles, as dispatch indexes the
    array by counting the list's bits."""
    raw = c.lines()
    arrays = {}
    current = ""
    collecting = False
    entries = ""
    reports = []
    for index in range(len(raw)):
        text = raw[index]
        opened = re.search(r"static sz_kernel_punned_t const [a-z0-9_]+\[\] = \{", text)
        if opened != None:
            current = re.sub(r"^.*const ([a-z0-9_]+)\[\].*$", r"\1", text)
            arrays[current] = ["serial"] if current == "cpu" else []
            continue
        if current != "":
            if re.search(r"#if STRINGZILLA_TARGET_[A-Z0-9]+", text) != None:
                arrays[current].append(re.sub(r"^.*#if STRINGZILLA_TARGET_([A-Z0-9]+).*$", r"\1", text).lower())
            if re.match(r"\s*\};", text) != None:
                current = ""
            continue
        if re.search(r"lists\[sz_capability_groups_k\] = \{", text) != None:
            collecting = True
            entries = ""
            continue
        if not collecting:
            continue
        if re.match(r"\s*\};", text) == None:
            entries += " " + text
            continue
        collecting = False
        for entry in re.findall(r"\{[^{}]*\}", entries):
            name = re.sub(r"^.*[^a-z0-9_]([a-z0-9_]+)\s*\}$", r"\1", entry)
            listed = sorted([re.sub(r"^sz_cap_([a-z0-9]+)_k$", r"\1", bit) for bit in re.findall(r"sz_cap_[a-z0-9]+_k", entry)])
            compiled = sorted(arrays.get(name, []))
            if listed != compiled:
                reports.append("line %d: %s lists %s for kernels %s" % (index + 1, name, listed, compiled))
        arrays = {}
    if not reports:
        return []
    return [c.deny(reports, "%s lists capabilities that differ from the tiers its kernel array compiles; dispatch picks a\n" % c.path() +
                            "            kernel by counting the list's bits, so every listed bit needs its #if STRINGZILLA_TARGET_ entry:")]

check("dispatch_masks_list_their_kernels", _dispatch_masks_list_their_kernels, paths = ["src/dispatch/*.c"], when = "always")
example(rejects = "dispatch_masks_list_their_kernels", path = "src/dispatch/probe.c", text = source_file("src/dispatch/probe.c", r"""static sz_capability_kernels_t const *sz_probe_capabilities(void) {
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        (sz_kernel_punned_t)&sz_probe_serial,
#if STRINGZILLA_TARGET_NEON
        (sz_kernel_punned_t)&sz_probe_neon,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k, cpu},
    };
    return lists;
}
"""))
example(accepts = "dispatch_masks_list_their_kernels", path = "src/dispatch/probe.c", text = source_file("src/dispatch/probe.c", r"""static sz_capability_kernels_t const *sz_probe_capabilities(void) {
    static sz_kernel_punned_t const cpu[] = {
        STRINGZILLA_NULL,
        (sz_kernel_punned_t)&sz_probe_serial,
#if STRINGZILLA_TARGET_NEON
        (sz_kernel_punned_t)&sz_probe_neon,
#endif
    };
    static sz_capability_kernels_t const lists[sz_capability_groups_k] = {
        {sz_cap_serial_k | sz_cap_neon_k * STRINGZILLA_TARGET_NEON, cpu},
    };
    return lists;
}
"""))

def _backend_includes_no_dispatch_umbrella(c):
    umbrellas = ["%d:%s" % (number, text) for number, text in _hit_texts(c, "umbrella").items() if not c.has("kept", number)]
    if not c.added() or not umbrellas:
        return []
    return [c.deny(umbrellas, "%s includes a dispatch umbrella;\n" % c.path() +
                              "            include the sibling <family>/<isa>.h and call its kernel instead:")]

check("backend_includes_no_dispatch_umbrella", _backend_includes_no_dispatch_umbrella, paths = KERNEL_HEADERS,
      exclude = ["include/stringzilla/*/serial.h"], view = "raw", when = "always",
      patterns = {"umbrella": r'^#include "stringzilla/[A-Za-z0-9_]+\.h"', "kept": r'"stringzilla/(types|metal)\.h"'})
example(rejects = "backend_includes_no_dispatch_umbrella", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""#include "stringzilla/find.h"
"""))
example(accepts = "backend_includes_no_dispatch_umbrella", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""#include "stringzilla/types.h"
#include "stringzilla/find/haswell.h"
"""))

def _helpers_end_in_capability(c):
    capability = _capability(c)
    ending = "_" + capability + "_(kernel_)?$"
    named = []
    for hit in c.hits("definition"):
        match = re.search(r"sz_[a-z0-9_#]+_\s*\(", hit.text)
        name = re.sub(r"\s*\($", "", match.group(0), 1) if match != None else ""
        if name != "" and not re.search(ending, name):
            named.append([hit.line, name])
    if not named:
        return []
    seen = {}
    for line in c.lines(rev = "head"):
        for match in re.finditer(r"\bsz_[a-z0-9_#]+_\(", line):
            seen[match.group(0)[:-1]] = True
    misnamed = ["line %d: %s" % (number, name) for number, name in named if not name in seen]
    if not misnamed:
        return []
    return [c.deny(misnamed, "%s defines a helper whose name does not end in its capability, %s;\n" % (c.path(), capability) +
                             "            name it sz_<operation>_%s_, a kernel_ role after it at most:" % capability)]

check("helpers_end_in_capability", _helpers_end_in_capability, paths = KERNEL_HEADERS,
      exclude = ["include/stringzilla/*/serial.h", "include/stringzilla/*/tables.h", "include/stringzilla/*/kernels.cuh"],
      patterns = {"definition": r"^\s*(static\s+)?(STRINGZILLA_INLINE|STRINGZILLA_OUTLINED|STRINGZILLA_DEVICE|STRINGZILLA_CONSTEXPR|__global__)"})
example(rejects = "helpers_end_in_capability", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""STRINGZILLA_INLINE int sz_probe_validate_(void) { return 1; }
"""))
example(accepts = "helpers_end_in_capability", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""STRINGZILLA_INLINE int sz_probe_validate_haswell_(void) { return 1; }
"""))

def _macro_functions(body):
    """The header of each function a macro body defines, with every parenthesized list in it as one `@`."""
    headers = []
    depth = 0
    start = 0
    for mark in re.finditer("[{};]", body):
        if mark.group(0) == "{":
            if depth == 0:
                header = re.sub(r"\s*##\s*", "##", body[start:mark.start()])
                for _ in range(header.count("(")):
                    header = re.sub(r"\([^()]*\)", "@", header)
                named = re.search(r"[A-Za-z0-9_@>#][\s*&]+([A-Za-z_][A-Za-z0-9_#]*)\s*@[^@=]*$", header)
                if named and not named.group(1) in ["if", "for", "while", "switch", "constexpr"]:
                    headers.append(header.strip())
            depth += 1
        elif mark.group(0) == "}":
            depth -= 1
        if depth == 0:
            start = mark.end()
    return headers

def _macro_last_line(lines, first):
    for last in range(first, len(lines)):
        if not re.search(r"\\\s*$", lines[last - 1]):
            return last
    return len(lines)

def _macros_define_no_functions(c):
    if not c.added() or not c.hit_lines("define"):
        return []
    generated = []
    for first in c.hit_lines("define"):
        last = _macro_last_line(c.lines(), first)
        if not any([c.is_added(number) for number in range(first, last + 1)]):
            continue
        macro = blank(blank(c.lines()[first - 1:last], "comments"), "literals")
        text = " ".join([re.sub(r"\\\s*$", "", line, 1).strip() for line in macro])
        name = re.match(r"\s*#\s*define\s+([A-Za-z0-9_]+)(\([^)]*\))?", text)
        generated.extend(["line %d: %s defines %s" % (first, name.group(1), function) for function in _macro_functions(text[name.end():])])
    if not generated:
        return []
    return [c.deny(generated, "%s defines a function through a macro, which no search finds;\n" % c.path() +
                              "            write each function out, over helpers its capabilities share in serial.h or simt.cuh:")]

check("macros_define_no_functions", _macros_define_no_functions, paths = C_SOURCES, when = "always",
      patterns = {"define": r"^\s*#\s*define\s+[A-Za-z_]"})
example(rejects = "macros_define_no_functions", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""#define sz_probe_kernels_(isa) \
    /* Probes one value of the capability named by the argument, and answers one for \
       every value it reads. */ \
    STRINGZILLA_INLINE int sz_probe_##isa##_(void) { return 1; }
"""))
example(rejects = "macros_define_no_functions", path = "include/stringzilla/probe.cuh", text = source_file("include/stringzilla/probe.cuh", r"""#define PROBE_KERNEL \
    __global__ static void __launch_bounds__(sz_probe_threads_k, 1) sz_probe_simt_kernel_(void) { sz_probe_simt_(); }
"""))
example(accepts = "macros_define_no_functions", path = "include/stringzilla/probe.h", text = source_file("include/stringzilla/probe.h", r"""#define sz_probe_swap_(i, j)                \
    do {                                    \
        if (pgrams[i] > pgrams[j]) {        \
            sz_swap_(sz_pgram_t, pgrams[i], pgrams[j]); \
        }                                   \
        else if (i) { sz_probe_note_("{"); } \
    } while (0)
#define sz_probe_assert_(condition, name) typedef char sz_probe_assert_##name[(condition) ? 1 : -1]
#define sz_probe_order_(a, b) ((sz_ordering_t) {sz_probe_(a), sz_probe_(b)})
"""))

def _names_in_head(t):
    """Every `sz_*` name of HEAD's C sources, so a check judges only the names a change introduces."""
    names = {}
    for path in t.files("head", within(["c", "include", "src"], C_SOURCES)):
        for name in re.findall(r"\bsz_[a-z0-9_]+", t.read("head", path) or ""):
            names[name] = True
    return names

fact("names_in_head", _names_in_head)

def _names_introduced(c, names):
    """Each name of the `[line, name]` pairs that HEAD never spells, as evidence at its first line."""
    first = {}
    for line, name in names:
        if not name in first and not name in c.fact("names_in_head"):
            first[name] = "line %d: %s" % (line, name)
    return list(first.values())

HELPER_DTYPE_WORD = "(f[0-9]+|[iub][0-9]+)(x|m[1248]|(x[0-9]+)+)?"

def _role_follows_dtype(name, suffixes):
    """Whether a helper names its role after its dtype; one that opens with a dtype has no family, and a conversion no role."""
    words = name[:-1].split("_")[1:]
    dtypes = [index for index, word in enumerate(words) if re.fullmatch(HELPER_DTYPE_WORD, word)]
    if not dtypes or dtypes[0] == 0:
        return False
    following = [word for word in words[dtypes[0] + 1:] if not re.fullmatch(HELPER_DTYPE_WORD, word)]
    if any([word in ["to", "as", "from"] for word in following]):
        return False
    return any([not word in suffixes for word in following])

def _helpers_name_role_before_dtype(c):
    suffixes = c.setting("generation_suffixes") + ["simt", "kernel", "t"]
    names = [[hit.line, hit.text[hit.start:hit.end]] for hit in c.hits("helper")]
    reversed_names = _names_introduced(c, [pair for pair in names if _role_follows_dtype(pair[1], suffixes)])
    if not reversed_names:
        return []
    return [c.deny(reversed_names, "%s names a helper's dtype before its role;\n" % c.path() +
                                   "            name it sz_<family>_<role>_<dtype>_<capability>_, like sz_levenshtein_step_u64x4_haswell_:")]

check("helpers_name_role_before_dtype", _helpers_name_role_before_dtype, paths = within(["c", "include", "src"], C_SOURCES),
      patterns = {"helper": r"\bsz_[a-z0-9_]+_\b"})
example(rejects = "helpers_name_role_before_dtype", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""STRINGZILLA_INLINE int sz_probe_u64x4_step_haswell_(void) { return 1; }
"""))
example(accepts = "helpers_name_role_before_dtype", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""STRINGZILLA_INLINE int sz_probe_step_u64x4_haswell_(void) { return 1; }
STRINGZILLA_INLINE int sz_u32_ctz_haswell_(void) { return 1; }
STRINGZILLA_INLINE int sz_u8x32_to_u16x16x2_haswell_(void) { return 1; }
"""))
example(accepts = "helpers_name_role_before_dtype", path = "include/stringzilla/probe/haswell.h",
        head = {"include/stringzilla/probe/skylake.h": "STRINGZILLA_INLINE int sz_probe_u8_row_haswell_(void) { return 1; }\n"},
        text = _guarded_source("include/stringzilla/probe/haswell.h", r"""STRINGZILLA_INLINE int sz_probe_u8_row_haswell_(void) { return 1; }
"""))

def _helpers_use_listed_roles(c):
    retired = _names_introduced(c, [[hit.line, hit.text[hit.start:hit.end]] for hit in c.hits(["walk", "engine"])])
    if not retired:
        return []
    return [c.deny(retired, "%s introduces a helper with a retired word;\n" % c.path() +
                            "            a pass over the text is a walk, and an engine is made by init and released by free, as in sz_ngrams_engine_init_:")]

check("helpers_use_listed_roles", _helpers_use_listed_roles, paths = within(["c", "include", "src"], C_SOURCES),
      patterns = {"walk": r"\bsz_([a-z0-9_]+_sweep|(levenshtein|ngrams)_([a-z0-9_]+_)?round)_([a-z0-9_]*_)?\b",
                  "engine": r"\bsz_[a-z0-9_]+_engine_(build|open|close)_([a-z0-9_]*_)?\b"})
example(rejects = "helpers_use_listed_roles", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""STRINGZILLA_INLINE int sz_probe_sweep_u64x4_haswell_(void) { return 1; }
"""))
example(rejects = "helpers_use_listed_roles", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""STRINGZILLA_INLINE int sz_ngrams_overlaps_round_haswell_(void) { return 1; }
"""))
example(rejects = "helpers_use_listed_roles", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""STRINGZILLA_INLINE int sz_probe_engine_open_haswell_(void) { return 1; }
"""))
example(rejects = "helpers_use_listed_roles", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""STRINGZILLA_INLINE int sz_probe_engine_build_haswell_(void) { return 1; }
"""))
example(accepts = "helpers_use_listed_roles", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""STRINGZILLA_INLINE int sz_probe_walk_u64x4_haswell_(void) { return 1; }
STRINGZILLA_INLINE int sz_aes256_round_key_haswell_(void) { return 1; }
STRINGZILLA_INLINE int sz_probe_engine_init_haswell_(void) { return 1; }
STRINGZILLA_INLINE int sz_probe_engine_free_haswell_(void) { return 1; }
"""))

SDK_SOURCES = ["c/*", "cpp/*", "python/*", "rust/*", "golang/*", "java/*", "csharp/*", "swift/*", "javascript/*", "mojo/*",
               "include/stringzilla/*.hpp"]

def _sdk_names_use_shared_words(c):
    demanded = c.setting("sdk_interface_names")
    retired = [hit for hit in c.hits(["retired", "native"])
               if not re.search("[A-Za-z0-9_]+", hit.text[hit.start:hit.end]).group(0) in demanded]
    denials = []
    if retired:
        denials.append(c.deny(retired, "%s spells a name with a word every SDK retired; `r` marks the reversed form, a set of bytes\n" % c.path() +
                                       "            is a byteset or a not_byteset, and code points are counted by utf8_count, in each language's casing:"))
    if c.path().endswith(".swift") and c.hits("prefixed"):
        denials.append(c.deny(c.hits("prefixed"), "%s prefixes a public type with the library's name; callers tell it from a standard type\n" % c.path() +
                                                  "            by the module, as StringZilla.Hasher and Swift.Hasher:"))
    borrowed = [] if c.path().endswith(".rs") else c.hits("newed")
    borrowed += [] if c.path().endswith((".hpp", ".cpp")) else c.hits("made")
    if borrowed:
        denials.append(c.deny(borrowed, "%s names a constructor with another language's word; an SDK makes a thing the way it already does, with make\n" % c.path() +
                                        "            in C++, new and new_in in Rust, the type in Python, init in Swift, from in JavaScript, New<Type> in Go and __init__ in Mojo:"))
    return denials

# The `native` words are also spelled by the languages' own libraries, so a call through a receiver passes.
check("sdk_names_use_shared_words", _sdk_names_use_shared_words, paths = SDK_SOURCES, exclude = ["*.md"],
      patterns = {"retired": r"[A-Za-z0-9_]*(find_(first|last)_of|(first|last)_not_of|[Ff]ind(First|Last)Of|([Ff]irst|[Ll]ast)NotOf|" +
                             r"[Cc]ountRunes|(find_all|split)_(other_)?characters)[A-Za-z0-9_]*",
                  "native": r"(^|[^A-Za-z0-9_.#:])[A-Za-z0-9_]*([Ii]ndexOf|LastIndex|IndexAny|IndexByte|find(First|Last))[A-Za-z0-9_]*(\s*\(|<)",
                  "prefixed": r"^\s*public\s+(final\s+)?(struct|class|enum|protocol|actor|typealias)\s+StringZilla[A-Za-z0-9_]",
                  "newed": r"(^|[^A-Za-z0-9_:.])(new_in|newIn)\s*\(|(^|[^A-Za-z0-9_])(def|func|function|static)\s+(\([^)]*\)\s*)?new\s*[(<]",
                  "made": r"(^|[^A-Za-z0-9_])(def|func|fn|function|static)\s+(\([^)]*\)\s*)?[Mm]ake\s*[(<]|" +
                          r"(^|\s)(public|private|protected|internal)\s[^;=(]*\s[Mm]ake\s*\("})
example(rejects = "sdk_names_use_shared_words", path = "c/stringzilla/probe.h", text = source_file("c/stringzilla/probe.h", r"""/** Probes the last byte of a set. */
STRINGZILLA_API sz_status_t sz_find_last_of_serial(sz_cptr_t haystack, sz_size_t haystack_length);
"""))
example(rejects = "sdk_names_use_shared_words", path = "include/stringzilla/probe.hpp", text = source_file("include/stringzilla/probe.hpp", r"""template <typename haystack_type_> auto rsplit_other_characters(haystack_type_ &&haystack) noexcept;
"""))
example(rejects = "sdk_names_use_shared_words", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package sz

// LastIndexAny returns the last byte of the set.
func LastIndexAny(str string, byteset string) int64 { return -1 }
"""))
example(rejects = "sdk_names_use_shared_words", path = "java/Probe.java",
        text = "public final class Probe {\n    public static long uncasedIndexOf(byte[] haystack, byte[] needle) { return -1; }\n}\n")
example(rejects = "sdk_names_use_shared_words", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""export function findLastOf(haystack: Uint8Array, byteset: Uint8Array): bigint {
  return -1n;
}
"""))
example(rejects = "sdk_names_use_shared_words", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""extension String {
    public func findFirst(substring needle: String) -> Index? { return nil }
    public var runes: Int { return self.utf8.countRunes() }
}
"""))
example(rejects = "sdk_names_use_shared_words", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""public final class StringZillaHasher {}
"""))
example(accepts = "sdk_names_use_shared_words", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""public final class Hasher {}
public struct Error: Swift.Error {}
extension String {
    public func rfindByteset(_ byteset: String) -> Index? { return nil }
}
"""))
example(accepts = "sdk_names_use_shared_words", path = "golang/probe_test.go", text = source_file("golang/probe_test.go", r"""package sz

// TestRFindByteset compares RFindByteset against strings.LastIndexAny, see https://pkg.go.dev/strings#LastIndexAny.
func TestRFindByteset(t *testing.T) {
	if int(RFindByteset("abc", "c")) != strings.LastIndexAny("abc", "c") {
		t.Fail()
	}
}
"""))
example(accepts = "sdk_names_use_shared_words", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""export function rfindByteset(haystack: Uint8Array, kinds: string[], kind: string): number {
  return kinds.indexOf(kind) + haystack.findLastIndex((byte) => byte === 0);
}
"""))
example(rejects = "sdk_names_use_shared_words", path = "swift/Probe.swift", text = source_file("swift/Probe.swift", r"""extension Probe {
    public static func make(_ text: String) -> Probe { return Probe() }
}
"""))
example(rejects = "sdk_names_use_shared_words", path = "javascript/probe.ts", text = source_file("javascript/probe.ts", r"""export class Probe {
  static newIn(allocator: Allocator): Probe {
    return new Probe(allocator);
  }
}
"""))
example(accepts = "sdk_names_use_shared_words", path = "rust/probe.rs", text = source_file("rust/probe.rs", r"""impl<A: Allocator> Probe<A> {
    pub fn new_in(allocator: A) -> Self {
        Self { bytes: Vec::new_in(allocator) }
    }
}
"""))
example(accepts = "sdk_names_use_shared_words", path = "include/stringzilla/probe.hpp", text = source_file("include/stringzilla/probe.hpp", r"""struct probe_t {
    static expected<probe_t> make(string_view_t text) noexcept;
};
"""))
example(accepts = "sdk_names_use_shared_words", path = "golang/probe.go", text = source_file("golang/probe.go", r"""package sz

// NewProbe makes a probe over eight bytes.
func NewProbe() *Probe { return &Probe{bytes: make([]byte, 8)} }
"""))
example(accepts = "sdk_names_use_shared_words", path = "csharp/Probe.cs", settings = {"sdk_interface_names": ["IndexOf"]},
        text = "public sealed class Probe {\n    public int IndexOf(byte item) { return -1; }\n}\n")
example(rejects = "sdk_names_use_shared_words", path = "csharp/Probe.cs",
        text = "public sealed class Probe {\n    public int IndexOf(byte item) { return -1; }\n}\n")

C_FUNCTION = r"^(STRINGZILLA_[A-Z_]+|static|inline)\s[^(=;]*[^A-Za-z0-9_]sz_[a-z0-9_]+\s*\("

def _c_function_name(declaration):
    return re.search(r"(sz_[a-z0-9_]+)\s*\($", re.search(C_FUNCTION, declaration).group(0)).group(1)

def _c_functions(t):
    """Where the C headers first declare each function, as `name: [path, line]`."""
    declared = {}
    for path, number, line in t.grep("proposed", C_FUNCTION, ["c/*.h"]):
        name = _c_function_name(line)
        if not name in declared:
            declared[name] = [path, number]
    return declared

fact("c_functions", _c_functions)

def _parameter_types(c, name):
    """The types a C function takes, its capabilities aside, which a dispatch point adds to its kernels' arguments,
    or nothing for a declaration this cannot read."""
    path, number = c.fact("c_functions")[name]
    declaration = " ".join((c.read("proposed", path) or "").split("\n")[number - 1:number + 15])
    listed = re.search(name + r"\s*\((([^()]|\([^()]*\))*)\)", declaration)
    if listed == None:
        return []
    types = [re.sub(r"\s*[A-Za-z_][A-Za-z0-9_]*$", "", " ".join(parameter.split()), 1) for parameter in listed.group(1).split(",")]
    return [kind for kind in types if kind != "sz_capability_t"]

def _base_names_have_one_signature(c):
    declared = c.fact("c_functions")
    clashes = {}
    for hit in c.hits("function"):
        base = re.sub("_(best|serial)$", "", _c_function_name(hit.text), 1)
        twin = base + ("_serial" if base + "_serial" in declared else "_best")
        if not (base in declared and twin in declared) or base in clashes:
            continue
        own, kernels = _parameter_types(c, base), _parameter_types(c, twin)
        if own and kernels and own != kernels:
            clashes[base] = "line %d: %s beside %s" % (hit.line, base, twin)
    if not clashes:
        return []
    return [c.deny(list(clashes.values()), "%s declares a function that shares its base name with a kernel family and takes other arguments;\n" % c.path() +
                                           "            a name without a capability suffix is that family's dispatch point, so name the helper for what it does:")]

check("base_names_have_one_signature", _base_names_have_one_signature, paths = ["c/*.h"], patterns = {"function": C_FUNCTION})
PROBE_FAMILY = r"""/** Probes a set, picking the kernel by @p capabilities. */
STRINGZILLA_API sz_status_t sz_probe_best(sz_cptr_t haystack, sz_size_t haystack_length, sz_byteset_t const *set,
                                          sz_capability_t capabilities, sz_stream_t stream);

/** @copydoc sz_probe_best */
STRINGZILLA_API sz_status_t sz_probe_serial(sz_cptr_t haystack, sz_size_t haystack_length, sz_byteset_t const *set,
                                            sz_stream_t stream);

"""
example(rejects = "base_names_have_one_signature", path = "c/stringzilla/probe.h", text = source_file("c/stringzilla/probe.h", PROBE_FAMILY + r"""/** Probes the bytes of a string. */
STRINGZILLA_INLINE sz_cptr_t sz_probe(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                      sz_size_t needle_length) {
    return haystack + haystack_length + needle_length - (needle != haystack);
}
"""))
example(accepts = "base_names_have_one_signature", path = "c/stringzilla/probe.h", text = source_file("c/stringzilla/probe.h", PROBE_FAMILY + r"""/** Probes a set, picking the kernel by the stream. */
STRINGZILLA_API sz_status_t sz_probe(sz_cptr_t haystack, sz_size_t haystack_length, sz_byteset_t const *set,
                                     sz_stream_t stream);

/** Probes the bytes of a string. */
STRINGZILLA_INLINE sz_cptr_t sz_probe_bytes(sz_cptr_t haystack, sz_size_t haystack_length, sz_cptr_t needle,
                                            sz_size_t needle_length) {
    return haystack + haystack_length + needle_length - (needle != haystack);
}
"""))

HARNESS_SOURCES = within(["test", "bench"], C_SOURCES)
CAPABILITY_UNIT = r"\.(cu|hip)$|(/cross_[^/]*|_metal)\.cpp$"
EXTERN_DECLARATION = r'(^|[^A-Za-z0-9_])extern\s+[^"\s]'
NAMESPACE_VARIABLE = r"^[A-Za-z_][A-Za-z0-9_:<>,*& \[\]]*[ *&][A-Za-z_][A-Za-z0-9_]*\s*(\[[^\]]*\]\s*)*(=|;|\{)"
NAMESPACE_OPENER = r'(inline\s+)?namespace(\s+[A-Za-z_][A-Za-z0-9_:]*)?\s*\{\s*$|extern\s*"\s*"\s*\{\s*$'

def _has_external_linkage(line):
    """Whether a line at namespace scope declares a variable other units can name: no constant, and nothing `static`."""
    declared = re.match(NAMESPACE_VARIABLE, line)
    if declared == None:
        return False
    typed = re.sub(r"[A-Za-z_][A-Za-z0-9_]*\s*(\[[^\]]*\]\s*)*(=|;|\{)$", "", declared.group(0), 1)
    internal = r"(^|[^A-Za-z0-9_])(static|inline|constexpr|using|typedef|template|concept|struct|class|union|enum|namespace|friend|extern|operator|typename|return)([^A-Za-z0-9_]|$)"
    return not re.search(internal, typed) and not re.search(r"(^|[^A-Za-z0-9_])const([^A-Za-z0-9_]|$)", typed[typed.rfind("*") + 1:])

def _lines_in_named_namespaces(lines, wanted):
    """The wanted lines at namespace scope outside every unnamed namespace, told by counting braces."""
    kept = []
    depth = 0
    opened = []
    for index, line in enumerate(lines):
        if re.match(NAMESPACE_OPENER, line):
            opened.append([depth, re.match(r"namespace\s*\{", line) != None])
        elif (index + 1) in wanted and depth == len(opened) and not any([unnamed for _, unnamed in opened]):
            kept.append(index + 1)
        depth += line.count("{") - line.count("}")
        opened = [scope for scope in opened if scope[0] < depth]
    return kept

def _harness_adds_no_externs(c):
    suspects = [hit.line for hit in c.hits("extern")]
    if re.search(CAPABILITY_UNIT, c.path()):
        suspects += [hit.line for hit in c.hits("variable") if _has_external_linkage(hit.text)]
    if not suspects:
        return []
    code = blank(c.lines(view = "code"), "literals")
    variables = {line: True for line in suspects if _has_external_linkage(code[line - 1])}
    added = [line for line in suspects if re.search(EXTERN_DECLARATION, code[line - 1])] + _lines_in_named_namespaces(code, variables)
    if not added:
        return []
    return [c.deny(sorted(added), "%s adds an external symbol to the harness; name a kernel directly where it is called, and keep a\n" % c.path() +
                                  "            constant `static`, `constexpr` or in an unnamed namespace:")]

# The runners own the state of a run, and a header defining a variable fails to link once two units include it.
check("harness_adds_no_externs", _harness_adds_no_externs, paths = HARNESS_SOURCES, exclude = ["test/main_*.*", "bench/main.*"],
      patterns = {"extern": EXTERN_DECLARATION, "variable": NAMESPACE_VARIABLE})
example(rejects = "harness_adds_no_externs", path = "bench/probe.hpp", text = source_file("bench/probe.hpp", r"""namespace ashvardanian::stringzilla::bench {
extern sz_kernel_find_t const probe_find;
} // namespace ashvardanian::stringzilla::bench
"""))
example(rejects = "harness_adds_no_externs", path = "bench/cross_serial.cpp", text = source_file("bench/cross_serial.cpp", r"""namespace ashvardanian::stringzilla::bench {
std::size_t probes_made = 0;
} // namespace ashvardanian::stringzilla::bench
"""))
example(rejects = "harness_adds_no_externs", path = "test/cross_serial.cpp", text = source_file("test/cross_serial.cpp", r"""namespace ashvardanian::stringzilla::test {
char const *probe_names[] = {"first", "second"};
} // namespace ashvardanian::stringzilla::test
"""))
example(accepts = "harness_adds_no_externs", path = "bench/cross_serial.cpp", text = source_file("bench/cross_serial.cpp", r"""extern "C" void openblas_set_num_threads(int) __attribute__((weak));
namespace ashvardanian::stringzilla::bench {
static constexpr std::size_t probe_rounds_k = 4;
char const *const probe_name = "extern int probes_made;";
namespace {
std::size_t probes_made = 0;
} // namespace
template <sz_kernel_find_t find_> std::size_t probe(std::size_t count) {
    std::size_t made = count;
    return made + probes_made;
}
std::size_t probe_serial(std::size_t count) { return probe<sz_find_serial>(count); }
} // namespace ashvardanian::stringzilla::bench
"""))
example(accepts = "harness_adds_no_externs", path = "bench/main.cpp", text = source_file("bench/main.cpp", r"""extern std::size_t probes_made;
"""))

def _engines_search_and_strings_find(c):
    misnamed = [hit for hit in c.hits("find") if not re.search(r"_find_(kernel|byte|prefixes)(_|$)", hit.text[hit.start:hit.end])]
    misnamed += [hit for hit in c.hits("search")
                 if not re.match("sz_(kernel_|parallel_)?(substrings|regex|subdocuments|utf8_uncased)_", hit.text[hit.start:hit.end])]
    if not misnamed:
        return []
    return [c.deny(misnamed, "%s names an engine's verb find, or a search over plain bytes; the substrings, regex and subdocuments\n" % c.path() +
                             "            engines search with prepared state, as utf8_uncased_search does with its needle's metadata, and the rest find:")]

check("engines_search_and_strings_find", _engines_search_and_strings_find, paths = C_SOURCES + BINDING_SOURCES + ["*.java", "*.cs"],
      patterns = {"find": r"(substrings|regex|subdocuments)_find[a-z0-9_]*|(Substrings|Regex|Subdocuments)(Engine(_|::|\.)r?find|Find)",
                  "search": r"\bsz_[a-z0-9_]*search[a-z0-9_]*"})
example(rejects = "engines_search_and_strings_find", path = "src/probe.c", text = source_file("src/probe.c", r"""sz_status_t probe(sz_regex_engine_t const *engine) { return sz_regex_find_serial(engine); }
"""))
example(rejects = "engines_search_and_strings_find", path = "src/probe.c", text = source_file("src/probe.c", r"""sz_cptr_t probe(sz_cptr_t haystack, sz_size_t length) { return sz_rsearch_byte_serial(haystack, length); }
"""))
example(rejects = "engines_search_and_strings_find", path = "python/probe.c", text = source_file("python/probe.c", r"""static PyObject *SubstringsEngine_find(PyObject *self) { return self; }
"""))
example(accepts = "engines_search_and_strings_find", path = "src/probe.c", text = source_file("src/probe.c", r"""sz_status_t probe(sz_regex_engine_t const *engine, sz_cptr_t haystack, sz_size_t length) {
    sz_kernel_regex_search_t search = &sz_regex_search_serial;
    sz_regex_find_prefixes_serial_(haystack, length);
    sz_regex_find_kernel(sz_kernel_regex_search_k, sz_cap_serial_k);
    sz_utf8_uncased_search_serial(haystack, length);
    return search(engine) + sz_substrings_search(engine) + (sz_find_byteset_serial(haystack, length) != 0);
}
"""))

check("vector_casts_use_portable_helpers", paths = KERNEL_HEADERS, exclude = ["include/stringzilla/*/loongsonasx.h"],
      patterns = {"cast": r"\(__m(64|128|256|512)(i|d|h|bh)?\)\s*[A-Za-z_(]"},
      message = "{path} casts an x86 vector in C style, which MSVC rejects; convert with a _mm*_cast* intrinsic:")
example(rejects = "vector_casts_use_portable_helpers", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""STRINGZILLA_INLINE __m256 sz_probe_haswell_(__m256i values_u8x32) { return (__m256)values_u8x32; }
"""))
example(accepts = "vector_casts_use_portable_helpers", path = "include/stringzilla/probe/haswell.h", text = _guarded_source("include/stringzilla/probe/haswell.h", r"""STRINGZILLA_INLINE __m256 sz_probe_haswell_(__m256i values_u8x32) { return _mm256_castsi256_ps(values_u8x32); }
"""))

def _guarded_lines(c, continue_directives_only, skip_defines):
    """Walks the code lines joined across raw backslash continuations, as `[line, text, guards]` outside directives.

    `guards` lists the open conditions, `#else` negating its `#if`; `continue_directives_only` joins only directives.
    """
    code = c.lines(view = "code")
    raw = c.lines()
    walked = []
    guard = {}
    depth = 0
    index = 0
    for _ in range(len(code)):
        if index >= len(code):
            break
        line = index + 1
        text = code[index]
        raw_line = raw[index]
        index += 1
        for _ in range(len(code)):
            if not ((not continue_directives_only or re.match(r"\s*#", text)) and re.search(r"\\\s*$", raw_line) and index < len(code)):
                break
            raw_line = raw[index]
            text = re.sub(r"\\\s*$", " ", text, 1) + " " + code[index]
            index += 1
        if skip_defines and re.match(r"\s*#\s*define", text):
            continue
        if re.match(r"\s*#\s*if", text):
            depth += 1
            guard[depth] = re.sub(r"^\s*#\s*if(n?def)?\s*", "", text, 1)
            continue
        if re.match(r"\s*#\s*elif", text):
            guard[depth] = re.sub(r"^\s*#\s*elif\s*", "", text, 1)
            continue
        if re.match(r"\s*#\s*else", text):
            guard[depth] = "!(" + guard.get(depth, "") + ")"
            continue
        if re.match(r"\s*#\s*endif", text):
            depth -= 1
            continue
        if re.match(r"\s*#", text):
            continue
        walked.append([line, text, [guard.get(level, "") for level in range(1, depth + 1)]])
    return walked


def _gpu_targets_hold_launches_only(c):
    if not c.added() or not c.hit_lines("device"):
        return []
    misplaced = []
    for walked in _guarded_lines(c, True, False):
        if re.match(r"\s*STRINGZILLA_DEVICE\s", walked[1]) and any(["STRINGZILLA_TARGET_" in condition for condition in walked[2]]):
            misplaced.append("line %d: building block inside a target: %s" % (walked[0], walked[1]))
    if not misplaced:
        return []
    return [c.deny(misplaced, "%s puts a STRINGZILLA_DEVICE building block inside a #if STRINGZILLA_TARGET_ region;\n" % c.path() +
                              "            kernels, the tables only they read and their launchers go under the targets that launch them,\n" +
                              "            STRINGZILLA_DEVICE helpers at the vendor's scope above:")]

check("gpu_targets_hold_launches_only", _gpu_targets_hold_launches_only, paths = ["include/stringzilla/*/*.cuh"], when = "always",
      patterns = {"device": r"^\s*STRINGZILLA_DEVICE\s"})
example(rejects = "gpu_targets_hold_launches_only", path = "include/stringzilla/probe/ampere.cuh", text = source_file("include/stringzilla/probe/ampere.cuh", r"""#if STRINGZILLA_ARCH_CUDA_
#if STRINGZILLA_ARCH_CUDA_AMPERE_

#if STRINGZILLA_TARGET_AMPERE
STRINGZILLA_DEVICE int sz_probe_ampere_(int value) { return value; }
#endif // STRINGZILLA_TARGET_AMPERE

#endif // STRINGZILLA_ARCH_CUDA_AMPERE_
#endif // STRINGZILLA_ARCH_CUDA_
"""))

check("statuses_checked_in_release", paths = ["include/*.hpp", "cpp/*.hpp"], view = "code",
      patterns = {"asserted": r"\b\w*assert_?\(\s*(succeeded\(|status\s*==)"},
      message = "{path} checks a status only in debug builds, so a release answers wrongly; return it or stop:")
example(rejects = "statuses_checked_in_release", path = "cpp/@project_include_prefix@/probe.hpp", text = source_file("cpp/@project_include_prefix@/probe.hpp", r"""inline void probe(int status) { probe_assert_(status == 0); }
"""))

check("statuses_never_discarded", paths = ["src/*.c"], view = "code",
      patterns = {"discarded": r"\bsz_unused_\(\s*sz_\w+\("},
      message = "{path} discards the status of a call; report it, or chain it behind the earlier one:")
example(rejects = "statuses_never_discarded", path = "src/probe.c", text = source_file("src/probe.c", r"""void probe(void) { sz_unused_(sz_probe_compiled(0)); }
"""))
example(accepts = "statuses_never_discarded", path = "src/probe.c", text = source_file("src/probe.c", r"""void probe(int value) { sz_unused_(value); }
"""))

# endregion StringZilla Rules
