/**
 *  @file bench/harness.hpp
 *  @author Ash Vardanian
 *  @date January 4, 2024
 *  @brief Helper structures and functions for C++ benchmarks.
 *
 *  The StringZilla benchmarking suite doesn't use any external frameworks like Criterion or Google
 *  Benchmark. There are several reasons for that:
 *
 *  1. Reduce the number of @b dependencies and the complexity of the build system.
 *
 *  2. Combine @b "stress-testing" with benchmarks to deduplicate logic.
 *
 *  As we work with often large datasets, with complex preprocessing, and many different backends,
 *  we want to minimize the surface area we debug and maintain, tracking string-specific properties:
 *
 *  - Is the string start aligned in memory?
 *  - Does it take more than one cache line? Is it's length a multiple of the SIMD vector size?
 *  - Is the string cached in the L1 or L2 cache? Can the dataset fit in L3?
 *
 *  As part of that stress-testing, on failure, those properties are persisted in a file on disk.
 *
 *  3. Integrate with Linux @b perf and other tools for more detailed analysis.
 *
 *  We can isolate the relevant pieces of code, excluding the preprocessing costs from the actual
 *  workload. We can also track individual hardware counters, including platform-specific
 *  @c PERF_TYPE_RAW ones, that are not handled by most tools.
 *
 *  4. Visualize results differently, with compact output for generic workloads and special cases.
 *
 *  Settings, read once by @c read_bench_settings. The @b STRINGWARS_* ones mean the same in
 *  StringWars, the @b STRINGZILLA_STRESS* ones only StringZilla has, and a flag overrides each,
 *  as <tt>--time-limit 1s</tt>:
 *
 *  @verbatim
 *  Variable                       Flag                 Default      Meaning
 *  STRINGWARS_DEVICES             --devices            unset        Comma-separated devices, like cuda:0,rocm:1
 *  STRINGWARS_DATASET             --dataset            per corpus   Corpus file, instead of "leipzig1M.txt" or "xlsum.csv"
 *  STRINGWARS_TOKENS              --tokens             per corpus   "file", "lines", "words", or an N-gram length like 64
 *  STRINGWARS_BYTES               --bytes              whole file   Bytes read from the corpus, like 4096, 64KB or 1GB; UTF-8 families read 64MB
 *  STRINGWARS_UNIQUE              --unique             0            Sorts the tokens and drops duplicates first
 *  STRINGWARS_FILTER              --filter             none         ECMAScript regex over benchmark names, or a substring when it does not compile
 *  STRINGWARS_SEED                --seed               42           Seed for every random generator, or "random" to draw one, which a run prints
 *  STRINGWARS_WARMUP              --warmup             1s           Untimed run before each benchmark, like 200ms or 1s
 *  STRINGWARS_TIME_LIMIT          --time-limit         10s          Timed run of each benchmark, like 200ms or 10s; 1s in debug builds
 *  STRINGWARS_BATCH_PER_CORE      --batch-per-core     per backend  Candidates per call per CPU core, CUDA or ROCm multiprocessor, or Metal GPU core
 *  STRINGZILLA_STRESS             --stress             1            Checks each backend against its baseline before timing
 *  STRINGZILLA_STRESS_TIME_LIMIT  --stress-time-limit  time limit   Time of each stress check, like 200ms or 10s
 *  STRINGZILLA_STRESS_DIR         --stress-dir         .tmp         Directory for stress-check failure logs
 *  STRINGZILLA_STRESS_LIMIT       --stress-limit       2            The stress-check failure that stops the run, so 1 stops at the first
 *  @endverbatim
 */
#pragma once
#include <cctype>  // `std::isalnum`
#include <climits> // `INT_MAX`
#include <clocale> // `std::setlocale`
#include <cmath>   // `std::isfinite`
#include <csignal> // `std::signal`, `std::raise`, `SIGSEGV`, `SIGABRT`
#include <cstdio>  // `std::fopen`, `std::fclose`, `std::FILE`
#include <cstdint> // `std::uint32_t`
#include <cstdlib> // `std::exit`, `std::getenv`
#include <cstring> // `std::memcpy`, `std::strcmp`, `std::strlen`

#include <algorithm>    // `std::sort`, `std::nth_element`
#include <array>        // `std::array`
#include <bit>          // `std::bit_floor`
#include <charconv>     // `std::from_chars`
#include <chrono>       // `std::chrono::steady_clock`, `std::chrono::milliseconds`
#include <concepts>     // `std::predicate`
#include <filesystem>   // `std::filesystem::create_directories`
#include <functional>   // `std::equal_to`
#include <limits>       // `std::numeric_limits`
#include <map>          // `std::map`
#include <new>          // `std::bad_alloc`
#include <numeric>      // `std::accumulate`
#include <optional>     // `std::optional`
#include <random>       // `std::random_device`, `std::mt19937`
#include <regex>        // `std::regex`, `std::regex_search`
#include <span>         // `std::span`, `std::as_bytes`
#include <stdexcept>    // `std::runtime_error`
#include <string>       // `std::hash`
#include <string_view>  // `std::string_view`
#include <system_error> // `std::errc`
#include <thread>       // `std::this_thread::sleep_for`, `std::thread::hardware_concurrency`
#include <tuple>        // `std::tuple`, for `call_best`
#include <type_traits>  // `std::remove_reference`
#include <utility>      // `std::index_sequence`
#include <vector>       // `std::vector`

#include <fmt/chrono.h> // `std::chrono::milliseconds` - the warm-up and time limits
#include <fmt/format.h> // `fmt::format`
#include <fmt/ranges.h> // `fmt::join`
#include <fmt/std.h>    // `std::byte`

#include "stringzilla/metal.h"       // `sz_device_enter_metal_`
#include "stringzilla/stringzilla.h" // `sz_stream_t`
#include "stringzilla/memory.hpp"    // `policy_allocator`
#include "stringzilla/strings.hpp"   // `vector`

#if defined(_MSC_VER)
#include <intrin.h> // `_ReadWriteBarrier`
#endif
#if STRINGZILLA_OS_WINDOWS_
#include <io.h> // `_write`
#else
#include <unistd.h> // `write`, `STDERR_FILENO`
#endif
/*  Only glibc and Darwin ship `backtrace` in libc itself; FreeBSD and musl need another library. */
#if (defined(__GLIBC__) || STRINGZILLA_OS_APPLE_) && __has_include(<execinfo.h>)
#include <execinfo.h> // `backtrace`, `backtrace_symbols_fd`
#endif

namespace sz = ashvardanian::stringzilla;

namespace ashvardanian::stringzilla::bench {

/** Writes one line to @p stream, formatted from @p format and @p args, then its newline. */
template <typename... args_types_>
void print_line(std::FILE *stream, fmt::format_string<args_types_...> format, args_types_ &&...args) {
    fmt::println(stream, format, std::forward<args_types_>(args)...);
}

#pragma region Shared Settings

/** Exits with one line naming a setting that does not parse, so a bad value never runs anything. */
[[noreturn]] inline void exit_unparsed(char const *variable, char const *text, char const *expected) noexcept {
    print_line(stderr, "{}=\"{}\" does not parse, expected {}", variable, text, expected);
    std::exit(1);
}

/** The text of a setting: its @p flag when given, else its environment @p variable , else null. */
inline char const *setting_text(int argc, char **argv, char const *variable, std::string_view flag) noexcept {
    for (int index = 1; index < argc; ++index) {
        std::string_view const argument {argv[index]};
        if (argument == flag)
            return index + 1 < argc && std::strncmp(argv[index + 1], "--", 2) != 0 ? argv[index + 1] : "1";
        if (argument.size() > flag.size() && argument.starts_with(flag) && argument[flag.size()] == '=')
            return argv[index] + flag.size() + 1;
    }
    char const *text = std::getenv(variable);
    return text && *text ? text : nullptr;
}

/** A switch, @p fallback when unset: 0, false, off and no turn it off, anything else on. */
inline bool read_flag_setting(int argc, char **argv, char const *variable, std::string_view flag,
                              bool fallback = false) noexcept {
    char const *text = setting_text(argc, argv, variable, flag);
    if (!text) return fallback;
    for (char const *off : {"0", "false", "off", "no"})
        if (std::strcmp(text, off) == 0) return false;
    return true;
}

/** A whole number, @p fallback when unset. */
inline std::size_t read_count_setting(int argc, char **argv, char const *variable, std::string_view flag,
                                      std::size_t fallback) noexcept {
    char const *text = setting_text(argc, argv, variable, flag);
    if (!text) return fallback;
    std::string_view const spelled {text};
    std::size_t count = 0;
    auto const [end, parse_status] = std::from_chars(spelled.data(), spelled.data() + spelled.size(), count);
    if (parse_status != std::errc {} || end != spelled.data() + spelled.size())
        exit_unparsed(variable, text, "a whole number");
    return count;
}

/** A positive real, @p fallback when unset. */
inline double read_real_setting(int argc, char **argv, char const *variable, std::string_view flag,
                                double fallback) noexcept {
    char const *text = setting_text(argc, argv, variable, flag);
    if (!text) return fallback;
    char *end = nullptr;
    double const value = std::strtod(text, &end);
    if (*end != '\0' || !(value > 0) || !std::isfinite(value))
        exit_unparsed(variable, text, "a positive number like 0.1 or 10");
    return value;
}

/** A positive duration such as 200ms, 10s or 2m, @p fallback when unset. */
inline std::chrono::milliseconds read_duration_setting(int argc, char **argv, char const *variable,
                                                       std::string_view flag,
                                                       std::chrono::milliseconds fallback) noexcept {
    char const *text = setting_text(argc, argv, variable, flag);
    if (!text) return fallback;
    std::string_view const spelled {text};
    std::uint32_t count = 0;
    auto const [end, parse_status] = std::from_chars(spelled.data(), spelled.data() + spelled.size(), count);
    std::string_view const unit = spelled.substr(static_cast<std::size_t>(end - spelled.data()));
    if (parse_status == std::errc {} && count != 0) {
        if (unit == "ms") return std::chrono::milliseconds(count);
        if (unit == "s") return std::chrono::seconds(count);
        if (unit == "m") return std::chrono::minutes(count);
    }
    exit_unparsed(variable, text, "a duration like 200ms, 10s or 2m");
}

/** The run's seed: 42 when unset, drawn afresh for @c random , else any unsigned 64-bit value. */
inline std::uint64_t read_seed_setting(int argc, char **argv, char const *variable, std::string_view flag) noexcept {
    char const *text = setting_text(argc, argv, variable, flag);
    if (!text) return 42;
    std::string_view const spelled {text};
    if (spelled == "random") {
        std::random_device device;
        return (static_cast<std::uint64_t>(device()) << 32) ^ device();
    }
    std::uint64_t seed = 0;
    auto const [end, parse_status] = std::from_chars(spelled.data(), spelled.data() + spelled.size(), seed);
    if (parse_status != std::errc {} || end != spelled.data() + spelled.size())
        exit_unparsed(variable, text, "an unsigned integer or random");
    return seed;
}

/** Which labels a run selects: those its regex matches somewhere, every label while unset. */
struct regex_filter_t {
    std::string_view text;
    std::regex regex {""};

    bool selects(std::string_view label) const noexcept { return std::regex_search(label.begin(), label.end(), regex); }
};

/** The filter a setting spells, compiled once; one that does not compile exits as a bad setting. */
inline regex_filter_t read_regex_filter_setting(int argc, char **argv, char const *variable,
                                                std::string_view flag) noexcept {
    regex_filter_t filter;
    char const *text = setting_text(argc, argv, variable, flag);
    if (!text) return filter;
    filter.text = text;
#if defined(__cpp_exceptions) && __cpp_exceptions
    try {
        filter.regex.assign(filter.text.begin(), filter.text.end());
    }
    catch (std::regex_error const &) {
        exit_unparsed(variable, text, "a regular expression");
    }
#else
    filter.regex.assign(filter.text.begin(), filter.text.end());
#endif
    return filter;
}

/** What every suite and bench reads before its own settings; @c program starts the rerun lines. */
struct common_settings_t {
    std::uint64_t seed = 42;
    regex_filter_t regex_filter;
    char const *program = "";
};

/** SplitMix64's finalizer, a bijection that spreads every input bit over all 64 output bits. */
constexpr std::uint64_t split_mix_bits(std::uint64_t value) noexcept {
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ull;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBull;
    return value ^ (value >> 31);
}

/** The @p index -th stream of the family @p name under @p seed , identical in every language. */
constexpr std::uint64_t stream_key(std::uint64_t seed, std::string_view name, std::uint64_t index = 0) noexcept {
    std::uint64_t hashed = 0xCBF29CE484222325ull;
    for (char const character : name) hashed = (hashed ^ static_cast<std::uint8_t>(character)) * 0x100000001B3ull;
    return split_mix_bits(split_mix_bits(seed ^ hashed) + index);
}

/**
 *  @brief SplitMix64 over one 64-bit counter, seeded by a @ref stream_key , bit-identical to the
 *      JavaScript generator NumKong ships.
 *
 *  Distributions are not specified to draw the same sequence on every standard library, so a
 *  failure would stop reproducing from its seed when the toolchain changed; @ref below is the
 *  portable bounded draw.
 */
struct split_mix_generator_t {
    using result_type = std::uint64_t;
    std::uint64_t counter = 0;

    explicit split_mix_generator_t(std::uint64_t key) noexcept : counter(key) {}
    static constexpr result_type(min)() noexcept { return 0; }
    static constexpr result_type(max)() noexcept { return ~result_type {0}; }
    result_type operator()() noexcept { return split_mix_bits(counter += 0x9E3779B97F4A7C15ull); }

    /** A uniform draw below @p bound , zero for an empty bound, without the bias of a modulo. */
    std::uint64_t below(std::uint64_t bound) noexcept {
        if (bound == 0) return 0;
        std::uint64_t const rejection_floor = (0u - bound) % bound;
        std::uint64_t draw = (*this)();
        while (draw < rejection_floor) draw = (*this)();
        return draw % bound;
    }
};

#pragma endregion Shared Settings

/** A positive thread count: "0" in the environment resolves to every core this process may use. */
struct threads_t {
    std::size_t count = 0;
};

/** A size in bytes, kept apart from element counts. */
struct bytes_t {
    std::size_t value = 0;
};

/** A positive whole number, like "64". */
inline std::optional<std::size_t> parse_count(std::string_view text) noexcept {
    std::size_t count = 0;
    auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), count);
    if (error != std::errc {} || end != text.data() + text.size() || !count) return std::nullopt;
    return count;
}

/** A positive duration in whole milliseconds or seconds, like "200ms" or "10s". */
inline std::optional<std::chrono::milliseconds> parse_duration(std::string_view text) noexcept {
    std::uint32_t count = 0;
    auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), count);
    if (error != std::errc {} || !count) return std::nullopt;
    std::string_view const unit = text.substr(end - text.data());
    if (unit == "ms") return std::chrono::milliseconds(count);
    if (unit == "s") return std::chrono::seconds(count);
    return std::nullopt;
}

/** A positive size in whole bytes or binary units of any case, like "4096", "64KB" or "1GB". */
inline std::optional<bytes_t> parse_size(std::string_view text) noexcept {
    std::size_t bytes = 0;
    auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), bytes);
    if (error != std::errc {} || !bytes) return std::nullopt;
    std::string_view const unit = text.substr(end - text.data());
    auto const same_letter = [](char given, char lower) noexcept {
        return std::tolower(static_cast<unsigned char>(given)) == lower;
    };
    for (std::string_view const known : std::array<std::string_view, 5> {"", "kb", "mb", "gb", "tb"}) {
        if (std::equal(unit.begin(), unit.end(), known.begin(), known.end(), same_letter)) return bytes_t {bytes};
        if (bytes > (std::numeric_limits<std::size_t>::max)() / 1024) return std::nullopt;
        bytes *= 1024;
    }
    return std::nullopt;
}

/** Parses a stress setting, one StringWars does not share, with @p parse , or returns @p fallback
 *  when unset; text that does not parse exits through @ref exit_unparsed . */
template <typename value_type_, typename parse_type_>
[[nodiscard]] value_type_ read_stress_setting(int argc, char **argv, char const *variable, std::string_view flag,
                                              value_type_ fallback, parse_type_ &&parse,
                                              char const *expected) noexcept {
    char const *const text = setting_text(argc, argv, variable, flag);
    if (!text) return fallback;
    if (std::optional<value_type_> value = parse(std::string_view(text))) return *std::move(value);
    exit_unparsed(variable, text, expected);
}

} // namespace ashvardanian::stringzilla::bench

/** Writes a @ref bytes_t as a user types it, in the largest binary unit dividing it, as "256MB". */
template <>
struct fmt::formatter<ashvardanian::stringzilla::bench::bytes_t> : fmt::formatter<std::string_view> {
    auto format(ashvardanian::stringzilla::bench::bytes_t size, fmt::format_context &context) const {
        constexpr char const *units[] {"", "KB", "MB", "GB", "TB"};
        std::size_t bytes = size.value, power = 0;
        while (power + 1 != std::size(units) && bytes && bytes % 1024 == 0) bytes /= 1024, ++power;
        return fmt::format_to(context.out(), "{}{}", bytes, units[power]);
    }
};

namespace ashvardanian::stringzilla::bench {

/** Calls the dispatch point @p best_ over @p capabilities with the arguments of its capability
 *  kernels, whose last one, the stream, follows the mask. */
template <auto best_, typename... arguments_types_>
sz_status_t call_best(sz_capability_t capabilities, arguments_types_... arguments) noexcept {
    std::tuple<arguments_types_...> const tuple {arguments...};
    return [&]<std::size_t... indices_>(std::index_sequence<indices_...>) {
        return best_(std::get<indices_>(tuple)..., capabilities, std::get<sizeof...(indices_)>(tuple));
    }(std::make_index_sequence<sizeof...(arguments_types_) - 1> {});
}

/** The CPU capabilities this process enables, asked through the C query, as header-only runners
 *  link no C++ SDK. */
inline sz_capability_t cpu_capabilities_enabled() noexcept {
    sz_capability_t enabled = 0;
    sz_capabilities_enabled_cpu(&enabled);
    return enabled;
}

/** The dispatch point @p best_ in the shape of its capability kernels, over the CPU capabilities
 *  this process enables: callable like them, and convertible to their function pointers. */
template <auto best_>
inline constexpr auto cpu_best =
    [](auto... arguments) noexcept { return call_best<best_>(cpu_capabilities_enabled(), arguments...); };

/** A requested GPU, before checking whether its runtime and ordinal are available. */
struct device_selection_t {
    sz_capability_t vendor;
    std::size_t ordinal;
};

inline std::string_view device_name(sz_capability_t vendor) noexcept {
    switch (vendor) {
    case sz_cap_cpus_k: return "cpu";
    case sz_cap_cuda_k: return "cuda";
    case sz_cap_rocm_k: return "rocm";
    case sz_cap_metal_k: return "metal";
    }
    return "unrecognized";
}

struct device_backend_t {
    device_selection_t selected {sz_cap_cpus_k, 0};
    sz_capability_t capabilities = 0;
    sz_stream_t stream = nullptr;
    sz_allocator_t device {}, pinned {};
    std::optional<std::size_t> multiprocessors, threads_per_multiprocessor;
    sz_status_t (*copy)(void *, void const *, sz_size_t, sz_stream_t) = nullptr;
    sz_size_t (*free_bytes)(sz_stream_t) = nullptr;

    /** Whether results live in the device's own memory and come back through @c pinned. */
    bool separate() const noexcept { return device.allocate && pinned.allocate && copy; }
};

/** A prepared C engine a benchmark owns, freed through @p free_ on the stream it was prepared on,
 *  once the benchmark is done. */
template <typename engine_type_, void (*free_)(engine_type_ *, sz_stream_t)>
struct prepared_engine {
    engine_type_ engine {};
    sz_stream_t stream = nullptr;

    prepared_engine() noexcept = default;
    explicit prepared_engine(sz_stream_t stream) noexcept : stream(stream) {}
    prepared_engine(prepared_engine &&other) noexcept : engine(std::exchange(other.engine, {})), stream(other.stream) {}
    prepared_engine &operator=(prepared_engine &&other) noexcept {
        std::swap(engine, other.engine), std::swap(stream, other.stream);
        return *this;
    }
    ~prepared_engine() noexcept { free_(&engine, stream); }

    engine_type_ &raw() noexcept { return engine; }
};

using levenshtein_prepared_t = prepared_engine<sz_levenshtein_engine_t, sz_levenshtein_engine_free>;
using ngrams_prepared_t = prepared_engine<sz_ngrams_engine_t, sz_ngrams_engine_free>;
using substrings_prepared_t = prepared_engine<sz_substrings_engine_t, sz_substrings_engine_free>;
using regex_prepared_t = prepared_engine<sz_regex_engine_t, sz_regex_engine_free>;
using subdocuments_prepared_t = prepared_engine<sz_subdocuments_engine_t, sz_subdocuments_engine_free>;

/** Where a round's outputs the host reads live: pinned host pages the device of @p capability
 *  writes, the heap on a CPU mask, as an engine's own allocator names only its host block. */
inline sz_allocator_t round_policy_(sz_capability_t capability) noexcept {
    sz_allocator_t policy {};
    // A header-only build links no dispatch point, and runs only on the CPU.
    if constexpr (STRINGZILLA_HEADER_ONLY) sz_unused_(sz_allocator_init_heap(&policy));
    else sz_unused_(sz_allocator_init_pinned_best(&policy, capability));
    return policy;
}

/** Where a round's workspace lives: memory where the stream of @p capability computes, the heap on
 *  a CPU mask. */
inline sz_allocator_t workspace_policy_(sz_capability_t capability) noexcept {
    sz_allocator_t policy {};
    if constexpr (STRINGZILLA_HEADER_ONLY) sz_unused_(sz_allocator_init_heap(&policy));
    else sz_unused_(sz_allocator_init_device_best(&policy, capability));
    return policy;
}

struct stream_t {
    sz_stream_t handle = nullptr;
    void (*release)(sz_stream_t);

    stream_t(sz_size_t ordinal, sz_status_t (*init)(sz_size_t, sz_stream_t *), void (*release)(sz_stream_t))
        : release(release) {
        if (init(ordinal, &handle) != sz_success_k)
            throw std::runtime_error("The device stream could not be initialized.");
    }
    stream_t(stream_t const &) = delete;
    stream_t &operator=(stream_t const &) = delete;
    ~stream_t() noexcept { release(handle); }
};

/** The twin of @c policy_allocator over a device policy picked at runtime. */
template <typename value_type_>
using device_policy_allocator = stream_allocator_<value_type_, sz_cap_cpus_k, nullptr, memory_access_t_::device_only_k>;

/** @p count copies of @p value in memory from @p allocator, throwing when it is exhausted. */
template <typename value_type_>
vector<value_type_, policy_allocator<value_type_>> filled_vector(std::size_t count,
                                                                 std::type_identity_t<value_type_> const &value,
                                                                 policy_allocator<value_type_> allocator) {
    vector<value_type_, policy_allocator<value_type_>> result(allocator);
    if (failed(result.resize_uninitialized(count))) throw std::bad_alloc();
    std::fill(result.begin(), result.end(), value);
    return result;
}

/** A copy of @p source in memory from @p allocator, throwing when it is exhausted. */
template <typename value_type_>
vector<value_type_, policy_allocator<value_type_>> copied_vector(
    std::span<std::type_identity_t<value_type_> const> source, policy_allocator<value_type_> allocator) {
    vector<value_type_, policy_allocator<value_type_>> result(allocator);
    if (failed(result.assign(source))) throw std::bad_alloc();
    return result;
}

/** The heap policy as a container allocator, on the default alignment every workspace sits on. */
template <typename value_type_>
policy_allocator<value_type_> heap_allocator_() noexcept {
    sz_allocator_t heap {};
    if (sz_allocator_init_heap(&heap) != sz_success_k) return {};
    return {heap};
}

template <typename value_type_>
using heap_vector = vector<value_type_, policy_allocator<value_type_>>;

/** The bytes @p strings spans together, saturating at @c STRINGZILLA_SIZE_MAX. */
inline sz_size_t strings_bytes_(sz_strings_view_t const *strings) noexcept {
    sz_string_view_t views[sz_strings_block_views_k];
    sz_size_t bytes = 0;
    for (sz_size_t start = 0; start < strings->count; start += sz_strings_block_views_k) {
        sz_size_t const block = sz_strings_get_block_(strings, start, views);
        for (sz_size_t position = 0; position != block; ++position)
            bytes = sz_size_saturating_add(bytes, views[position].length);
    }
    return bytes;
}

/** A tape in device memory, which only kernels read, freed on the stream it was gathered on. */
struct device_strings_t {
    sz_strings_span_t raw {};
    sz_allocator_t policy {};
    sz_capability_t capabilities = sz_cap_serial_k;
    sz_stream_t stream = nullptr;

    device_strings_t() noexcept = default;
    device_strings_t(sz_allocator_t const &policy, sz_capability_t capabilities, sz_stream_t stream) noexcept
        : policy(policy), capabilities(capabilities), stream(stream) {}
    device_strings_t(device_strings_t &&other) noexcept
        : raw(std::exchange(other.raw, {})), policy(other.policy), capabilities(other.capabilities),
          stream(other.stream) {}
    device_strings_t &operator=(device_strings_t &&other) noexcept {
        std::swap(raw, other.raw), std::swap(policy, other.policy), std::swap(capabilities, other.capabilities);
        std::swap(stream, other.stream);
        return *this;
    }
    ~device_strings_t() noexcept { sz_strings_span_free(&raw, &policy, capabilities, stream); }

    std::size_t size() const noexcept { return raw.count; }
    sz_strings_view_t view() const noexcept {
        sz_strings_view_t strings;
        sz_strings_from_span(&raw, &strings);
        return strings;
    }
};

/** Gathers @p strings on the host into pinned pages, copies both blocks into the memory of the
 *  @p runtime device, and waits for it once. */
inline device_strings_t resident_strings(device_backend_t const &runtime, sz_strings_view_t strings) {
    sz_allocator_t pinned = runtime.pinned;
    device_strings_t resident(runtime.device, runtime.capabilities, runtime.stream);
    sz_size_t const bytes = strings_bytes_(&strings);
    sz_strings_span_t staged {};
    sz_status_t status = sz_strings_span_allocate(&staged, strings.count, bytes, &pinned, runtime.capabilities,
                                                  runtime.stream);
    if (status == sz_success_k)
        status = sz_strings_to_tape_best(&strings, nullptr, strings.count, &staged, nullptr, 0,
                                         cpu_capabilities_enabled(), nullptr);
    if (status == sz_success_k)
        status = sz_strings_span_allocate(&resident.raw, staged.count, bytes, &resident.policy, runtime.capabilities,
                                          runtime.stream);
    if (status == sz_success_k)
        status = sz_memory_copy_best(sz_strings_payload_(&resident.raw), sz_strings_payload_(&staged), bytes,
                                     runtime.capabilities, runtime.stream);
    if (status == sz_success_k)
        status = sz_memory_copy_best(sz_strings_offsets_block_(&resident.raw), sz_strings_offsets_block_(&staged),
                                     sz_strings_offsets_bytes_(staged.layout, staged.count), runtime.capabilities,
                                     runtime.stream);
    sz_status_t const joined = sz_stream_synchronize_best(runtime.capabilities, runtime.stream);
    if (status == sz_success_k) status = joined;
    sz_strings_span_free(&staged, &pinned, runtime.capabilities, runtime.stream);
    if (status != sz_success_k) throw std::runtime_error("The tape would not reach the device.");
    return resident;
}

/** Page-locked host memory, which the host reads and the device writes over the bus. */
template <typename value_type_>
using pinned_vector = vector<value_type_, policy_allocator<value_type_>>;

/**
 *  @brief Plain device memory a kernel can write and the host cannot touch.
 *
 *  @c vector is what the engines already store device-resident scratch in, and its
 *  @c resize_uninitialized is the only growth a non-host-accessible allocator admits.
 */
template <typename value_type_>
using device_vector = vector<value_type_, device_policy_allocator<value_type_>>;

/**
 *  @brief Queues a copy of a device-resident buffer into @p destination on the backend's stream,
 *      which the caller joins.
 *  @param[out] destination At least as many elements as @p source holds; only that prefix is set.
 */
template <typename value_type_>
inline sz_status_t copy_device_to_host(device_vector<value_type_> const &source, std::span<value_type_> destination,
                                       device_backend_t const &backend) {
    if (source.size() == 0) return sz_success_k;
    if (destination.size() < source.size()) return sz_unexpected_dimensions_k;
    return backend.copy(destination.data(), source.data(), source.size() * sizeof(value_type_), backend.stream);
}

/** Waits for the rounds an engine of @p capability queued on @p stream, if a device runs them. */
inline void join_engine(sz_capability_t capability, sz_stream_t stream) {
    if (capability & sz_cap_gpus_k)
        if (sz_stream_synchronize_best(capability, stream) != sz_success_k)
            throw std::runtime_error("The engine's stream would not synchronize.");
}

/** Writes into host-visible memory on CPU and Metal, or into a device block read back into pinned
 *  host memory when @p runtime separates the two. */
template <typename value_type_>
struct round_output {
    device_backend_t const *runtime = nullptr;
    sz_stream_t stream = nullptr;
    device_vector<value_type_> device;
    pinned_vector<value_type_> host;

    round_output(std::size_t count, sz_allocator_t const &host_allocator,
                 std::optional<std::reference_wrapper<device_backend_t const>> backend = {})
        : runtime(backend ? &backend->get() : nullptr), stream(runtime ? runtime->stream : nullptr) {
        bool const separate = runtime && runtime->separate();
        host = filled_vector(count, value_type_ {},
                             policy_allocator<value_type_>(separate ? runtime->pinned : host_allocator, stream));
        if (!separate) return;
        device = device_vector<value_type_>(device_policy_allocator<value_type_>(runtime->device, stream));
        if (device.resize_uninitialized(count) != sz::status_t::success_k)
            throw std::runtime_error("The device would not hold the round's output.");
    }

    /** Where the round writes. */
    value_type_ *data() noexcept { return device.size() ? device.data() : host.data(); }

    /** The round's output on the host, once the engine of @p capability is done writing it. */
    std::span<value_type_ const> read(sz_capability_t capability) {
        if (device.size() && copy_device_to_host(device, std::span<value_type_>(host), *runtime) != sz_success_k)
            throw std::runtime_error("The round's output would not come back.");
        join_engine(capability, stream);
        return host;
    }
};

/** Reads a file into a string via LibC @c <cstdio>. A @p read_limit stops the read after that many
 *  bytes, so the file tail is never touched. */
inline std::string read_file(std::string const &path, std::optional<bytes_t> read_limit) noexcept(false) {
    std::FILE *file = std::fopen(path.c_str(), "rb");
    if (!file) throw std::runtime_error("Failed to open file: " + path);
    std::size_t capacity = read_limit ? read_limit->value : 0;
    if (!read_limit) {
        std::fseek(file, 0, SEEK_END);
        long const size = std::ftell(file);
        std::fseek(file, 0, SEEK_SET);
        capacity = size > 0 ? static_cast<std::size_t>(size) : 0;
    }
    std::string content(capacity, '\0');
    std::size_t const read_bytes = std::fread(&content[0], 1, capacity, file);
    std::fclose(file);
    content.resize(read_bytes);
    return content;
}

/** Prints a backtrace on a fatal signal, so a crashing kernel self-localizes instead of dying
 *  silently under output redirection. Writes raw, since the crashing thread may already hold the
 *  stdio lock that @c fmt::println takes. */
inline void bench_fatal_signal_handler(int signal_number) noexcept {
    std::string_view constexpr message = "\n*** Fatal signal - backtrace follows ***\n";
#if STRINGZILLA_OS_WINDOWS_
    [[maybe_unused]] auto const written = _write(2, message.data(), static_cast<unsigned>(message.size()));
#else
    [[maybe_unused]] auto const written = ::write(STDERR_FILENO, message.data(), message.size());
#endif
#if (defined(__GLIBC__) || STRINGZILLA_OS_APPLE_) && __has_include(<execinfo.h>)
    void *frames[64];
    int const frames_count = backtrace(frames, sizeof(frames) / sizeof(frames[0]));
    backtrace_symbols_fd(frames, frames_count, STDERR_FILENO);
#endif
    std::signal(signal_number, SIG_DFL);
    std::raise(signal_number);
}

/** Installs the fatal-signal backtrace handler and line-buffers stdout; call once from @c main. */
inline void install_bench_signal_handlers() noexcept {
    // Size must be nonzero: Windows ucrt fast-fails on a zero-sized buffering mode.
    std::setvbuf(stdout, nullptr, _IOLBF, BUFSIZ);
    for (int signal_number : {SIGSEGV, SIGABRT, SIGILL, SIGFPE}) std::signal(signal_number, bench_fatal_signal_handler);
#if defined(SIGBUS)
    std::signal(SIGBUS, bench_fatal_signal_handler);
#endif
}

template <std::size_t multiple_>
std::size_t round_up_to_multiple(std::size_t n) {
    return n == 0 ? multiple_ : sz::round_up_to_multiple(n, multiple_);
}

using check_value_t = std::uint64_t;

struct call_result_t {

    /** Number of input bytes processed. */
    std::size_t bytes_passed = 0;

    /** Some value used to compare execution result between the baseline and accelerated backend. */
    check_value_t check_value = 0;

    /** For operations with non-linear complexity, the throughput should be measured differently. */
    std::size_t operations_count = 0;

    call_result_t() = default;
    call_result_t(std::size_t bytes_passed, check_value_t check_value = 0, std::size_t operations_count = 0)
        : bytes_passed(bytes_passed), check_value(check_value), operations_count(operations_count) {}
};

struct callable_no_op_t {
    call_result_t operator()(std::size_t) const { return {}; }
};

/** Keeps @p value, and every write before it, from being optimized away. */
template <typename value_type_>
inline void do_not_optimize(value_type_ &&value) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    [[maybe_unused]] auto volatile *pointer = &value;
    _ReadWriteBarrier();
#elif defined(__clang__)
    asm volatile("" : "+r,m"(value) : : "memory");
#else
    asm volatile("" : "+m,r"(value) : : "memory");
#endif
}

/** How @c print shows a counter: as is, or per second in decimal units or in binary bytes. */
enum class counter_kind_t : unsigned char { value_k, decimal_rate_k, byte_rate_k };

/** A named amount per call, shown as its @c kind says. */
struct counter_t {
    char const *name = nullptr;
    double value = 0;
    counter_kind_t kind = counter_kind_t::value_k;
};

/** The width every row pads its name to, so the counters line up in one column. */
inline constexpr std::size_t row_name_width_k = 56;

/** A finished benchmark: its name, calls per second and counters, or why it was skipped. The name
 *  is owned, since @c environment_t::serial_rows keeps rows past the call. */
struct row_t {
    std::string name;
    double calls_per_second = 0;
    std::array<counter_t, 4> counters {};
    std::optional<std::string_view> skip_reason;
};

/** Prints @p row on one line: byte rates in binary units like "GB/s", other rates like "47.6/s" or
 *  "1.234 M/s", then the speed-up over @p baseline_calls_per_second when there is one. */
inline void print(row_t const &row, std::optional<double> baseline_calls_per_second = std::nullopt) {
    if (row.skip_reason) return fmt::println("{:<{}} skipped: {}", row.name, row_name_width_k, *row.skip_reason);
    auto const print_rate = [](char const *name, double per_second, counter_kind_t kind) {
        bool const binary = kind == counter_kind_t::byte_rate_k;
        double const step = binary ? 1024 : 1000;
        char const *prefix = "";
        for (char const *next : binary ? std::array {"K", "M", "G", "T", "P"} : std::array {"k", "M", "G", "T", "P"})
            if (per_second >= step) per_second /= step, prefix = next;
        // Significant digits rather than decimals, so a slow rate never rounds to zero
        char const *const separator = binary || *prefix ? " " : "";
        fmt::print("  {} {:.4g}{}{}{}/s", name, per_second, separator, prefix, binary ? "B" : "");
    };
    fmt::print("{:<{}}", row.name, row_name_width_k);
    print_rate("calls", row.calls_per_second, counter_kind_t::decimal_rate_k);
    for (counter_t const &counter : row.counters)
        if (counter.kind != counter_kind_t::value_k)
            print_rate(counter.name, counter.value * row.calls_per_second, counter.kind);
        else if (counter.name) fmt::print("  {} {:.4g}", counter.name, counter.value);
    if (baseline_calls_per_second) fmt::print("  {:.2f}x", row.calls_per_second / *baseline_calls_per_second);
    fmt::print("\n");
}

/** Prints @p row when the filter selected it. */
inline void print(std::optional<row_t> const &row, std::optional<double> baseline_calls_per_second = std::nullopt) {
    if (row) print(*row, baseline_calls_per_second);
}

/** The calls per second of @p row to print others against, unless filtered out or skipped. */
inline std::optional<double> baseline_of(std::optional<row_t> const &row) noexcept {
    if (!row || row->skip_reason) return std::nullopt;
    return row->calls_per_second;
}

/**
 *  @brief One benchmark's timed loop, iterated as `for (std::size_t call : loop)`.
 *
 *  Setup above the loop stays untimed, and the clock starts at @c begin. The loop runs untimed for
 *  the warm-up, then counts calls until the time limit. It reads the clock again only once the
 *  calls so far have grown by a 64th, so a short call doesn't time the clock itself.
 */
class loop_t {
    using steady_clock_t = std::chrono::steady_clock;
    using time_point_t = steady_clock_t::time_point;
    using seconds_t = std::chrono::duration<double>;

    /** Where the loop is: untimed, timed, or finished by the time limit or a skip. */
    enum class phase_t : unsigned char {

        /** Calls run untimed until the warm-up passes. */
        warming_up_k,

        /** Calls count until the time limit passes. */
        timed_k,

        /** No call runs again. */
        done_k,
    };

    /** The calls so far, divided by this, run between two reads of the clock. */
    static constexpr std::size_t clock_stride_k = 64;

    std::chrono::milliseconds warmup_, time_limit_;
    time_point_t start_ {};
    steady_clock_t::duration elapsed_ {};
    std::size_t calls_ = 0, next_check_ = 0;
    phase_t phase_ = phase_t::warming_up_k;
    std::optional<std::string_view> skip_reason_;
    std::array<counter_t, 4> counters_ {};

    bool keep_running() noexcept {
        if (phase_ == phase_t::done_k) return false;
        if (calls_ < next_check_) return true;
        elapsed_ = steady_clock_t::now() - start_;
        if (phase_ == phase_t::warming_up_k && elapsed_ >= warmup_)
            phase_ = phase_t::timed_k, start_ = steady_clock_t::now(), elapsed_ = {}, calls_ = 0;
        else if (phase_ == phase_t::timed_k && elapsed_ >= time_limit_) return phase_ = phase_t::done_k, false;
        next_check_ = calls_ + calls_ / clock_stride_k + 1;
        return true;
    }

    void add(counter_t counter) noexcept {
        for (counter_t &slot : counters_)
            if (!slot.name) return void(slot = counter);
    }

  public:
    struct end_t {};
    struct iterator_t {
        loop_t *loop;
        bool operator!=(end_t) noexcept { return loop->keep_running(); }
        std::size_t operator*() const noexcept { return loop->calls_; }
        void operator++() noexcept { ++loop->calls_; }
    };

    loop_t(std::chrono::milliseconds warmup, std::chrono::milliseconds time_limit) noexcept
        : warmup_(warmup), time_limit_(time_limit) {}

    iterator_t begin() noexcept { return start_ = steady_clock_t::now(), iterator_t {this}; }
    end_t end() const noexcept { return {}; }

    /** Stops the loop and reports @p reason instead of results. */
    void skip(std::string_view reason) noexcept { skip_reason_ = reason, phase_ = phase_t::done_k; }

    /** Reports @p per_call of @p name per second, in decimal units. */
    void rate(char const *name, double per_call) noexcept { add({name, per_call, counter_kind_t::decimal_rate_k}); }

    /** Reports @p bytes_per_call per second, in binary units. */
    void byte_rate(double bytes_per_call) noexcept { add({"bytes", bytes_per_call, counter_kind_t::byte_rate_k}); }

    /** The finished benchmark under @p name. */
    row_t row(std::string_view name) const {
        if (skip_reason_) return {std::string(name), 0, {}, skip_reason_};
        return {std::string(name), calls_ / seconds_t(elapsed_).count(), counters_, std::nullopt};
    }
};

/** The smallest read that still exercises the control-flow paths of a compute-bound bench on the
 *  multilingual corpus. Memory-bound benches ignore it and read the whole file. */
inline constexpr bytes_t compute_bound_slice_k {64ull << 20};

using dataset_t = std::string;
using token_view_t = std::string_view;
using tokens_t = std::vector<token_view_t>;

/**
 *  @brief Tokenizes a string with the given separator predicate.
 *  @see For faster ways to tokenize a string with STL: https://ashvardanian.com/posts/splitting-strings-cpp/
 */
template <std::predicate<char> is_separator_callback_type_>
tokens_t tokenize(std::string_view str, is_separator_callback_type_ &&is_separator) {

    std::size_t separator_count = 0;
    for (std::size_t i = 0; i < str.length(); ++i)
        if (is_separator(str[i])) separator_count++;

    std::size_t const token_upper_bound = separator_count + 1;
    tokens_t tokens(token_upper_bound);

    // Empty tokens are dropped, so the count is an upper bound until the trailing resize.
    std::size_t tokens_found = 0;
    for (std::size_t start = 0, end = 0; end <= str.length(); ++end)
        if (end == str.length() || is_separator(str[end])) {
            if (start < end) tokens[tokens_found] = {&str[start], end - start}, ++tokens_found;
            start = end + 1;
        }

    tokens.resize(tokens_found);
    return tokens;
}

/** Splits a string around any separator byte, dropping empty tokens. */
inline tokens_t tokenize(std::string_view str, std::string_view separators) {
    return tokenize(str, [&](char c) { return separators.find(c) != std::string_view::npos; });
}

/** Splits a string into words around newlines, tabs, and other ASCII whitespaces. */
inline tokens_t tokenize(std::string_view str) { return tokenize(str, " \t\n\r\f\v"); }

template <typename result_string_type_ = std::string_view, typename from_string_type_ = result_string_type_,
          typename comparator_type_ = std::equal_to<std::size_t>, typename allocator_type_ = std::allocator<char>>
std::vector<result_string_type_, allocator_type_> filter_by_length(
    std::vector<from_string_type_, allocator_type_> const &tokens, //
    std::size_t n, comparator_type_ &&comparator = {}) {

    std::vector<result_string_type_, allocator_type_> result;
    for (auto const &str : tokens)
        if (comparator(str.length(), n)) result.push_back({str.data(), str.length()});
    return result;
}

/** How a corpus splits its dataset into tokens. */
enum class tokenization_t : unsigned char { file_k, lines_k, words_k, ngrams_k };

/** How @c fmt spells a tokenization: @c file, @c lines, @c words, or @c ngrams. */
inline std::string_view format_as(tokenization_t tokenization) noexcept {
    std::string_view constexpr names[] = {"file", "lines", "words", "ngrams"};
    return names[static_cast<unsigned char>(tokenization)];
}

/** The tokenization @c format_as spells as @p text. */
inline std::optional<tokenization_t> parse_tokenization(std::string_view text) noexcept {
    if (text == "file") return tokenization_t::file_k;
    if (text == "lines") return tokenization_t::lines_k;
    if (text == "words") return tokenization_t::words_k;
    if (text == "ngrams") return tokenization_t::ngrams_k;
    return std::nullopt;
}

/**
 *  @brief One corpus the benchmarks run on: the dataset file, loaded and split into @c tokens.
 *
 *  The tokens keep their file order, so every language's harness sees the same inputs; the seed
 *  only seeds the random generators that sample from them.
 */
struct corpus_t {

    /** Absolute path of the textual input file on disk. */
    std::string path;

    /** Tokenization mode to convert the @c dataset to @c tokens. */
    tokenization_t tokenization = tokenization_t::words_k;

    /** Token length in bytes that @c ngrams_k keeps. */
    std::size_t ngram_bytes = 0;

    /** Textual content of the dataset file, fully loaded into memory. */
    dataset_t dataset;

    /** Array of tokens extracted from the @c dataset. */
    tokens_t tokens;

    std::string_view operator[](std::size_t i) const {
        if (i >= tokens.size()) throw std::out_of_range("Index out of range");
        return {tokens[i].data(), tokens[i].size()};
    }
};

/** Whether a corpus keeps its duplicate tokens or sorts them out. */
enum class duplicates_t : bool { keep_k, drop_k };

/** How @c fmt spells a duplicates policy: @c keep or @c drop. */
inline std::string_view format_as(duplicates_t duplicates) noexcept {
    return duplicates == duplicates_t::drop_k ? "drop" : "keep";
}

/** The duplicates policy @c format_as spells as @p text. */
inline std::optional<duplicates_t> parse_duplicates(std::string_view text) noexcept {
    if (text == "keep") return duplicates_t::keep_k;
    if (text == "drop") return duplicates_t::drop_k;
    return std::nullopt;
}

/** Whether backends are checked against baselines before timing. */
enum class stress_t : bool { skip_k, check_k };

/** How @c fmt spells a stress policy: @c skip or @c check. */
inline std::string_view format_as(stress_t stress) noexcept { return stress == stress_t::check_k ? "check" : "skip"; }

/** The stress policy @c format_as spells as @p text. */
inline std::optional<stress_t> parse_stress(std::string_view text) noexcept {
    if (text == "skip") return stress_t::skip_k;
    if (text == "check") return stress_t::check_k;
    return std::nullopt;
}

inline std::optional<std::vector<device_selection_t>> parse_devices(std::string_view text) {
    std::vector<device_selection_t> devices;
    do {
        std::size_t const comma = text.find(',');
        std::string_view const entry = text.substr(0, comma);
        std::size_t const colon = entry.find(':');
        if (colon == std::string_view::npos) return std::nullopt;
        std::string_view const name = entry.substr(0, colon);
        sz_capability_t vendor = 0;
        if (name == "cuda") vendor = sz_cap_cuda_k;
        else if (name == "rocm") vendor = sz_cap_rocm_k;
        else if (name == "metal") vendor = sz_cap_metal_k;
        else return std::nullopt;
        std::string_view const number = entry.substr(colon + 1);
        std::size_t ordinal = 0;
        auto const [end, error] = std::from_chars(number.data(), number.data() + number.size(), ordinal);
        if (error != std::errc {} || end != number.data() + number.size()) return std::nullopt;
        devices.push_back({vendor, ordinal});
        if (comma == std::string_view::npos) return devices;
        text.remove_prefix(comma + 1);
    } while (!text.empty());
    return std::nullopt;
}

/** Whether the runtime of @p device answers and holds its ordinal, asked through the C queries, so
 *  header-only runners check devices as linked ones do. */
inline sz_status_t check_device(device_selection_t device) noexcept {
    sz_size_t count = 1;
    sz_status_t status = sz_success_k;
    switch (device.vendor) {
    case sz_cap_cpus_k: break;
    case sz_cap_cuda_k: status = sz_count_devices_cuda(&count); break;
    case sz_cap_rocm_k: status = sz_count_devices_rocm(&count); break;
    case sz_cap_metal_k: status = sz_count_devices_metal(&count); break;
    }
    if (status != sz_success_k) return status;
    return device.ordinal < count ? sz_success_k : sz_missing_gpu_k;
}

/** Every benchmark setting, its default as the initializer, filled once by @c read_bench_settings.
 *  An unset optional leaves the choice to each corpus or backend. */
struct bench_settings_t : common_settings_t {
    std::optional<std::vector<device_selection_t>> devices;

    /** Corpus file, instead of each corpus' own. */
    std::optional<std::string_view> dataset;

    /** Tokenization, instead of each corpus' own. */
    std::optional<tokenization_t> tokenization;

    /** Token length in bytes when @c tokenization is @c ngrams_k. */
    std::size_t ngram_bytes = 0;

    /** Bytes read from the corpus file, else each corpus' own. */
    std::optional<bytes_t> read_limit;

    /** Whether duplicate tokens are kept or sorted out. */
    duplicates_t duplicates = duplicates_t::keep_k;

    /** Untimed run ahead of each benchmark. */
    std::chrono::milliseconds warmup = std::chrono::seconds(1);

    /** Timed run of each benchmark. */
    std::chrono::milliseconds time_limit = std::chrono::seconds(STRINGZILLA_DEBUG ? 1 : 10);

    /** Candidates per call per core, else each backend's own. */
    std::optional<std::size_t> candidates_per_core;

    /** Whether backends are checked against baselines before timing. */
    stress_t stress = stress_t::check_k;

    /** Time of each stress check. */
    std::chrono::milliseconds stress_time_limit = time_limit;

    /** Directory for stress-check failure logs. */
    std::string_view stress_log_dir = ".tmp";

    /** The stress-check failure that stops the run: 1 stops at the first. */
    std::size_t stress_failures_to_stop = 2;
};

/** Reads every @c bench_settings_t field; a stress time limit left unset follows the time limit. */
inline bench_settings_t read_bench_settings(int argc, char **argv) noexcept {
    bench_settings_t settings;
    settings.seed = read_seed_setting(argc, argv, "STRINGWARS_SEED", "--seed");
    settings.regex_filter = read_regex_filter_setting(argc, argv, "STRINGWARS_FILTER", "--filter");
    settings.program = argc != 0 ? argv[0] : "";
    if (char const *text = setting_text(argc, argv, "STRINGWARS_DEVICES", "--devices")) {
        settings.devices = parse_devices(text);
        if (!settings.devices)
            exit_unparsed("STRINGWARS_DEVICES", text, "comma-separated devices such as cuda:0,rocm:1");
    }
    if (char const *text = setting_text(argc, argv, "STRINGWARS_DATASET", "--dataset")) settings.dataset = text;
    if (char const *text = setting_text(argc, argv, "STRINGWARS_TOKENS", "--tokens")) {
        std::optional<std::size_t> const length = parse_count(text);
        settings.tokenization = length ? tokenization_t::ngrams_k : parse_tokenization(text);
        if (length) settings.ngram_bytes = *length;
        else if (!settings.tokenization || *settings.tokenization == tokenization_t::ngrams_k)
            exit_unparsed("STRINGWARS_TOKENS", text, "file, lines, words or an N-gram length");
    }
    if (char const *text = setting_text(argc, argv, "STRINGWARS_BYTES", "--bytes")) {
        settings.read_limit = parse_size(text);
        if (!settings.read_limit) exit_unparsed("STRINGWARS_BYTES", text, "a size like 4096, 64KB or 1GB");
    }
    settings.duplicates = duplicates_t(read_flag_setting(argc, argv, "STRINGWARS_UNIQUE", "--unique"));
    settings.warmup = read_duration_setting(argc, argv, "STRINGWARS_WARMUP", "--warmup", settings.warmup);
    settings.time_limit = read_duration_setting(argc, argv, "STRINGWARS_TIME_LIMIT", "--time-limit",
                                                settings.time_limit);
    if (char const *text = setting_text(argc, argv, "STRINGWARS_BATCH_PER_CORE", "--batch-per-core")) {
        settings.candidates_per_core = parse_count(text);
        if (!settings.candidates_per_core) exit_unparsed("STRINGWARS_BATCH_PER_CORE", text, "a positive count");
    }
    auto const parse_switch = [](std::string_view text) noexcept -> std::optional<bool> {
        if (text == "1" || text == "true") return true;
        if (text == "0" || text == "false") return false;
        return std::nullopt;
    };
    auto const parse_text = [](std::string_view text) noexcept { return std::optional<std::string_view>(text); };
    settings.stress = stress_t(
        read_stress_setting(argc, argv, "STRINGZILLA_STRESS", "--stress", true, parse_switch, "0, 1, true or false"));
    settings.stress_time_limit = read_stress_setting(argc, argv, "STRINGZILLA_STRESS_TIME_LIMIT", "--stress-time-limit",
                                                     settings.time_limit, parse_duration,
                                                     "a duration like 200ms or 10s");
    settings.stress_log_dir = read_stress_setting(argc, argv, "STRINGZILLA_STRESS_DIR", "--stress-dir",
                                                  settings.stress_log_dir, parse_text, "a directory");
    settings.stress_failures_to_stop = read_stress_setting(argc, argv, "STRINGZILLA_STRESS_LIMIT", "--stress-limit",
                                                           settings.stress_failures_to_stop, parse_count,
                                                           "a positive count");
    return settings;
}

/** Prints each setting as "- Name: value", in the grammar it parses from. */
inline void print(bench_settings_t const &settings) {
    if (settings.devices) {
        for (device_selection_t const &device : *settings.devices)
            fmt::println("- Device: {}:{}", device_name(device.vendor), device.ordinal);
    }
    else fmt::println("- Devices: auto");
    fmt::println("- Seed: {}", settings.seed);
    fmt::println("- Filter: {}",
                 settings.regex_filter.text.empty() ? std::string_view("none") : settings.regex_filter.text);
    fmt::println("- Warm-up: {}", settings.warmup);
    fmt::println("- Time limit: {}", settings.time_limit);
    if (settings.read_limit) fmt::println("- Bytes: {}", *settings.read_limit);
    else fmt::println("- Bytes: per corpus");
    if (settings.candidates_per_core) fmt::println("- Batch per core: {}", *settings.candidates_per_core);
    else fmt::println("- Batch per core: per backend");
    fmt::println("- Dataset: {}", settings.dataset.value_or("per corpus"));
    if (!settings.tokenization) fmt::println("- Tokens: per corpus");
    else if (*settings.tokenization == tokenization_t::ngrams_k) fmt::println("- Tokens: {}", settings.ngram_bytes);
    else fmt::println("- Tokens: {}", *settings.tokenization);
    fmt::println("- Unique: {}", settings.duplicates == duplicates_t::drop_k);
    fmt::println("- Stress: {}", settings.stress == stress_t::check_k);
    fmt::println("- Stress time limit: {}", settings.stress_time_limit);
    fmt::println("- Stress dir: {}", settings.stress_log_dir);
    fmt::println("- Stress limit: {}", settings.stress_failures_to_stop);
}

/** The facts this binary and this machine report: the library version, the capabilities compiled
 *  in and detected, and the cache geometry that cache-resident benchmark shapes are sized from. */
struct machine_t {
    std::array<unsigned, 3> version {STRINGZILLA_VERSION_MAJOR, STRINGZILLA_VERSION_MINOR, STRINGZILLA_VERSION_PATCH};
    sz_capability_t compiled = 0;
    sz_capability_t detected = 0;
    sz_capability_t enabled = 0;
    std::size_t l1_bytes = 32 * 1024;
    std::size_t l3_bytes = 8 * 1024 * 1024;
};

/** Probes the capabilities @c machine_t reports. */
inline machine_t probe_machine() noexcept {
    machine_t machine;
    sz_capabilities_compiled_cpu(&machine.compiled), sz_capabilities_detected_cpu(&machine.detected);
    sz_capabilities_enabled_cpu(&machine.enabled);
    return machine;
}

/** A capability mask, formatted as the comma-separated names @c sz_capabilities_name spells. */
struct capability_names_t {
    sz_capability_t capabilities = 0;
};

} // namespace ashvardanian::stringzilla::bench

/** Writes a @ref capability_names_t through @c sz_capabilities_name , its one staging buffer. */
template <>
struct fmt::formatter<ashvardanian::stringzilla::bench::capability_names_t> {
    constexpr auto parse(fmt::format_parse_context &context) { return context.begin(); }
    template <typename context_type_>
    auto format(ashvardanian::stringzilla::bench::capability_names_t const &names, context_type_ &context) const {
        char spelled[STRINGZILLA_CAPABILITIES_NAME_CAPACITY];
        std::size_t const length = sz_capabilities_name(names.capabilities, spelled, sizeof(spelled));
        return std::copy_n(spelled, length, context.out());
    }
};

namespace ashvardanian::stringzilla::bench {

/** Prints the version line, then "- Compiled for:", "- This machine:", "- Caches:", and in GPU
 *  builds report device facts separately. */
inline void print(machine_t const &machine) {
    fmt::println("StringZilla {}.{}.{}", machine.version[0], machine.version[1], machine.version[2]);
    fmt::println("- Compiled for: {}", capability_names_t {machine.compiled});
    fmt::println("- This machine: {}", capability_names_t {machine.detected});
    fmt::println("- Caches: {} first-level, assumed, and {} confined to a compute domain", bytes_t {machine.l1_bytes},
                 bytes_t {machine.l3_bytes});
}

/** Loads one corpus: @p default_dataset split by @p default_tokenization and cut at
 *  @p default_read_limit, or read whole without one, unless the @p settings override them. */
inline corpus_t build_corpus(bench_settings_t const &settings, char const *default_dataset,
                             tokenization_t default_tokenization,
                             std::optional<bytes_t> default_read_limit) noexcept(false) {
    corpus_t corpus {std::string(settings.dataset.value_or(default_dataset)),
                     settings.tokenization.value_or(default_tokenization),
                     settings.ngram_bytes,
                     {},
                     {}};
    std::optional<bytes_t> const read_limit = settings.read_limit ? settings.read_limit : default_read_limit;

    corpus.dataset = read_file(corpus.path, read_limit);
    corpus.dataset.resize(std::bit_floor(corpus.dataset.size())); // Shrink to the nearest power of two

    // Tokenize the dataset according to the tokenization mode. The corpus is already bounded by the read,
    // so each mode walks it to the end.
    if (corpus.tokenization == tokenization_t::file_k) {
        corpus.tokens.push_back({corpus.dataset.data(), corpus.dataset.size()});
    }
    else if (corpus.tokenization == tokenization_t::lines_k) { corpus.tokens = tokenize(corpus.dataset, "\n"); }
    else if (corpus.tokenization == tokenization_t::words_k) { corpus.tokens = tokenize(corpus.dataset); }
    else {
        corpus.tokens = filter_by_length<token_view_t>(tokenize(corpus.dataset), corpus.ngram_bytes,
                                                       std::equal_to<std::size_t>());
    }

    // Deduplicate tokens if requested
    if (settings.duplicates == duplicates_t::drop_k) {
        std::sort(corpus.tokens.begin(), corpus.tokens.end());
        auto last = std::unique(corpus.tokens.begin(), corpus.tokens.end());
        corpus.tokens.erase(last, corpus.tokens.end());
    }

    corpus.tokens.resize(std::bit_floor(corpus.tokens.size())); // Shrink to the nearest power of two

    auto const mean_token_length = std::accumulate(corpus.tokens.begin(), corpus.tokens.end(), (std::size_t)0u,
                                                   [](std::size_t sum, token_view_t token) -> std::size_t {
                                                       return sum + token.size();
                                                   }) *
                                   1.0 / corpus.tokens.size();

    fmt::print(
        R"(Corpus loaded:
- Dataset path: {path}
- Tokenization mode: {tokenization}
- Loaded dataset size: {dataset_bytes} bytes
- Dataset limit: {dataset_limit}
- Number of tokens: {tokens}
- Mean token length: {mean_token_length:.2f} bytes
)",
        fmt::arg("path", corpus.path), fmt::arg("tokenization", corpus.tokenization),
        fmt::arg("dataset_bytes", corpus.dataset.size()),
        fmt::arg("dataset_limit", read_limit ? fmt::format("{}", *read_limit) : std::string("whole file")),
        fmt::arg("tokens", corpus.tokens.size()), fmt::arg("mean_token_length", mean_token_length));

    return corpus;
}

/**
 *  @brief The corpora the families run on, each built by @c build_corpus on first use and kept for
 *      the rest of the run, so a family's kernels see the same tokens as its dispatch points.
 *
 *  The @b STRINGWARS_* variables override every corpus alike, so a run over one dataset loads it
 *  once per tokenization and limit rather than once per family.
 */
class corpora_t {
    bench_settings_t const &settings_;
    std::optional<corpus_t> words_, lines_, multilingual_lines_, multilingual_slice_, documents_;

    corpus_t const &build_(std::optional<corpus_t> &corpus, char const *dataset, tokenization_t tokenization,
                           std::optional<bytes_t> read_limit) {
        if (!corpus) corpus.emplace(build_corpus(settings_, dataset, tokenization, read_limit));
        return *corpus;
    }

  public:
    explicit corpora_t(bench_settings_t const &settings) noexcept : settings_(settings) {}

    /** English words of `leipzig1M.txt`: short tokens for search, sorting, and containers. */
    corpus_t const &words() { return build_(words_, "leipzig1M.txt", tokenization_t::words_k, std::nullopt); }

    /** English lines of `leipzig1M.txt`: longer tokens for hashing, memory, and ciphers. */
    corpus_t const &lines() { return build_(lines_, "leipzig1M.txt", tokenization_t::lines_k, std::nullopt); }

    /** Multilingual lines of the whole `xlsum.csv`: the engines' queries and candidates. */
    corpus_t const &multilingual_lines() {
        return build_(multilingual_lines_, "xlsum.csv", tokenization_t::lines_k, std::nullopt);
    }

    /** Multilingual lines of a compute-bound `xlsum.csv` slice: the UTF-8 families' text. */
    corpus_t const &multilingual_slice() {
        return build_(multilingual_slice_, "xlsum.csv", tokenization_t::lines_k, compute_bound_slice_k);
    }

    /** One JSON event per line of a GH Archive hour's first 64 MB: the documents of path queries,
     *  which a `.xml` dataset turns into XML rows. */
    corpus_t const &documents() {
        return build_(documents_, "gharchive/2024-01-01-15.json", tokenization_t::lines_k, compute_bound_slice_k);
    }
};

/** Everything a benchmark reads, built once in @c main and passed down by reference. Not copyable,
 *  since @c corpora reads the @c settings beside it. */
struct environment_t {
    bench_settings_t settings;
    machine_t machine;
    corpora_t corpora {settings};

    /** The serial kernels' rows by name, which the other capabilities' kernels print against. */
    std::map<std::string, row_t, std::less<>> serial_rows {};

    environment_t(bench_settings_t settings, machine_t machine) noexcept
        : settings(std::move(settings)), machine(std::move(machine)) {}
    environment_t(environment_t const &) = delete;
    environment_t &operator=(environment_t const &) = delete;
};

/** Prints @p title, and returns whether this machine runs @p capabilities; otherwise prints why
 *  it skips. */
inline bool section(environment_t const &env, std::string_view title, sz_capability_t capabilities) noexcept {
    sz_capability_t const missing = capabilities & ~env.machine.detected;
    if (!missing) {
        fmt::println("\n{}:", title);
        return true;
    }
    fmt::println("\n{}: skipped, {} not detected", title, capability_names_t {missing});
    return false;
}

/** The median token length of @p corpus in bytes: the short query, and the typical candidate. */
inline std::size_t median_token_bytes(corpus_t const &corpus) {
    std::vector<std::size_t> lengths(corpus.tokens.size());
    std::transform(corpus.tokens.begin(), corpus.tokens.end(), lengths.begin(),
                   [](token_view_t token) { return token.size(); });
    std::nth_element(lengths.begin(), lengths.begin() + lengths.size() / 2, lengths.end());
    return lengths[lengths.size() / 2];
}

/** Candidates one call scores on its one core: @c STRINGWARS_BATCH_PER_CORE if set, else as many
 *  median tokens of @p corpus as fill the first-level cache. */
inline std::size_t candidates_per_call(environment_t const &env, corpus_t const &corpus) {
    if (env.settings.candidates_per_core) return *env.settings.candidates_per_core;
    return max_of<std::size_t>(1, env.machine.l1_bytes / median_token_bytes(corpus));
}

/** Candidates per device call, using reported geometry or one group of 2048 when unavailable. */
inline std::size_t resident_candidates_per_call(environment_t const &env, device_backend_t const &runtime) {
    std::size_t const multiprocessors = runtime.multiprocessors.value_or(1);
    std::size_t const per_core = env.settings.candidates_per_core.value_or(
        runtime.threads_per_multiprocessor.value_or(2048));
    if (!multiprocessors || !per_core) throw std::runtime_error("The device reported empty geometry.");
    return per_core * multiprocessors;
}

/** Uses C-style file IO to save information about the most recent stress test failure. Files are
 *  written to @c STRINGZILLA_STRESS_DIR as `failed_<time>_<name>.txt`. */
inline void log_failure(                                              //
    bench_settings_t const &settings, corpus_t const &corpus,         //
    std::string_view name,                                            //
    std::size_t expected_check_value, std::size_t actual_check_value, //
    std::optional<std::size_t> token_index) noexcept(false) {

    // Benchmark names embed shape labels like `...:q4xc4:allpairs`; `:` and `/` are invalid in path
    // components on common filesystems, so map every non-portable character to `_` before composing the path.
    std::string safe_name {name};
    for (char &c : safe_name)
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '.' || c == '_')) c = '_';
    std::string const file_path = fmt::format("{}/failed_{}_{}_.txt", settings.stress_log_dir, std::time(nullptr),
                                              safe_name);
    std::error_code ignored;
    std::filesystem::create_directories(settings.stress_log_dir, ignored);
    std::FILE *file = std::fopen(file_path.c_str(), "w");
    if (!file) throw std::runtime_error(fmt::format("Failed to open file for writing: {}", file_path));

    fmt::println(file, "Dataset path: {}\nTokenization mode: {}\nSeed: {}", corpus.path, corpus.tokenization,
                 settings.seed);
    if (token_index)
        fmt::println(file, "Token index: {}\nToken Hex: {:02X}", *token_index,
                     fmt::join(std::as_bytes(std::span(corpus[*token_index])), " "));
    fmt::println(file, "Expected: {}\nActual: {}", expected_check_value, actual_check_value);
    std::fclose(file);
}

/** Checks @p callable against @p baseline for the stress time limit, untimed, logging each
 *  mismatch and ending the run with status 1 at the failure that stops it. A unary pair is called
 *  with the token index. */
template <typename callable_type_, typename baseline_type_, typename check_validator_type_>
void stress_check(environment_t const &env, corpus_t const &corpus, std::string_view name, callable_type_ &callable,
                  baseline_type_ &baseline, check_validator_type_ &check_validator) {
    constexpr bool unary_k = std::is_invocable_v<callable_type_ &, std::size_t>;
    std::size_t const lookup_mask = std::bit_floor(corpus.tokens.size()) - 1;
    std::size_t errors = 0, calls = 0;
    loop_t stress({}, env.settings.stress_time_limit);
    for (std::size_t call : stress) {
        std::size_t const token_index = call & lookup_mask;
        call_result_t accelerated_result, baseline_result;
        if constexpr (unary_k) accelerated_result = callable(token_index), baseline_result = baseline(token_index);
        else accelerated_result = callable(), baseline_result = baseline();
        ++calls;
        if (check_validator(accelerated_result.check_value, baseline_result.check_value)) continue;
        log_failure(env.settings, corpus, name, baseline_result.check_value, accelerated_result.check_value,
                    unary_k ? std::optional<std::size_t>(token_index) : std::nullopt);
        if (++errors >= env.settings.stress_failures_to_stop) {
            fmt::println(stderr, "{}: {} stress calls disagreed with the baseline after {} calls", name, errors, calls);
            std::exit(1);
        }
    }
    if (errors) fmt::println("{}: {} of {} stress calls disagreed with the baseline", name, errors, calls);
}

/**
 *  @brief Times a @b nullary function over the whole dataset, checked against a baseline first.
 *  @param[in] env The settings, the machine, and the corpora.
 *  @param[in] corpus The dataset and tokens the stress failures are logged with.
 *  @param[in] name Name of the benchmark, which the filter matches.
 *  @param[in] baseline Optional serial analog to stress-test the accelerated function against.
 *  @param[in] callable Nullary function taking no arguments and returning a @b call_result_t.
 *  @param[in] check_validator Optional function to validate the results of the benchmark.
 *
 *  A @p baseline or @p callable with a @c preprocess() member prepares its data there, once the
 *  filter keeps the row, so a filtered-out row pays no setup.
 */
template <                                                        //
    typename callable_type_,                                      //
    typename baseline_type_ = callable_no_op_t,                   //
    typename check_validator_type_ = std::equal_to<check_value_t> //
    >
std::optional<row_t> bench_nullary(                   //
    environment_t const &env, corpus_t const &corpus, //
    std::string_view name,                            //
    baseline_type_ &&baseline,                        //
    callable_type_ &&callable,                        //
    check_validator_type_ &&check_validator = check_validator_type_ {}) {

    if (!env.settings.regex_filter.selects(name)) return std::nullopt;
    if constexpr (requires { baseline.preprocess(); }) baseline.preprocess();
    if constexpr (requires { callable.preprocess(); }) callable.preprocess();
    if constexpr (!is_same_type<baseline_type_, callable_no_op_t>::value)
        if (env.settings.stress == stress_t::check_k)
            stress_check(env, corpus, name, callable, baseline, check_validator);

    loop_t loop(env.settings.warmup, env.settings.time_limit);
    std::size_t calls = 0, bytes = 0, operations = 0;
    for ([[maybe_unused]] std::size_t call : loop) {
        call_result_t const result = callable();
        ++calls, bytes += result.bytes_passed, operations += result.operations_count;
    }
    loop.byte_rate(double(bytes) / calls);
    if (operations) loop.rate("ops", double(operations) / calls);
    return loop.row(name);
}

/**
 *  @brief Times a @b unary function over the tokens of @p corpus, checked against a baseline first.
 *  @param[in] env The settings, the machine, and the corpora.
 *  @param[in] corpus The dataset and tokens the calls rotate over.
 *  @param[in] name Name of the benchmark, which the filter matches.
 *  @param[in] baseline Optional serial analog to stress-test the accelerated function against.
 *  @param[in] callable Unary function from a @c std::size_t token index to a @b call_result_t.
 *  @param[in] check_validator Optional function to validate the results of the benchmark.
 *
 *  The token index is the call index masked to the largest power of two of tokens. A @p baseline
 *  or @p callable with a @c preprocess() member prepares its data there, once the filter keeps the
 *  row, so a filtered-out row pays no setup.
 */
template <                                                        //
    typename callable_type_,                                      //
    typename baseline_type_ = callable_no_op_t,                   //
    typename check_validator_type_ = std::equal_to<check_value_t> //
    >
std::optional<row_t> bench_unary(                     //
    environment_t const &env, corpus_t const &corpus, //
    std::string_view name,                            //
    baseline_type_ &&baseline,                        //
    callable_type_ &&callable,                        //
    check_validator_type_ &&check_validator = check_validator_type_ {}) {

    if (!env.settings.regex_filter.selects(name)) return std::nullopt;
    if constexpr (requires { baseline.preprocess(); }) baseline.preprocess();
    if constexpr (requires { callable.preprocess(); }) callable.preprocess();
    if constexpr (!is_same_type<baseline_type_, callable_no_op_t>::value)
        if (env.settings.stress == stress_t::check_k)
            stress_check(env, corpus, name, callable, baseline, check_validator);

    std::size_t const lookup_mask = std::bit_floor(corpus.tokens.size()) - 1;
    loop_t loop(env.settings.warmup, env.settings.time_limit);
    std::size_t calls = 0, bytes = 0, operations = 0;
    for (std::size_t call : loop) {
        call_result_t const result = callable(call & lookup_mask);
        ++calls, bytes += result.bytes_passed, operations += result.operations_count;
    }
    loop.byte_rate(double(bytes) / calls);
    if (operations) loop.rate("ops", double(operations) / calls);
    return loop.row(name);
}

/** Times a @b nullary function over the whole dataset, with no baseline to check it against. */
template <typename callable_type_>
std::optional<row_t> bench_nullary(environment_t const &env, corpus_t const &corpus, std::string_view name,
                                   callable_type_ &&callable) {
    return bench_nullary(env, corpus, name, callable_no_op_t {}, callable);
}

/** Times a @b unary function over the tokens of @p corpus, with no baseline to check it against. */
template <typename callable_type_>
std::optional<row_t> bench_unary(environment_t const &env, corpus_t const &corpus, std::string_view name,
                                 callable_type_ &&callable) {
    return bench_unary(env, corpus, name, callable_no_op_t {}, callable);
}

/**
 *  @brief Times the serial baseline @p name, printed against @p against when the filter keeps it.
 *  @return Its calls per second, whenever the filter keeps it or any of @p arms printed against it.
 */
template <typename callable_type_>
std::optional<double> bench_baseline(environment_t const &env, corpus_t const &corpus, std::string const &name,
                                     std::initializer_list<std::string_view> arms, callable_type_ &callable,
                                     std::optional<double> against = std::nullopt) {
    bool const printed = env.settings.regex_filter.selects(name);
    std::string_view timed_as = name;
    if (!printed)
        for (std::string_view const arm : arms)
            if (env.settings.regex_filter.selects(arm)) timed_as = arm;
    // ? Timed under a kept arm's name, so a filter naming only the arms still times their baseline
    std::optional<row_t> row = bench_unary(env, corpus, timed_as, callable);
    if (!row) return std::nullopt;
    row->name = name;
    if (printed) print(*row, against);
    return baseline_of(row);
}

/*  The families, one file each, time the dispatch points against the standard baselines. */
void bench_find(environment_t &env);
void bench_token(environment_t &env);
void bench_sort(environment_t &env);
void bench_strings(environment_t &env);
void bench_cipher(environment_t &env);
void bench_container(environment_t &env);
void bench_levenshtein(environment_t &env);
void bench_ngrams(environment_t &env);
void bench_substrings(environment_t &env);
void bench_regex(environment_t &env);
void bench_subdocuments(environment_t &env);
void bench_utf8_traverse(environment_t &env);
void bench_utf8_scan(environment_t &env);
void bench_utf8_segment(environment_t &env);
void bench_utf8_normalize(environment_t &env);
void bench_utf8_uncased(environment_t &env);

/*  The kernels by name, one file per architecture, each against its operation's serial kernel. */
void bench_cross_serial(environment_t &env);
void bench_cross_x8664(environment_t &env);
void bench_cross_arm64(environment_t &env);
void bench_cross_riscv64(environment_t &env);
void bench_cross_loongarch64(environment_t &env);
void bench_cross_ppc64(environment_t &env);
void bench_cross_wasm(environment_t &env);
void bench_cross_cuda(environment_t &env, std::size_t ordinal);
void bench_cross_rocm(environment_t &env, std::size_t ordinal);
void bench_cross_metal(environment_t &env, std::size_t ordinal);

} // namespace ashvardanian::stringzilla::bench
