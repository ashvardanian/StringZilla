"""The loaded shared object, and every entry point resolved once into a typed function pointer.

The library is opened by name rather than linked, so a consumer builds without a linker flag.

File: mojo/stringzilla/library.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import OwnedDLHandle, RTLD, __fn_type_is_cabi, c_int, default_rtld
from std.memory import ArcPointer
from std.sys.info import CompilationTarget

from stringzilla.cipher import (
    AES256CTRXorKernel,
    AES256GCMDecryptKernel,
    AES256GCMDecryptorVerifyKernel,
    AES256GCMEncryptKernel,
    AES256GCMEncryptorDigestKernel,
    AES256GCMStateAssociateKernel,
    AES256GCMStateInitKernel,
    AES256GCMStateUpdateKernel,
    AES256KeyInitKernel,
)
from stringzilla.compare import (
    EqualKernel,
    OrderKernel,
)
from stringzilla.devices import (
    AllocatorInit,
    ConfigureThread,
    CountDevices,
    DeviceCapabilities,
    HostCapabilities,
    MemoryCopy,
    StreamAdopt,
    StreamFree,
    StreamInit,
    StreamSynchronize,
)
from stringzilla.find import (
    FindByteKernel,
    FindBytesetKernel,
    FindKernel,
    FindStringsKernel,
)
from stringzilla.hash import (
    BytesumKernel,
    FillRandomKernel,
    HashKernel,
    HashMultiseedKernel,
    HashStateInitKernel,
    HashStringsKernel,
    SHA256MultistateDigestKernel,
    SHA256MultistateUpdateKernel,
    SHA256StateInitKernel,
    StateDigestKernel,
    StateUpdateKernel,
)
from stringzilla.intersect import (
    IntersectKernel,
)
from stringzilla.levenshtein import (
    LevenshteinDistancesKernel,
    LevenshteinFreeKernel,
    LevenshteinInitKernel,
    LevenshteinWorkspaceKernel,
)
from stringzilla.ngrams import (
    NgramsFreeKernel,
    NgramsInitKernel,
    NgramsOverlapsKernel,
    NgramsOverlapsWorkspaceKernel,
    NgramsSketchesKernel,
    NgramsSketchesWorkspaceKernel,
)
from stringzilla.regex import (
    RegexContainsKernel,
    RegexCountsKernel,
    RegexExtractKernel,
    RegexFindKernel,
    RegexFreeKernel,
    RegexInitKernel,
    RegexReplaceKernel,
    RegexWorkspaceKernel,
)
from stringzilla.sort import (
    SortOrderKernel,
)
from stringzilla.strings import (
    EscapeKernel,
    EscapeWorkspaceKernel,
    JoinKernel,
    LookupKernel,
    NormalizeKernel,
    NormalizeWorkspaceKernel,
    SplitKernel,
    SplitLinesKernel,
    TapeWorkspaceKernel,
    ToRowsKernel,
    ToTapeKernel,
    UnescapeKernel,
)
from stringzilla.subdocuments import (
    SubdocumentsContainsKernel,
    SubdocumentsCountsKernel,
    SubdocumentsFindKernel,
    SubdocumentsFreeKernel,
    SubdocumentsInitKernel,
    SubdocumentsWorkspaceKernel,
)
from stringzilla.substrings import (
    SubstringsBM25ScoresKernel,
    SubstringsContainsKernel,
    SubstringsCountsKernel,
    SubstringsFindKernel,
    SubstringsFreeKernel,
    SubstringsInitKernel,
    SubstringsReplaceKernel,
    SubstringsWorkspaceKernel,
)
from stringzilla.types import CString, Capabilities, Error, Size, Status, _check, _slot
from stringzilla.utf8_graphemes import (
    UTF8GraphemesKernel,
)
from stringzilla.utf8_linebreaks import (
    UTF8LinebreaksKernel,
)
from stringzilla.utf8_normalize import (
    UTF8FindDenormalizedKernel,
    UTF8NormalizeKernel,
)
from stringzilla.utf8_runes import (
    UTF8CountKernel,
    UTF8CountStringsKernel,
    UTF8DecodeKernel,
    UTF8SeekKernel,
)
from stringzilla.utf8_sentences import (
    UTF8SentencesKernel,
)
from stringzilla.utf8_tokens import (
    UTF8TokensKernel,
)
from stringzilla.utf8_uncased import (
    UTF8FindCasedKernel,
    UTF8UncasedNeedleInitKernel,
    UTF8UncasedSearchKernel,
)
from stringzilla.utf8_uncased_fold import (
    UTF8UncasedFoldKernel,
)
from stringzilla.utf8_wordbreaks import (
    UTF8WordbreaksKernel,
)

comptime LIBRARY_FILE = StaticString(
    "libstringzilla_shared.dylib" if CompilationTarget.is_macos() else "libstringzilla_shared.so"
)
"""The name the loader searches for, in the environment's library folder first."""

comptime BINDING_MAJOR = 6
"""The major version this binding was written against; another one is refused at load."""

# region Signatures

comptime VersionPart = def() thin abi("C") -> c_int
"""`sz_version_major` and its minor and patch twins."""

comptime StatusName = def(c_int) thin abi("C") -> CString
"""`sz_status_name`."""

comptime CapabilitiesName = def(Capabilities, Pointer[UInt8, MutAnyOrigin], Size) thin abi("C") -> Size
"""`sz_capabilities_name`: the mask, and a buffer with its size."""

# endregion Signatures


@inline(.always)
def _resolve[
    Signature: TrivialRegisterPassable
](ref handle: OwnedDLHandle, name: StaticString) raises Error -> Signature:
    comptime assert __fn_type_is_cabi[Signature](), 'the signature must hold abi("C")'
    guard case .some(address) = handle.get_symbol[NoneType](name) else:
        raise Error(Status.SYMBOL_MISSING, name)
    return Pointer(to=address).unsafe_bitcast[Signature]()[]


struct Symbols(Movable):
    """Every entry point the binding calls, resolved when the library loads."""

    var version_major: VersionPart
    """`sz_version_major`."""
    var version_minor: VersionPart
    """`sz_version_minor`."""
    var version_patch: VersionPart
    """`sz_version_patch`."""
    var status_name: StatusName
    """`sz_status_name`."""
    var capabilities_name: CapabilitiesName
    """`sz_capabilities_name`."""
    var capabilities_detected_cpu: HostCapabilities
    """`sz_capabilities_detected_cpu`."""
    var capabilities_compiled_cpu: HostCapabilities
    """`sz_capabilities_compiled_cpu`."""
    var capabilities_enabled_cpu: HostCapabilities
    """`sz_capabilities_enabled_cpu`."""
    var count_devices_cuda: CountDevices
    """`sz_count_devices_cuda`."""
    var capabilities_detected_cuda: DeviceCapabilities
    """`sz_capabilities_detected_cuda`."""
    var capabilities_compiled_cuda: DeviceCapabilities
    """`sz_capabilities_compiled_cuda`."""
    var capabilities_enabled_cuda: DeviceCapabilities
    """`sz_capabilities_enabled_cuda`."""
    var stream_init_cuda: StreamInit
    """`sz_stream_init_cuda`."""
    var stream_adopt_cuda: StreamAdopt
    """`sz_stream_adopt_cuda`."""
    var stream_free_cuda: StreamFree
    """`sz_stream_free_cuda`."""
    var count_devices_rocm: CountDevices
    """`sz_count_devices_rocm`."""
    var capabilities_detected_rocm: DeviceCapabilities
    """`sz_capabilities_detected_rocm`."""
    var capabilities_compiled_rocm: DeviceCapabilities
    """`sz_capabilities_compiled_rocm`."""
    var capabilities_enabled_rocm: DeviceCapabilities
    """`sz_capabilities_enabled_rocm`."""
    var stream_init_rocm: StreamInit
    """`sz_stream_init_rocm`."""
    var stream_adopt_rocm: StreamAdopt
    """`sz_stream_adopt_rocm`."""
    var stream_free_rocm: StreamFree
    """`sz_stream_free_rocm`."""
    var count_devices_metal: CountDevices
    """`sz_count_devices_metal`."""
    var capabilities_detected_metal: DeviceCapabilities
    """`sz_capabilities_detected_metal`."""
    var capabilities_compiled_metal: DeviceCapabilities
    """`sz_capabilities_compiled_metal`."""
    var capabilities_enabled_metal: DeviceCapabilities
    """`sz_capabilities_enabled_metal`."""
    var stream_init_metal: StreamInit
    """`sz_stream_init_metal`."""
    var stream_adopt_metal: StreamAdopt
    """`sz_stream_adopt_metal`."""
    var stream_free_metal: StreamFree
    """`sz_stream_free_metal`."""
    var stream_synchronize: StreamSynchronize
    """`sz_stream_synchronize_best`."""
    var configure_thread: ConfigureThread
    """`sz_configure_thread_cpu`."""
    var allocator_init_device: AllocatorInit
    """`sz_allocator_init_device_best`."""
    var allocator_init_pinned: AllocatorInit
    """`sz_allocator_init_pinned_best`."""
    var allocator_init_unified: AllocatorInit
    """`sz_allocator_init_unified_best`."""
    var memory_copy: MemoryCopy
    """`sz_memory_copy_best`."""
    var find_byte: FindByteKernel
    """`sz_find_byte_best`."""
    var rfind_byte: FindByteKernel
    """`sz_rfind_byte_best`."""
    var find: FindKernel
    """`sz_find_best`."""
    var rfind: FindKernel
    """`sz_rfind_best`."""
    var find_byteset: FindBytesetKernel
    """`sz_find_byteset_best`."""
    var rfind_byteset: FindBytesetKernel
    """`sz_rfind_byteset_best`."""
    var find_strings: FindStringsKernel
    """`sz_find_strings_best`."""
    var equal: EqualKernel
    """`sz_equal_best`."""
    var order: OrderKernel
    """`sz_order_best`."""
    var bytesum: BytesumKernel
    """`sz_bytesum_best`."""
    var hash: HashKernel
    """`sz_hash_best`."""
    var hash_strings: HashStringsKernel
    """`sz_hash_strings_best`."""
    var hash_multiseed: HashMultiseedKernel
    """`sz_hash_multiseed_best`."""
    var fill_random: FillRandomKernel
    """`sz_fill_random_best`."""
    var hash_state_init: HashStateInitKernel
    """`sz_hash_state_init_best`."""
    var hash_state_update: StateUpdateKernel
    """`sz_hash_state_update_best`."""
    var hash_state_digest: StateDigestKernel
    """`sz_hash_state_digest_best`."""
    var sha256_state_init: SHA256StateInitKernel
    """`sz_sha256_state_init_best`."""
    var sha256_state_update: StateUpdateKernel
    """`sz_sha256_state_update_best`."""
    var sha256_state_digest: StateDigestKernel
    """`sz_sha256_state_digest_best`."""
    var sha256_multistate_update: SHA256MultistateUpdateKernel
    """`sz_sha256_multistate_update_best`."""
    var sha256_multistate_digest: SHA256MultistateDigestKernel
    """`sz_sha256_multistate_digest_best`."""
    var utf8_count: UTF8CountKernel
    """`sz_utf8_count_best`."""
    var utf8_count_strings: UTF8CountStringsKernel
    """`sz_utf8_count_strings_best`."""
    var utf8_seek: UTF8SeekKernel
    """`sz_utf8_seek_best`."""
    var utf8_decode: UTF8DecodeKernel
    """`sz_utf8_decode_best`."""
    var sort_order: SortOrderKernel
    """`sz_sort_order_best`."""
    var sort_uncased_order: SortOrderKernel
    """`sz_sort_uncased_order_best`."""
    var intersect: IntersectKernel
    """`sz_intersect_best`."""
    var utf8_graphemes: UTF8GraphemesKernel
    """`sz_utf8_graphemes_best`."""
    var utf8_wordbreaks: UTF8WordbreaksKernel
    """`sz_utf8_wordbreaks_best`."""
    var utf8_sentences: UTF8SentencesKernel
    """`sz_utf8_sentences_best`."""
    var utf8_linebreaks: UTF8LinebreaksKernel
    """`sz_utf8_linebreaks_best`."""
    var utf8_newlines: UTF8TokensKernel
    """`sz_utf8_newlines_best`."""
    var utf8_whitespaces: UTF8TokensKernel
    """`sz_utf8_whitespaces_best`."""
    var utf8_delimiters: UTF8TokensKernel
    """`sz_utf8_delimiters_best`."""
    var utf8_normalize: UTF8NormalizeKernel
    """`sz_utf8_normalize_best`."""
    var utf8_find_denormalized: UTF8FindDenormalizedKernel
    """`sz_utf8_find_denormalized_best`."""
    var utf8_uncased_fold: UTF8UncasedFoldKernel
    """`sz_utf8_uncased_fold_best`."""
    var utf8_uncased_needle_init: UTF8UncasedNeedleInitKernel
    """`sz_utf8_uncased_needle_init_best`."""
    var utf8_uncased_search: UTF8UncasedSearchKernel
    """`sz_utf8_uncased_search_best`."""
    var utf8_find_cased: UTF8FindCasedKernel
    """`sz_utf8_find_cased_best`."""
    var utf8_uncased_order: OrderKernel
    """`sz_utf8_uncased_order_best`."""
    var strings_to_tape_workspace: TapeWorkspaceKernel
    """`sz_strings_to_tape_workspace_best`."""
    var strings_to_tape: ToTapeKernel
    """`sz_strings_to_tape_best`."""
    var strings_escape_workspace: EscapeWorkspaceKernel
    """`sz_strings_escape_workspace_best`."""
    var strings_escape: EscapeKernel
    """`sz_strings_escape_best`."""
    var strings_unescape_workspace: TapeWorkspaceKernel
    """`sz_strings_unescape_workspace_best`."""
    var strings_unescape: UnescapeKernel
    """`sz_strings_unescape_best`."""
    var strings_lookup_workspace: TapeWorkspaceKernel
    """`sz_strings_lookup_workspace_best`."""
    var strings_lookup: LookupKernel
    """`sz_strings_lookup_best`."""
    var strings_normalize_workspace: NormalizeWorkspaceKernel
    """`sz_strings_normalize_workspace_best`."""
    var strings_normalize: NormalizeKernel
    """`sz_strings_normalize_best`."""
    var strings_split: SplitKernel
    """`sz_strings_split_best`."""
    var strings_split_lines: SplitLinesKernel
    """`sz_strings_split_lines_best`."""
    var strings_to_rows: ToRowsKernel
    """`sz_strings_to_rows_best`."""
    var strings_join: JoinKernel
    """`sz_strings_join_best`."""
    var aes256_key_init: AES256KeyInitKernel
    """`sz_aes256_key_init_best`."""
    var aes256_ctr_xor: AES256CTRXorKernel
    """`sz_aes256_ctr_xor_best`."""
    var aes256_gcm_key_init: AES256KeyInitKernel
    """`sz_aes256_gcm_key_init_best`."""
    var aes256_gcm_encrypt: AES256GCMEncryptKernel
    """`sz_aes256_gcm_encrypt_best`."""
    var aes256_gcm_decrypt: AES256GCMDecryptKernel
    """`sz_aes256_gcm_decrypt_best`."""
    var aes256_gcm_encryptor_init: AES256GCMStateInitKernel
    """`sz_aes256_gcm_encryptor_init_best`."""
    var aes256_gcm_encryptor_associate: AES256GCMStateAssociateKernel
    """`sz_aes256_gcm_encryptor_associate_best`."""
    var aes256_gcm_encryptor_update: AES256GCMStateUpdateKernel
    """`sz_aes256_gcm_encryptor_update_best`."""
    var aes256_gcm_decryptor_init: AES256GCMStateInitKernel
    """`sz_aes256_gcm_decryptor_init_best`."""
    var aes256_gcm_decryptor_associate: AES256GCMStateAssociateKernel
    """`sz_aes256_gcm_decryptor_associate_best`."""
    var aes256_gcm_decryptor_update_unverified: AES256GCMStateUpdateKernel
    """`sz_aes256_gcm_decryptor_update_unverified_best`."""
    var aes256_gcm_encryptor_digest: AES256GCMEncryptorDigestKernel
    """`sz_aes256_gcm_encryptor_digest_best`."""
    var aes256_gcm_decryptor_verify: AES256GCMDecryptorVerifyKernel
    """`sz_aes256_gcm_decryptor_verify_best`."""
    var levenshtein_engine_init: LevenshteinInitKernel
    """`sz_levenshtein_engine_init`."""
    var levenshtein_engine_free: LevenshteinFreeKernel
    """`sz_levenshtein_engine_free`."""
    var levenshtein_distances_workspace: LevenshteinWorkspaceKernel
    """`sz_levenshtein_distances_workspace`."""
    var levenshtein_distances: LevenshteinDistancesKernel
    """`sz_levenshtein_distances`."""
    var ngrams_engine_init: NgramsInitKernel
    """`sz_ngrams_engine_init`."""
    var ngrams_engine_free: NgramsFreeKernel
    """`sz_ngrams_engine_free`."""
    var ngrams_overlaps_workspace: NgramsOverlapsWorkspaceKernel
    """`sz_ngrams_overlaps_workspace`."""
    var ngrams_overlaps: NgramsOverlapsKernel
    """`sz_ngrams_overlaps`."""
    var ngrams_sketches_workspace: NgramsSketchesWorkspaceKernel
    """`sz_ngrams_sketches_workspace`."""
    var ngrams_sketches: NgramsSketchesKernel
    """`sz_ngrams_sketches`."""
    var substrings_engine_init: SubstringsInitKernel
    """`sz_substrings_engine_init`."""
    var substrings_engine_free: SubstringsFreeKernel
    """`sz_substrings_engine_free`."""
    var substrings_workspace: SubstringsWorkspaceKernel
    """`sz_substrings_workspace`."""
    var substrings_contains: SubstringsContainsKernel
    """`sz_substrings_contains`."""
    var substrings_counts: SubstringsCountsKernel
    """`sz_substrings_counts`."""
    var substrings_find: SubstringsFindKernel
    """`sz_substrings_find`."""
    var substrings_replace: SubstringsReplaceKernel
    """`sz_substrings_replace`."""
    var substrings_bm25_scores: SubstringsBM25ScoresKernel
    """`sz_substrings_bm25_scores`."""
    var regex_engine_init: RegexInitKernel
    """`sz_regex_engine_init`."""
    var regex_engine_free: RegexFreeKernel
    """`sz_regex_engine_free`."""
    var regex_workspace: RegexWorkspaceKernel
    """`sz_regex_workspace`."""
    var regex_contains: RegexContainsKernel
    """`sz_regex_contains`."""
    var regex_counts: RegexCountsKernel
    """`sz_regex_counts`."""
    var regex_find: RegexFindKernel
    """`sz_regex_find`."""
    var regex_replace: RegexReplaceKernel
    """`sz_regex_replace`."""
    var regex_extract: RegexExtractKernel
    """`sz_regex_extract`."""
    var subdocuments_engine_init: SubdocumentsInitKernel
    """`sz_subdocuments_engine_init`."""
    var subdocuments_engine_free: SubdocumentsFreeKernel
    """`sz_subdocuments_engine_free`."""
    var subdocuments_workspace: SubdocumentsWorkspaceKernel
    """`sz_subdocuments_workspace`."""
    var subdocuments_contains: SubdocumentsContainsKernel
    """`sz_subdocuments_contains`."""
    var subdocuments_counts: SubdocumentsCountsKernel
    """`sz_subdocuments_counts`."""
    var subdocuments_find: SubdocumentsFindKernel
    """`sz_subdocuments_find`."""

    def __init__(out self, ref handle: OwnedDLHandle) raises Error:
        """Resolves every entry point.

        Args:
            handle: The open library.

        Raises:
            `SYMBOL_MISSING` for the first one missing.
        """
        self.version_major = _resolve[VersionPart](handle, "sz_version_major")
        self.version_minor = _resolve[VersionPart](handle, "sz_version_minor")
        self.version_patch = _resolve[VersionPart](handle, "sz_version_patch")
        self.status_name = _resolve[StatusName](handle, "sz_status_name")
        self.capabilities_name = _resolve[CapabilitiesName](handle, "sz_capabilities_name")
        self.capabilities_detected_cpu = _resolve[HostCapabilities](handle, "sz_capabilities_detected_cpu")
        self.capabilities_compiled_cpu = _resolve[HostCapabilities](handle, "sz_capabilities_compiled_cpu")
        self.capabilities_enabled_cpu = _resolve[HostCapabilities](handle, "sz_capabilities_enabled_cpu")
        self.count_devices_cuda = _resolve[CountDevices](handle, "sz_count_devices_cuda")
        self.capabilities_detected_cuda = _resolve[DeviceCapabilities](handle, "sz_capabilities_detected_cuda")
        self.capabilities_compiled_cuda = _resolve[DeviceCapabilities](handle, "sz_capabilities_compiled_cuda")
        self.capabilities_enabled_cuda = _resolve[DeviceCapabilities](handle, "sz_capabilities_enabled_cuda")
        self.stream_init_cuda = _resolve[StreamInit](handle, "sz_stream_init_cuda")
        self.stream_adopt_cuda = _resolve[StreamAdopt](handle, "sz_stream_adopt_cuda")
        self.stream_free_cuda = _resolve[StreamFree](handle, "sz_stream_free_cuda")
        self.count_devices_rocm = _resolve[CountDevices](handle, "sz_count_devices_rocm")
        self.capabilities_detected_rocm = _resolve[DeviceCapabilities](handle, "sz_capabilities_detected_rocm")
        self.capabilities_compiled_rocm = _resolve[DeviceCapabilities](handle, "sz_capabilities_compiled_rocm")
        self.capabilities_enabled_rocm = _resolve[DeviceCapabilities](handle, "sz_capabilities_enabled_rocm")
        self.stream_init_rocm = _resolve[StreamInit](handle, "sz_stream_init_rocm")
        self.stream_adopt_rocm = _resolve[StreamAdopt](handle, "sz_stream_adopt_rocm")
        self.stream_free_rocm = _resolve[StreamFree](handle, "sz_stream_free_rocm")
        self.count_devices_metal = _resolve[CountDevices](handle, "sz_count_devices_metal")
        self.capabilities_detected_metal = _resolve[DeviceCapabilities](handle, "sz_capabilities_detected_metal")
        self.capabilities_compiled_metal = _resolve[DeviceCapabilities](handle, "sz_capabilities_compiled_metal")
        self.capabilities_enabled_metal = _resolve[DeviceCapabilities](handle, "sz_capabilities_enabled_metal")
        self.stream_init_metal = _resolve[StreamInit](handle, "sz_stream_init_metal")
        self.stream_adopt_metal = _resolve[StreamAdopt](handle, "sz_stream_adopt_metal")
        self.stream_free_metal = _resolve[StreamFree](handle, "sz_stream_free_metal")
        self.stream_synchronize = _resolve[StreamSynchronize](handle, "sz_stream_synchronize_best")
        self.configure_thread = _resolve[ConfigureThread](handle, "sz_configure_thread_cpu")
        self.allocator_init_device = _resolve[AllocatorInit](handle, "sz_allocator_init_device_best")
        self.allocator_init_pinned = _resolve[AllocatorInit](handle, "sz_allocator_init_pinned_best")
        self.allocator_init_unified = _resolve[AllocatorInit](handle, "sz_allocator_init_unified_best")
        self.memory_copy = _resolve[MemoryCopy](handle, "sz_memory_copy_best")
        self.find_byte = _resolve[FindByteKernel](handle, "sz_find_byte_best")
        self.rfind_byte = _resolve[FindByteKernel](handle, "sz_rfind_byte_best")
        self.find = _resolve[FindKernel](handle, "sz_find_best")
        self.rfind = _resolve[FindKernel](handle, "sz_rfind_best")
        self.find_byteset = _resolve[FindBytesetKernel](handle, "sz_find_byteset_best")
        self.rfind_byteset = _resolve[FindBytesetKernel](handle, "sz_rfind_byteset_best")
        self.find_strings = _resolve[FindStringsKernel](handle, "sz_find_strings_best")
        self.equal = _resolve[EqualKernel](handle, "sz_equal_best")
        self.order = _resolve[OrderKernel](handle, "sz_order_best")
        self.bytesum = _resolve[BytesumKernel](handle, "sz_bytesum_best")
        self.hash = _resolve[HashKernel](handle, "sz_hash_best")
        self.hash_strings = _resolve[HashStringsKernel](handle, "sz_hash_strings_best")
        self.hash_multiseed = _resolve[HashMultiseedKernel](handle, "sz_hash_multiseed_best")
        self.fill_random = _resolve[FillRandomKernel](handle, "sz_fill_random_best")
        self.hash_state_init = _resolve[HashStateInitKernel](handle, "sz_hash_state_init_best")
        self.hash_state_update = _resolve[StateUpdateKernel](handle, "sz_hash_state_update_best")
        self.hash_state_digest = _resolve[StateDigestKernel](handle, "sz_hash_state_digest_best")
        self.sha256_state_init = _resolve[SHA256StateInitKernel](handle, "sz_sha256_state_init_best")
        self.sha256_state_update = _resolve[StateUpdateKernel](handle, "sz_sha256_state_update_best")
        self.sha256_state_digest = _resolve[StateDigestKernel](handle, "sz_sha256_state_digest_best")
        self.sha256_multistate_update = _resolve[SHA256MultistateUpdateKernel](
            handle, "sz_sha256_multistate_update_best"
        )
        self.sha256_multistate_digest = _resolve[SHA256MultistateDigestKernel](
            handle, "sz_sha256_multistate_digest_best"
        )
        self.utf8_count = _resolve[UTF8CountKernel](handle, "sz_utf8_count_best")
        self.utf8_count_strings = _resolve[UTF8CountStringsKernel](handle, "sz_utf8_count_strings_best")
        self.utf8_seek = _resolve[UTF8SeekKernel](handle, "sz_utf8_seek_best")
        self.utf8_decode = _resolve[UTF8DecodeKernel](handle, "sz_utf8_decode_best")
        self.sort_order = _resolve[SortOrderKernel](handle, "sz_sort_order_best")
        self.sort_uncased_order = _resolve[SortOrderKernel](handle, "sz_sort_uncased_order_best")
        self.intersect = _resolve[IntersectKernel](handle, "sz_intersect_best")
        self.utf8_graphemes = _resolve[UTF8GraphemesKernel](handle, "sz_utf8_graphemes_best")
        self.utf8_wordbreaks = _resolve[UTF8WordbreaksKernel](handle, "sz_utf8_wordbreaks_best")
        self.utf8_sentences = _resolve[UTF8SentencesKernel](handle, "sz_utf8_sentences_best")
        self.utf8_linebreaks = _resolve[UTF8LinebreaksKernel](handle, "sz_utf8_linebreaks_best")
        self.utf8_newlines = _resolve[UTF8TokensKernel](handle, "sz_utf8_newlines_best")
        self.utf8_whitespaces = _resolve[UTF8TokensKernel](handle, "sz_utf8_whitespaces_best")
        self.utf8_delimiters = _resolve[UTF8TokensKernel](handle, "sz_utf8_delimiters_best")
        self.utf8_normalize = _resolve[UTF8NormalizeKernel](handle, "sz_utf8_normalize_best")
        self.utf8_find_denormalized = _resolve[UTF8FindDenormalizedKernel](handle, "sz_utf8_find_denormalized_best")
        self.utf8_uncased_fold = _resolve[UTF8UncasedFoldKernel](handle, "sz_utf8_uncased_fold_best")
        self.utf8_uncased_needle_init = _resolve[UTF8UncasedNeedleInitKernel](
            handle, "sz_utf8_uncased_needle_init_best"
        )
        self.utf8_uncased_search = _resolve[UTF8UncasedSearchKernel](handle, "sz_utf8_uncased_search_best")
        self.utf8_find_cased = _resolve[UTF8FindCasedKernel](handle, "sz_utf8_find_cased_best")
        self.utf8_uncased_order = _resolve[OrderKernel](handle, "sz_utf8_uncased_order_best")
        self.strings_to_tape_workspace = _resolve[TapeWorkspaceKernel](handle, "sz_strings_to_tape_workspace_best")
        self.strings_to_tape = _resolve[ToTapeKernel](handle, "sz_strings_to_tape_best")
        self.strings_escape_workspace = _resolve[EscapeWorkspaceKernel](handle, "sz_strings_escape_workspace_best")
        self.strings_escape = _resolve[EscapeKernel](handle, "sz_strings_escape_best")
        self.strings_unescape_workspace = _resolve[TapeWorkspaceKernel](handle, "sz_strings_unescape_workspace_best")
        self.strings_unescape = _resolve[UnescapeKernel](handle, "sz_strings_unescape_best")
        self.strings_lookup_workspace = _resolve[TapeWorkspaceKernel](handle, "sz_strings_lookup_workspace_best")
        self.strings_lookup = _resolve[LookupKernel](handle, "sz_strings_lookup_best")
        self.strings_normalize_workspace = _resolve[NormalizeWorkspaceKernel](
            handle, "sz_strings_normalize_workspace_best"
        )
        self.strings_normalize = _resolve[NormalizeKernel](handle, "sz_strings_normalize_best")
        self.strings_split = _resolve[SplitKernel](handle, "sz_strings_split_best")
        self.strings_split_lines = _resolve[SplitLinesKernel](handle, "sz_strings_split_lines_best")
        self.strings_to_rows = _resolve[ToRowsKernel](handle, "sz_strings_to_rows_best")
        self.strings_join = _resolve[JoinKernel](handle, "sz_strings_join_best")
        self.aes256_key_init = _resolve[AES256KeyInitKernel](handle, "sz_aes256_key_init_best")
        self.aes256_ctr_xor = _resolve[AES256CTRXorKernel](handle, "sz_aes256_ctr_xor_best")
        self.aes256_gcm_key_init = _resolve[AES256KeyInitKernel](handle, "sz_aes256_gcm_key_init_best")
        self.aes256_gcm_encrypt = _resolve[AES256GCMEncryptKernel](handle, "sz_aes256_gcm_encrypt_best")
        self.aes256_gcm_decrypt = _resolve[AES256GCMDecryptKernel](handle, "sz_aes256_gcm_decrypt_best")
        self.aes256_gcm_encryptor_init = _resolve[AES256GCMStateInitKernel](handle, "sz_aes256_gcm_encryptor_init_best")
        self.aes256_gcm_encryptor_associate = _resolve[AES256GCMStateAssociateKernel](
            handle, "sz_aes256_gcm_encryptor_associate_best"
        )
        self.aes256_gcm_encryptor_update = _resolve[AES256GCMStateUpdateKernel](
            handle, "sz_aes256_gcm_encryptor_update_best"
        )
        self.aes256_gcm_decryptor_init = _resolve[AES256GCMStateInitKernel](handle, "sz_aes256_gcm_decryptor_init_best")
        self.aes256_gcm_decryptor_associate = _resolve[AES256GCMStateAssociateKernel](
            handle, "sz_aes256_gcm_decryptor_associate_best"
        )
        self.aes256_gcm_decryptor_update_unverified = _resolve[AES256GCMStateUpdateKernel](
            handle, "sz_aes256_gcm_decryptor_update_unverified_best"
        )
        self.aes256_gcm_encryptor_digest = _resolve[AES256GCMEncryptorDigestKernel](
            handle, "sz_aes256_gcm_encryptor_digest_best"
        )
        self.aes256_gcm_decryptor_verify = _resolve[AES256GCMDecryptorVerifyKernel](
            handle, "sz_aes256_gcm_decryptor_verify_best"
        )
        self.levenshtein_engine_init = _resolve[LevenshteinInitKernel](handle, "sz_levenshtein_engine_init")
        self.levenshtein_engine_free = _resolve[LevenshteinFreeKernel](handle, "sz_levenshtein_engine_free")
        self.levenshtein_distances_workspace = _resolve[LevenshteinWorkspaceKernel](
            handle, "sz_levenshtein_distances_workspace"
        )
        self.levenshtein_distances = _resolve[LevenshteinDistancesKernel](handle, "sz_levenshtein_distances")
        self.ngrams_engine_init = _resolve[NgramsInitKernel](handle, "sz_ngrams_engine_init")
        self.ngrams_engine_free = _resolve[NgramsFreeKernel](handle, "sz_ngrams_engine_free")
        self.ngrams_overlaps_workspace = _resolve[NgramsOverlapsWorkspaceKernel](handle, "sz_ngrams_overlaps_workspace")
        self.ngrams_overlaps = _resolve[NgramsOverlapsKernel](handle, "sz_ngrams_overlaps")
        self.ngrams_sketches_workspace = _resolve[NgramsSketchesWorkspaceKernel](handle, "sz_ngrams_sketches_workspace")
        self.ngrams_sketches = _resolve[NgramsSketchesKernel](handle, "sz_ngrams_sketches")
        self.substrings_engine_init = _resolve[SubstringsInitKernel](handle, "sz_substrings_engine_init")
        self.substrings_engine_free = _resolve[SubstringsFreeKernel](handle, "sz_substrings_engine_free")
        self.substrings_workspace = _resolve[SubstringsWorkspaceKernel](handle, "sz_substrings_workspace")
        self.substrings_contains = _resolve[SubstringsContainsKernel](handle, "sz_substrings_contains")
        self.substrings_counts = _resolve[SubstringsCountsKernel](handle, "sz_substrings_counts")
        self.substrings_find = _resolve[SubstringsFindKernel](handle, "sz_substrings_find")
        self.substrings_replace = _resolve[SubstringsReplaceKernel](handle, "sz_substrings_replace")
        self.substrings_bm25_scores = _resolve[SubstringsBM25ScoresKernel](handle, "sz_substrings_bm25_scores")
        self.regex_engine_init = _resolve[RegexInitKernel](handle, "sz_regex_engine_init")
        self.regex_engine_free = _resolve[RegexFreeKernel](handle, "sz_regex_engine_free")
        self.regex_workspace = _resolve[RegexWorkspaceKernel](handle, "sz_regex_workspace")
        self.regex_contains = _resolve[RegexContainsKernel](handle, "sz_regex_contains")
        self.regex_counts = _resolve[RegexCountsKernel](handle, "sz_regex_counts")
        self.regex_find = _resolve[RegexFindKernel](handle, "sz_regex_find")
        self.regex_replace = _resolve[RegexReplaceKernel](handle, "sz_regex_replace")
        self.regex_extract = _resolve[RegexExtractKernel](handle, "sz_regex_extract")
        self.subdocuments_engine_init = _resolve[SubdocumentsInitKernel](handle, "sz_subdocuments_engine_init")
        self.subdocuments_engine_free = _resolve[SubdocumentsFreeKernel](handle, "sz_subdocuments_engine_free")
        self.subdocuments_workspace = _resolve[SubdocumentsWorkspaceKernel](handle, "sz_subdocuments_workspace")
        self.subdocuments_contains = _resolve[SubdocumentsContainsKernel](handle, "sz_subdocuments_contains")
        self.subdocuments_counts = _resolve[SubdocumentsCountsKernel](handle, "sz_subdocuments_counts")
        self.subdocuments_find = _resolve[SubdocumentsFindKernel](handle, "sz_subdocuments_find")


struct _Loaded(Movable):
    """The handle and its symbols, kept together so neither outlives the other."""

    var handle: OwnedDLHandle
    var symbols: Symbols

    def __init__(out self) raises Error:
        try:
            # Stays mapped, as pending GPU work may run its code after the last handle is gone.
            self.handle = OwnedDLHandle(String(LIBRARY_FILE), default_rtld | RTLD.NODELETE)
        except:
            raise Error(Status.LIBRARY_MISSING, LIBRARY_FILE)
        if _resolve[VersionPart](self.handle, "sz_version_major")() != BINDING_MAJOR:
            raise Error(Status.VERSION_MISMATCH, "sz_version_major")
        self.symbols = Symbols(self.handle)


struct Library(ImplicitlyCopyable):
    """A reference to the loaded library, cheap to copy and shared by every stream."""

    var _shared: ArcPointer[_Loaded]

    def __init__(out self) raises Error:
        """Opens the library and resolves it.

        Raises:
            `LIBRARY_MISSING` when nothing is on the loader's path, `VERSION_MISMATCH` when what loaded is of
            another major version, or `SYMBOL_MISSING` when it lacks an entry point.
        """
        self._shared = ArcPointer(_Loaded())

    @inline(.always)
    def symbols(self) -> ref[origin_of(self._shared[].symbols)] Symbols:
        """The resolved entry points.

        Returns:
            A reference valid while this library is held.
        """
        return self._shared[].symbols

    def version(self) -> Tuple[Int, Int, Int]:
        """The version of the loaded library. Calls `sz_version_major` and its twins.

        Returns:
            Its major, minor and patch parts.
        """
        ref symbols = self.symbols()
        return (Int(symbols.version_major()), Int(symbols.version_minor()), Int(symbols.version_patch()))

    def status_name(self, status: Status) -> String:
        """C's spelling of a status. Calls `sz_status_name`.

        Args:
            status: The status.

        Returns:
            The name.
        """
        return String(unsafe_from_utf8_ptr=self.symbols().status_name(status.code).unsafe_bitcast[UInt8]())

    def capabilities_name(self, capabilities: Capabilities) -> String:
        """C's spelling of every capability in a mask. Calls `sz_capabilities_name`.

        Args:
            capabilities: The mask.

        Returns:
            The names, separated by commas.
        """
        var buffer = List[UInt8](length=1024, fill=0)
        var length = self.symbols().capabilities_name(
            capabilities, buffer.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), len(buffer)
        )
        buffer.shrink(length)
        return String(unsafe_from_utf8=buffer)

    def device_count[vendor: Capabilities](self) raises Error -> Int:
        """How many GPUs of a vendor answer, zero without its runtime. Calls `sz_count_devices_*`.

        Parameters:
            vendor: `Capabilities.CUDA`, `ROCM` or `METAL`.

        Returns:
            The count.
        """
        ref symbols = self.symbols()
        var count = Int(0)
        var code: c_int
        comptime if vendor == Capabilities.CUDA:
            code = symbols.count_devices_cuda(_slot(count))
        elif vendor == Capabilities.ROCM:
            code = symbols.count_devices_rocm(_slot(count))
        else:
            comptime assert vendor == Capabilities.METAL, "only GPUs are counted"
            code = symbols.count_devices_metal(_slot(count))
        if Status(code) != Status.MISSING_GPU:
            _check(code, "sz_count_devices_*")
        return count

    def capabilities_detected[vendor: Capabilities](self, ordinal: Int = 0) raises Error -> Capabilities:
        """The capabilities of a device, whether or not this build has kernels for them. Calls `sz_capabilities_detected_*`.

        Parameters:
            vendor: `Capabilities.CPUS`, `CUDA`, `ROCM` or `METAL`.

        Args:
            ordinal: The device, as its vendor numbers them; zero on the CPU.

        Returns:
            The mask.
        """
        ref symbols = self.symbols()
        var capabilities = Capabilities(0)
        comptime if vendor == Capabilities.CPUS:
            _check(symbols.capabilities_detected_cpu(_slot(capabilities)), "sz_capabilities_detected_cpu")
        elif vendor == Capabilities.CUDA:
            _check(symbols.capabilities_detected_cuda(ordinal, _slot(capabilities)), "sz_capabilities_detected_cuda")
        elif vendor == Capabilities.ROCM:
            _check(symbols.capabilities_detected_rocm(ordinal, _slot(capabilities)), "sz_capabilities_detected_rocm")
        else:
            comptime assert vendor == Capabilities.METAL, "the vendor is one of the four"
            _check(symbols.capabilities_detected_metal(ordinal, _slot(capabilities)), "sz_capabilities_detected_metal")
        return capabilities

    def capabilities_compiled[vendor: Capabilities](self, ordinal: Int = 0) raises Error -> Capabilities:
        """The capabilities this build has kernels for. Calls `sz_capabilities_compiled_*`.

        Parameters:
            vendor: `Capabilities.CPUS`, `CUDA`, `ROCM` or `METAL`.

        Args:
            ordinal: The device, as its vendor numbers them; zero on the CPU.

        Returns:
            The mask.
        """
        ref symbols = self.symbols()
        var capabilities = Capabilities(0)
        comptime if vendor == Capabilities.CPUS:
            _check(symbols.capabilities_compiled_cpu(_slot(capabilities)), "sz_capabilities_compiled_cpu")
        elif vendor == Capabilities.CUDA:
            _check(symbols.capabilities_compiled_cuda(ordinal, _slot(capabilities)), "sz_capabilities_compiled_cuda")
        elif vendor == Capabilities.ROCM:
            _check(symbols.capabilities_compiled_rocm(ordinal, _slot(capabilities)), "sz_capabilities_compiled_rocm")
        else:
            comptime assert vendor == Capabilities.METAL, "the vendor is one of the four"
            _check(symbols.capabilities_compiled_metal(ordinal, _slot(capabilities)), "sz_capabilities_compiled_metal")
        return capabilities

    def capabilities_enabled[vendor: Capabilities](self, ordinal: Int = 0) raises Error -> Capabilities:
        """The capabilities both the device and this build have. Calls `sz_capabilities_enabled_*`.

        Parameters:
            vendor: `Capabilities.CPUS`, `CUDA`, `ROCM` or `METAL`.

        Args:
            ordinal: The device, as its vendor numbers them; zero on the CPU.

        Returns:
            The mask.
        """
        ref symbols = self.symbols()
        var capabilities = Capabilities(0)
        comptime if vendor == Capabilities.CPUS:
            _check(symbols.capabilities_enabled_cpu(_slot(capabilities)), "sz_capabilities_enabled_cpu")
        elif vendor == Capabilities.CUDA:
            _check(symbols.capabilities_enabled_cuda(ordinal, _slot(capabilities)), "sz_capabilities_enabled_cuda")
        elif vendor == Capabilities.ROCM:
            _check(symbols.capabilities_enabled_rocm(ordinal, _slot(capabilities)), "sz_capabilities_enabled_rocm")
        else:
            comptime assert vendor == Capabilities.METAL, "the vendor is one of the four"
            _check(symbols.capabilities_enabled_metal(ordinal, _slot(capabilities)), "sz_capabilities_enabled_metal")
        return capabilities
