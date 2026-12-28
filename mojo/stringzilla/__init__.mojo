"""StringZilla for Mojo: search, hashing, Unicode, encryption and pattern matching over strings.

Every verb takes its stream after its operands: a `CPUStream` finishes before returning, a GPU stream queues.

File: mojo/stringzilla/__init__.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from stringzilla.cipher import (
    AES256CTRKey,
    AES256GCMDecryptor,
    AES256GCMEncryptor,
    AES256GCMKey,
    AES256Nonce,
    AES256Secret,
    AES256Tag,
)
from stringzilla.compare import equal, order
from stringzilla.devices import (
    Allocator,
    CPUStream,
    CUDADeviceAllocator,
    CUDAPinnedAllocator,
    CUDAStream,
    CUDAUnifiedAllocator,
    HeapAllocator,
    HIPDeviceAllocator,
    HIPPinnedAllocator,
    HIPStream,
    HIPUnifiedAllocator,
    MetalDeviceAllocator,
    MetalPinnedAllocator,
    MetalStream,
    MetalUnifiedAllocator,
    Stream,
    Strings,
    Vector,
    copy,
)
from stringzilla.find import find, find_first_of, find_last_of, rfind, split
from stringzilla.hash import (
    Hasher,
    SHA256,
    SHA256Digest,
    bytesum,
    fill_random,
    hash,
    hash_multiseed,
    hashes,
    sha256_multistate_digest,
    sha256_multistate_update,
)
from stringzilla.intersect import intersect
from stringzilla.levenshtein import LevenshteinEngine, LevenshteinSymbol
from stringzilla.library import Library
from stringzilla.ngrams import NgramsEngine
from stringzilla.regex import RegexEngine
from stringzilla.sort import SortDirection, argsort, argsort_utf8_uncased
from stringzilla.strings import (
    EscapeKind,
    SplitKind,
    escape,
    escape_workspace,
    gather,
    gather_workspace,
    join,
    lookup,
    lookup_workspace,
    normalize,
    normalize_workspace,
    split_into,
    split_lines,
    to_rows,
    unescape,
    unescape_workspace,
)
from stringzilla.subdocuments import SubdocumentsEngine, SubdocumentsFormat, SubdocumentsOptions
from stringzilla.substrings import (
    SUBSTRINGS_HOT_STATES_AUTO,
    SubstringsBM25,
    SubstringsEngine,
    SubstringsOverlapPolicy,
)
from stringzilla.types import (
    Byteset,
    Capabilities,
    CaseSensitivity,
    Error,
    Match,
    Ordering,
    Status,
    StringView,
    StringsGet,
    StringsLayout,
    StringsSpan,
    StringsView,
    Workspace,
    WorkspaceShape,
)
from stringzilla.utf8_graphemes import utf8_graphemes
from stringzilla.utf8_linebreaks import utf8_linebreaks
from stringzilla.utf8_normalize import NormalForm, utf8_find_denormalized, utf8_normalize
from stringzilla.utf8_runes import utf8_count, utf8_decode, utf8_seek
from stringzilla.utf8_sentences import utf8_sentences
from stringzilla.utf8_tokens import utf8_delimiters, utf8_newlines, utf8_whitespaces
from stringzilla.utf8_uncased import (
    SizedMatch,
    UTF8UncasedNeedle,
    utf8_find_cased,
    utf8_uncased_order,
    utf8_uncased_search,
)
from stringzilla.utf8_uncased_fold import utf8_uncased_fold
from stringzilla.utf8_wordbreaks import utf8_wordbreaks
