"""Unicode normalization of UTF-8 text.

File: mojo/stringzilla/utf8_normalize.mojo
Author: Ash Vardanian
Date: December 28, 2026
"""

from std.ffi import c_int

from stringzilla.devices import Stream
from stringzilla.types import (
    Capabilities,
    Error,
    Input,
    Output,
    Size,
    StreamHandle,
    StringView,
    _check,
    _output,
    _require,
    _slot,
)


@fieldwise_init
struct NormalForm(Equatable, ImplicitlyCopyable, TrivialRegisterPassable):
    """A Unicode normalization form: `sz_normal_form_t`."""

    var code: c_int
    """The `sz_normal_form_t` value."""
    comptime NFD = Self(0)
    """Canonical decomposition."""
    comptime NFC = Self(1)
    """Canonical decomposition, then composition."""
    comptime NFKD = Self(2)
    """Compatibility decomposition."""
    comptime NFKC = Self(3)
    """Compatibility decomposition, then composition."""
    comptime NFKC_CASEFOLD = Self(4)
    """NFKC with case folded and default ignorables dropped."""

    def growth(self) -> Int:
        """The most bytes one byte may become, as `sz_utf8_normalize_target_capacity` counts them.

        Returns:
            The factor.
        """
        return 3 if self.code < 2 else 11


comptime UTF8NormalizeKernel = def(
    Input, Size, NormalForm, Output, Pointer[Size, MutAnyOrigin], Capabilities, StreamHandle
) thin abi("C") -> c_int
"""The source, its length, the form, the target, and the bytes written."""

comptime UTF8FindDenormalizedKernel = def(
    Input, Size, NormalForm, Pointer[Int, MutAnyOrigin], Capabilities, StreamHandle
) thin abi("C") -> c_int
"""The source, its length, the form, and the address of the first violation or zero."""


def utf8_normalize(
    text: StringView[_], form: NormalForm, target: Span[mut=True, UInt8, _], mut written: Int, stream: Stream[_]
) raises Error:
    """Brings a text into a normalization form, passing ill-formed bytes through. Calls `sz_utf8_normalize_best`.

    Args:
        text: The text.
        form: The form.
        target: Room for `len(text) * form.growth()` bytes.
        written: How many of them the text took, in memory the device reaches.
        stream: Where to compute.

    Raises:
        `UNEXPECTED_DIMENSIONS` for a target that the worst case would overrun.
    """
    _require(len(target) // form.growth() >= len(text), "sz_utf8_normalize")
    _check(
        stream.library()
        .symbols()
        .utf8_normalize(
            text._input(),
            len(text),
            form,
            _output(target),
            _slot(written),
            stream.capabilities(),
            stream.handle(),
        ),
        "sz_utf8_normalize",
    )


def utf8_find_denormalized(text: StringView[_], form: NormalForm, stream: Stream[_]) raises Error -> Optional[Int]:
    """Finds where a text stops following a normalization form. Calls `sz_utf8_find_denormalized_best`.

    Args:
        text: The text.
        form: The form.
        stream: Where to compute.

    Returns:
        The offset in bytes of the first codepoint breaking the form, or none when the text is already in the form.
    """
    var found = Int(0)
    _check(
        stream.library()
        .symbols()
        .utf8_find_denormalized(text._input(), len(text), form, _slot(found), stream.capabilities(), stream.handle()),
        "sz_utf8_find_denormalized",
    )
    if found == 0:
        return None
    return found - Int(text._start)
