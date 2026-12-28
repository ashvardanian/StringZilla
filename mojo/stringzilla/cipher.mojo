"""AES-256 in counter and Galois/counter modes.

File: mojo/stringzilla/cipher.mojo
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
    _input,
    _input_slot,
    _output,
    _output_slot,
    _require,
)

# region Signatures

comptime AES256Secret = Array[UInt8, 32]
"""The bytes of a key."""

comptime AES256Nonce = Array[UInt8, 12]
"""The bytes that must never repeat under one key."""

comptime AES256Tag = Array[UInt8, 16]
"""The bytes that prove a ciphertext and its associated data."""

comptime AES256KeyInitKernel = def(Output, Input, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The key, and its secret."""

comptime AES256CTRXorKernel = def(Input, Input, UInt64, Input, Size, Output, Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""The key, the nonce, the offset into the keystream, the text with its length, and the target."""

comptime AES256GCMEncryptKernel = def(
    Input, Input, Input, Size, Input, Size, Output, Output, Capabilities, StreamHandle
) thin abi("C") -> c_int
"""The key, the nonce, the associated data and the text with their lengths, the target, and the tag."""

comptime AES256GCMDecryptKernel = def(
    Input, Input, Input, Size, Input, Size, Output, Input, Capabilities, StreamHandle
) thin abi("C") -> c_int
"""`AES256GCMEncryptKernel` with a tag to verify."""

comptime AES256GCMStateInitKernel = def(Output, Input, Input, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The state, the key, and the nonce."""

comptime AES256GCMStateAssociateKernel = def(Output, Input, Size, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The state, and associated data with its length."""

comptime AES256GCMStateUpdateKernel = def(Output, Input, Size, Output, Capabilities, StreamHandle) thin abi(
    "C"
) -> c_int
"""The state, the text with its length, and the target."""

comptime AES256GCMEncryptorDigestKernel = def(Output, Output, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The state, and the tag."""

comptime AES256GCMDecryptorVerifyKernel = def(Input, Input, Capabilities, StreamHandle) thin abi("C") -> c_int
"""The state, and the tag to verify."""


# endregion Signatures


def _wipe[count: Int, //](mut words: Array[UInt64, count]):
    for index in range(count):
        Pointer(to=words[index]).unsafe_store[volatile=True](0)


struct AES256CTRKey(Movable):
    """An AES-256 key expanded for counter mode, which hides text but does not prove it: `sz_aes256_key_t`."""

    var _words: Array[UInt64, 30]

    def __init__(out self, secret: AES256Secret, stream: Stream[_]) raises Error:
        """Expands a key. Calls `sz_aes256_key_init_best`.

        Args:
            secret: Its bytes.
            stream: Where to compute.
        """
        self._words = Array[UInt64, 30](fill=0)
        _check(
            stream.library()
            .symbols()
            .aes256_key_init(_output_slot(self._words), _input_slot(secret), stream.capabilities(), stream.handle()),
            "sz_aes256_key_init",
        )

    def __deinit__(deinit self):
        """Overwrites the key, by stores no optimizer drops."""
        _wipe(self._words)

    def xor_into(
        self,
        nonce: AES256Nonce,
        byte_offset: UInt64,
        text: StringView[_],
        output: Span[mut=True, UInt8, _],
        stream: Stream[_],
    ) raises Error:
        """Encrypts or decrypts, as either undoes the other. Calls `sz_aes256_ctr_xor_best`.

        Args:
            nonce: Twelve bytes, never repeated under one key.
            byte_offset: Where the text starts in the whole message.
            text: The bytes to read.
            output: As many bytes, not overlapping them.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the text and the output differ in length.
        """
        _require(len(text) == len(output), "sz_aes256_ctr_xor")
        _check(
            stream.library()
            .symbols()
            .aes256_ctr_xor(
                _input_slot(self._words),
                _input_slot(nonce),
                byte_offset,
                text._input(),
                len(text),
                _output(output),
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_aes256_ctr_xor",
        )

    def xor_in_place(
        self, nonce: AES256Nonce, byte_offset: UInt64, text: Span[mut=True, UInt8, _], stream: Stream[_]
    ) raises Error:
        """Encrypts or decrypts in place, as either undoes the other. Calls `sz_aes256_ctr_xor_best`.

        Args:
            nonce: Twelve bytes, never repeated under one key.
            byte_offset: Where the text starts in the whole message.
            text: The bytes to replace.
            stream: Where to compute.
        """
        _check(
            stream.library()
            .symbols()
            .aes256_ctr_xor(
                _input_slot(self._words),
                _input_slot(nonce),
                byte_offset,
                _input(text),
                len(text),
                _output(text),
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_aes256_ctr_xor",
        )


struct AES256GCMKey(Movable):
    """An AES-256 key expanded for Galois/counter mode, which hides text and proves it: `sz_aes256_gcm_key_t`."""

    var _words: Array[UInt64, 46]

    def __init__(out self, secret: AES256Secret, stream: Stream[_]) raises Error:
        """Expands a key. Calls `sz_aes256_gcm_key_init_best`.

        Args:
            secret: Its bytes.
            stream: Where to compute.
        """
        self._words = Array[UInt64, 46](fill=0)
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_key_init(
                _output_slot(self._words), _input_slot(secret), stream.capabilities(), stream.handle()
            ),
            "sz_aes256_gcm_key_init",
        )

    def __deinit__(deinit self):
        """Overwrites the key, by stores no optimizer drops."""
        _wipe(self._words)

    def encrypt_into(
        self,
        nonce: AES256Nonce,
        associated: StringView[_],
        text: StringView[_],
        output: Span[mut=True, UInt8, _],
        stream: Stream[_],
    ) raises Error -> AES256Tag:
        """Encrypts a message. Calls `sz_aes256_gcm_encrypt_best`.

        Args:
            nonce: Twelve bytes, never repeated under one key.
            associated: Bytes the tag proves but nothing hides.
            text: The bytes to read.
            output: As many bytes, not overlapping them.
            stream: Where to compute.

        Returns:
            The tag that proves the ciphertext and the associated bytes.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the text and the output differ in length.
        """
        _require(len(text) == len(output), "sz_aes256_gcm_encrypt")
        var tag = AES256Tag(fill=0)
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_encrypt(
                _input_slot(self._words),
                _input_slot(nonce),
                associated._input(),
                len(associated),
                text._input(),
                len(text),
                _output(output),
                _output_slot(tag),
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_aes256_gcm_encrypt",
        )
        return tag^

    def encrypt_in_place(
        self, nonce: AES256Nonce, associated: StringView[_], text: Span[mut=True, UInt8, _], stream: Stream[_]
    ) raises Error -> AES256Tag:
        """Encrypts a message in place. Calls `sz_aes256_gcm_encrypt_best`.

        Args:
            nonce: Twelve bytes, never repeated under one key.
            associated: Bytes the tag proves but nothing hides.
            text: The bytes to replace.
            stream: Where to compute.

        Returns:
            The tag that proves the ciphertext and the associated bytes.
        """
        var tag = AES256Tag(fill=0)
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_encrypt(
                _input_slot(self._words),
                _input_slot(nonce),
                associated._input(),
                len(associated),
                _input(text),
                len(text),
                _output(text),
                _output_slot(tag),
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_aes256_gcm_encrypt",
        )
        return tag^

    def decrypt_into(
        self,
        nonce: AES256Nonce,
        associated: StringView[_],
        text: StringView[_],
        output: Span[mut=True, UInt8, _],
        tag: AES256Tag,
        stream: Stream[_],
    ) raises Error:
        """Verifies and decrypts a message. Calls `sz_aes256_gcm_decrypt_best`.

        Args:
            nonce: The bytes it was encrypted under.
            associated: The bytes it was encrypted with.
            text: The bytes to read.
            output: As many bytes, not overlapping them.
            tag: What encrypting returned.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the text and the output differ in length, or `AUTHENTICATION_FAILED` for a tag that proves something else, leaving zeros.
        """
        _require(len(text) == len(output), "sz_aes256_gcm_decrypt")
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_decrypt(
                _input_slot(self._words),
                _input_slot(nonce),
                associated._input(),
                len(associated),
                text._input(),
                len(text),
                _output(output),
                _input_slot(tag),
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_aes256_gcm_decrypt",
        )

    def decrypt_in_place(
        self,
        nonce: AES256Nonce,
        associated: StringView[_],
        text: Span[mut=True, UInt8, _],
        tag: AES256Tag,
        stream: Stream[_],
    ) raises Error:
        """Verifies and decrypts a message in place. Calls `sz_aes256_gcm_decrypt_best`.

        Args:
            nonce: The bytes it was encrypted under.
            associated: The bytes it was encrypted with.
            text: The bytes to replace.
            tag: What encrypting returned.
            stream: Where to compute.

        Raises:
            `AUTHENTICATION_FAILED` for a tag that proves something else, leaving zeros.
        """
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_decrypt(
                _input_slot(self._words),
                _input_slot(nonce),
                associated._input(),
                len(associated),
                _input(text),
                len(text),
                _output(text),
                _input_slot(tag),
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_aes256_gcm_decrypt",
        )


struct AES256GCMEncryptor(Movable):
    """Encrypts a message that arrives in chunks: `sz_aes256_gcm_encryptor_t`."""

    var _words: Array[UInt64, 59]

    def __init__(out self, key: AES256GCMKey, nonce: AES256Nonce, stream: Stream[_]) raises Error:
        """Starts a message. Calls `sz_aes256_gcm_encryptor_init_best`.

        Args:
            key: The key, copied.
            nonce: Twelve bytes, never repeated under one key.
            stream: Where to compute.
        """
        self._words = Array[UInt64, 59](fill=0)
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_encryptor_init(
                _output_slot(self._words),
                _input_slot(key._words),
                _input_slot(nonce),
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_aes256_gcm_encryptor_init",
        )

    def __deinit__(deinit self):
        """Overwrites the key, by stores no optimizer drops."""
        _wipe(self._words)

    def associate(mut self, associated: StringView[_], stream: Stream[_]) raises Error:
        """Adds bytes the tag proves but nothing hides, all before any text. Calls `sz_aes256_gcm_encryptor_associate_best`.

        Args:
            associated: The next bytes.
            stream: Where to compute.
        """
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_encryptor_associate(
                _output_slot(self._words), associated._input(), len(associated), stream.capabilities(), stream.handle()
            ),
            "sz_aes256_gcm_encryptor_associate",
        )

    def encrypt_into(mut self, text: StringView[_], output: Span[mut=True, UInt8, _], stream: Stream[_]) raises Error:
        """Encrypts the next chunk. Calls `sz_aes256_gcm_encryptor_update_best`.

        Args:
            text: The bytes to read.
            output: As many bytes, not overlapping them.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the text and the output differ in length.
        """
        _require(len(text) == len(output), "sz_aes256_gcm_encryptor_update")
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_encryptor_update(
                _output_slot(self._words),
                text._input(),
                len(text),
                _output(output),
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_aes256_gcm_encryptor_update",
        )

    def encrypt_in_place(mut self, text: Span[mut=True, UInt8, _], stream: Stream[_]) raises Error:
        """Encrypts the next chunk in place. Calls `sz_aes256_gcm_encryptor_update_best`.

        Args:
            text: The bytes to replace.
            stream: Where to compute.
        """
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_encryptor_update(
                _output_slot(self._words),
                _input(text),
                len(text),
                _output(text),
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_aes256_gcm_encryptor_update",
        )

    def digest(mut self, stream: Stream[_]) raises Error -> AES256Tag:
        """Ends the message. Calls `sz_aes256_gcm_encryptor_digest_best`.

        Args:
            stream: Where to compute.

        Returns:
            The tag that proves the ciphertext and the associated bytes.
        """
        var tag = AES256Tag(fill=0)
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_encryptor_digest(
                _output_slot(self._words), _output_slot(tag), stream.capabilities(), stream.handle()
            ),
            "sz_aes256_gcm_encryptor_digest",
        )
        return tag^


struct AES256GCMDecryptor(Movable):
    """Decrypts a message that arrives in chunks: `sz_aes256_gcm_decryptor_t`."""

    var _words: Array[UInt64, 59]

    def __init__(out self, key: AES256GCMKey, nonce: AES256Nonce, stream: Stream[_]) raises Error:
        """Starts a message. Calls `sz_aes256_gcm_decryptor_init_best`.

        Args:
            key: The key, copied.
            nonce: The bytes it was encrypted under.
            stream: Where to compute.
        """
        self._words = Array[UInt64, 59](fill=0)
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_decryptor_init(
                _output_slot(self._words),
                _input_slot(key._words),
                _input_slot(nonce),
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_aes256_gcm_decryptor_init",
        )

    def __deinit__(deinit self):
        """Overwrites the key, by stores no optimizer drops."""
        _wipe(self._words)

    def associate(mut self, associated: StringView[_], stream: Stream[_]) raises Error:
        """Adds bytes the tag proves but nothing hides, all before any text. Calls `sz_aes256_gcm_decryptor_associate_best`.

        Args:
            associated: The next bytes.
            stream: Where to compute.
        """
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_decryptor_associate(
                _output_slot(self._words), associated._input(), len(associated), stream.capabilities(), stream.handle()
            ),
            "sz_aes256_gcm_decryptor_associate",
        )

    def decrypt_unverified_into(
        mut self, text: StringView[_], output: Span[mut=True, UInt8, _], stream: Stream[_]
    ) raises Error:
        """Decrypts the next chunk, which nothing proves until `verify`. Calls `sz_aes256_gcm_decryptor_update_unverified_best`.

        Args:
            text: The bytes to read.
            output: As many bytes, not overlapping them.
            stream: Where to compute.

        Raises:
            `UNEXPECTED_DIMENSIONS` when the text and the output differ in length.
        """
        _require(len(text) == len(output), "sz_aes256_gcm_decryptor_update_unverified")
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_decryptor_update_unverified(
                _output_slot(self._words),
                text._input(),
                len(text),
                _output(output),
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_aes256_gcm_decryptor_update_unverified",
        )

    def decrypt_unverified_in_place(mut self, text: Span[mut=True, UInt8, _], stream: Stream[_]) raises Error:
        """Decrypts the next chunk in place, which nothing proves until `verify`. Calls `sz_aes256_gcm_decryptor_update_unverified_best`.

        Args:
            text: The bytes to replace.
            stream: Where to compute.
        """
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_decryptor_update_unverified(
                _output_slot(self._words),
                _input(text),
                len(text),
                _output(text),
                stream.capabilities(),
                stream.handle(),
            ),
            "sz_aes256_gcm_decryptor_update_unverified",
        )

    def verify(self, tag: AES256Tag, stream: Stream[_]) raises Error:
        """Ends the message, proving every chunk. Calls `sz_aes256_gcm_decryptor_verify_best`.

        Args:
            tag: What encrypting returned.
            stream: Where to compute.

        Raises:
            `AUTHENTICATION_FAILED` for a tag that proves something else; discard the text then.
        """
        _check(
            stream.library()
            .symbols()
            .aes256_gcm_decryptor_verify(
                _input_slot(self._words), _input_slot(tag), stream.capabilities(), stream.handle()
            ),
            "sz_aes256_gcm_decryptor_verify",
        )
