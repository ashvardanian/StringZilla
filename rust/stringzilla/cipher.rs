//! AES-256 in counter mode and in Galois/counter mode.
//!
//! File: rust/stringzilla/cipher.rs
//! Author: Ash Vardanian
//! Date: August 7, 2026

use core::ffi::c_void;
use core::fmt;

use super::*;

/// Bytes in an AES-256 secret key.
pub const AES256_KEY_LENGTH: usize = 32;

/// Bytes in the nonce both AES-256 modes accept, the width NIST SP 800-38D recommends.
pub const AES256_NONCE_LENGTH: usize = 12;

/// Bytes in a Galois/counter mode, or GCM, authentication tag.
pub const AES256_TAG_LENGTH: usize = 16;

/// Round keys in an AES-256 schedule: 15 of them, four 32-bit words each.
const AES256_ROUND_KEYS: usize = 60;

/// Bytes of Galois hash, or GHASH, subkey powers, holding H¹ through H⁸ ascending.
const AES256_GALOIS_POWERS: usize = 8 * 16;

/// Expanded AES-256 round-key schedule for counter mode, the construction named AES-256-CTR.
///
/// Counter mode is unauthenticated and seekable: the keystream at a byte offset depends on nothing
/// but the key, the nonce and that offset, so a caller may decrypt the middle of a file without
/// touching its start. Reusing a nonce under one key exposes the exclusive-or of two plaintexts.
///
/// Mirrors `sz_aes256_key_t`, and carries none of the Galois hash powers counter mode never reads.
#[repr(C)]
pub struct AES256CTRKey {
    round_keys: [u32; AES256_ROUND_KEYS],
}

/// Expanded AES-256 schedule plus the Galois hash subkey powers, the
/// construction named AES-256-GCM.
///
/// Authentication costs the ability to seek, so this mode transforms whole messages or bounded
/// chunks in order. Reusing a nonce under one key exposes the hash subkey, from which every message
/// under that key can be forged.
///
/// Mirrors `sz_aes256_gcm_key_t`.
#[repr(C)]
pub struct AES256GCMKey {
    block: AES256CTRKey,
    powers: [u8; AES256_GALOIS_POWERS],
}

/// The payload both directions of a chunked transformation carry.
///
/// Mirrors `sz_aes256_gcm_state_t`. It holds no direction: the Galois hash absorbs ciphertext both
/// ways, the output buffer when sealing and the input when opening, and the C core encodes that in
/// the type of the wrapper rather than in a field. The key is embedded rather than borrowed, so a
/// state cannot outlive it, and wipes with the state.
#[repr(C)]
struct AES256GCMState {
    key: AES256GCMKey,
    accumulator: [u8; 16],
    counter: [u8; 16],
    tag_mask: [u8; 16],
    partial: [u8; 16],
    keystream: [u8; 16],
    associated_length: u64,
    text_length: u64,
    buffered: u8,
    keystream_used: u8,
}

/// Seals a message delivered in chunks under Galois/counter mode, or GCM, accumulating its tag
/// as it goes.
///
/// A chunk boundary is invisible to the result, so any chunking produces the ciphertext and tag a
/// single [`AES256GCMKey::encrypt_into`] would.
///
/// Mirrors `sz_aes256_gcm_encryptor_t`, whose address every call below passes.
#[repr(C)]
pub struct AES256GCMEncryptor {
    state: AES256GCMState,
}

/// Opens a message delivered in chunks under Galois/counter mode, or GCM, accumulating its tag
/// as it goes.
///
/// Every emitted byte leaves this type unauthenticated, which is why the methods that emit
/// them say so in their names. Only [`AES256GCMDecryptor::verify`] tells the caller whether
/// they were genuine.
///
/// Mirrors `sz_aes256_gcm_decryptor_t`, whose address every call below passes.
#[repr(C)]
pub struct AES256GCMDecryptor {
    state: AES256GCMState,
}

impl AES256CTRKey {
    /// Expands a 32-byte secret into the AES-256 round-key schedule.
    pub fn new(secret: &[u8; AES256_KEY_LENGTH]) -> Self {
        let mut key = AES256CTRKey::zeroed();
        unsafe {
            sz_aes256_key_init_best(
                &mut key as *mut _ as *mut c_void,
                secret.as_ptr(),
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .infallible();
        key
    }

    /// Exclusive-ors `text` against the keystream starting at `byte_offset`, writing `output`.
    /// Counter mode is its own inverse, so this call both encrypts and decrypts.
    ///
    /// Returns [`Status::UnexpectedDimensions`] if `output` is not as long as `text`.
    pub fn xor_into(
        &self,
        nonce: &[u8; AES256_NONCE_LENGTH],
        byte_offset: u64,
        text: &[u8],
        output: &mut [u8],
    ) -> Result<()> {
        if text.len() != output.len() {
            return Err(fail(Status::UnexpectedDimensions, "the output must be as long as the text"));
        }
        unsafe {
            sz_aes256_ctr_xor_best(
                self as *const _ as *const c_void,
                nonce.as_ptr(),
                byte_offset,
                text.as_ptr() as *const c_void,
                text.len(),
                output.as_mut_ptr() as *mut c_void,
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .check()
    }

    /// Exclusive-ors `text` against the keystream starting at `byte_offset`, in place.
    /// Counter mode is its own inverse, so this call both encrypts and decrypts.
    pub fn xor_in_place(&self, nonce: &[u8; AES256_NONCE_LENGTH], byte_offset: u64, text: &mut [u8]) {
        let length = text.len();
        let pointer = text.as_mut_ptr() as *mut c_void;
        unsafe {
            sz_aes256_ctr_xor_best(
                self as *const _ as *const c_void,
                nonce.as_ptr(),
                byte_offset,
                pointer as *const c_void,
                length,
                pointer,
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .infallible();
    }

    /// An all-zero schedule, expanded in place by the C core before any caller sees it.
    const fn zeroed() -> Self {
        AES256CTRKey { round_keys: [0; AES256_ROUND_KEYS] }
    }
}

impl Drop for AES256CTRKey {
    /// Overwrites the schedule so the key does not outlive its use.
    ///
    /// The write is volatile because a plain assignment is a dead store - nothing reads the
    /// schedule after this returns, so the optimizer is free to delete it - and the fence stops the
    /// zeros from sinking past the end of the drop.
    fn drop(&mut self) {
        unsafe { core::ptr::write_volatile(self as *mut Self, Self::zeroed()) };
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

impl fmt::Debug for AES256CTRKey {
    /// Prints a placeholder, because a key that reaches a log is a key that has leaked.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("AES256CTRKey(<secret>)")
    }
}

impl AES256GCMKey {
    /// Expands a 32-byte secret into a schedule and the Galois hash subkey powers.
    pub fn new(secret: &[u8; AES256_KEY_LENGTH]) -> Self {
        let mut key = AES256GCMKey::zeroed();
        unsafe {
            sz_aes256_gcm_key_init_best(
                &mut key as *mut _ as *mut c_void,
                secret.as_ptr(),
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .infallible();
        key
    }

    /// Encrypts `text` into `output`, returning the tag over the ciphertext and `associated`.
    /// The associated bytes are authenticated but not encrypted, such as a routing header.
    ///
    /// Returns [`Status::UnexpectedDimensions`] if `output` is not as long as `text`.
    /// Returns [`Status::OverflowRisk`], writing nothing, past 2³⁶ − 32 bytes of `text`.
    pub fn encrypt_into(
        &self,
        nonce: &[u8; AES256_NONCE_LENGTH],
        associated: &[u8],
        text: &[u8],
        output: &mut [u8],
    ) -> Result<[u8; AES256_TAG_LENGTH]> {
        if text.len() != output.len() {
            return Err(fail(Status::UnexpectedDimensions, "the output must be as long as the text"));
        }
        let mut tag = [0u8; AES256_TAG_LENGTH];
        unsafe {
            sz_aes256_gcm_encrypt_best(
                self as *const _ as *const c_void,
                nonce.as_ptr(),
                associated.as_ptr() as *const c_void,
                associated.len(),
                text.as_ptr() as *const c_void,
                text.len(),
                output.as_mut_ptr() as *mut c_void,
                tag.as_mut_ptr(),
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .check()?;
        Ok(tag)
    }

    /// Encrypts `text` in place, returning the tag over the ciphertext and `associated`.
    ///
    /// Returns [`Status::OverflowRisk`], writing nothing, past 2³⁶ − 32 bytes of `text`.
    pub fn encrypt_in_place(
        &self,
        nonce: &[u8; AES256_NONCE_LENGTH],
        associated: &[u8],
        text: &mut [u8],
    ) -> Result<[u8; AES256_TAG_LENGTH]> {
        let mut tag = [0u8; AES256_TAG_LENGTH];
        let length = text.len();
        let pointer = text.as_mut_ptr() as *mut c_void;
        unsafe {
            sz_aes256_gcm_encrypt_best(
                self as *const _ as *const c_void,
                nonce.as_ptr(),
                associated.as_ptr() as *const c_void,
                associated.len(),
                pointer as *const c_void,
                length,
                pointer,
                tag.as_mut_ptr(),
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .check()?;
        Ok(tag)
    }

    /// Verifies `tag` and decrypts `text` into `output`, which holds the plaintext only on success.
    /// A rejected tag, [`Status::AuthenticationFailed`], leaves `output` zeroed, so a caller who
    /// drops the error still cannot read forged plaintext. The comparison takes the same time
    /// wherever the tag first differs.
    ///
    /// Returns [`Status::UnexpectedDimensions`], writing nothing, if `output` is not as long as
    /// `text`.
    /// Returns [`Status::OverflowRisk`], writing nothing, past 2³⁶ − 32 bytes of `text`.
    pub fn decrypt_into(
        &self,
        nonce: &[u8; AES256_NONCE_LENGTH],
        associated: &[u8],
        text: &[u8],
        output: &mut [u8],
        tag: &[u8; AES256_TAG_LENGTH],
    ) -> Result<()> {
        if text.len() != output.len() {
            return Err(fail(Status::UnexpectedDimensions, "the output must be as long as the text"));
        }
        unsafe {
            sz_aes256_gcm_decrypt_best(
                self as *const _ as *const c_void,
                nonce.as_ptr(),
                associated.as_ptr() as *const c_void,
                associated.len(),
                text.as_ptr() as *const c_void,
                text.len(),
                output.as_mut_ptr() as *mut c_void,
                tag.as_ptr(),
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .check()
    }

    /// Verifies `tag` and decrypts `text` in place, which holds the plaintext only on success.
    /// A rejected tag, [`Status::AuthenticationFailed`], zeroes `text`, destroying the ciphertext
    /// it arrived with.
    pub fn decrypt_in_place(
        &self,
        nonce: &[u8; AES256_NONCE_LENGTH],
        associated: &[u8],
        text: &mut [u8],
        tag: &[u8; AES256_TAG_LENGTH],
    ) -> Result<()> {
        let length = text.len();
        let pointer = text.as_mut_ptr() as *mut c_void;
        unsafe {
            sz_aes256_gcm_decrypt_best(
                self as *const _ as *const c_void,
                nonce.as_ptr(),
                associated.as_ptr() as *const c_void,
                associated.len(),
                pointer as *const c_void,
                length,
                pointer,
                tag.as_ptr(),
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .check()
    }

    /// An all-zero key, expanded in place by the C core before any caller sees it.
    const fn zeroed() -> Self {
        AES256GCMKey { block: AES256CTRKey::zeroed(), powers: [0; AES256_GALOIS_POWERS] }
    }
}

impl Drop for AES256GCMKey {
    /// Overwrites the schedule and the hash powers so the key does not outlive its use.
    ///
    /// The write is volatile for the same reason as in [`AES256CTRKey`]: a plain assignment is a
    /// dead store the optimizer may delete, and the fence stops the zeros from sinking past the end
    /// of the drop.
    fn drop(&mut self) {
        unsafe { core::ptr::write_volatile(self as *mut Self, Self::zeroed()) };
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

impl fmt::Debug for AES256GCMKey {
    /// Prints a placeholder, because a key that reaches a log is a key that has leaked.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("AES256GCMKey(<secret>)")
    }
}

impl AES256GCMState {
    /// An all-zero payload, filled in by the typed C entry point before any caller sees it.
    const fn zeroed() -> Self {
        AES256GCMState {
            key: AES256GCMKey::zeroed(),
            accumulator: [0; 16],
            counter: [0; 16],
            tag_mask: [0; 16],
            partial: [0; 16],
            keystream: [0; 16],
            associated_length: 0,
            text_length: 0,
            buffered: 0,
            keystream_used: 0,
        }
    }
}

impl Drop for AES256GCMEncryptor {
    /// Overwrites the payload so a streamed message leaves nothing behind.
    ///
    /// The embedded key scrubs itself through [`AES256GCMKey`]'s drop; the rest does not, and 77
    /// bytes of tag mask, live keystream and pending hash block survived before this existed.
    fn drop(&mut self) {
        unsafe { core::ptr::write_volatile(&mut self.state as *mut AES256GCMState, AES256GCMState::zeroed()) };
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

impl Drop for AES256GCMDecryptor {
    /// Overwrites the payload for the same reason [`AES256GCMEncryptor`] does.
    fn drop(&mut self) {
        unsafe { core::ptr::write_volatile(&mut self.state as *mut AES256GCMState, AES256GCMState::zeroed()) };
        core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);
    }
}

impl AES256GCMEncryptor {
    /// Begins a chunked encryption under `key` and `nonce`, copying `key` in so this
    /// cannot outlive it.
    pub fn new(key: &AES256GCMKey, nonce: &[u8; AES256_NONCE_LENGTH]) -> Self {
        let mut encryptor = AES256GCMEncryptor { state: AES256GCMState::zeroed() };
        unsafe {
            sz_aes256_gcm_encryptor_init_best(
                &mut encryptor as *mut _ as *mut c_void,
                key as *const _ as *const c_void,
                nonce.as_ptr(),
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .infallible();
        encryptor
    }

    /// Absorbs associated data, which is authenticated but not encrypted.
    /// All of it must be absorbed before the first chunk of the message.
    ///
    /// Returns [`Status::UnexpectedDimensions`], absorbing nothing, once the message has begun.
    pub fn associate(&mut self, associated: &[u8]) -> Result<&mut Self> {
        unsafe {
            sz_aes256_gcm_encryptor_associate_best(
                self as *mut _ as *mut c_void,
                associated.as_ptr() as *const c_void,
                associated.len(),
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .check()?;
        Ok(self)
    }

    /// Encrypts one chunk into `output` and folds its ciphertext into the running tag.
    ///
    /// Returns [`Status::UnexpectedDimensions`], absorbing nothing, if `output` is not as long as
    /// `text`.
    /// Returns [`Status::OverflowRisk`], absorbing nothing, if the message passes 2³⁶ − 32 bytes.
    pub fn encrypt_into(&mut self, text: &[u8], output: &mut [u8]) -> Result<&mut Self> {
        if text.len() != output.len() {
            return Err(fail(Status::UnexpectedDimensions, "the output must be as long as the text"));
        }
        unsafe {
            sz_aes256_gcm_encryptor_update_best(
                self as *mut _ as *mut c_void,
                text.as_ptr() as *const c_void,
                text.len(),
                output.as_mut_ptr() as *mut c_void,
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .check()?;
        Ok(self)
    }

    /// Encrypts one chunk in place and folds its ciphertext into the running tag.
    ///
    /// Returns [`Status::OverflowRisk`], absorbing nothing, if the message passes 2³⁶ − 32 bytes.
    pub fn encrypt_in_place(&mut self, text: &mut [u8]) -> Result<&mut Self> {
        let length = text.len();
        let pointer = text.as_mut_ptr() as *mut c_void;
        unsafe {
            sz_aes256_gcm_encryptor_update_best(
                self as *mut _ as *mut c_void,
                pointer as *const c_void,
                length,
                pointer,
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .check()?;
        Ok(self)
    }

    /// Ends the message and returns its tag.
    ///
    /// Takes the encryptor by value, as the tags of a message and of its continuation together
    /// reveal the hash subkey, with which anyone can forge messages under the same key.
    pub fn digest(mut self) -> [u8; AES256_TAG_LENGTH] {
        let mut tag = [0u8; AES256_TAG_LENGTH];
        unsafe {
            sz_aes256_gcm_encryptor_digest_best(
                &mut self as *mut _ as *mut c_void,
                tag.as_mut_ptr(),
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .infallible();
        tag
    }
}

impl AES256GCMDecryptor {
    /// Begins a chunked decryption under `key` and `nonce`, copying `key` in so this
    /// cannot outlive it.
    pub fn new(key: &AES256GCMKey, nonce: &[u8; AES256_NONCE_LENGTH]) -> Self {
        let mut decryptor = AES256GCMDecryptor { state: AES256GCMState::zeroed() };
        unsafe {
            sz_aes256_gcm_decryptor_init_best(
                &mut decryptor as *mut _ as *mut c_void,
                key as *const _ as *const c_void,
                nonce.as_ptr(),
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .infallible();
        decryptor
    }

    /// Absorbs associated data, which is authenticated but not encrypted.
    /// All of it must be absorbed before the first chunk of the message.
    ///
    /// Returns [`Status::UnexpectedDimensions`], absorbing nothing, once the message has begun.
    pub fn associate(&mut self, associated: &[u8]) -> Result<&mut Self> {
        unsafe {
            sz_aes256_gcm_decryptor_associate_best(
                self as *mut _ as *mut c_void,
                associated.as_ptr() as *const c_void,
                associated.len(),
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .check()?;
        Ok(self)
    }

    /// Decrypts one chunk into `output` and folds its ciphertext into the running tag.
    ///
    /// The emitted bytes are __not authenticated__. Nothing has yet checked that this ciphertext is
    /// genuine, so the caller owns that risk: buffer the output until [`Self::verify`] succeeds and
    /// discard it if it does not. A streaming decryption cannot avoid this, which is why the name
    /// says so. Callers who can hold the whole message should use [`AES256GCMKey::decrypt_into`],
    /// which emits nothing until the tag has matched.
    ///
    /// Returns [`Status::UnexpectedDimensions`], absorbing nothing, if `output` is not as long as
    /// `text`.
    /// Returns [`Status::OverflowRisk`], absorbing nothing, if the message passes 2³⁶ − 32 bytes.
    pub fn decrypt_unverified_into(&mut self, text: &[u8], output: &mut [u8]) -> Result<&mut Self> {
        if text.len() != output.len() {
            return Err(fail(Status::UnexpectedDimensions, "the output must be as long as the text"));
        }
        unsafe {
            sz_aes256_gcm_decryptor_update_unverified_best(
                self as *mut _ as *mut c_void,
                text.as_ptr() as *const c_void,
                text.len(),
                output.as_mut_ptr() as *mut c_void,
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .check()?;
        Ok(self)
    }

    /// Decrypts one chunk in place and folds its ciphertext into the running tag.
    ///
    /// The emitted bytes are __not authenticated__, exactly as in
    /// [`Self::decrypt_unverified_into`], and in place they also overwrite the ciphertext a failed
    /// [`Self::verify`] would have to discard.
    ///
    /// Returns [`Status::OverflowRisk`], absorbing nothing, if the message passes 2³⁶ − 32 bytes.
    pub fn decrypt_unverified_in_place(&mut self, text: &mut [u8]) -> Result<&mut Self> {
        let length = text.len();
        let pointer = text.as_mut_ptr() as *mut c_void;
        unsafe {
            sz_aes256_gcm_decryptor_update_unverified_best(
                self as *mut _ as *mut c_void,
                pointer as *const c_void,
                length,
                pointer,
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .check()?;
        Ok(self)
    }

    /// Checks `tag` against everything absorbed so far, in time independent of where it differs,
    /// returning [`Status::AuthenticationFailed`] on a mismatch.
    /// Until this returns `Ok`, every byte the decryptor emitted is an attacker's to choose.
    pub fn verify(&self, tag: &[u8; AES256_TAG_LENGTH]) -> Result<()> {
        unsafe {
            sz_aes256_gcm_decryptor_verify_best(
                self as *const _ as *const c_void,
                tag.as_ptr(),
                Capabilities::CPUS.bits(),
                core::ptr::null_mut(),
            )
        }
        .check()
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use alloc::vec;
    use alloc::vec::Vec;

    use crate as sz;
    use crate::testing::status_of;

    /// Decodes a hexadecimal literal into `output`, returning how many bytes were written.
    fn bytes_from_hex(hex: &str, output: &mut [u8]) -> usize {
        let digits = hex.as_bytes();
        let written = digits.len() / 2;
        for index in 0..written {
            let high = (digits[index * 2] as char).to_digit(16).expect("hexadecimal digit");
            let low = (digits[index * 2 + 1] as char).to_digit(16).expect("hexadecimal digit");
            output[index] = ((high << 4) | low) as u8;
        }
        written
    }

    /// One published Galois/counter mode vector, spelled out rather than derived from any backend.
    struct KnownGcmVector {
        secret: &'static str,
        nonce: &'static str,
        associated: &'static str,
        plaintext: &'static str,
        ciphertext: &'static str,
        tag: &'static str,
    }

    /// Cases 13 through 16 of McGrew and Viega's Galois/counter mode note, the AES-256 vectors
    /// NIST's validation suite is built from.
    const KNOWN_GCM_VECTORS: [KnownGcmVector; 4] = [
        // Empty message, empty associated data.
        KnownGcmVector {
            secret: "0000000000000000000000000000000000000000000000000000000000000000",
            nonce: "000000000000000000000000",
            associated: "",
            plaintext: "",
            ciphertext: "",
            tag: "530f8afbc74536b9a963b4f1c4cb738b",
        },
        // One zero block, empty associated data.
        KnownGcmVector {
            secret: "0000000000000000000000000000000000000000000000000000000000000000",
            nonce: "000000000000000000000000",
            associated: "",
            plaintext: "00000000000000000000000000000000",
            ciphertext: "cea7403d4d606b6e074ec5d3baf39d18",
            tag: "d0d1c8a799996bf0265b98b5d48ab919",
        },
        // Four whole blocks, empty associated data.
        KnownGcmVector {
            secret: "feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308",
            nonce: "cafebabefacedbaddecaf888",
            associated: "",
            plaintext: concat!(
                "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72",
                "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255"
            ),
            ciphertext: concat!(
                "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa",
                "8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662898015ad"
            ),
            tag: "b094dac5d93471bdec1a502270e3cc6c",
        },
        // A partial trailing block plus associated data, which exercises both zero pads.
        KnownGcmVector {
            secret: "feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308",
            nonce: "cafebabefacedbaddecaf888",
            associated: "feedfacedeadbeeffeedfacedeadbeefabaddad2",
            plaintext: concat!(
                "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72",
                "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39"
            ),
            ciphertext: concat!(
                "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa",
                "8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662"
            ),
            tag: "76fc6ece0f4e1768cddf8853bb2d551b",
        },
    ];

    #[test]
    fn aes256_counter_mode_round_trips() {
        let secret = [0x2Bu8; sz::AES256_KEY_LENGTH];
        let nonce = [0x07u8; sz::AES256_NONCE_LENGTH];
        let key = sz::AES256CTRKey::new(&secret);
        let plaintext = b"counter mode is its own inverse, so one call serves both directions";

        let mut ciphertext = vec![0u8; plaintext.len()];
        key.xor_into(&nonce, 0, plaintext, &mut ciphertext).unwrap();
        assert_ne!(ciphertext.as_slice(), &plaintext[..]);

        let mut recovered = vec![0u8; plaintext.len()];
        key.xor_into(&nonce, 0, &ciphertext, &mut recovered).unwrap();
        assert_eq!(recovered.as_slice(), &plaintext[..]);
        assert_eq!(
            status_of(key.xor_into(&nonce, 0, &ciphertext, &mut recovered[1..])),
            Some(sz::Status::UnexpectedDimensions)
        );

        // Transforming in place must agree with transforming into a separate buffer.
        let mut in_place = plaintext.to_vec();
        key.xor_in_place(&nonce, 0, &mut in_place);
        assert_eq!(in_place, ciphertext);
    }

    #[test]
    fn aes256_counter_mode_seeks_to_any_offset() {
        let secret = [0x3Cu8; sz::AES256_KEY_LENGTH];
        let nonce = [0x5Du8; sz::AES256_NONCE_LENGTH];
        let key = sz::AES256CTRKey::new(&secret);
        let whole: Vec<u8> = (0..512u32).map(|index| (index * 31 + 7) as u8).collect();

        let mut from_zero = vec![0u8; whole.len()];
        key.xor_into(&nonce, 0, &whole, &mut from_zero).unwrap();

        // Seeking is the whole reason counter mode is exposed separately, so every offset - block
        // aligned or not - must land on the keystream the from-zero transformation used.
        for offset in 0..200usize {
            let mut sliced = vec![0u8; whole.len() - offset];
            key.xor_into(&nonce, offset as u64, &whole[offset..], &mut sliced).unwrap();
            assert_eq!(sliced.as_slice(), &from_zero[offset..]);
        }

        // Past 2³⁶ bytes the stream goes on under the next nonce.
        let nonce_end = 1u64 << 36;
        let mut next_nonce = nonce;
        next_nonce[11] += 1;
        let mut expected = [0u8; 64];
        key.xor_in_place(&nonce, nonce_end - 24, &mut expected[..24]);
        key.xor_in_place(&next_nonce, 0, &mut expected[24..]);
        let mut crossing = [0u8; 64];
        key.xor_in_place(&nonce, nonce_end - 24, &mut crossing);
        assert_eq!(crossing, expected);
    }

    #[test]
    fn aes256_gcm_reaches_the_known_answers() {
        for vector in KNOWN_GCM_VECTORS.iter() {
            let mut secret = [0u8; sz::AES256_KEY_LENGTH];
            let mut nonce = [0u8; sz::AES256_NONCE_LENGTH];
            let mut expected_tag = [0u8; sz::AES256_TAG_LENGTH];
            let mut associated = [0u8; 32];
            let mut plaintext = [0u8; 64];
            let mut expected = [0u8; 64];
            bytes_from_hex(vector.secret, &mut secret);
            bytes_from_hex(vector.nonce, &mut nonce);
            let associated_length = bytes_from_hex(vector.associated, &mut associated);
            let length = bytes_from_hex(vector.plaintext, &mut plaintext);
            bytes_from_hex(vector.ciphertext, &mut expected);
            bytes_from_hex(vector.tag, &mut expected_tag);
            let associated = &associated[..associated_length];

            let key = sz::AES256GCMKey::new(&secret);
            let mut produced = vec![0u8; length];
            let tag = key.encrypt_into(&nonce, associated, &plaintext[..length], &mut produced).unwrap();
            assert_eq!(produced.as_slice(), &expected[..length]);
            assert_eq!(tag, expected_tag);

            let mut recovered = vec![0u8; length];
            key.decrypt_into(&nonce, associated, &produced, &mut recovered, &tag).expect("the genuine tag must verify");
            assert_eq!(recovered.as_slice(), &plaintext[..length]);

            // In place must reach the same ciphertext and come back the same way.
            let mut in_place = plaintext[..length].to_vec();
            assert_eq!(key.encrypt_in_place(&nonce, associated, &mut in_place), Ok(expected_tag));
            assert_eq!(in_place, produced);
            key.decrypt_in_place(&nonce, associated, &mut in_place, &tag).expect("the genuine tag must verify");
            assert_eq!(in_place.as_slice(), &plaintext[..length]);
        }
    }

    #[test]
    fn aes256_gcm_refuses_a_forged_tag() {
        let secret = [0x11u8; sz::AES256_KEY_LENGTH];
        let nonce = [0x22u8; sz::AES256_NONCE_LENGTH];
        let associated = b"routing header";
        let plaintext = b"the tag is the only thing between the reader and forged plaintext";
        let key = sz::AES256GCMKey::new(&secret);

        let mut ciphertext = vec![0u8; plaintext.len()];
        let tag = key.encrypt_into(&nonce, associated, plaintext, &mut ciphertext).unwrap();

        // A single flipped tag bit must be refused, and a caller who drops the error must not find
        // forged plaintext waiting in the buffer.
        let mut forged_tag = tag;
        forged_tag[0] ^= 0x01;
        let mut recovered = vec![0xA5u8; plaintext.len()];
        assert_eq!(
            status_of(key.decrypt_into(&nonce, associated, &ciphertext, &mut recovered, &forged_tag)),
            Some(sz::Status::AuthenticationFailed)
        );
        assert!(recovered.iter().all(|byte| *byte == 0));

        // The associated data is authenticated too, so changing it must be refused just as loudly.
        let mut recovered = vec![0xA5u8; plaintext.len()];
        assert_eq!(
            status_of(key.decrypt_into(&nonce, b"forged header", &ciphertext, &mut recovered, &tag)),
            Some(sz::Status::AuthenticationFailed)
        );
        assert!(recovered.iter().all(|byte| *byte == 0));

        // The genuine tag still recovers the message, but only into a buffer of the right length.
        let mut recovered = vec![0u8; plaintext.len() + 1];
        assert_eq!(
            status_of(key.decrypt_into(&nonce, associated, &ciphertext, &mut recovered, &tag)),
            Some(sz::Status::UnexpectedDimensions)
        );
        let recovered = &mut recovered[..plaintext.len()];
        key.decrypt_into(&nonce, associated, &ciphertext, recovered, &tag).expect("the genuine tag must verify");
        assert_eq!(recovered, &plaintext[..]);
    }

    #[test]
    fn aes256_gcm_chunks_reach_the_one_shot_tag() {
        let secret = [0x9Eu8; sz::AES256_KEY_LENGTH];
        let nonce = [0x4Fu8; sz::AES256_NONCE_LENGTH];
        let associated = b"chunked records still authenticate their header";
        let plaintext: Vec<u8> = (0..300u32).map(|index| (index * 17 + 3) as u8).collect();
        let key = sz::AES256GCMKey::new(&secret);

        let mut whole = vec![0u8; plaintext.len()];
        let whole_tag = key.encrypt_into(&nonce, associated, &plaintext, &mut whole).unwrap();

        // A chunk boundary must be invisible: the keystream block and the hash block
        // both straddle it.
        for chunk in [1usize, 7, 15, 16, 17, 64] {
            let mut streamed = vec![0u8; plaintext.len()];
            let mut encryptor = sz::AES256GCMEncryptor::new(&key, &nonce);
            encryptor.associate(associated).unwrap();
            for offset in (0..plaintext.len()).step_by(chunk) {
                let taken = chunk.min(plaintext.len() - offset);
                encryptor
                    .encrypt_into(&plaintext[offset..offset + taken], &mut streamed[offset..offset + taken])
                    .unwrap();
            }
            assert_eq!(streamed, whole);
            assert_eq!(encryptor.digest(), whole_tag);

            let mut recovered = vec![0u8; plaintext.len()];
            let mut decryptor = sz::AES256GCMDecryptor::new(&key, &nonce);
            decryptor.associate(associated).unwrap();
            for offset in (0..plaintext.len()).step_by(chunk) {
                let taken = chunk.min(plaintext.len() - offset);
                decryptor
                    .decrypt_unverified_into(&whole[offset..offset + taken], &mut recovered[offset..offset + taken])
                    .unwrap();
            }
            decryptor.verify(&whole_tag).expect("the genuine tag must verify");
            assert_eq!(recovered, plaintext);
        }

        // The streaming path emits bytes before anything authenticates them, so the refusal comes
        // from `verify` and the caller is left holding output it must discard itself. That is the
        // risk `decrypt_unverified_into` names, and the reason the one-shot call exists.
        let mut forged_tag = whole_tag;
        forged_tag[15] ^= 0x80;
        let mut recovered = vec![0u8; plaintext.len()];
        let mut decryptor = sz::AES256GCMDecryptor::new(&key, &nonce);
        decryptor.associate(associated).unwrap();
        decryptor.decrypt_unverified_into(&whole, &mut recovered).unwrap();
        assert_eq!(status_of(decryptor.verify(&forged_tag)), Some(sz::Status::AuthenticationFailed));
        assert_eq!(recovered, plaintext);

        // Associated data arriving after the message has begun is refused and absorbs nothing.
        let mut encryptor = sz::AES256GCMEncryptor::new(&key, &nonce);
        encryptor.associate(associated).unwrap().encrypt_into(&plaintext, &mut recovered).unwrap();
        assert_eq!(status_of(encryptor.associate(b"late")), Some(sz::Status::UnexpectedDimensions));
        assert_eq!(status_of(decryptor.associate(b"late")), Some(sz::Status::UnexpectedDimensions));
        assert_eq!(encryptor.digest(), whole_tag);
        assert_eq!(decryptor.verify(&whole_tag), Ok(()));

        // One nonce seals 2³⁶ − 32 bytes over all its chunks, reached here by presetting the total.
        let mut encryptor = sz::AES256GCMEncryptor::new(&key, &nonce);
        encryptor.state.text_length = (1 << 36) - 32;
        decryptor.state.text_length = (1 << 36) - 32;
        let mut refused = [0x55u8; 1];
        assert_eq!(status_of(encryptor.encrypt_in_place(&mut refused)), Some(sz::Status::OverflowRisk));
        assert_eq!(status_of(decryptor.decrypt_unverified_in_place(&mut refused)), Some(sz::Status::OverflowRisk));
        assert_eq!(refused, [0x55u8; 1]);
    }

    /// A dropped encryptor must leave none of its payload behind, which a passing
    /// build cannot show.
    ///
    /// The encryptor lives in storage this test owns so the bytes can be read back. Only the named
    /// fields are checked; the six trailing padding bytes are never written by the C core.
    #[test]
    fn aes256_gcm_chunked_states_scrub_on_drop() {
        use core::mem::{MaybeUninit, size_of};

        let secret = [0xA5u8; sz::AES256_KEY_LENGTH];
        let nonce = [0x5Au8; sz::AES256_NONCE_LENGTH];
        let key = sz::AES256GCMKey::new(&secret);

        let mut slot = MaybeUninit::<sz::AES256GCMEncryptor>::uninit();
        unsafe { slot.as_mut_ptr().write(sz::AES256GCMEncryptor::new(&key, &nonce)) };

        // Drive it so the keystream and the pending block hold live material rather than zeros.
        let mut text = *b"material that must not survive the drop";
        unsafe { (*slot.as_mut_ptr()).encrypt_in_place(&mut text) }.unwrap();
        unsafe { core::ptr::drop_in_place(slot.as_mut_ptr()) };

        let payload =
            unsafe { core::slice::from_raw_parts(slot.as_ptr() as *const u8, size_of::<sz::AES256GCMEncryptor>()) };
        let named_fields = &payload[..payload.len() - 6];
        let surviving = named_fields.iter().filter(|byte| **byte != 0).count();
        assert_eq!(surviving, 0, "{surviving} bytes of a dropped encryptor's payload survived");
    }

    #[test]
    fn aes256_gcm_decryptor_takes_its_header_in_pieces() {
        let secret = [0x6Du8; sz::AES256_KEY_LENGTH];
        let nonce = [0x1Au8; sz::AES256_NONCE_LENGTH];
        let associated = b"a header the caller happens to hold in two pieces";
        let plaintext: Vec<u8> = (0..201u32).map(|index| (index * 29 + 11) as u8).collect();
        let key = sz::AES256GCMKey::new(&secret);

        let mut ciphertext = vec![0u8; plaintext.len()];
        let tag = key.encrypt_into(&nonce, associated, &plaintext, &mut ciphertext).unwrap();

        // The decryptor hashes the bytes it is given rather than the bytes it emits, so both emit
        // paths must reach the tag the one-shot call made, and the header may arrive in any pieces.
        let mut opened = vec![0u8; plaintext.len()];
        let mut decryptor = sz::AES256GCMDecryptor::new(&key, &nonce);
        decryptor.associate(&associated[..17]).unwrap();
        decryptor.associate(&associated[17..]).unwrap();
        for offset in (0..ciphertext.len()).step_by(23) {
            let taken = 23.min(ciphertext.len() - offset);
            decryptor
                .decrypt_unverified_into(&ciphertext[offset..offset + taken], &mut opened[offset..offset + taken])
                .unwrap();
        }
        decryptor.verify(&tag).expect("the genuine tag must verify");
        assert_eq!(opened, plaintext);

        // In place both buffers live at one address, which is the case the direction of the hash
        // could hide in, so it must agree byte for byte with the separate-buffer opening.
        let mut opened_in_place = ciphertext.clone();
        let mut decryptor = sz::AES256GCMDecryptor::new(&key, &nonce);
        decryptor.associate(associated).unwrap();
        for chunk in opened_in_place.chunks_mut(23) {
            decryptor.decrypt_unverified_in_place(chunk).unwrap();
        }
        decryptor.verify(&tag).expect("the genuine tag must verify");
        assert_eq!(opened_in_place, plaintext);

        // A decryptor that never absorbed the header authenticates a shorter message than the
        // sender sealed, so the same tag must be refused.
        let mut unassociated = ciphertext.clone();
        let mut decryptor = sz::AES256GCMDecryptor::new(&key, &nonce);
        decryptor.decrypt_unverified_in_place(&mut unassociated).unwrap();
        assert_eq!(status_of(decryptor.verify(&tag)), Some(sz::Status::AuthenticationFailed));

        // A decryptor started on the wrong nonce emits neither the plaintext nor a matching tag.
        let mut wrong_nonce = nonce;
        wrong_nonce[0] ^= 0x01;
        let mut mismatched = ciphertext.clone();
        let mut decryptor = sz::AES256GCMDecryptor::new(&key, &wrong_nonce);
        decryptor.associate(associated).unwrap();
        decryptor.decrypt_unverified_in_place(&mut mismatched).unwrap();
        assert_eq!(status_of(decryptor.verify(&tag)), Some(sz::Status::AuthenticationFailed));
        assert_ne!(mismatched, plaintext);
    }
}
