//! Unicode normalization of UTF-8 text — NFC, NFD, NFKC, NFKD, and NFKC_Casefold.
//!
//! File: rust/stringzilla/utf8_normalize.rs
//! Author: Ash Vardanian
//! Date: August 7, 2026

use core::alloc::Layout;
use core::ffi::c_void;

use super::*;

fn target_capacity(source_length: usize, form: NormalForm) -> Option<usize> {
    let growth = match form {
        NormalForm::Nfd | NormalForm::Nfc => 3,
        _ => 11,
    };
    source_length.checked_mul(growth)
}

/// Normalizes a UTF-8 string to the requested Unicode Normal Form, writing the result to a
/// target buffer.
///
/// Covers all four standard forms: NFD, NFC, NFKD, and NFKC. NFC is the most common form on the
/// web; NFD is useful for collation. Compatibility forms (NFKD/NFKC) additionally decompose
/// ligatures and compatibility characters (e.g., U+FB03 ﬃ → "ffi"), and NFKC_Casefold folds case
/// on top of NFKC, so "Straße" becomes "strasse".
///
/// # Arguments
///
/// - `source`: The UTF-8 string to normalize.
/// - `form`: The Unicode normalization form to produce.
/// - `target`: The target buffer to write the normalized string.
///
/// # Returns
///
/// Returns the number of bytes written to the target buffer.
///
/// # Errors
///
/// The C kernel writes without a capacity, so `target` must hold the worst-case expansion of
/// `source.len() * 3` bytes for NFD and NFC and `source.len() * 11` for the other forms, whatever
/// the input, or [`Status::UnexpectedDimensions`] is returned.
///
/// # Examples
///
/// ```
/// use stringzilla as sz;
/// use sz::NormalForm;
/// let source = "caf\u{00E9}"; // "café" NFC (precomposed é)
/// let mut dest = vec![0u8; source.len() * 3];
/// let len = sz::utf8_normalize(source, NormalForm::Nfc, &mut dest).unwrap();
/// assert_eq!(&dest[..len], "caf\u{00E9}".as_bytes()); // unchanged — already NFC
/// ```
///
pub fn utf8_normalize<Source, Target>(source: Source, form: NormalForm, target: &mut Target) -> Result<usize>
where
    Source: AsRef<[u8]>,
    Target: AsMut<[u8]> + ?Sized,
{
    let source_ref = source.as_ref();
    let target_slice = target.as_mut();
    let worst_case =
        target_capacity(source_ref.len(), form).ok_or(fail(Status::OverflowRisk, "the worst-case length overflows"))?;
    if target_slice.len() < worst_case {
        return Err(fail(Status::UnexpectedDimensions, "the target is shorter than the worst case of its form"));
    }

    let mut written = 0;
    unsafe {
        sz_utf8_normalize_best(
            source_ref.as_ptr() as *const c_void,
            source_ref.len(),
            form,
            target_slice.as_mut_ptr() as *mut c_void,
            &mut written,
            Capabilities::CPUS.bits(),
            core::ptr::null_mut(),
        )
    }
    .check()?;
    Ok(written)
}

/// [`utf8_normalize`] on the device of `stream`, joining the stream before returning.
///
/// On a GPU, `source` and `target` lie in memory the device reaches, like a `Vec` of a
/// [`PinnedAllocator`], or [`Status::DeviceMemoryMismatch`] is returned.
pub fn utf8_normalize_on<V: Vendor>(
    source: &[u8],
    form: NormalForm,
    target: &mut [u8],
    stream: &Stream<V>,
) -> Result<usize> {
    if target.len()
        < target_capacity(source.len(), form).ok_or(fail(Status::OverflowRisk, "the worst-case length overflows"))?
    {
        return Err(fail(Status::UnexpectedDimensions, "the target is shorter than the worst case of its form"));
    }
    // A device writes the length too, so it lands in memory that device reaches.
    let pinned = StreamMemory::pinned(stream)?;
    let layout = Layout::new::<usize>();
    let written = pinned
        .allocate(layout)
        .map_err(|_| fail(Status::BadAlloc, "no memory for the written length"))?
        .cast::<usize>();
    let status = unsafe {
        sz_utf8_normalize_best(
            source.as_ptr() as *const c_void,
            source.len(),
            form,
            target.as_mut_ptr() as *mut c_void,
            written.as_ptr(),
            stream.capabilities().bits(),
            stream.as_raw(),
        )
    };
    let result = stream.scope(|_| status.check()).map(|()| unsafe { written.read() });
    unsafe { pinned.deallocate(written.cast(), layout) };
    result
}

/// Returns the byte offset of the first byte in `source` that violates the given Unicode Normal
/// Form, or `None` if `source` is already in the requested form.
///
/// This is a fast check — it does not produce the normalized output. Use it to avoid an
/// unnecessary [`utf8_normalize`] call when the input is likely already normalized.
///
/// # Arguments
///
/// - `source`: The UTF-8 string to inspect.
/// - `form`: The normalization form to check against.
///
/// # Returns
///
/// - `None` if `source` already conforms to `form`.
/// - `Some(offset)` with the byte offset of the first offending byte otherwise.
///
/// # Examples
///
/// ```
/// use stringzilla as sz;
/// use sz::NormalForm;
/// // NFD string (decomposed): base 'e' + combining acute U+0301
/// let nfd = "cafe\u{0301}";
/// assert!(sz::utf8_find_denormalized(nfd, NormalForm::Nfc).is_some());
/// assert!(sz::utf8_find_denormalized("café", NormalForm::Nfc).is_none());
/// ```
///
pub fn utf8_find_denormalized<Source>(source: Source, form: NormalForm) -> Option<usize>
where
    Source: AsRef<[u8]>,
{
    let source_ref = source.as_ref();
    let mut ptr = core::ptr::null();
    unsafe {
        sz_utf8_find_denormalized_best(
            source_ref.as_ptr() as *const c_void,
            source_ref.len(),
            form,
            &mut ptr,
            Capabilities::CPUS.bits(),
            core::ptr::null_mut(),
        )
    }
    .infallible();
    if ptr.is_null() { None } else { Some(match_offset(ptr as *const u8, source_ref.as_ptr())) }
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use alloc::vec;

    use super::*;
    use crate as sz;
    use crate::testing::status_of;

    // "cafe": precomposed e-acute U+00E9 in NFC vs. base 'e' + combining acute U+0301 in NFD - the
    // shared NFC/NFD fixture pair for the UTF-8 normalization tests.
    const CAFE_NFC: &str = "caf\u{00E9}";
    const CAFE_NFD: &str = "cafe\u{0301}";

    #[test]
    fn utf8_normalize_matches_golden_vectors() {
        // ASCII is invariant under all normalization forms.
        for form in [NormalForm::Nfd, NormalForm::Nfc, NormalForm::Nfkd, NormalForm::Nfkc] {
            let source = "Hello, world! 123";
            let mut dest = vec![0u8; source.len() * 11];
            let len = sz::utf8_normalize(source, form, &mut dest).unwrap();
            assert_eq!(&dest[..len], source.as_bytes(), "ASCII unchanged under {:?}", form);
        }

        // CAFE_NFC has precomposed é, U+00E9; NFC → NFC is a no-op, emitting the same bytes.
        {
            let mut dest = vec![0u8; CAFE_NFC.len() * 11];
            let len = sz::utf8_normalize(CAFE_NFC, NormalForm::Nfc, &mut dest).unwrap();
            assert_eq!(&dest[..len], CAFE_NFC.as_bytes(), "café NFC→NFC unchanged");
        }

        // CAFE_NFD has decomposed é (base 'e' + combining acute U+0301); NFD → NFC must produce
        // the precomposed form.
        {
            let mut dest = vec![0u8; CAFE_NFD.len() * 11];
            let len = sz::utf8_normalize(CAFE_NFD, NormalForm::Nfc, &mut dest).unwrap();
            assert_eq!(&dest[..len], CAFE_NFC.as_bytes(), "café NFD→NFC gives precomposed form");
        }

        // NFD of the precomposed form must give the decomposed form.
        {
            let mut dest = vec![0u8; CAFE_NFC.len() * 11];
            let len = sz::utf8_normalize(CAFE_NFC, NormalForm::Nfd, &mut dest).unwrap();
            assert_eq!(&dest[..len], CAFE_NFD.as_bytes(), "café NFC→NFD gives decomposed form");
        }

        // Ligature U+FB03 ﬃ: NFKD and NFKC both decompose to "ffi".
        let ligature = "\u{FB03}"; // 3 bytes: 0xEF 0xAC 0x83
        {
            let mut dest = vec![0u8; ligature.len() * 11];
            let len = sz::utf8_normalize(ligature, NormalForm::Nfkd, &mut dest).unwrap();
            assert_eq!(&dest[..len], b"ffi", "ligature NFKD → ffi");
        }
        {
            let mut dest = vec![0u8; ligature.len() * 11];
            let len = sz::utf8_normalize(ligature, NormalForm::Nfkc, &mut dest).unwrap();
            assert_eq!(&dest[..len], b"ffi", "ligature NFKC → ffi");
        }
        {
            let source = "Stra\u{DF}e";
            let mut dest = vec![0u8; source.len() * 11];
            let len = sz::utf8_normalize(source, NormalForm::NfkcCasefold, &mut dest).unwrap();
            assert_eq!(&dest[..len], b"strasse", "NFKC_Casefold folds the sharp s");
        }

        // Idempotence: normalize(normalize(x, NFC), NFC) == normalize(x, NFC).
        {
            let source = CAFE_NFD;
            let mut first = vec![0u8; source.len() * 11];
            let first_len = sz::utf8_normalize(source, NormalForm::Nfc, &mut first).unwrap();
            let first_result = first[..first_len].to_vec();

            let mut second = vec![0u8; first_len * 11];
            let second_len = sz::utf8_normalize(&first_result[..], NormalForm::Nfc, &mut second).unwrap();
            assert_eq!(&second[..second_len], &first_result[..], "NFC is idempotent");
        }

        // Refused below the worst case although this input fits, as the kernel takes no capacity.
        let mut short = vec![0u8; CAFE_NFC.len() * 3 - 1];
        assert_eq!(
            status_of(sz::utf8_normalize(CAFE_NFC, NormalForm::Nfc, &mut short)),
            Some(sz::Status::UnexpectedDimensions)
        );
    }

    #[test]
    fn utf8_find_denormalized_locates_the_first_violation() {
        // NFC string: precomposed é — no violation.
        assert_eq!(sz::utf8_find_denormalized(CAFE_NFC, NormalForm::Nfc), None, "NFC string has no NFC violation");

        // NFD string: decomposed e + combining acute U+0301.
        // The combining mark violates NFC: it should be composed with the preceding base.
        assert_eq!(sz::utf8_find_denormalized(CAFE_NFD, NormalForm::Nfc), Some(4), "the combining mark breaks NFC");
        assert_eq!(sz::utf8_find_denormalized(CAFE_NFC, NormalForm::Nfd), Some(3), "the precomposed é breaks NFD");

        // NFC string has no NFD violation only if it contains no precomposed characters.
        // ASCII is valid NFD.
        assert_eq!(sz::utf8_find_denormalized("hello", NormalForm::Nfd), None, "pure ASCII has no NFD violation");
    }
}
