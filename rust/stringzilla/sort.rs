//! Argument-sorting of string sequences.
//!
//! File: rust/stringzilla/sort.rs
//! Author: Ash Vardanian
//! Date: August 7, 2026

use super::*;

/// Knobs for [`sort_order`] and [`sort_order_by`].
///
/// The default is a full, ascending, byte-lexicographic, __stable__ sort (equal elements keep their
/// input order). Tweak the public fields directly or chain the builder methods:
///
/// ```rust
/// use stringzilla as sz;
///
/// let descending = sz::SortOrderOptions::default().reversed();
/// let top_10_folded = sz::SortOrderOptions { uncased: true, top: Some(10), ..Default::default() };
/// # let _ = (descending, top_10_folded);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SortOrderOptions {
    /// Sort in descending order; equal elements still keep their input order, as the
    /// sort is stable.
    pub reverse: bool,
    /// Order under Unicode case-folding instead of raw bytes.
    pub uncased: bool,
    /// Only fully order the leading `Some(k)` elements (top-K / partial sort); `None` sorts
    /// everything. The remaining entries of `order` stay a valid - but arbitrary - permutation of
    /// the leftover indices.
    pub top: Option<usize>,
}

impl SortOrderOptions {
    /// Sort in descending order.
    pub const fn reversed(mut self) -> Self {
        self.reverse = true;
        self
    }
    /// Order under Unicode case-folding instead of raw bytes.
    pub const fn uncased(mut self) -> Self {
        self.uncased = true;
        self
    }
    /// Only fully order the leading `count` elements (top-K / partial sort).
    pub const fn top(mut self, count: usize) -> Self {
        self.top = Some(count);
        self
    }
}

/// Computes the permutation that sorts `data` by its byte-slice representations.
///
/// The caller supplies an output buffer `order` of length at least `data.len()`, or gets
/// [`Status::UnexpectedDimensions`]; on success the sorted permutation indices are written into its
/// first `data.len()` slots. See [`SortOrderOptions`] for descending, uncased, and top-K variants.
///
/// # Example
///
/// ```rust
/// use stringzilla as sz;
///
/// let fruits = ["banana", "apple", "cherry"];
/// let mut order = [0; 3];
/// sz::sort_order(&fruits, &mut order, Default::default()).expect("sort failed");
/// assert_eq!(&order, &[1, 0, 2]); // "apple", "banana", "cherry"
///
/// // Descending, uncased:
/// let labels = ["beta", "Alpha", "BETA"];
/// let mut order = [0; 3];
/// sz::sort_order(&labels, &mut order, sz::SortOrderOptions::default().reversed().uncased()).unwrap();
/// assert_eq!(labels[order[0]], "beta"); // "beta"/"BETA" (fold-equal) before "Alpha", stable on ties
/// ```
pub fn sort_order<Element: AsRef<[u8]>>(
    data: &[Element],
    order: &mut [usize],
    options: SortOrderOptions,
) -> Result<()> {
    sort_order_by(data, |item| item.as_ref(), order, options)
}

/// Computes the permutation that sorts `data` by a byte-slice `key` of each element.
///
/// `order` must hold at least `data.len()` entries, as in [`sort_order`]. `key` runs inside the C
/// call, where a panic cannot unwind and aborts the process.
///
/// # Example
///
/// ```rust
/// use stringzilla as sz;
///
/// struct Person { name: &'static str, age: u32 }
/// let people = [
///     Person { name: "Charlie", age: 20 },
///     Person { name: "Alice", age: 25 },
///     Person { name: "Bob", age: 30 },
/// ];
/// let mut order = [0; 3];
/// sz::sort_order_by(&people, |person| person.name.as_bytes(), &mut order, Default::default()).expect("sort failed");
/// assert_eq!(&order, &[1, 2, 0]); // "Alice", "Bob", "Charlie"
/// ```
pub fn sort_order_by<Element, Key>(
    data: &[Element],
    key: Key,
    order: &mut [usize],
    options: SortOrderOptions,
) -> Result<()>
where
    Key: Fn(&Element) -> &[u8],
{
    let order = order
        .get_mut(..data.len())
        .ok_or(fail(Status::UnexpectedDimensions, "the order must hold one entry per string"))?;
    let top_count = options.top.unwrap_or(0);
    let reverse = options.reverse as i32;
    let kernel = if options.uncased { sz_sort_uncased_order_best } else { sz_sort_order_best };
    with_strings_by(data, key, |strings| unsafe {
        kernel(
            strings,
            top_count,
            reverse,
            order.as_mut_ptr(),
            core::ptr::null(),
            Capabilities::CPUS.bits(),
            core::ptr::null_mut(),
        )
    })
    .check()
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use alloc::vec;
    use alloc::vec::Vec;

    use crate as sz;
    use crate::testing::status_of;

    #[test]
    fn sort_order_orders_strings_lexicographically() {
        // Test with a slice of string literals.
        let fruits = ["banana", "apple", "cherry"];
        let mut order = [0; 3]; // output buffer must be at least fruits.len()
        sz::sort_order(&fruits, &mut order, Default::default()).expect("sort_order failed");

        // Reconstruct sorted order using the returned indices.
        let sorted_from_api: Vec<_> = order.iter().map(|&i| fruits[i]).collect();

        // Compute expected order using the standard sort.
        let mut expected = fruits.to_vec();
        expected.sort();

        assert_eq!(sorted_from_api, expected);

        let mut short_order = [0; 2];
        assert_eq!(
            status_of(sz::sort_order(&fruits, &mut short_order, Default::default())),
            Some(sz::Status::UnexpectedDimensions)
        );
    }

    #[test]
    fn sort_order_by_orders_custom_types_by_key() {
        // Define a custom type.
        #[derive(Debug)]
        #[allow(dead_code)]
        struct Person {
            name: &'static str,
            age: u32, //? We won't use this field for intersection
        }

        let people =
            [Person { name: "Charlie", age: 30 }, Person { name: "Alice", age: 25 }, Person { name: "Bob", age: 40 }];
        let mut order = [0; 3];
        sz::sort_order_by(&people, |person| person.name.as_bytes(), &mut order, Default::default())
            .expect("sort_order_by failed");

        let sorted_from_api: Vec<_> = order.iter().map(|&i| people[i].name).collect();

        // Compute expected order using standard sorting on the names.
        let mut expected: Vec<_> = people.iter().map(|p| p.name).collect();
        expected.sort();

        assert_eq!(sorted_from_api, expected);
    }

    #[test]
    fn sort_order_reverse_is_stable() {
        // Two equal "beta"s must keep their input order even when sorting descending.
        let labels = ["beta", "alpha", "beta", "gamma"];
        let mut order = [0; 4];
        sz::sort_order(&labels, &mut order, sz::SortOrderOptions::default().reversed()).expect("sort_order failed");
        let sorted: Vec<_> = order.iter().map(|&i| labels[i]).collect();
        assert_eq!(sorted, vec!["gamma", "beta", "beta", "alpha"]);
        // Stability: the first "beta", at index 0, precedes the second, at index 2.
        let beta_positions: Vec<_> = order.iter().filter(|&&i| labels[i] == "beta").copied().collect();
        assert_eq!(beta_positions, vec![0, 2]);
    }

    #[test]
    fn sort_order_top_sorts_only_the_smallest_prefix() {
        let words = ["delta", "alpha", "echo", "bravo", "charlie"];
        let mut order = [0; 5];
        sz::sort_order(&words, &mut order, sz::SortOrderOptions::default().top(2)).expect("sort_order failed");
        // Only the first two entries are guaranteed sorted, being the two smallest.
        assert_eq!(words[order[0]], "alpha");
        assert_eq!(words[order[1]], "bravo");
        // `order` is still a full permutation.
        let mut seen = order.to_vec();
        seen.sort();
        assert_eq!(seen, vec![0, 1, 2, 3, 4]);
    }

    #[test]
    fn sort_order_uncased_keeps_fold_equal_strings_in_input_order() {
        let labels = ["Banana", "apple", "BANANA", "Apple"];
        let mut order = [0; 4];
        sz::sort_order(&labels, &mut order, sz::SortOrderOptions::default().uncased()).expect("sort_order failed");
        let sorted: Vec<_> = order.iter().map(|&i| labels[i]).collect();
        // Fold-equal strings group together and stay in input order:
        // "apple","Apple" then "Banana","BANANA".
        assert_eq!(sorted, vec!["apple", "Apple", "Banana", "BANANA"]);
    }
}
