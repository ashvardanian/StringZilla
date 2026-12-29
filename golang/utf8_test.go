// UTF-8 counting, normalization and uncased search, with their benchmarks.
//
// File: golang/utf8_test.go
// Author: Ash Vardanian
// Date: September 25, 2026

package sz_test

import (
	"errors"
	"strings"
	"testing"

	sz "github.com/ashvardanian/stringzilla/golang"
)

func TestUTF8UncasedFold(t *testing.T) {
	folded, err := sz.UTF8UncasedFold("Straße", true)
	if err != nil {
		t.Fatalf("UTF8UncasedFold returned error: %v", err)
	}
	if folded != "strasse" {
		t.Fatalf("UTF8UncasedFold(\"Straße\") = %q, want %q", folded, "strasse")
	}
}

func TestUTF8UncasedSearch(t *testing.T) {
	haystack := "Die Temperaturschwankungen im kosmischen Mikrowellenhintergrund sind ein Maß von etwa 20 µK.\n" +
		"Typografisch sieht man auch: ein Maß von etwa 20 μK."
	needle := "EIN MASS VON ETWA 20 μK"

	firstIndex, firstLength, err := sz.UTF8UncasedSearch(haystack, needle, true)
	if err != nil {
		t.Fatalf("UTF8UncasedSearch returned error: %v", err)
	}
	if firstIndex < 0 || firstLength <= 0 {
		t.Fatalf("UTF8UncasedSearch failed: index=%d length=%d", firstIndex, firstLength)
	}
	firstMatch := haystack[firstIndex : firstIndex+firstLength]
	if firstMatch != "ein Maß von etwa 20 µK" {
		t.Fatalf("first match = %q, want %q", firstMatch, "ein Maß von etwa 20 µK")
	}

	compiledNeedle, err := sz.NewUTF8UncasedNeedle(needle, true)
	if err != nil {
		t.Fatalf("NewUTF8UncasedNeedle returned error: %v", err)
	}

	remainingHaystack := haystack[firstIndex+firstLength:]
	secondIndex, secondLength, err := compiledNeedle.FindIn(remainingHaystack, true)
	if err != nil {
		t.Fatalf("UTF8UncasedNeedle.FindIn returned error: %v", err)
	}
	if secondIndex < 0 || secondLength <= 0 {
		t.Fatalf("UTF8UncasedNeedle.FindIn failed: index=%d length=%d", secondIndex, secondLength)
	}
	secondMatch := remainingHaystack[secondIndex : secondIndex+secondLength]
	if secondMatch != "ein Maß von etwa 20 μK" {
		t.Fatalf("second match = %q, want %q", secondMatch, "ein Maß von etwa 20 μK")
	}

	// A needle built at run time lives on the Go heap, where cgo checks what points at it
	heapNeedle := strings.ToUpper("ein mass")
	if index, _, err := sz.UTF8UncasedSearch(haystack, heapNeedle, false); err != nil || index != firstIndex {
		t.Fatalf("UTF8UncasedSearch with a heap needle = %d, %v, want %d", index, err, firstIndex)
	}
	heapCompiled, _ := sz.NewUTF8UncasedNeedle(heapNeedle, false)
	if index, _, err := heapCompiled.FindIn(haystack, false); err != nil || index != firstIndex {
		t.Fatalf("FindIn with a heap needle = %d, %v, want %d", index, err, firstIndex)
	}

	// An empty needle matches at the start, even of an empty haystack
	if index, length, err := sz.UTF8UncasedSearch("", "", false); index != 0 || length != 0 || err != nil {
		t.Fatalf("UTF8UncasedSearch(\"\", \"\") = %d, %d, %v, want 0, 0, nil", index, length, err)
	}

	// An empty needle still validates the haystack
	if _, _, err := sz.UTF8UncasedSearch("\xff", "", true); !errors.Is(err, sz.ErrInvalidUTF8) {
		t.Fatalf("UTF8UncasedSearch with an empty needle returned %v, want ErrInvalidUTF8", err)
	}
	emptyNeedle, _ := sz.NewUTF8UncasedNeedle("", true)
	if _, _, err := emptyNeedle.FindIn("\xff", true); err != sz.ErrInvalidUTF8 {
		t.Fatalf("FindIn with an empty needle returned %v, want ErrInvalidUTF8", err)
	}
}

// TestUTF8Count verifies SIMD codepoint counting across byte widths.
func TestUTF8Count(t *testing.T) {
	tests := []struct {
		s    string
		want int
	}{
		{"", 0},
		{"hello", 5}, // 1-byte ASCII
		{"héllo", 5}, // é is 2 bytes, 1 codepoint
		{"日本語", 3},   // 3-byte CJK
		{"a👍b", 3},   // 👍 is 4 bytes, 1 codepoint
		{"éé", 2},    // two précomposed é
	}
	for _, tt := range tests {
		if got := sz.UTF8Count(tt.s); got != tt.want {
			t.Errorf("UTF8Count(%q) = %d, want %d", tt.s, got, tt.want)
		}
	}
}

// TestUTF8Normalize verifies NFC composition, NFKC folding, and idempotence.
func TestUTF8Normalize(t *testing.T) {
	// NFC composes base + combining mark: "e" + U+0301 → "é", which is U+00E9.
	if got, err := sz.UTF8Normalize("é", sz.NFC); got != "é" || err != nil {
		t.Errorf("UTF8Normalize(NFC, e+combining acute) = %q, %v, want %q", got, err, "é")
	}
	// NFKC folds the compatibility ligature U+FB01 (ﬁ) to "fi".
	if got, err := sz.UTF8Normalize("ﬁ", sz.NFKC); got != "fi" || err != nil {
		t.Errorf("UTF8Normalize(NFKC, ligature fi) = %q, %v, want %q", got, err, "fi")
	}
	// Idempotence: normalizing an already-NFC string is a no-op.
	nfc, _ := sz.UTF8Normalize("é", sz.NFC)
	if got, _ := sz.UTF8Normalize(nfc, sz.NFC); got != nfc {
		t.Errorf("UTF8Normalize not idempotent: %q -> %q", nfc, got)
	}
	// Empty input.
	if got, err := sz.UTF8Normalize("", sz.NFC); got != "" || err != nil {
		t.Errorf("UTF8Normalize(\"\") = %q, %v, want \"\"", got, err)
	}
}

func BenchmarkUTF8Count(b *testing.B) {
	s := strings.Repeat("Hello, 世界! café 👍 ", 64)
	b.SetBytes(int64(len(s)))
	for i := 0; i < b.N; i++ {
		_ = sz.UTF8Count(s)
	}
}

func BenchmarkUTF8Normalize(b *testing.B) {
	s := strings.Repeat("café é ﬁ ", 64)
	b.SetBytes(int64(len(s)))
	for i := 0; i < b.N; i++ {
		_, _ = sz.UTF8Normalize(s, sz.NFC)
	}
}
