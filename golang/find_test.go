// Substring and byte-set search against the standard strings package.
//
// File: golang/find_test.go
// Author: Ash Vardanian
// Date: September 25, 2026

package sz_test

import (
	"strings"
	"testing"

	sz "github.com/ashvardanian/stringzilla/golang"
)

// TestContains verifies that the Contains function behaves as expected.
func TestContains(t *testing.T) {
	tests := []struct {
		s, substr string
		want      bool
	}{
		{"test", "s", true},
		{"test", "test", true},
		{"test", "zest", false},
		{"test", "z", false},
		{"", "", true},
		{"test", "", true},
	}

	for _, tt := range tests {
		if got := sz.Contains(tt.s, tt.substr); got != tt.want {
			t.Errorf("Contains(%q, %q) = %v, want %v", tt.s, tt.substr, got, tt.want)
		}
	}
}

// TestFind compares our binding's Find against the standard strings.Index.
func TestFind(t *testing.T) {
	// We'll use both a long string and some simple cases.
	longStr := strings.Repeat("0123456789", 100000) + "something"
	tests := []struct {
		s, substr string
	}{
		{longStr, "some"},
		{"test", ""},
		{"test", "t"},
		{"test", "s"},
		{"test", "z"},
	}

	for _, tt := range tests {
		std := strings.Index(tt.s, tt.substr)
		got := int(sz.Find(tt.s, tt.substr))
		if got != std {
			t.Errorf("Find(%q, %q) = %d, want %d", tt.s, tt.substr, got, std)
		}
	}
}

// TestRFind compares our binding's RFind against the standard strings.LastIndex.
func TestRFind(t *testing.T) {
	tests := []struct {
		s, substr string
	}{
		{"test", "t"},
		{"test", "s"},
		{"test", ""},
		{"test", "z"},
	}

	for _, tt := range tests {
		std := strings.LastIndex(tt.s, tt.substr)
		got := int(sz.RFind(tt.s, tt.substr))
		if got != std {
			t.Errorf("RFind(%q, %q) = %d, want %d", tt.s, tt.substr, got, std)
		}
	}
}

// TestFindByte compares our binding's FindByte against the standard strings.IndexByte.
func TestFindByte(t *testing.T) {
	tests := []struct {
		s string
		c byte
	}{
		{"test", 't'},
		{"test", 's'},
		{"test", 'z'},
	}

	for _, tt := range tests {
		std := strings.IndexByte(tt.s, tt.c)
		got := int(sz.FindByte(tt.s, tt.c))
		if got != std {
			t.Errorf("FindByte(%q, %q) = %d, want %d", tt.s, string(tt.c), got, std)
		}
	}
}

// TestRFindByte compares our binding's RFindByte against the standard
// strings.LastIndexByte.
func TestRFindByte(t *testing.T) {
	tests := []struct {
		s string
		c byte
	}{
		{"test", 't'},
		{"test", 's'},
		{"test", 'z'},
	}

	for _, tt := range tests {
		std := strings.LastIndexByte(tt.s, tt.c)
		got := int(sz.RFindByte(tt.s, tt.c))
		if got != std {
			t.Errorf("RFindByte(%q, %q) = %d, want %d", tt.s, string(tt.c), got, std)
		}
	}
}

// TestFindByteset compares our binding's FindByteset against the standard strings.IndexAny.
func TestFindByteset(t *testing.T) {
	tests := []struct {
		s, byteset string
	}{
		{"test", "st"},
		{"west east", "ta"},
		{"test", "z"},
	}

	for _, tt := range tests {
		std := strings.IndexAny(tt.s, tt.byteset)
		got := int(sz.FindByteset(tt.s, tt.byteset))
		if got != std {
			t.Errorf("FindByteset(%q, %q) = %d, want %d", tt.s, tt.byteset, got, std)
		}
	}
}

// TestRFindByteset compares our binding's RFindByteset against the standard strings.LastIndexAny.
func TestRFindByteset(t *testing.T) {
	tests := []struct {
		s, byteset string
	}{
		{"test", "st"},
		{"west east", "ta"},
		{"test", "z"},
	}

	for _, tt := range tests {
		std := strings.LastIndexAny(tt.s, tt.byteset)
		got := int(sz.RFindByteset(tt.s, tt.byteset))
		if got != std {
			t.Errorf("RFindByteset(%q, %q) = %d, want %d", tt.s, tt.byteset, got, std)
		}
	}
}

// TestCount verifies the Count function for overlapping and non-overlapping cases.
func TestCount(t *testing.T) {
	tests := []struct {
		s, substr string
		overlap   bool
		want      int
	}{
		{"aaaaa", "a", false, 5},
		{"aaaaa", "aa", false, 2},
		{"aaaaa", "aa", true, 4},
		{"", "", false, 1},    // empty substring counts as len("") + 1
		{"", "", true, 1},     // overlap flag doesn't affect empty-substring semantics
		{"abc", "", false, 4}, // empty substring counts as len("abc") + 1
		{"", "a", false, 0},   // non-empty needle in empty haystack
	}

	for _, tt := range tests {
		got := int(sz.Count(tt.s, tt.substr, tt.overlap))
		if got != tt.want {
			t.Errorf("Count(%q, %q, %v) = %d, want %d", tt.s, tt.substr, tt.overlap, got, tt.want)
		}
	}
}
