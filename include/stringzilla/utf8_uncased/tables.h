/**
 *  @file include/stringzilla/utf8_uncased/tables.h
 *  @author Ash Vardanian
 *  @date December 30, 2026
 *  @brief Which profiles misread the letters folding to a rune, for choosing a needle's window.
 *
 *  A profile misreads a letter when its fold leaves other bytes than Unicode case folding does. If
 *  its alarm stays silent, the profile is blind to the letter, and its windows must avoid the runes
 *  the letter folds to. If it alarms, the serial scan takes over, and only the lead byte matters.
 *
 *  An entry of the run list is a run's first rune shifted left by five, with an index into the
 *  traits in the low bits, and a run lasts up to the next entry. A letter folding to several runes
 *  that are common on their own, like 'ﬁ', is kept as pairs of neighbors, and
 *  @c sz_utf8_uncased_in_pair_k tells to look for them. Only the array contents are generated, from
 *  Unicode 17.0.0 and the folds and alarms of every tier with vectorized profiles, Ice Lake,
 *  Haswell, NEON, SVE2, RVV and WebAssembly:
 *
 *  @code{.c}
 *  for (sz_rune_t rune = 0; rune != 0x110000; ++rune) { // Skipping surrogates
 *      sz_size_t const count = sz_unicode_fold_codepoint_(rune, folded);
 *      sz_utf8_uncased_traits_t misread = {0, 0};
 *      for (each tier, and each script from 1 to 8) {
 *          // The alarm on a register with `rune` in it, and the one rune its fold leaves, if any
 *          int const alarms = look(tier, script, rune, &seen);
 *          if (count == 1 && seen == folded[0]) continue;
 *          sz_utf8_uncased_traits_t traits = {0, 0};
 *          if (alarms) traits.relevant_leads = 1u << (lead_byte(rune) & 15);
 *          else traits.blind = 1u << script;
 *          merge(&misread, traits);
 *          if (seen != rune) merge(&runes[seen], traits);
 *      }
 *      if (count == 1) merge(&runes[folded[0]], misread);
 *      else if (folded[0] < 0x80 || folded[0] == 0x2BC || is_armenian(folded[0]))
 *          for (sz_size_t index = 1; index != count; ++index)
 *              merge(&pairs[folded[index - 1]][folded[index]], misread),
 *                  runes[folded[index - 1]].blind |= sz_utf8_uncased_in_pair_k,
 *                  runes[folded[index]].blind |= sz_utf8_uncased_in_pair_k;
 *      else
 *          for (sz_size_t index = 0; index != count; ++index)
 *              merge(&runes[folded[index]], misread);
 *  }
 *  for (sz_rune_t rune = 0, last = 0; rune != 0x110000; ++rune) {
 *      if (folds_to_another(rune)) continue; // Never looked up
 *      sz_u32_t const value = index_of(run_traits, runes[rune]);
 *      if (rune < 0x80) ascii_values[rune] = value;
 *      if (!rune || (rune >= 0x80 && value != last)) runs[runs_count++] = rune << 5 | value;
 *      last = value;
 *  }
 *  @endcode
 */
#ifndef STRINGZILLA_UTF8_UNCASED_TABLES_H_
#define STRINGZILLA_UTF8_UNCASED_TABLES_H_

#include "stringzilla/types.h" // `sz_u16_t`

#ifdef __cplusplus
extern "C" {
#endif

enum {

    /** Low bits of a run entry holding its value. */
    sz_utf8_uncased_run_value_bits_k = 5,

    /** Set in @c blind, where no profile has a bit, of a rune @c sz_utf8_uncased_pairs_ lists. */
    sz_utf8_uncased_in_pair_k = 1,
};

/** What the profiles make of the text letters that fold to a rune, or to a pair of them. */
typedef struct sz_utf8_uncased_traits_t {

    /** A bit per profile that silently misreads one of the letters. */
    sz_u16_t blind;

    /** A bit per low nibble of the lead bytes of the letters some profile alarms on. */
    sz_u16_t relevant_leads;
} sz_utf8_uncased_traits_t;

/** Neighboring runes that one text letter folds to. */
typedef struct sz_utf8_uncased_pair_t {
    sz_u16_t first, second;
    sz_utf8_uncased_traits_t traits;
} sz_utf8_uncased_pair_t;

/** Runs of runes that share their traits, where ASCII has its own table below. */
STRINGZILLA_CONSTANT sz_u32_t const sz_utf8_uncased_runs_[275] = {
    0x0,      0x1C04,   0x1CA5,   0x1CC4,   0x1EE0,   0x1F04,   0x1FE6,   0x2027,   0x2620,   0x2667,   0x2708,
    0x2747,   0x2809,   0x2847,   0x2F4A,   0x300B,   0x31A0,   0x324B,   0x342C,   0x346B,   0x3540,   0x35AB,
    0x360C,   0x368B,   0x3740,   0x37AB,   0x37C0,   0x37EB,   0x3800,   0x38CB,   0x3BAD,   0x3BEB,   0x4420,
    0x446B,   0x4680,   0x478B,   0x4A6D,   0x4AA0,   0x4ACD,   0x4B00,   0x4B2D,   0x4B40,   0x4B6D,   0x4B8B,
    0x4BA0,   0x4C0D,   0x4C2B,   0x4C40,   0x4C6D,   0x4C8B,   0x4CE0,   0x4D0D,   0x4D4B,   0x4DA0,   0x4DED,
    0x4E00,   0x4E2B,   0x4E4D,   0x4E60,   0x4EAD,   0x4EC0,   0x4FAB,   0x4FC0,   0x500D,   0x5020,   0x504B,
    0x506D,   0x5080,   0x50EB,   0x510D,   0x512B,   0x514D,   0x518B,   0x51A0,   0x524D,   0x5260,   0x53AB,
    0x53E0,   0x5781,   0x57A0,   0x57C1,   0x57E0,   0x600E,   0x602F,   0x6040,   0x60E1,   0x6110,   0x6120,
    0x6141,   0x6160,   0x6181,   0x61A0,   0x626E,   0x6280,   0x6621,   0x6640,   0x684E,   0x6860,   0x6E31,
    0x6E80,   0x6EF1,   0x6F00,   0x6F6B,   0x6FC0,   0x758E,   0x75B2,   0x75CE,   0x75F2,   0x762E,   0x7653,
    0x7672,   0x76B3,   0x76D2,   0x76EE,   0x7713,   0x7734,   0x7753,   0x7772,   0x7813,   0x7835,   0x7872,
    0x78AF,   0x78D3,   0x78F2,   0x7936,   0x7952,   0x79CE,   0x7A40,   0x7AEB,   0x7E71,   0x7EC0,   0x7F0B,
    0x7F80,   0x8617,   0x8658,   0x8677,   0x8698,   0x86B7,   0x87D8,   0x87F7,   0x8838,   0x8877,   0x8958,
    0x8977,   0x8C2B,   0x8C79,   0x8CAB,   0x9040,   0x916B,   0xA600,   0xAC3A,   0xACBB,   0xACDA,   0xAD7B,
    0xAD9A,   0xADBB,   0xADDA,   0xAE9B,   0xAEBA,   0xAEDB,   0xAEFA,   0xAFDB,   0xAFFA,   0xB05B,   0xB07A,
    0xB100,   0x21A1C,  0x21F60,  0x21FBC,  0x22000,  0x2740B,  0x27E0E,  0x27EC0,  0x3915C,  0x39160,  0x3AF2B,
    0x3AF40,  0x3AFAB,  0x3AFC0,  0x3B1CB,  0x3B1E0,  0x3C03D,  0x3D380,  0x3D43D,  0x3E00E,  0x3E2C0,  0x3E40E,
    0x3E8C0,  0x3EA2E,  0x3EB00,  0x3EC0E,  0x3EFC0,  0x3F60E,  0x3F6A0,  0x3FA0E,  0x3FA80,  0x3FC0E,  0x3FDA0,
    0x429DE,  0x429E0,  0x42E0B,  0x43000,  0x4308B,  0x430A0,  0x49A0B,  0x49D40,  0x5860B,  0x58E20,  0x58E6B,
    0x58E80,  0x58ECB,  0x58EE0,  0x5902B,  0x59C80,  0x59D8B,  0x59DE0,  0x59E6B,  0x59E80,  0x5A01C,  0x5A40E,
    0x5A4C0,  0x5A4EE,  0x5A500,  0x5A5AE,  0x5A5C0,  0x14C82B, 0x14C979, 0x14C9AB, 0x14CDC0, 0x14D02B, 0x14D380,
    0x14E46B, 0x14E600, 0x14E66B, 0x14EE00, 0x14EF4B, 0x14F100, 0x14F18B, 0x14F1C0, 0x14F22B, 0x14F2A0, 0x14F2EB,
    0x14F5E0, 0x14F6AB, 0x14FBA0, 0x14FECB, 0x14FEE0, 0x156A6B, 0x156A80, 0x1FE82B, 0x1FEB60, 0x20850B, 0x208A00,
    0x209B0B, 0x209F80, 0x20B2EB, 0x20B440, 0x20B46B, 0x20B640, 0x20B66B, 0x20B740, 0x20B76B, 0x20B7A0, 0x21980B,
    0x219E60, 0x21AE0B, 0x21B0C0, 0x23180B, 0x231C00, 0x2DCC0B, 0x2DD000, 0x2DD76B, 0x2DDA80, 0x3D244B, 0x3D2880};

/** The distinct traits that runs and ASCII letters index. */
STRINGZILLA_CONSTANT sz_utf8_uncased_traits_t const sz_utf8_uncased_run_traits_[31] = {
    {0x0, 0x0},      {0x1, 0x0},      {0x152, 0x4},    {0x173, 0x20},   {0x172, 0x0}, {0x172, 0x4},    {0x1F2, 0x20},
    {0x176, 0x0},    {0x80, 0x0},     {0x1F6, 0x10},   {0x1F6, 0x0},    {0x1FE, 0x0}, {0x17E, 0x0},    {0x1FE, 0x40},
    {0x1DE, 0x2},    {0x1DE, 0x4002}, {0x1DF, 0x4002}, {0x1DE, 0x2000}, {0x1DE, 0x0}, {0x1DE, 0x8000}, {0x1DE, 0x6002},
    {0x1DE, 0x8002}, {0x1DE, 0x6},    {0x1EE, 0x0},    {0x1EE, 0x2},    {0x1FE, 0x2}, {0x1BE, 0x0},    {0x1BF, 0x0},
    {0xDE, 0x2},     {0x15E, 0x2},    {0x156, 0x4}};

/** Every pair, for the runes marked @c sz_utf8_uncased_in_pair_k. */
STRINGZILLA_CONSTANT sz_utf8_uncased_pair_t const sz_utf8_uncased_pairs_[19] = {
    {'s', 's', {0x17A, 0xA}},        {'i', 0x307, {0x1F6, 0x10}},     {0x2BC, 'n', {0x1FE, 0x20}},
    {'j', 0x30C, {0x1FE, 0x0}},      {0x565, 0x582, {0x1BE, 0x40}},   {'h', 0x331, {0x15A, 0x2}},
    {'t', 0x308, {0x15A, 0x2}},      {'w', 0x30A, {0x15A, 0x2}},      {'y', 0x30A, {0x15A, 0x2}},
    {'a', 0x2BE, {0x15A, 0x2}},      {'f', 'f', {0x132, 0x8000}},     {'f', 'i', {0x132, 0x8000}},
    {'f', 'l', {0x132, 0x8000}},     {'s', 't', {0x132, 0x8000}},     {0x574, 0x576, {0x132, 0x8000}},
    {0x574, 0x565, {0x132, 0x8000}}, {0x574, 0x56B, {0x132, 0x8000}}, {0x57E, 0x576, {0x132, 0x8000}},
    {0x574, 0x56D, {0x132, 0x8000}}};

/** Indices of the traits of the 128 ASCII runes. */
STRINGZILLA_CONSTANT sz_u8_t const sz_utf8_uncased_ascii_values_[128] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 2, 1, 0, 1, 0, 0, 0, 0, 3, 1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0};

#ifdef __cplusplus
}
#endif

#endif // STRINGZILLA_UTF8_UNCASED_TABLES_H_
