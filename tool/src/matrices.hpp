#pragma once
#include <cstdint>
#include <array>

namespace chronoclade {

// Alphabet encoding:
// 0:A 1:R 2:N 3:D 4:C 5:Q 6:E 7:G 8:H 9:I
// 10:L 11:K 12:M 13:F 14:P 15:S 16:T 17:W 18:Y 19:V
// 20:B 21:Z 22:X 23:SENTINEL
static constexpr int ALPHA_SIZE = 24;

inline constexpr std::array<uint8_t, 256> make_aa_table() {
    std::array<uint8_t, 256> t{};
    for (int i = 0; i < 256; ++i) t[i] = 22; // X
    auto set = [&](char c, uint8_t v) {
        t[static_cast<unsigned char>(c)] = v;
        if (c >= 'A' && c <= 'Z') {
            t[static_cast<unsigned char>(c + 32)] = v;
        }
    };
    set('A', 0);  set('R', 1);  set('N', 2);  set('D', 3);  set('C', 4);
    set('Q', 5);  set('E', 6);  set('G', 7);  set('H', 8);  set('I', 9);
    set('L', 10); set('K', 11); set('M', 12); set('F', 13); set('P', 14);
    set('S', 15); set('T', 16); set('W', 17); set('Y', 18); set('V', 19);
    set('B', 20); set('Z', 21); set('X', 22);
    set('U', 4);  // Sec -> Cys
    set('O', 11); // Pyl -> Lys
    set('J', 10); // Xle -> Leu
    return t;
}

inline constexpr auto AA_ENCODE = make_aa_table();

// 11-letter reduced alphabet (0..10, 11 = invalid)
inline constexpr std::array<uint8_t, ALPHA_SIZE> REDUCED_11 = {
    0,  // A (A,S,T)
    9,  // R (K,R)
    2,  // N (D,N,B)
    2,  // D
    1,  // C (C)
    3,  // Q (E,Q,Z)
    3,  // E
    6,  // G (G)
    7,  // H (H)
    8,  // I (I,L,V,M)
    8,  // L
    9,  // K
    8,  // M
    4,  // F (F,Y)
    10, // P (P)
    0,  // S
    0,  // T
    5,  // W (W)
    4,  // Y
    8,  // V
    2,  // B
    3,  // Z
    11, // X
    11  // SENTINEL
};

// 10-letter Murphy10-style reduced alphabet unifying all aromatics {F,Y,W} (0..9, 10 = invalid)
inline constexpr std::array<uint8_t, ALPHA_SIZE> REDUCED_10 = {
    0,  // A (A,S,T)
    8,  // R (K,R)
    2,  // N (D,N,B)
    2,  // D
    1,  // C (C)
    3,  // Q (E,Q,Z)
    3,  // E
    5,  // G (G)
    6,  // H (H)
    7,  // I (I,L,V,M)
    7,  // L
    8,  // K
    7,  // M
    4,  // F (F,Y,W)
    9,  // P (P)
    0,  // S
    0,  // T
    4,  // W (F,Y,W)
    4,  // Y (F,Y,W)
    7,  // V
    2,  // B
    3,  // Z
    10, // X
    10  // SENTINEL
};

// Balanced 12-letter reduced alphabet (max class freq ~14%, sum p^2 = 0.098) for ultra-fast primary search:
// 0:A  1:S,T  2:C  3:D,N,B  4:E,Q,Z  5:F,Y,W  6:G  7:H  8:I,V  9:L,M  10:K,R  11:P  12:invalid
inline constexpr std::array<uint8_t, ALPHA_SIZE> BALANCED_12 = {
    0,  // A
    10, // R
    3,  // N
    3,  // D
    2,  // C
    4,  // Q
    4,  // E
    6,  // G
    7,  // H
    8,  // I (I,V)
    9,  // L (L,M)
    10, // K
    9,  // M (L,M)
    5,  // F (F,Y,W)
    11, // P
    1,  // S (S,T)
    1,  // T (S,T)
    5,  // W (F,Y,W)
    5,  // Y (F,Y,W)
    8,  // V (I,V)
    3,  // B
    4,  // Z
    12, // X
    12  // SENTINEL
};

// Standard BLOSUM62 scoring matrix (24x24, row/col 23 = sentinel -16)
alignas(64) inline constexpr int8_t BLOSUM62[ALPHA_SIZE][ALPHA_SIZE] = {
//   A  R  N  D  C  Q  E  G  H  I  L  K  M  F  P  S  T  W  Y  V  B  Z  X  *
    { 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-2,-1, 0,-16}, // A
    {-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-1, 0,-1,-16}, // R
    {-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3, 3, 0,-1,-16}, // N
    {-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3, 4, 1,-1,-16}, // D
    { 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-3,-3,-2,-16}, // C
    {-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2, 0, 3,-1,-16}, // Q
    {-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-16}, // E
    { 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-1,-2,-1,-16}, // G
    {-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3, 0, 0,-1,-16}, // H
    {-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-3,-3,-1,-16}, // I
    {-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-4,-3,-1,-16}, // L
    {-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2, 0, 1,-1,-16}, // K
    {-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-3,-1,-1,-16}, // M
    {-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-3,-3,-1,-16}, // F
    {-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-2,-1,-2,-16}, // P
    { 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2, 0, 0, 0,-16}, // S
    { 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0,-1,-1, 0,-16}, // T
    {-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-4,-3,-2,-16}, // W
    {-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-3,-2,-1,-16}, // Y
    { 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-3,-2,-1,-16}, // V
    {-2,-1, 3, 4,-3, 0, 1,-1, 0,-3,-4, 0,-3,-3,-2, 0,-1,-4,-3,-3, 4, 1,-1,-16}, // B
    {-1, 0, 0, 1,-3, 3, 4,-2, 0,-3,-3, 1,-1,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-16}, // Z
    { 0,-1,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-2, 0, 0,-2,-1,-1,-1,-1,-1,-16}, // X
    {-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16,-16}
};

static constexpr int GAP_OPEN_EXT = 12; // 11 open + 1 extend for first gap residue
static constexpr int GAP_EXT = 1;
static constexpr double KA_LAMBDA = 0.267;
static constexpr double KA_LN_K = -3.194183212277829; // ln(0.041)
static constexpr double LN2 = 0.69314718055994530942;

inline double raw_to_bits(double raw_score) {
    if (raw_score <= 0.0) return 0.0;
    double b = (KA_LAMBDA * raw_score - KA_LN_K) / LN2;
    return (b > 0.0) ? b : 0.0;
}

} // namespace chronoclade
