// src/kernels/cpu/iq_avx2_gemm.inl - IQ4_XS (23) and IQ2_XS (17) expert rows against many tokens, as a packed GEMM.
// Not a header: iq_avx2.cpp includes it once, after its decode helpers.  Opt-in: STRATA_IQ256_GEMM (native_expert.cpp).
//
// The row kernels of iq_avx2_rows.inl decode a 32-value chunk and apply it to the 1-8 tokens of the call at once.  Here
// the two sides are repacked first, the way a matrix product is blocked:
//
//   weights      a row is decoded once into signed int8 values and its int16 sub-scales (a "panel" of kGemmRows rows).
//                Every tile of tokens reads the panel, so a row is decoded once per call and not once per 8 tokens.
//   activations  kGemmTile tokens interleaved chunk by chunk, so the kernel reads one stream and needs one pointer.
//   kernel       one row x one tile: the tile's int32 sums stay in registers over a block, one weight chunk at a time.
//
// The panel lives in the thread's L1 / L2 and is thrown away: the expert in RAM keeps its 2.3 / 4.25 bits a weight.  A
// permanently repacked copy would read more bytes from DRAM, which is what bounds the pool with one or two tokens.
//
// IQ2_XS: |w| <= 43, so u8 activations (q + 128) times signed weights cannot saturate maddubs (255 * 43 * 2 < 32767) and
// no per-token sign is needed; 128 * sum(w * scale) is taken off once per block, lane for lane.  IQ4_XS: |w| <= 127, that
// product would saturate, so it keeps |w| times sign(q, w), whose pairs are at most 2 * 127 * 128 (as in iq_avx2_rows.inl).
//
// The integer sums are those of the rows they replace in every int32 lane, and the float steps are the same in the same
// order, so the results are the same bits: GGML false = iq256_rows / iq256_gu_rows, GGML true = ggml's one-token dot.
//
// Blocked repacking for multi-token CPU rows is an idea of ik_llama.cpp and llama.cpp's repacked kernels (docs/HOW_IT_WORKS.md,
// Credits); no code was taken from either, and the layout here (per call, along the row) is not theirs (stored, 8 rows interleaved).

namespace gemm {

constexpr int kGemmTile = 8;    // tokens a tile: 8 sums + the chunk's weights and scale + a temporary in 16 registers
constexpr int kGemmRows = 32;   // rows a panel, when more than one tile reads it (at most ~180 KB, inside an L2 of 512 KB)

// ---- one packed row: int8 w[nb * 256], the sub-scales, (IQ2_XS) the offset correction, the block scales
template <int TY> struct Packed {
    static constexpr size_t sc_bytes = TY == 23 ? 32 : 256;   // a block: 8 pairs of int16 to broadcast / 8 vectors of 16 int16
    static constexpr size_t fix_bytes = TY == 17 ? 32 : 0;    // a block: -128 * sum(w * scale) per int32 lane
    static size_t bytes(int nb) { return ((size_t) nb * (256 + sc_bytes + fix_bytes + 4) + 63) & ~(size_t) 63; }
    uint8_t* p;
    int nb;
    int8_t* w(int i) const { return (int8_t*) p + (size_t) i * 256; }
    uint8_t* sc(int i) const { return p + (size_t) nb * 256 + (size_t) i * sc_bytes; }
    int32_t* fix(int i) const { return (int32_t*) (p + (size_t) nb * (256 + sc_bytes) + (size_t) i * fix_bytes); }
    float* dx() const { return (float*) (p + (size_t) nb * (256 + sc_bytes + fix_bytes)); }
};

// IQ4_XS: d, scales_h (8 x 2 bits), scales_l (8 x 4 bits), 128 bytes of nibbles.  Values 0-15 of a chunk are the low nibbles
// of its 16 bytes and 16-31 the high ones: the bytes in both lanes, the upper lane shifted by 4, one table lookup.
template <bool GGML>
inline void pack_row(const Packed<23>& o, const uint8_t* row, int pf) {
    const __m256i values = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kvalues_iq4nl));
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const __m128i m4x = _mm256_castsi256_si128(m4);
    const __m256i hi_lane = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    const __m256i sh2 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    for (int i = 0; i < o.nb; ++i) {
        const uint8_t* blk = row + (size_t) i * 136;
        rows_ahead(blk, pf);
        // the eight 6-bit sub-scales, minus 32, each as a pair of equal int16
        const __m128i l = _mm_cvtsi32_si128((int) u32(blk + 4));
        const __m128i lo = _mm_unpacklo_epi8(_mm_and_si128(l, m4x), _mm_and_si128(_mm_srli_epi16(l, 4), m4x));
        const __m256i hi = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) u16(blk + 2) << 4), sh2),
                                            _mm256_set1_epi32(0x30));
        const __m256i ls = _mm256_sub_epi32(_mm256_or_si256(_mm256_cvtepu8_epi32(lo), hi), _mm256_set1_epi32(32));
        _mm256_store_si256((__m256i*) o.sc(i), _mm256_blend_epi16(_mm256_slli_epi32(ls, 16), ls, 0x55));
        for (int k = 0; k < 8; ++k) {
            const __m256i b = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) (blk + 8 + 16 * k)));
            _mm256_store_si256((__m256i*) (o.w(i) + 32 * k),
                               _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srlv_epi32(b, hi_lane), m4)));
        }
        o.dx()[i] = h2f(u16(blk));
    }
}

// IQ2_XS: the decode of row_dot_iq2xs (the 8th sign bit by parity, the sign bytes by one pshufb, scalar grid loads), into memory.
template <bool GGML>
inline void pack_row(const Packed<17>& o, const uint8_t* row, int pf) {
    const __m256i bsel = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    const __m256i shev = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2,
                                          4, 4, 4, 4, 4, 4, 4, 4, 6, 6, 6, 6, 6, 6, 6, 6);
    const __m256i shod = _mm256_add_epi8(shev, _mm256_set1_epi8(8));
    const __m256i bhelp = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, (char) 0x80, (char) 0x80, 0, (char) 0x80, 0, 0, (char) 0x80, (char) 0x80, 0, 0, (char) 0x80, 0, (char) 0x80, (char) 0x80, 0));
    const __m256i m511 = _mm256_set1_epi16(511), one8 = _mm256_set1_epi8(1);
    for (int i = 0; i < o.nb; ++i) {
        const uint8_t* blk = row + (size_t) i * 74;
        rows_ahead(blk, pf);
        __m256i sum = _mm256_setzero_si256();
        for (int jj = 0; jj < 2; ++jj) {   // 128 values (16 u16) a step
            const __m256i q2 = _mm256_loadu_si256((const __m256i*) (blk + 2 + 32 * jj));
            const __m256i p7 = _mm256_srli_epi16(q2, 9);
            const __m256i fsb = _mm256_or_si256(p7, _mm256_shuffle_epi8(bhelp, _mm256_xor_si256(p7, _mm256_srli_epi16(q2, 13))));
            const __m256i s01 = _mm256_permute4x64_epi64(fsb, 0x44), s23 = _mm256_permute4x64_epi64(fsb, 0xEE);
            alignas(32) uint16_t gi[16];
            _mm256_store_si256((__m256i*) gi, _mm256_and_si256(q2, m511));
            for (int h = 0; h < 4; ++h) {
                const int k = 4 * jj + h;
                const __m256i g = _mm256_set_epi64x((long long) iq2xs_grid[gi[4 * h + 3]], (long long) iq2xs_grid[gi[4 * h + 2]],
                                                   (long long) iq2xs_grid[gi[4 * h + 1]], (long long) iq2xs_grid[gi[4 * h]]);
                const __m256i sb = _mm256_shuffle_epi8(h < 2 ? s01 : s23, (h & 1) ? shod : shev);
                const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(sb, bsel), bsel);
                const __m256i w = _mm256_sub_epi8(_mm256_xor_si256(g, neg), neg);
                const __m256i sc = scale_vec(scale_vecs.s16[blk[66 + k]]);
                _mm256_store_si256((__m256i*) (o.w(i) + 32 * k), w);
                _mm256_store_si256((__m256i*) (o.sc(i) + 32 * k), sc);
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(one8, w), sc));
            }
        }
        _mm256_store_si256((__m256i*) o.fix(i), _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(sum, 7)));
        o.dx()[i] = GGML ? h2f(u16(blk)) : h2f(u16(blk)) * 0.125f;   // the constant before the sum or after it, as the rows replaced
    }
}

// ---- one tile of activations: chunk k of token 0, 1, .. NT-1, then chunk k + 1; and the blocks' scales the same way
template <int TY>
inline void pack_acts(const void* const* act, int NT, int nb, uint8_t* u, float* yd) {
    const __m256i flip = _mm256_set1_epi8(TY == 17 ? (char) 0x80 : 0);
    for (int i = 0; i < nb; ++i) {
        for (int k = 0; k < 8; ++k)
            for (int t = 0; t < NT; ++t, u += 32)
                _mm256_store_si256((__m256i*) u, _mm256_xor_si256(flip, _mm256_loadu_si256(
                    (const __m256i*) (((const block_q8_K*) act[t])[i].qs + 32 * k))));
        for (int t = 0; t < NT; ++t) *yd++ = ((const block_q8_K*) act[t])[i].d;
    }
}

// the horizontal sums of eight float accumulators, each in the order of hsum8 (GGML false) or ggml_hsum8 (GGML true)
template <bool GGML>
inline __m256 hsum8x8(const __m256* a) {
    __m256 h[4];
    for (int p = 0; p < 4; ++p)   // token 2p's four lane sums | token 2p+1's
        h[p] = _mm256_add_ps(_mm256_permute2f128_ps(a[2 * p], a[2 * p + 1], 0x20), _mm256_permute2f128_ps(a[2 * p], a[2 * p + 1], 0x31));
    __m256 q[2];
    for (int p = 0; p < 2; ++p)
        q[p] = GGML ? _mm256_add_ps(_mm256_shuffle_ps(h[2 * p], h[2 * p + 1], 0x44), _mm256_shuffle_ps(h[2 * p], h[2 * p + 1], 0xEE))
                    : _mm256_hadd_ps(h[2 * p], h[2 * p + 1]);
    const __m256 s = _mm256_hadd_ps(q[0], q[1]);   // tokens 0 2 4 6 | 1 3 5 7
    return _mm256_permutevar8x32_ps(s, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

#if defined(__GNUC__) && !defined(__clang__)
#define STRATA_GEMM_UNROLL _Pragma("GCC unroll 8")
#else
#define STRATA_GEMM_UNROLL
#endif

// one packed row x one tile of NT tokens -> res[0..8) (the lanes from NT on are zero)
template <int TY, int NT, bool GGML>
void tile_row(const Packed<TY>& o, const uint8_t* u, const float* yd, float* res) {
    __m256 accf[kGemmTile];
    for (int t = 0; t < kGemmTile; ++t) accf[t] = _mm256_setzero_ps();
    for (int i = 0; i < o.nb; ++i) {
        const int8_t* w = o.w(i);
        const uint8_t* sc = o.sc(i);
        __m256i acc[NT];
        STRATA_GEMM_UNROLL
        for (int t = 0; t < NT; ++t)
            acc[t] = TY == 17 ? _mm256_load_si256((const __m256i*) o.fix(i)) : _mm256_setzero_si256();
        for (int k = 0; k < 8; ++k, u += 32 * NT) {
            const __m256i wv = _mm256_load_si256((const __m256i*) (w + 32 * k));
            if constexpr (TY == 17) {
                const __m256i sv = _mm256_load_si256((const __m256i*) (sc + 32 * k));
                STRATA_GEMM_UNROLL
                for (int t = 0; t < NT; ++t)
                    acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(
                        _mm256_maddubs_epi16(_mm256_load_si256((const __m256i*) (u + 32 * t)), wv), sv));
            } else {
                const __m256i sv = _mm256_set1_epi32((int) u32(sc + 4 * k));
                const __m256i aw = _mm256_abs_epi8(wv);
                STRATA_GEMM_UNROLL
                for (int t = 0; t < NT; ++t)
                    acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(
                        _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_load_si256((const __m256i*) (u + 32 * t)), wv)), sv));
            }
        }
        const __m256 dx = _mm256_broadcast_ss(o.dx() + i);
        STRATA_GEMM_UNROLL
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm256_fmadd_ps(_mm256_mul_ps(dx, _mm256_broadcast_ss(yd + t)), _mm256_cvtepi32_ps(acc[t]), accf[t]);
        yd += NT;
    }
    __m256 s = hsum8x8<GGML>(accf);
    if (GGML && TY == 17) s = _mm256_mul_ps(_mm256_set1_ps(0.125f), s);
    _mm256_storeu_ps(res, s);
}

template <int TY> using TileFn = void (*)(const Packed<TY>&, const uint8_t*, const float*, float*);
template <int TY, bool GGML> TileFn<TY> tile_fn(int nt) {
    switch (nt) {
        case 1: return tile_row<TY, 1, GGML>;
        case 2: return tile_row<TY, 2, GGML>;
        case 3: return tile_row<TY, 3, GGML>;
        case 4: return tile_row<TY, 4, GGML>;
        case 5: return tile_row<TY, 5, GGML>;
        case 6: return tile_row<TY, 6, GGML>;
        case 7: return tile_row<TY, 7, GGML>;
        default: return tile_row<TY, 8, GGML>;
    }
}

// the calling thread's buffers, 64-byte aligned, kept from call to call
inline uint8_t* scratch(std::vector<uint8_t>& v, size_t bytes) {
    if (v.size() < bytes + 63) v.resize(bytes + 63);
    return (uint8_t*) (((uintptr_t) v.data() + 63) & ~(uintptr_t) 63);
}

// the call's activations, packed once for all its rows
template <int TY, bool GGML> struct Tiles {
    const uint8_t* u;
    const float* yd;
    int nt, nb, n_tiles;
    TileFn<TY> full, tail;   // `tail`: the last tile's width
    Tiles(const void* const* act, int nt_, int nb_) : nt(nt_), nb(nb_), n_tiles((nt_ + kGemmTile - 1) / kGemmTile) {
        static thread_local std::vector<uint8_t> buf;
        const size_t ub = (size_t) nt * nb * 256;
        uint8_t* b = scratch(buf, ub + (size_t) nt * nb * 4);
        u = b;
        yd = (const float*) (b + ub);
        for (int k = 0; k < n_tiles; ++k)
            pack_acts<TY>(act + k * kGemmTile, width(k), nb, b + tile_at(k) * 256, (float*) (b + ub) + tile_at(k));
        full = tile_fn<TY, GGML>(kGemmTile);
        tail = tile_fn<TY, GGML>(width(n_tiles - 1));
    }
    int width(int k) const { return nt - k * kGemmTile < kGemmTile ? nt - k * kGemmTile : kGemmTile; }
    size_t tile_at(int k) const { return (size_t) k * kGemmTile * nb; }   // tokens before the tile x blocks
    void run(int k, const Packed<TY>& o, float* res) const {
        (k + 1 < n_tiles ? full : tail)(o, u + tile_at(k) * 256, yd + tile_at(k), res + k * kGemmTile);
    }
};

// rows [0, rows) of w (rows <= kGemmRows) against every tile -> res[row * stride + token]
template <int TY, bool GGML>
inline void panel(const uint8_t* w, size_t row_bytes, int rows, const Tiles<TY, GGML>& a, uint8_t* pan, float* res, int stride, int pf) {
    const size_t pb = Packed<TY>::bytes(a.nb);
    const bool keep = a.n_tiles > 1;   // one tile: the same packed row again and again, in L1
    for (int r = 0; r < rows; ++r) {
        const Packed<TY> o{pan + (keep ? (size_t) r * pb : 0), a.nb};
        pack_row<GGML>(o, w + (size_t) r * row_bytes, pf);
        a.run(0, o, res + (size_t) r * stride);
    }
    for (int k = 1; k < a.n_tiles; ++k)
        for (int r = 0; r < rows; ++r) a.run(k, Packed<TY>{pan + (size_t) r * pb, a.nb}, res + (size_t) r * stride);
}

template <int TY, bool GGML>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt, float* const* ff, int r0, int r1) {
    static thread_local std::vector<uint8_t> panb, resb;
    const Tiles<TY, GGML> a(act, nt, n / QK_K);
    const int stride = a.n_tiles * kGemmTile, pf = prefetch_distance();
    uint8_t* pan = scratch(panb, Packed<TY>::bytes(a.nb) * (a.n_tiles > 1 ? kGemmRows : 1));
    float* g = (float*) scratch(resb, (size_t) 2 * kGemmRows * stride * sizeof(float));
    float* u = g + (size_t) kGemmRows * stride;
    for (int r = r0; r < r1; r += kGemmRows) {
        const int rows = r1 - r < kGemmRows ? r1 - r : kGemmRows;
        panel<TY, GGML>(blob + (size_t) r * gu_row, gu_row, rows, a, pan, g, stride, pf);
        panel<TY, GGML>(blob + up_off + (size_t) r * gu_row, gu_row, rows, a, pan, u, stride, pf);
        for (int q = 0; q < rows; ++q)
            for (int t = 0; t < nt; ++t) {
                const float gv = g[(size_t) q * stride + t];
                ff[t][r + q] = (gv / (1.f + std::exp(-gv))) * u[(size_t) q * stride + t];
            }
    }
}

template <int TY, bool GGML>
void dot_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    static thread_local std::vector<uint8_t> panb, resb;
    const Tiles<TY, GGML> a(act, nt, n / QK_K);
    const int stride = a.n_tiles * kGemmTile, pf = prefetch_distance();
    uint8_t* pan = scratch(panb, Packed<TY>::bytes(a.nb) * (a.n_tiles > 1 ? kGemmRows : 1));
    float* s = (float*) scratch(resb, (size_t) kGemmRows * stride * sizeof(float));
    for (int r = r0; r < r1; r += kGemmRows) {
        const int rows = r1 - r < kGemmRows ? r1 - r : kGemmRows;
        panel<TY, GGML>(w + (size_t) r * row_bytes, row_bytes, rows, a, pan, s, stride, pf);
        for (int t = 0; t < nt; ++t)
            for (int q = 0; q < rows; ++q) out[t][r + q] = s[(size_t) q * stride + t];
    }
}

#undef STRATA_GEMM_UNROLL

}  // namespace gemm
