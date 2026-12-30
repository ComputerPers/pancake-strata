// src/kernels/cuda/select_pf_gfx1100.cuh - a long prompt's block selection on gfx1100: block_scores_kernel's and
// block_topk_kernel's cells, for far less work.  Included by qsa_select.cu.
//
// A query's cells are those of its best blocks, some 513 of up to 65,536, and a score is four heads' relu(q . key).
// Most blocks are nowhere near the limit, so they do not need their exact score:
//   1. every block gets an estimate: queries and keys in FP16, one matrix instruction for 16 x 16 x 16 products;
//   2. the estimates give the limit T, the K-th largest.  No estimate is further than E from the block's exact score, so
//      a block above T + 2 E is in, one below T - 2 E is out;
//   3. the blocks between (some 100) get their exact score, block_scores_kernel's to the bit, and the best are in.
// So the cells are the definition's, always.  A query may leave any number of blocks open: they are taken 512 at a time.
//
// E, for a query q and any block k, with q', k' the FP16 values:  |q.k - q'.k'| <= |q - q'| |k| + |q'| |k - k'| for a head
// (Cauchy-Schwarz), relu does not widen it, and the heads add up.  |k| and |k - k'| are the largest of all the blocks'.
// kSums is for the roundings of the FP32 sums over 128 products: at most 192 in an estimate (64 steps of two products) and 136 in an exact score, each
// of no more than 2^-24 of the sum of the products' sizes, which is at most |q| |k|.  It allows for 768 of them.
namespace pick1100 {
constexpr int QS = 64;                       // the queries a group of the estimates holds in its shared memory
constexpr int TILE = 32;                     // the blocks of a wave: one a lane
constexpr int BINS = 4096, STEP = 65536 / BINS;
constexpr int CAP = 512, BEST = 516;         // open blocks taken at a time; the most blocks a query can need (2,051 cells)
constexpr float kSums = 768 * 0x1p-24f;
constexpr float kRange = 0.4f;               // the estimates' 16 bits reach to this part of the largest score there can be; more than that is cut off
struct Query { float scale; uint32_t slack; };       // a unit of the estimates is 1 / (65535 scale); slack: 2 E in units, rounded up
struct Norms { uint32_t key, lost; };                // the bits of the largest |k| and |k - k'|
struct Layout {                                      // the parts of the scratch memory, in bytes
    int64_t norms, keys, image, query, rows, stride, total;
};
inline Layout layout(int64_t blocks, int64_t nq) {
    Layout l{};
    auto take = [&](int64_t& at, int64_t n) { at = l.total; l.total += (n + 255) / 256 * 256; };
    take(l.norms, sizeof(Norms));
    take(l.keys, (blocks + TILE - 1) / TILE * TILE * 256);
    take(l.image, (nq + QS - 1) / QS * QS * 1024);
    take(l.query, (nq + QS - 1) / QS * QS * (int64_t) sizeof(Query));
    l.stride = (blocks + 63) / 64 * 128;             // FP16-sized estimates, 64 blocks a 128-byte line
    take(l.rows, nq * l.stride);
    return l;
}
#if defined(__gfx1100__)
typedef const __attribute__((address_space(1))) uint8_t* Dev;     // device memory: a flat load would count as a local one too, and a barrier would wait for it
typedef float F4 __attribute__((ext_vector_type(4)));
template <class T> __device__ __forceinline__ Dev dev(const T* p) { return (Dev) p; }
template <class V> __device__ __forceinline__ V at(Dev p, uint32_t byte) { return *(const __attribute__((address_space(1))) V*) (p + byte); }     // a uniform base, a lane's 32-bit offset
template <class V> __device__ __forceinline__ V streamed(Dev p, uint32_t byte) { return __builtin_nontemporal_load((const __attribute__((address_space(1))) V*) (p + byte)); }
__device__ __forceinline__ void keep() { asm volatile("" ::: "memory"); }             // no memory access moves across
__device__ __forceinline__ void order() { __builtin_amdgcn_sched_barrier(0); }        // no instruction moves across
template <class V> __device__ __forceinline__ void hold(V& v) { asm volatile("" : "+v"(v)); }      // v is worked out here; its value is news to the compiler
__device__ __forceinline__ uint32_t of_first(uint32_t v) { return (uint32_t) __builtin_amdgcn_readfirstlane((int) v); }
__device__ __forceinline__ void set_lane(uint32_t& v, int value, int lane) { asm("v_writelane_b32 %0, %1, %2" : "+v"(v) : "s"(value), "i"(lane)); }
__device__ __forceinline__ void lds_barrier() {              // a work-group barrier that orders shared memory only: it does not wait for loads from device memory
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template <int O> __device__ __forceinline__ uint32_t below(uint32_t v) { return (uint32_t) __builtin_amdgcn_update_dpp(0, (int) v, 0x110 + O, 0xf, 0xf, false); }   // lane - O's within 16 lanes, or 0
__device__ __forceinline__ uint32_t scan(uint32_t v, uint32_t lane) {               // the sum of lanes 0 .. this one
    v += below<1>(v); v += below<2>(v); v += below<4>(v); v += below<8>(v);
    const uint32_t low = (uint32_t) __builtin_amdgcn_readlane((int) v, 15);
    return v + (lane >= 16 ? low : 0u);
}
template <int J, int N, class F> __device__ __forceinline__ void each(int n, F&& f) {      // f(0) .. f(n - 1), written out: their registers have fixed places
    if constexpr (J < N) if (J < n) { f(std::integral_constant<int, J>{}); each<J + 1, N>(n, f); }
}
// The sums over the wave of N values, each in the butterfly's order (the lanes 16, 8, 4, 2, 1 apart): value i's ends in the lane whose five bits, read backwards, are i.
template <int N, int O = 16> __device__ __forceinline__ float sums(float* v, uint32_t lane) {
    if constexpr (O == 0) return v[0];
    else {
        const bool hi = (lane & O) != 0;
#pragma unroll
        for (int i = 0; i < N / 2; ++i) v[i] = (hi ? v[2 * i + 1] : v[2 * i]) + s26ts::xmov<O>(hi ? v[2 * i] : v[2 * i + 1]);
        return sums<N / 2, O / 2>(v, lane);
    }
}
typedef _Float16 H8 __attribute__((ext_vector_type(8)));
typedef _Float16 H16 __attribute__((ext_vector_type(16)));
typedef float F8 __attribute__((ext_vector_type(8)));
typedef uint32_t W4 __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) uint8_t* Out;
__device__ __forceinline__ float up(float v) { return v * (1.0f + 0x1p-20f); }        // more than the roundings of a norm's 128 additions and its root
#endif
}  // namespace pick1100

// The keys in FP16, as the estimates' waves take them (16 bytes a lane, 32 lanes in a row), and the largest norms.  A wave a tile.
__global__ void __launch_bounds__(256) pick_keys_gfx1100_kernel(const float* keys, int blocks, uint8_t* out, pick1100::Norms* norms) {
#if defined(__gfx1100__)
    using namespace pick1100;
    const uint32_t lane = threadIdx.x & 31, tile = blockIdx.x * 8 + (threadIdx.x >> 5), b = tile * TILE + lane;
    const bool there = b < (uint32_t) blocks;
    const float4* const p = reinterpret_cast<const float4*>(keys) + (size_t) (there ? b : 0) * (IDX_DIM / 4);
    float n2 = 0.0f, l2 = 0.0f;
    for (int i = 0; i < IDX_DIM / 8; ++i) {
        const float4 u = p[2 * i], v = p[2 * i + 1];
        const float x[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
        H8 h;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w = there ? x[j] : 0.0f;
            const _Float16 f = (_Float16) w;
            const float d = w - (float) f;
            h[j] = f; n2 = fmaf(w, w, n2); l2 = fmaf(d, d, l2);
        }
        *(H8*) (out + ((size_t) tile * IDX_DIM / 8 + i) * 512 + lane * 16) = h;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { n2 = fmaxf(n2, __shfl_xor_sync(0xffffffffu, n2, o)); l2 = fmaxf(l2, __shfl_xor_sync(0xffffffffu, l2, o)); }
    if (lane == 0) { atomicMax(&norms->key, __float_as_uint(up(sqrtf(n2)))); atomicMax(&norms->lost, __float_as_uint(up(sqrtf(l2)))); }
#endif
}

// The queries in FP16, a set of 64 as the shared memory of the estimates' groups holds it: [head][8 dimensions][query].  A wave a head of 32 queries.
__global__ void __launch_bounds__(256) pick_queries_gfx1100_kernel(const float* q, int nq, const pick1100::Norms* norms, uint8_t* image, pick1100::Query* query) {
#if defined(__gfx1100__)
    using namespace pick1100;
    __shared__ float s_n[4][QS], s_l[4][QS];
    const uint32_t lane = threadIdx.x & 31, wv = threadIdx.x >> 5, h = wv & 3, i = (wv >> 2) * 32 + lane, qi = blockIdx.x * QS + i;
    const bool there = qi < (uint32_t) nq;
    const float4* const p = reinterpret_cast<const float4*>(q + (size_t) (there ? qi : 0) * IDX_HEADS * IDX_DIM + h * IDX_DIM);
    float n2 = 0.0f, l2 = 0.0f;
    for (int k = 0; k < IDX_DIM / 8; ++k) {
        const float4 u = p[2 * k], v = p[2 * k + 1];
        const float x[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
        H8 a;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float w = there ? x[j] : 0.0f;
            const _Float16 f = (_Float16) w;
            const float g = (float) f, d = w - g;
            a[j] = f; n2 = fmaf(g, g, n2); l2 = fmaf(d, d, l2);
        }
        *(H8*) (image + (size_t) blockIdx.x * QS * 1024 + (((h * 16 + k) * QS + i) * 16)) = a;
    }
    s_n[h][i] = up(sqrtf(n2)); s_l[h][i] = up(sqrtf(l2));
    __syncthreads();
    if (h == 0) {
        const float n = s_n[0][i] + s_n[1][i] + s_n[2][i] + s_n[3][i], l = s_l[0][i] + s_l[1][i] + s_l[2][i] + s_l[3][i];
        const float key = __uint_as_float(norms->key), lost = __uint_as_float(norms->lost);
        const float e = up(up(l * key) + up(n * lost) + up((n + l) * key * kSums)), most = (n + l) * key * kRange;
        const float scale = most > 0.0f ? 1.0f / most : 0.0f, units = 2.0f * 65535.0f * e * scale + 6.0f;         // 6: the estimates' rounding to units, twice
        query[qi] = Query{scale, units < 65535.0f ? (uint32_t) units : 65535u};                                    // not below it either when it is no number at all
    }
#endif
}

// The estimates: a group has 64 queries in shared memory, a wave 32 blocks in registers.  gfx1100's matrix instruction takes the even rows of the result from
// the lanes 0 .. 15 of both factors and the odd rows from the lanes 16 .. 31.  So the lanes can hold 32 blocks, not twice the same 16: one pass gives
// the even queries for the first 16 blocks and the odd ones for the others, a second one, the queries exchanged in pairs, the rest.
__global__ void __launch_bounds__(512) pick_scores_gfx1100_kernel(const uint8_t* keys, const uint8_t* image, const pick1100::Query* query, int nq, int blocks,
                                                                  uint8_t* rows, int64_t stride) {
#if defined(__gfx1100__)
    using namespace pick1100;
    __shared__ __align__(16) uint8_t sq[QS * 1024];
    const uint32_t t = threadIdx.x, lane = t & 31, wv = of_first(t >> 5), g = lane >> 4;
    const uint32_t tile = blockIdx.y * 16 + wv, q0 = blockIdx.x * QS;
    const bool there = tile * TILE < (uint32_t) blocks;
    const Dev im = dev(image) + (size_t) q0 * 1024, kp = dev(keys) + (size_t) (there ? tile : 0) * TILE * 256;
    H8 kv[16], qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = at<H8>(im, i * 8192 + 16 * t);
#pragma unroll
    for (int i = 0; i < 16; ++i) kv[i] = at<H8>(kp, i * 512 + 16 * lane);
    keep();
#pragma unroll
    for (int i = 0; i < 8; ++i) *(H8*) (sq + i * 8192 + 16 * t) = qv[i];
    lds_barrier();
    if (!there) return;
    H16 k[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { k[i].lo = kv[2 * i]; k[i].hi = kv[2 * i + 1]; hold(k[i]); }
    order();
    const uint32_t byte = 128 * (tile >> 1) + 4 * lane + 2 * (tile & 1);        // where this lane's block is in a row: blocks b and b + 32 share 4 bytes
    const __attribute__((address_space(4))) Query* const qr = (const __attribute__((address_space(4))) Query*) (uintptr_t) (query + q0);
    for (int n = 0; n < QS && q0 + n < (uint32_t) nq; n += 16) {
        F8 s[2];
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            uint32_t row = 16 * (n + ((((lane & 14) | g)) ^ x));                 // the lanes that are not asked read what their neighbours read
            hold(row);
            F8 sum = F8{0, 0, 0, 0, 0, 0, 0, 0};
            H16 a[2];
            const auto ask = [&](H16& to, int m) {                                // the factors of step m of 32
                to.lo = *(const H8*) (sq + (2 * m * QS * 16 + row));
                to.hi = *(const H8*) (sq + ((2 * m + 1) * QS * 16 + row));
            };
            ask(a[0], 0);
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                F8 c = F8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m = 8 * h + i;
                    if (m < 31) ask(a[(m + 1) & 1], m + 1);
                    order();
                    c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[m & 1], k[i], c);
                    order();
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) sum[r] += fmaxf(c[r], 0.0f);
            }
            s[x] = sum;
        }
        // query n + 2 r + e: of the first pass where e is the lane's half, else of the second
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float v0 = g ? s[1][r] : s[0][r], v1 = g ? s[0][r] : s[1][r];
            const int q = n + 2 * r;
            constexpr float two = 2.0f / 65535.0f;                               // 0 is for blocks that are not there; what is no number becomes 2
            const uint32_t w = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pknorm_u16(fmaxf(fmaf(v0, qr[q].scale, two), two), fmaxf(fmaf(v1, qr[q + 1].scale, two), two)));
            const Out o = (Out) rows + (size_t) (q0 + q) * stride;
            if (q0 + q < (uint32_t) nq) *(__attribute__((address_space(1))) uint16_t*) (o + byte) = (uint16_t) w;
            if (q0 + q + 1 < (uint32_t) nq) *(__attribute__((address_space(1))) uint16_t*) (o + stride + byte) = (uint16_t) (w >> 16);
        }
    }
#endif
}

#if defined(__gfx1100__)
namespace pick1100 {
struct Shared {
    uint32_t hist[BINS / 2];                 // two bins of 16 bits a word, the best first; then the open blocks, a bit each
    uint32_t in[BINS / 2];                   // the blocks that are in, a bit each
    __align__(16) uint32_t key[BEST + CAP], num[BEST + CAP];      // the open blocks' exact scores (their bits) and numbers
    float dot[CAP][IDX_HEADS];
    uint32_t rank[BEST + CAP], nkey[BEST], nnum[BEST], part[16], bin;
};
}
#endif

// The cells of a query: a group.  A wave has every 16th piece of 64 blocks, a register each: block b in the low half, b + 32 in the high one.
// P registers do for 1,024 P blocks.
template <int P> __global__ void __launch_bounds__(512) __attribute__((amdgpu_num_vgpr(128))) pick_cells_gfx1100_kernel(const uint8_t* rows, int64_t stride, const pick1100::Query* query, const float* keys, const float* q,
                                                                 const int32_t* steps, int64_t cap, int32_t* ids) {
#if defined(__gfx1100__)
    using namespace pick1100;
    __shared__ __align__(16) Shared sh;
    const uint32_t t = threadIdx.x, lane = t & 31, wv = of_first(t >> 5), qi = blockIdx.x;
    const int32_t* const st = steps + (size_t) qi * kStepCount;
    const int n_kv = st[kStepNKv], nb = st[kStepNBid], width = st[kStepWidth];
    int32_t* const out = ids + (size_t) qi * cap;
    if (n_kv <= width) { for (int j = (int) t; j < n_kv; j += 512) out[j] = j; return; }
    // The block that is being filled is in (its score is 1e9 more).  want: how many whole blocks are, the last of them maybe with rem cells only
    const int tail = n_kv - nb * R, room = width - tail, rem = room % R, want = (room + R - 1) / R;
    const uint32_t pieces = (uint32_t) (nb + 63) / 64;
    const Dev row = dev(rows) + (size_t) qi * stride;
    uint32_t v[P];
    F4 qv[IDX_HEADS];
#pragma unroll
    for (int j = 0; j < P; ++j) v[j] = streamed<uint32_t>(row + 128 * min(wv + 16 * j, pieces - 1), 4 * lane);
    {
        const Dev p = dev(q) + (size_t) qi * IDX_HEADS * IDX_DIM * 4;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) qv[h] = at<F4>(p, 512 * h + 16 * lane);
    }
    ((W4*) sh.hist)[t] = W4{0, 0, 0, 0}; ((W4*) sh.in)[t] = W4{0, 0, 0, 0};
    keep();
    const int mine = (int) ((pieces + 15 - wv) / 16);
    {   // blocks from nb on are other queries': 0, which no block's estimate is
        const int left = nb - 64 * (int) (wv + 16 * (mine - 1)) - (int) lane;
        const uint32_t cut = left > 32 ? ~0u : left > 0 ? 0xffffu : 0u;
#pragma unroll
        for (int j = 0; j < P; ++j) v[j] &= j == mine - 1 ? cut : ~0u;
    }
    lds_barrier();
    // The bin of the how-manieth best value
    const auto count = [&](uint32_t* h, uint32_t x) {
        const uint32_t b = (BINS - 1) - x / STEP;
        (void) __hip_atomic_fetch_add(&h[b >> 1], b & 1 ? 0x10000u : 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    };
    const auto limit = [&](const uint32_t* hist, uint32_t which, uint32_t& all) {
        lds_barrier();
        const W4 h = ((const W4*) hist)[t];
        uint32_t c[8], sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) { c[2 * i] = h[i] & 0xffffu; c[2 * i + 1] = h[i] >> 16; sum += c[2 * i] + c[2 * i + 1]; }
        const uint32_t run = scan(sum, lane);
        if (lane == 31) sh.part[wv] = run;
        lds_barrier();
        const uint32_t w = lane < 16 ? sh.part[lane] : 0u, to = scan(w, lane);
        all = (uint32_t) __builtin_amdgcn_readlane((int) to, 31);
        uint32_t at0 = (uint32_t) __builtin_amdgcn_readlane((int) (to - w), (int) wv) + run - sum;
        if (at0 < which && at0 + sum >= which) {
            int i = 0;
            for (; i < 7 && at0 + c[i] < which; ++i) at0 += c[i];
            sh.bin = (BINS - 1) - (8 * t + i);
        }
        lds_barrier();
        return of_first(sh.bin);
    };
    // Which bin has the limit?  With many blocks one in 16 tells first what is surely above it: only the values from there on are counted.  Too few: the others too
    uint32_t floor16 = 1, total = 0;
    if (P >= 8 && nb >= 4096) {
        uint32_t some[(P + 15) / 16] = {};
        each<0, P>(mine, [&](auto jc) { constexpr int j = jc; some[j / 16] = (lane & 15) == (uint32_t) (j & 15) ? v[j] : some[j / 16]; });
#pragma unroll
        for (int i = 0; i < (P + 15) / 16; ++i) {
            if ((some[i] & 0xffffu) != 0) count(sh.in, some[i] & 0xffffu);
            if ((some[i] >> 16) != 0) count(sh.in, some[i] >> 16);
        }
        const uint32_t which = (uint32_t) want / 16 + 24;                       // four standard deviations more
        const uint32_t b = limit(sh.in, which, total);
        if (total >= which) floor16 = max(b * STEP, 1u);
    }
    uint32_t bin = 0;
#pragma clang loop unroll(disable)
    for (uint32_t from = floor16, to = 0xffffu;;) {
        each<0, P>(mine, [&](auto jc) {
            constexpr int j = jc;
            uint32_t x = v[j];
            asm volatile("" : "+v"(x));                                          // else the compiler splits all of them before the loop and keeps the parts
            const uint32_t lo = x & 0xffffu, hi = x >> 16;
            if (lo - from <= to - from) count(sh.hist, lo);
            if (hi - from <= to - from) count(sh.hist, hi);
        });
        bin = limit(sh.hist, (uint32_t) want, total);
        if (total >= (uint32_t) want || from <= 1) break;
        to = from - 1; from = 1;
    }
    // T lies in [low, high]
    const uint32_t slack = query[qi].slack;
    const uint32_t low = bin * STEP, high = bin == BINS - 1 ? 0x20000u : low + STEP - 1;        // the last bin has everything that was cut off
    const uint32_t from = low > slack ? low - slack : 1u, above = high + slack;                  // open: from .. above
    uint32_t wi[4] = {0, 0, 0, 0}, wo[4] = {0, 0, 0, 0};
    each<0, P>(mine, [&](auto jc) {
        constexpr int j = jc;
        uint32_t x = v[j];
        asm volatile("" : "+v"(x));
        const uint32_t lo = x & 0xffffu, hi = x >> 16;
        const uint32_t i0 = __builtin_amdgcn_ballot_w32(lo > above), i1 = __builtin_amdgcn_ballot_w32(hi > above);
        const uint32_t g0 = __builtin_amdgcn_ballot_w32(lo >= from), g1 = __builtin_amdgcn_ballot_w32(hi >= from);
        set_lane(wi[j / 16], (int) i0, 2 * (j % 16)); set_lane(wi[j / 16], (int) i1, 2 * (j % 16) + 1);
        set_lane(wo[j / 16], (int) (g0 & ~i0), 2 * (j % 16)); set_lane(wo[j / 16], (int) (g1 & ~i1), 2 * (j % 16) + 1);
        order();
    });
    // the blocks as bits, in their order
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t w = 32 * (16 * g + (lane >> 1)) + 2 * wv + (lane & 1);
        sh.in[w] = wi[g]; sh.hist[w] = wo[g];
    }
    lds_barrier();
    // Which of the bits is the how manieth?  A thread has up to four words
    const uint32_t each = (2 * pieces + 511) / 512;
    const auto place = [&](const uint32_t* from_w, uint32_t (&w)[4], uint32_t& all) {
        uint32_t sum = 0;
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) { w[i] = i < each ? from_w[min(each * t + i, BINS / 2 - 1u)] : 0u; if (each * t + i >= BINS / 2) w[i] = 0; sum += __builtin_popcount(w[i]); }
        const uint32_t run = scan(sum, lane);
        if (lane == 31) sh.part[wv] = run;
        lds_barrier();
        const uint32_t y = lane < 16 ? sh.part[lane] : 0u, to = scan(y, lane);
        all = (uint32_t) __builtin_amdgcn_readlane((int) to, 31);
        const uint32_t r = (uint32_t) __builtin_amdgcn_readlane((int) (to - y), (int) wv) + run - sum;
        lds_barrier();
        return r;
    };
    uint32_t w[4], sure = 0, open = 0;
    (void) place(sh.in, w, sure);
    const uint32_t first = place(sh.hist, w, open);
    const uint32_t need = (uint32_t) want - sure;                                // 1 or more: the last block that is in is an open one
    uint32_t have = 0;
#pragma clang loop unroll(disable)
    for (uint32_t done = 0; done < open; done += CAP) {
        uint32_t at0 = first - done;                                             // the next CAP open blocks
#pragma unroll
        for (int i = 0; i < 4; ++i)
            for (uint32_t x = w[i]; x != 0; x &= x - 1, ++at0) if (at0 < (uint32_t) CAP) sh.num[have + at0] = (each * t + i) * 32 + __builtin_ctz(x);
        lds_barrier();
        const uint32_t now = min(open - done, (uint32_t) CAP);
#pragma clang loop unroll(disable)
        for (uint32_t e = wv; e < now; e += 128) {                               // their exact scores: eight blocks of a wave at a time
            uint32_t b[8];
            F4 k[8];
            float d[8 * IDX_HEADS];
#pragma unroll
            for (int i = 0; i < 8; ++i) b[i] = sh.num[have + min(e + 16 * i, now - 1)];
#pragma unroll
            for (int i = 0; i < 8; ++i) k[i] = at<F4>(dev(keys) + (size_t) of_first(b[i]) * IDX_DIM * 4, 16 * lane);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h)                              // block_scores_kernel's arithmetic, its order and its roundings
                    d[IDX_HEADS * i + h] = fmaf(k[i].w, qv[h].w, fmaf(k[i].z, qv[h].z, fmaf(k[i].x, qv[h].x, k[i].y * qv[h].y)));
            const float v1 = sums<8 * IDX_HEADS>(d, lane);
            const uint32_t which = __builtin_bitreverse32(lane) >> 27, en = e + 16 * (which / IDX_HEADS);
            if (en < now) sh.dot[en][which % IDX_HEADS] = v1;
        }
        lds_barrier();
        // the best of these and of those kept before, in their order
        const uint32_t all = have + now, share = all <= 128 ? 4 : all <= 256 ? 2 : 1;       // so many waves compare a value, each with a part of the others
        for (uint32_t e = t; e < all; e += 512) sh.rank[e] = 0;
        if (t < now) {
            float x = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) { const float d = sh.dot[t][h]; x = x + (d > 0.0f ? d : 0.0f); }
            sh.key[have + t] = __float_as_uint(x);
        }
        lds_barrier();
#pragma clang loop unroll(disable)
        for (uint32_t e = t % (512 / share); e < all; e += 512 / share) {
            const uint32_t kk = sh.key[e], kn = sh.num[e];
            uint32_t r = 0;
#pragma clang loop unroll(disable)
            for (uint32_t o = 4 * (wv * share / 16); o < all; o += 4 * share) {
                const W4 ok = *(const W4*) (sh.key + o), on = *(const W4*) (sh.num + o);
#pragma unroll
                for (uint32_t i = 0; i < 4; ++i) r += o + i < all && (ok[i] > kk || (ok[i] == kk && on[i] < kn)) ? 1u : 0u;
            }
            (void) __hip_atomic_fetch_add(&sh.rank[e], r, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
        lds_barrier();
        for (uint32_t e = t; e < all; e += 512) { const uint32_t r = sh.rank[e]; if (r < need) { sh.nkey[r] = sh.key[e]; sh.nnum[r] = sh.num[e]; } }
        lds_barrier();
        have = min(all, need);
        for (uint32_t e = t; e < have; e += 512) { sh.key[e] = sh.nkey[e]; sh.num[e] = sh.nnum[e]; }
        lds_barrier();
    }
    const uint32_t last = of_first(sh.num[need - 1]);
    for (uint32_t e = t; e < need; e += 512) (void) __hip_atomic_fetch_or(&sh.in[sh.num[e] >> 5], 1u << (sh.num[e] & 31), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
    lds_barrier();
    uint32_t n_in = 0, at0 = place(sh.in, w, n_in);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        for (uint32_t x = w[i]; x != 0; x &= x - 1, ++at0) {
            const uint32_t b = (each * t + i) * 32 + __builtin_ctz(x);
            const int id = (int) (R * b), p = (int) (R * at0) - (rem != 0 && b > last ? R - rem : 0), n = rem != 0 && b == last ? rem : R;
            typedef int U4A __attribute__((ext_vector_type(4), aligned(4)));
            if (n == R) *(__attribute__((address_space(1))) U4A*) (out + p) = U4A{id, id + 1, id + 2, id + 3};
            else for (int c = 0; c < n; ++c) out[p + c] = id + c;
        }
    if ((int) t < tail) out[width - tail + (int) t] = R * nb + (int) t;
#endif
}

// STRATA_SELECT_PICK=1 (opt-in) on an RX 7900 (gfx1100); else the prompt's scorer and top-k as before
bool pick_gfx1100_on() {
    static const bool on = [] {
        const char* const v = std::getenv("STRATA_SELECT_PICK");
        if (v == nullptr || v[0] == '\0' || v[0] == '0') return false;
        int dev = 0;
        cudaDeviceProp prop;
        const bool ok = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess && strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1100");
        if (!ok) (void) cudaGetLastError();
        if (!ok) std::fprintf(stderr, "qsa select: STRATA_SELECT_PICK=1: not used, this card is not a gfx1100\n");
        return ok;
    }();
    return on;
}
// The cells of the queries q[0 .. nq) into ids.  layer_blocks: how many keys the layer has; blocks: how many of them these queries can see.
// keys_ready: the scratch memory has the layer's keys already
void pick_gfx1100(const float* keys, const float* q, const int32_t* steps, int64_t nq, int64_t layer_blocks, int64_t blocks, int64_t cap, int32_t* ids,
                  uint8_t* scratch, const pick1100::Layout& l, bool keys_ready, cudaStream_t st) {
    using namespace pick1100;
    auto* const norms = reinterpret_cast<Norms*>(scratch + l.norms);
    auto* const query = reinterpret_cast<Query*>(scratch + l.query);
    if (!keys_ready) {
        (void) cudaMemsetAsync(norms, 0, sizeof(Norms), st);
        pick_keys_gfx1100_kernel<<<(unsigned) ((layer_blocks + 255) / 256), 256, 0, st>>>(keys, (int) layer_blocks, scratch + l.keys, norms);
    }
    const unsigned sets = (unsigned) ((nq + QS - 1) / QS);
    pick_queries_gfx1100_kernel<<<sets, 256, 0, st>>>(q, (int) nq, norms, scratch + l.image, query);
    pick_scores_gfx1100_kernel<<<dim3(sets, (unsigned) ((blocks + 511) / 512)), 512, 0, st>>>(scratch + l.keys, scratch + l.image, query, (int) nq, (int) blocks,
                                                                                              scratch + l.rows, l.stride);
    const auto cells = [&](auto p) {
        pick_cells_gfx1100_kernel<p><<<(unsigned) nq, 512, 0, st>>>(scratch + l.rows, l.stride, query, keys, q, steps, cap, ids);
    };
    if (blocks <= 4 * 1024) cells(std::integral_constant<int, 4>{});
    else if (blocks <= 16 * 1024) cells(std::integral_constant<int, 16>{});
    else if (blocks <= 32 * 1024) cells(std::integral_constant<int, 32>{});
    else cells(std::integral_constant<int, 64>{});
}
