// src/prefill/gdn_rec_gfx1100.cuh - the prompt's GDN recurrence and its output norm in one program for gfx1100 (STRATA_GDN_PP=3, its default there).
// The bits of gdn_rec_quad_kernel + gdn_out_norm_loop_kernel<false> (tests/hip/gdn_rec_head.cpp, variant 7).  Included by kernels.cu.
//
// One block a value head, twelve waves of 32.  They work on tokens NT = 6 at a time and meet once a group of six:
//   waves 0-3   the recurrence.  A lane holds a whole column of the state, its 128 rows in registers.  A token's q and k are the same for the whole
//               wave, so they come as scalar registers, 16 at a time through the scalar cache, and nearly every vector instruction is two multiply-adds.
//               One walk over the rows does all of a token: t = k delta four steps ahead, t += g s two ahead, o += q t, and the sum of k' t for the next k'.
//   waves 4-11  bring and end.  They copy the q and k rows in the order of the walk, put v, exp(gate) and beta in shared memory, pull the copies into the
//               scalar cache a group ahead, and do the norm and the gate of the finished outputs.
// Two things decide the speed.  The next group's lines are pulled at the END of a turn: the scalar cache (16 KB a processor) drops what was touched longest
// ago, and lines pulled at the start of a turn are older than the finished group's.  And a pair of multiply-adds takes one cycle only when its registers come
// from different banks (number mod 4): the walk's blocks are a bank apart, and its sums two banks from what they add.
#if defined(__gfx1100__)
namespace gdn1100 {
constexpr int NT = 6;       // tokens a group: after two tokens the state is back in its banks, after three in its registers
typedef float Row4 __attribute__((ext_vector_type(4)));
typedef float Rows32 __attribute__((ext_vector_type(32)));
__device__ __forceinline__ void lds_barrier() {     // the block's waves meet; only shared memory is ordered (a full barrier would wait for the loads on their way)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
template <int X> __device__ __forceinline__ float of_xor(float x) {     // lane ^ X's value, X < 8
    constexpr unsigned lanes = (unsigned) ((0 ^ X) | (1 ^ X) << 3 | (2 ^ X) << 6 | (3 ^ X) << 9 | (4 ^ X) << 12 | (5 ^ X) << 15 | (6 ^ X) << 18 | (7 ^ X) << 21);
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp8(__builtin_bit_cast(unsigned, x), lanes));
}
__device__ __forceinline__ float of_lane(float v, int l) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), l)); }
template <class T> __device__ __forceinline__ unsigned lds_of(T* p) { return (unsigned) (uintptr_t) (__attribute__((address_space(3))) T*) p; }
}  // namespace gdn1100
// The walk over a group's tokens.  Steps i = 0 .. 31 of a token are the rows i of the four groups of 32 rows (each has its own sum, as in the other kernels).
//   registers  v20-v27 the groups' sums, v28 o, v29 the sum k s, v30 v31 delta twice (two banks), v32-v43 v and o by token, v44-v55 exp(gate) and beta by
//              token, v60-v251 the state: three blocks of 64, of which a token's result takes the free one and the first (a, b, z -> z, a, b)
//              s0-s31 s36-s51, s52-s99 two sets of lines: q, the next token's k, and this token's k one line ahead (s32 is the compiler's stack pointer)
//   %[p]       the group's rows, by token 1 KB: q, then k, each in lines of 16: [step / 4][group][step % 4]
//   %[n]       tokens left from this group on: the walk ends after the last one, whose "next k" is its own (never used)
#define STRATA_GDN1100_WALK \
    ".macro gdn_lines tt, u\n" \
    " .if \\u <= 6\n" \
    "  .set gdn_n, ((\\u+1)&1)*52\n" \
    "  s_load_b512 s[gdn_n:15+gdn_n], %[p], \\tt*1024+(\\u+1)*64\n" \
    "  s_load_b512 s[16+gdn_n:31+gdn_n], %[p], %[k] offset:\\tt*1024+512+(\\u+1)*64\n" \
    " .endif\n" \
    " .if \\u <= 5\n" \
    "  .set gdn_n, 36+((\\u+1)&1)*48\n" \
    "  s_load_b512 s[gdn_n:15+gdn_n], %[p], \\tt*1024+512+(\\u+2)*64\n" \
    " .endif\n" \
    " .if \\u >= 6 && \\tt < 5\n" \
    "  s_cmp_gt_i32 %[n], \\tt+1\n" \
    "  s_cbranch_scc0 71f\n" \
    "  .if \\u == 6\n" \
    "   s_load_b512 s[84:99], %[p], (\\tt+1)*1024+512\n" \
    "  .else\n" \
    "   s_cmp_eq_i32 %[n], \\tt+2\n" \
    "   s_cselect_b32 %[k], 0, 0x400\n" \
    "   s_load_b512 s[0:15], %[p], (\\tt+1)*1024\n" \
    "   s_load_b512 s[16:31], %[p], %[k] offset:(\\tt+1)*1024+512\n" \
    "   s_load_b512 s[36:51], %[p], (\\tt+1)*1024+512+64\n" \
    "  .endif\n" \
    " 71:\n" \
    " .endif\n" \
    ".endm\n" \
    ".macro gdn_pair op, d, j, s0, f0, s1, f1\n" \
    " \\op v[\\d+((\\j+2*gdn_q)&3)], \\s0, \\f0 :: \\op v[\\d+((\\j+1+2*gdn_q)&3)], \\s1, \\f1\n" \
    ".endm\n" \
    ".macro gdn_token tt, a, b, z\n" \
    " .set gdn_q, (\\tt+1)&1\n .set gdn_o, (\\tt&1)*2\n .set gdn_lo, 22-2*gdn_q\n .set gdn_hi, 20+2*gdn_q\n" \
    " v_fma_f32 v[32+2*\\tt], -v[44+2*\\tt], v29, v[32+2*\\tt]\n" \
    " v_readfirstlane_b32 %[g], v[44+2*\\tt]\n" \
    " v_dual_mov_b32 v20, 0 :: v_dual_mov_b32 v21, 0\n v_dual_mov_b32 v22, 0 :: v_dual_mov_b32 v23, 0\n" \
    " v_dual_mov_b32 v24, 0 :: v_dual_mov_b32 v25, 0\n v_dual_mov_b32 v26, 0 :: v_dual_mov_b32 v27, 0\n" \
    " v_dual_mul_f32 v30, v[45+2*\\tt], v[32+2*\\tt] :: v_dual_mul_f32 v31, v[32+2*\\tt], v[45+2*\\tt]\n" \
    " .set gdn_i, -4\n" \
    " .rept 36\n" \
    "  .set gdn_e, gdn_i&3\n  .set gdn_k, 36+((gdn_i>>2)&1)*48+gdn_e\n  .set gdn_s, ((gdn_i>>2)&1)*52+gdn_e\n" \
    "  .if gdn_i >= 0 && gdn_e == 0\n" \
    "   s_waitcnt lgkmcnt(0)\n" \
    "   gdn_lines \\tt, gdn_i/4\n" \
    "  .endif\n" \
    "  .if gdn_i < 28\n"            /* t = k delta */ \
    "   .if gdn_i+4 < 16\n    .set gdn_d, \\z+4*(gdn_i+4)\n   .else\n    .set gdn_d, \\a+4*(gdn_i-12)\n   .endif\n" \
    "   gdn_pair v_dual_mul_f32, gdn_d, 0, s[gdn_k], v30, s[4+gdn_k], v31\n" \
    "   gdn_pair v_dual_mul_f32, gdn_d, 2, s[8+gdn_k], v30, s[12+gdn_k], v31\n" \
    "  .endif\n" \
    "  .if gdn_i >= 0\n"            /* the groups' sums of q t and k' t */ \
    "   .if gdn_i < 16\n    .set gdn_d, \\z+4*gdn_i\n   .else\n    .set gdn_d, \\a+4*(gdn_i-16)\n   .endif\n" \
    "   .set gdn_0, gdn_d+((2*gdn_q)&3)\n   .set gdn_1, gdn_d+((1+2*gdn_q)&3)\n   .set gdn_2, gdn_d+((2+2*gdn_q)&3)\n   .set gdn_3, gdn_d+((3+2*gdn_q)&3)\n" \
    "   v_dual_fmac_f32 v[gdn_lo], s[gdn_s], v[gdn_0] :: v_dual_fmac_f32 v[gdn_lo+1], s[20+gdn_s], v[gdn_1]\n" \
    "   v_dual_fmac_f32 v[gdn_hi], s[8+gdn_s], v[gdn_2] :: v_dual_fmac_f32 v[gdn_hi+1], s[28+gdn_s], v[gdn_3]\n" \
    "  .endif\n" \
    "  .if gdn_i >= -2 && gdn_i < 30\n"     /* t += g s */ \
    "   .if gdn_i+2 < 16\n    .set gdn_d, \\z+4*(gdn_i+2)\n    .set gdn_f, \\a+4*(gdn_i+2)\n   .else\n    .set gdn_d, \\a+4*(gdn_i-14)\n    .set gdn_f, \\b+4*(gdn_i-14)\n   .endif\n" \
    "   gdn_pair v_dual_fmac_f32, gdn_d, 0, %[g], v[gdn_f+((0+gdn_o)&3)], %[g], v[gdn_f+((1+gdn_o)&3)]\n" \
    "   gdn_pair v_dual_fmac_f32, gdn_d, 2, %[g], v[gdn_f+((2+gdn_o)&3)], %[g], v[gdn_f+((3+gdn_o)&3)]\n" \
    "  .endif\n" \
    "  .if gdn_i >= 0\n" \
    "   v_dual_fmac_f32 v[gdn_lo+4], s[4+gdn_s], v[gdn_1] :: v_dual_fmac_f32 v[gdn_lo+5], s[16+gdn_s], v[gdn_0]\n" \
    "   v_dual_fmac_f32 v[gdn_hi+4], s[12+gdn_s], v[gdn_3] :: v_dual_fmac_f32 v[gdn_hi+5], s[24+gdn_s], v[gdn_2]\n" \
    "  .endif\n" \
    "  .set gdn_i, gdn_i+1\n" \
    " .endr\n" \
    " v_dual_add_f32 v28, v[gdn_lo], v[gdn_lo+4] :: v_dual_add_f32 v29, v[gdn_lo+5], v[gdn_lo+1]\n" \
    " v_dual_add_f32 v28, v28, v[gdn_hi] :: v_dual_add_f32 v29, v29, v[gdn_hi+5]\n" \
    " v_dual_add_f32 v28, v28, v[gdn_hi+4] :: v_dual_add_f32 v29, v29, v[gdn_hi+1]\n" \
    " v_mul_f32_e32 v[33+2*\\tt], %[r], v28\n" \
    " .if \\tt < 5\n" \
    "  s_cmp_eq_i32 %[n], \\tt+1\n" \
    "  s_cbranch_scc1 79f\n" \
    " .endif\n" \
    ".endm\n" \
    " .set gdn_j, 0\n" \
    " .rept 6\n" \
    "  ds_load_b32 v[32+2*gdn_j], %[v] offset:gdn_j*512\n" \
    "  ds_load_b64 v[44+2*gdn_j:45+2*gdn_j], %[u] offset:gdn_j*8\n" \
    "  .set gdn_j, gdn_j+1\n" \
    " .endr\n" \
    " s_cmp_eq_i32 %[n], 1\n" \
    " s_cselect_b32 %[k], 0, 0x400\n" \
    " s_load_b512 s[84:99], %[p], 512\n" \
    " s_load_b512 s[0:15], %[p], 0\n" \
    " s_load_b512 s[16:31], %[p], %[k] offset:512\n" \
    " s_load_b512 s[36:51], %[p], 512+64\n" \
    " s_waitcnt lgkmcnt(0)\n" \
    " gdn_token 0, 60, 124, 188\n" \
    " gdn_token 1, 188, 60, 124\n" \
    " gdn_token 2, 124, 188, 60\n" \
    " gdn_token 3, 60, 124, 188\n" \
    " gdn_token 4, 188, 60, 124\n" \
    " gdn_token 5, 124, 188, 60\n" \
    "79:\n" \
    " .set gdn_j, 0\n" \
    " .rept 6\n" \
    "  ds_store_b32 %[o], v[33+2*gdn_j] offset:gdn_j*512\n" \
    "  .set gdn_j, gdn_j+1\n" \
    " .endr\n" \
    ".purgem gdn_lines\n .purgem gdn_token\n .purgem gdn_pair\n"
#define STRATA_GDN1100_TEN(a) "s" #a "0", "s" #a "1", "s" #a "2", "s" #a "3", "s" #a "4", "s" #a "5", "s" #a "6", "s" #a "7", "s" #a "8", "s" #a "9"
#endif

/// `y`: scratch of T * HV * S floats, on a 128-byte boundary (the copies of the q and k rows take 2 HK / HV of it).
__global__ void __launch_bounds__(384) gdn_rec_gfx1100_kernel(float* __restrict__ state, const float* __restrict__ h, const float* __restrict__ gate, const float* __restrict__ beta,
                                                              const float* __restrict__ z, const float* __restrict__ gamma, float eps, float* __restrict__ y,
                                                              uint16_t* __restrict__ y16, int64_t ld16, int T) {
#if defined(__gfx1100__)
    if constexpr (S == 128 && HV >= 2 * HK) {
    using namespace gdn1100;
    __shared__ __align__(16) float lv[3][NT][S], lo[2][NT][S];      // [group of tokens % 3 or 2][token][column]: v, and the outputs before the norm
    __shared__ __align__(8) float lg[3][NT][2];                     // exp(gate), beta
    const int head = blockIdx.x, qh = head % HK, lane = threadIdx.x & 31, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), groups = (T + NT - 1) / NT;
    float* const mine = y + (size_t) qh * T * (2 * S);              // [token][q | k][step / 4][row group][step % 4]
    if (wave >= 4) {
        // A wave takes rows of 128, four columns a lane, three of them a turn:
        //   w = 0-5  one of a group's 12 rows of q and k (a token's q, the next token's k), v and z of token w, and that token's norm and gate
        //   w = 6-7  three rows of q and k each, and exp(gate) or beta
        const int w = wave - 4, first = w < 6 ? w : 3 * w - 12;
        const bool ends = w < 6;
        const uint32_t from = lane * 16, to = (lane & 7) * 16 + (lane >> 3) * 4;    // a row group of 32 is eight lanes: the walk's order puts the four side by side
        Row4 x0, x1, x2;
        float gb;
        auto row = [&](const float* base) { asm volatile("" : "+s"(base)); return *(const Row4*) ((const char*) base + from); };
        auto token = [&](int c, int i) { return c * NT + (i >> 1) + (i & 1); };     // row i of a group: token i / 2's q, or the k after it
        auto qk = [&](int c, int i) { return h + (size_t) min(token(c, i), T - 1) * C + ((i & 1) * HK + qh) * S; };
        // The rows for group c's walk, and z for group p's end, start on their way.  The same four loads in every wave: loads under a condition would make
        // the compiler wait for all of them at the first use of one.
        auto ask = [&](int c, int p) {
            x0 = row(qk(c, first));
            x1 = row(ends ? h + (size_t) min(c * NT + w, T - 1) * C + (2 * HK + head) * S : qk(c, first + 1));
            x2 = row(ends ? z + ((size_t) min(p * NT + w, T - 1) * HV + head) * S : qk(c, first + 2));
            gb = (w == 6 ? gate : beta)[(size_t) min(c * NT + min(lane, NT - 1), T - 1) * HV + head];
        };
        auto store = [&](int c, int i, const Row4& x) { if (token(c, i) < T) *(Row4*) (mine + (size_t) token(c, i) * (2 * S) + (i & 1) * S + to) = x; };
        auto write = [&](int c) {                       // and go where the walk reads them
            if (c >= groups) return;
            store(c, first, x0);
            if (ends) *(Row4*) &lv[c % 3][w][lane * 4] = x1;
            if (!ends) {
                store(c, first + 1, x1);
                store(c, first + 2, x2);
                if (lane < NT) lg[c % 3][lane][w - 6] = w == 6 ? __expf(gb) : gb;
            }
        };
        auto pull = [&](int c) {                        // this wave's own copies, written a turn ago, into the scalar cache
            asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
            if ((c + 1) * NT >= T) return;              // the last groups: the walk takes them from L2
            for (int i = first; i < first + (ends ? 1 : 3); ++i) {
                int any;
                asm volatile(".set gdn_l, 0\n .rept 8\n  s_load_b32 %0, %1, gdn_l*64\n  .set gdn_l, gdn_l+1\n .endr\n s_waitcnt lgkmcnt(0)"
                             : "=&s"(any) : "s"(mine + (size_t) token(c, i) * (2 * S) + (i & 1) * S) : "memory");
            }
        };
        const Row4 ga = *(const Row4*) (gamma + lane * 4);
        auto end = [&](int c) {                         // y16 = rmsnorm(o) gamma sigmoid(z)
            const int t = c * NT + w;
            if (!ends || c < 0 || t >= T) return;
            const Row4 x = *(const Row4*) &lo[c & 1][w][lane * 4], z0 = x2;
            // the butterfly of a wave of 32 columns (16, 8, 4, 2, 1 apart) with four columns to a lane, then the four waves' sums in order
            const float a0 = fmaf(x.x, x.x, of_xor<4>(x.x * x.x)), a1 = fmaf(x.y, x.y, of_xor<4>(x.y * x.y));
            const float a2 = fmaf(x.z, x.z, of_xor<4>(x.z * x.z)), a3 = fmaf(x.w, x.w, of_xor<4>(x.w * x.w));
            const float b0 = a0 + of_xor<2>(a0), b1 = a1 + of_xor<2>(a1), b2 = a2 + of_xor<2>(a2), b3 = a3 + of_xor<2>(a3);
            const float c0 = b0 + of_xor<1>(b0), c1 = b1 + of_xor<1>(b1), c2 = b2 + of_xor<1>(b2), c3 = b3 + of_xor<1>(b3);
            const float d0 = c0 + c2, d1 = c1 + c3, e = d0 + d1;
            const float ss = of_lane(e, 0) + of_lane(e, 8) + of_lane(e, 16) + of_lane(e, 24), scale = rsqrtf(ss / (float) S + eps);
            unsigned r0, r1;
            asm("v_fma_mixlo_f16 %0, %1, %2, 0" : "=v"(r0) : "v"(sigm(z0.x)), "v"(x.x * scale * ga.x));
            asm("v_fma_mixhi_f16 %0, %1, %2, 0" : "+v"(r0) : "v"(sigm(z0.y)), "v"(x.y * scale * ga.y));
            asm("v_fma_mixlo_f16 %0, %1, %2, 0" : "=v"(r1) : "v"(sigm(z0.z)), "v"(x.z * scale * ga.z));
            asm("v_fma_mixhi_f16 %0, %1, %2, 0" : "+v"(r1) : "v"(sigm(z0.w)), "v"(x.w * scale * ga.w));
            *(uint2*) (y16 + (size_t) t * ld16 + head * S + lane * 4) = make_uint2(r0, r1);
        };
        if (w == 0) *(Row4*) (mine + S + to) = *(const Row4*) (h + (HK + qh) * S + lane * 4);     // token 0's k is no token's next
        ask(0, 0); write(0); ask(1, 0); write(1); ask(2, 0); pull(0);
        lds_barrier();
        for (int p = 0; p <= groups; ++p) {     // turn p: the walk is at group p, the outputs of p - 1 are ready
            write(p + 2);
            end(p - 1);
            ask(p + 3, p);
            pull(p + 1);
            lds_barrier();
        }
    } else {
        const int col = wave * 32 + lane;
        float* const sb = state + (size_t) head * S;
        Rows32 b[6];                            // the three blocks of 64: step i's rows of the four groups at 4 (i % 16)
#pragma unroll
        for (int r = 0; r < S; ++r) { const int i = r & 31; b[i / 8][(i & 7) * 4 + (r >> 5)] = sb[(size_t) r * HV * S + col]; }
        b[4] = 0.0f; b[5] = 0.0f;
        float kv;
        {   // the first token's k s; every later one comes out of the walk
            float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int i = 0; i < 32; ++i)
#pragma unroll
                for (int g = 0; g < 4; ++g) part[g] = fmaf(b[i / 8][(i & 7) * 4 + g], h[(HK + qh) * S + g * 32 + i], part[g]);
            kv = part[0] + part[1] + part[2] + part[3];
        }
        const float rs = rsqrtf((float) S);
        // The walk leaves the compiler few scalar registers: what moves on from group to group is one pointer, one count and three shared-memory addresses.
        const float* rows = mine;
        int left = T;
        unsigned v_at = lds_of(&lv[0][0][0]) + col * 4, g_at = lds_of(&lg[0][0][0]), o_at = lds_of(&lo[0][0][0]) + col * 4;
        const unsigned v_end = v_at + (unsigned) sizeof(lv), g_end = g_at + (unsigned) sizeof(lg), o_end = o_at + (unsigned) sizeof(lo);
        lds_barrier();
        for (;;) {
            int g, k;
            asm volatile(STRATA_GDN1100_WALK
                         : "+{v[60:91]}"(b[0]), "+{v[92:123]}"(b[1]), "+{v[124:155]}"(b[2]), "+{v[156:187]}"(b[3]), "+{v[188:219]}"(b[4]), "+{v[220:251]}"(b[5]),
                           "+{v29}"(kv), [g] "=&s"(g), [k] "=&s"(k)
                         : [p] "s"(rows), [n] "s"(left), [r] "v"(rs), [v] "v"(v_at), [o] "v"(o_at), [u] "v"(g_at)
                         : "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v30", "v31", "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", "v40",
                           "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", STRATA_GDN1100_TEN(),
                           STRATA_GDN1100_TEN(1), STRATA_GDN1100_TEN(2), "s30", "s31", "s36", "s37", "s38", "s39", STRATA_GDN1100_TEN(4), STRATA_GDN1100_TEN(5),
                           STRATA_GDN1100_TEN(6), STRATA_GDN1100_TEN(7), STRATA_GDN1100_TEN(8), STRATA_GDN1100_TEN(9), "scc", "memory");
            lds_barrier();
            if (left <= NT) break;
            left -= NT;
            rows += NT * (2 * S);
            v_at += sizeof(lv[0]); if (v_at == v_end) v_at -= sizeof(lv);
            g_at += sizeof(lg[0]); if (g_at == g_end) g_at -= sizeof(lg);
            o_at += sizeof(lo[0]); if (o_at == o_end) o_at -= sizeof(lo);
        }
        lds_barrier();
        auto put = [&](const Rows32& b0, const Rows32& b1, const Rows32& b2, const Rows32& b3, int odd) {   // odd: a token count that leaves the row groups two banks on
            uint32_t at = col;
            asm volatile("" : "+v"(at));
#pragma unroll
            for (int r = 0; r < S; ++r) {
                const int i = r & 31, x = (i & 7) * 4 + (((r >> 5) + 2 * odd) & 3);
                sb[(size_t) r * HV * S + at] = i < 8 ? b0[x] : i < 16 ? b1[x] : i < 24 ? b2[x] : b3[x];
            }
        };
        switch (left) {
            case 1: put(b[4], b[5], b[0], b[1], 1); break;
            case 2: put(b[2], b[3], b[4], b[5], 0); break;
            case 3: put(b[0], b[1], b[2], b[3], 1); break;
            case 4: put(b[4], b[5], b[0], b[1], 0); break;
            case 5: put(b[2], b[3], b[4], b[5], 1); break;
            default: put(b[0], b[1], b[2], b[3], 0);
        }
    }
    }
#endif
}
/// Whether the program runs here: gfx1100, the compiled shapes, and scratch whose rows do not share a cache line.
static bool gdn_rec_gfx1100_ok(const float* y, int64_t T) {
    static thread_local int known = -1, ok = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != known) {
        cudaDeviceProp p{};
        known = dev;
        ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1100");
    }
    return ok && S == 128 && HV >= 2 * HK && ((uintptr_t) y & 127) == 0 && T > 0 && T < (int64_t) 1 << 30;
}
