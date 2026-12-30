// tests/prefill/hip_prompt_path_test.cpp - Unit tests for X2 unified HIP prompt_path(card, gate, down).
#include "strata/core/xtx_q4_pf.hpp"
#include "strata/prefill/hip_prompt_path.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
using strata::prefill::hip_prompt::Card;
using strata::prefill::hip_prompt::Path;
using strata::prefill::hip_prompt::prompt_path;
using strata::quant::Type;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}
}  // namespace

int main() {
    // 1. R9700 (gfx1201): h12p vs w12p priority across K, IQ, Q6_K
    {
        Card c{};
        c.ok = true; c.w12 = true; c.n_ff_256 = true; c.has_x16 = true;
        c.r9700_moe = true; c.r9700_h12p = true;
        require(prompt_path(c, (int) Type::Q4_K, (int) Type::Q5_K) == Path::kH12p, "R9700 h12p Q4_K/Q5_K");
        require(prompt_path(c, (int) Type::IQ3_S, (int) Type::IQ3_S) == Path::kH12p, "R9700 h12p IQ3_S/IQ3_S");
        require(prompt_path(c, (int) Type::Q6_K, (int) Type::Q6_K) == Path::kH12p, "R9700 h12p Q6_K/Q6_K");
        c.r9700_w12p = true; c.r9700_h12p = false;
        require(prompt_path(c, (int) Type::Q4_K, (int) Type::Q5_K) == Path::kW12p, "R9700 w12p Q4_K/Q5_K");
    }

    // 2. RX 9060/9070 (gfx12 without R9700 switch): #10909 STRATA_PF_FUSED_IQD=1 unlocks IQ3_XXS/IQ3_S, IQ4_XS/Q4_K, IQ3_S/IQ4_XS
    {
        Card c{};
        c.ok = true; c.w12 = true; c.n_ff_256 = true; c.fused_env = 1;
        require(prompt_path(c, (int) Type::IQ3_XXS, (int) Type::IQ3_S) == Path::kFallback, "gfx12 IQD off blocks IQ3_S down");
        require(prompt_path(c, (int) Type::IQ4_XS, (int) Type::Q4_K) == Path::kFallback, "gfx12 IQD off blocks Q4_K down");
        c.iqd_on = true;
        require(prompt_path(c, (int) Type::IQ3_XXS, (int) Type::IQ3_S) == Path::kW11, "gfx12 IQD on unlocks IQ3_XXS/IQ3_S");
        require(prompt_path(c, (int) Type::IQ4_XS, (int) Type::Q4_K) == Path::kW11, "gfx12 IQD on unlocks IQ4_XS/Q4_K");
        require(prompt_path(c, (int) Type::IQ3_S, (int) Type::IQ4_XS) == Path::kW11, "gfx12 IQD on unlocks IQ3_S/IQ4_XS");
    }

    // 3. Discrete RDNA3 (RX 7700 XT / RX 7900 XT): #11185 Q2_K/Q3_K gated cleanly behind f16_kq23_on
    {
        Card c{};
        c.ok = true; c.g11_wmma = true; c.g11 = true; c.n_ff_256 = true; c.fused_env = 1; c.f16_req = true; c.kq_on = true;
        require(prompt_path(c, (int) Type::Q3_K, (int) Type::Q3_K) == Path::kFallback, "gfx11 Q3_K stays off without STRATA_PF_F16_KQ23=1");
        require(prompt_path(c, (int) Type::Q2_K, (int) Type::Q3_K) == Path::kFallback, "gfx11 Q2_K stays off without STRATA_PF_F16_KQ23=1");
        c.f16_kq23_on = true;
        require(prompt_path(c, (int) Type::Q3_K, (int) Type::Q3_K) == Path::kF16Kq23, "gfx11 Q3_K/Q3_K takes kF16Kq23 when opted in");
        require(prompt_path(c, (int) Type::Q2_K, (int) Type::Q3_K) == Path::kF16Kq23, "gfx11 Q2_K/Q3_K takes kF16Kq23 when opted in");
        require(prompt_path(c, (int) Type::Q4_K, (int) Type::Q5_K) == Path::kF16, "gfx11 Q4_K/Q5_K takes kF16");
    }

    // 4. Strix Halo (gfx1151): KQP h11p default + register-direct Q6_K/Q8_0
    {
        Card c{};
        c.ok = true; c.g1151 = true; c.g11_wmma = true; c.n_ff_256 = true; c.has_x16 = true;
        c.kqp_strix = true; c.kqp_strix_h11p = true;
        require(prompt_path(c, (int) Type::Q3_K, (int) Type::Q3_K) == Path::kH11p, "Strix Halo KQP h11p covers Q3_K/Q3_K");
        require(prompt_path(c, (int) Type::Q4_K, (int) Type::Q5_K) == Path::kH11p, "Strix Halo KQP h11p covers Q4_K/Q5_K");
        c.kqp_strix = false; c.kqp_strix_h11p = false; c.halo_q4_fast = true;
        require(prompt_path(c, (int) Type::Q6_K, (int) Type::Q6_K) == Path::kHaloRegDirect, "Strix Halo regdirect Q6_K/Q6_K");
        require(prompt_path(c, (int) Type::Q8_0, (int) Type::Q8_0) == Path::kHaloRegDirect, "Strix Halo regdirect Q8_0/Q8_0");
    }

    // 5. RX 7900 XTX / XT (gfx1100): STRATA_XTX_Q4_PF, off by default; fp16 takes every K-quant / i-quant pair, int8 what STRATA_PF_F16=2 leaves
    {
        Card c{};
        c.ok = true; c.g11_wmma = true; c.g11 = true; c.rx7900xt = true; c.n_ff_256 = true; c.has_x16 = true;
        c.h11p_f16_2 = true; c.f16_req = true;
        require(prompt_path(c, (int) Type::IQ4_XS, (int) Type::Q4_K) == Path::kFallback, "gfx11 IQ4_XS/Q4_K stays off without STRATA_XTX_Q4_PF");
        require(prompt_path(c, (int) Type::Q3_K, (int) Type::Q3_K) == Path::kFallback, "gfx11 Q3_K/Q3_K stays off without STRATA_XTX_Q4_PF");
        const Path tq = prompt_path(c, 145, 146), nv = prompt_path(c, (int) Type::NVFP4, (int) Type::NVFP4);

        Card f = c;
        f.xtx_pf_fp16 = true;
        require(prompt_path(f, (int) Type::IQ4_XS, (int) Type::Q4_K) == Path::kH11p, "STRATA_XTX_Q4_PF=fp16 takes IQ4_XS/Q4_K");
        require(prompt_path(f, (int) Type::Q3_K, (int) Type::Q3_K) == Path::kH11p, "STRATA_XTX_Q4_PF=fp16 takes Q3_K/Q3_K");
        require(prompt_path(f, (int) Type::IQ1_M, (int) Type::Q5_0) == Path::kH11p, "STRATA_XTX_Q4_PF=fp16 takes IQ1_M/Q5_0");
        require(prompt_path(f, 145, 146) == tq && prompt_path(f, (int) Type::NVFP4, (int) Type::NVFP4) == nv, "fp16 leaves the trellis and NVFP4 pairs alone");
        f.n_ff_256 = false;
        require(prompt_path(f, (int) Type::IQ4_XS, (int) Type::Q4_K) == Path::kFallback, "a Q4_K down needs n_ff % 256 == 0");
        f.n_ff_256 = true; f.h11p_f16_2 = false; f.f16_req = false;
        require(prompt_path(f, (int) Type::IQ4_XS, (int) Type::Q4_K) == Path::kH11p, "STRATA_XTX_Q4_PF=fp16 does not need STRATA_PF_F16");
        f.fused_env = 0;
        require(prompt_path(f, (int) Type::IQ4_XS, (int) Type::Q4_K) == Path::kFallback, "STRATA_PF_FUSED=0 wins over STRATA_XTX_Q4_PF");

        Card i = c;
        i.xtx_pf_int8 = true;
        require(prompt_path(i, (int) Type::IQ4_XS, (int) Type::Q4_K) == Path::kW11, "STRATA_XTX_Q4_PF=int8 takes IQ4_XS/Q4_K");
        require(prompt_path(i, (int) Type::Q3_K, (int) Type::Q3_K) == Path::kW11, "STRATA_XTX_Q4_PF=int8 takes Q3_K/Q3_K");
        require(prompt_path(i, (int) Type::IQ4_XS, (int) Type::IQ4_NL) == Path::kH11p, "int8 leaves STRATA_PF_F16=2's pairs on it");
        require(prompt_path(i, (int) Type::IQ1_M, (int) Type::Q4_K) == Path::kFallback, "int8 has no IQ1_M gate/up");
        require(prompt_path(i, (int) Type::IQ4_XS, (int) Type::IQ1_M) == Path::kFallback, "int8 has no IQ1_M down");
        require(prompt_path(i, (int) Type::Q3_K, (int) Type::Q5_0) == Path::kFallback, "int8 has no Q5_0 down");
        require(prompt_path(i, 145, 146) == tq, "int8 leaves the trellis pairs alone");

        Card s = c;   // the card guard says no: a gfx1151 or a gfx12 never sees the switch, whatever the fields hold
        s.g11 = false; s.g1151 = true; s.rx7900xt = false; s.xtx_pf_fp16 = true;
        require(prompt_path(s, (int) Type::IQ4_XS, (int) Type::Q4_K) == Path::kFallback, "STRATA_XTX_Q4_PF is a discrete RDNA3 switch");
    }
    {
        using strata::core::XtxPf;
        using strata::core::xtx_q4_pf_parse;
        bool known = false;
        require(xtx_q4_pf_parse(nullptr) == XtxPf::Off && xtx_q4_pf_parse("") == XtxPf::Off && xtx_q4_pf_parse("0") == XtxPf::Off, "unset and 0 are off");
        require(xtx_q4_pf_parse("fp16", &known) == XtxPf::Fp16 && known && xtx_q4_pf_parse("int8", &known) == XtxPf::Int8 && known, "fp16 and int8");
        require(xtx_q4_pf_parse("1", &known) == XtxPf::Off && !known && xtx_q4_pf_parse("int4", &known) == XtxPf::Off && !known, "any other text is off");

        // the cards: the RX 7900 XTX and the RX 7900 XT, not the RX 7900 GRE (the same gfx1100) nor another RDNA3 card
        using strata::core::Rdna23Props;
        using strata::core::xtx_q4_pf_card;
        const auto card = [](const char* arch, int cus, uint64_t gib, const char* name) {
            Rdna23Props p{};
            p.warpSize = 32; p.gcnArchName = arch; p.multiProcessorCount = cus; p.totalGlobalMem = gib << 30; p.name = name;
            return p;
        };
        require(xtx_q4_pf_card(card("gfx1100", 96, 24, "AMD Radeon RX 7900 XTX")) && xtx_q4_pf_card(card("gfx1100", 48, 24, "")), "RX 7900 XTX, CUs or WGPs");
        require(xtx_q4_pf_card(card("gfx1100", 84, 20, "AMD Radeon RX 7900 XT")) && xtx_q4_pf_card(card("gfx1100", 42, 20, "AMD Radeon RX 7900 XT")), "RX 7900 XT, CUs or WGPs");
        require(!xtx_q4_pf_card(card("gfx1100", 80, 16, "AMD Radeon RX 7900 GRE")), "not the RX 7900 GRE");
        require(!xtx_q4_pf_card(card("gfx1101", 60, 16, "AMD Radeon RX 7800 XT")) && !xtx_q4_pf_card(card("gfx1151", 96, 24, "")), "not another gfx11 card");
        Rdna23Props igpu = card("gfx1100", 96, 24, "");
        igpu.integrated = 1;
        require(!xtx_q4_pf_card(igpu) && !xtx_q4_pf_card(Rdna23Props{}), "not an integrated GPU, not an unread one");
    }

    // 6. Explicit STRATA_PF_FUSED=0 disables all fused routes
    {
        Card c{};
        c.ok = true; c.w12 = true; c.r9700_moe = true; c.r9700_h12p = true; c.has_x16 = true; c.fused_env = 0;
        require(prompt_path(c, (int) Type::Q4_K, (int) Type::Q5_K) == Path::kFallback, "STRATA_PF_FUSED=0 disables all");
    }

    std::printf("hip_prompt_path_test: all checks passed\n");
    return 0;
}
