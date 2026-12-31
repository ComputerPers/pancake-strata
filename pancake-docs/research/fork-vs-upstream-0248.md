# Fork against upstream 0.2.48: the complete map

Compared: upstream main `0ad1f3d24` (v0.2.48) and the port branch `port-v0248` at `6b902b14b`, folders `engine terminal tools app .github`, 2026-12-31.
Every hunk of `git diff -U0 --ignore-space-at-eol` is assigned to one feature. The assignment starts from `git blame`; merge commits, removed lines and shared files were assigned by reading. Nothing was built or run for this map.

## Totals

| State | Features | Hunks | Lines added or changed |
|---|---|---|---|
| a) open upstream already, or in upstream | 9 | 88 | 1440 |
| b) being prepared by others now | 7 | 130 | 5499 |
| c) not ours to send | 9 | 227 | 5753 |
| d) fork only | 8 | 227 | 2752 |
| e) measured without gain | 1 | 49 | 705 |
| f) ours, missing upstream | 11 | 41 | 229 |
| g) an accident | 1 | 3 | 6 |
| **Sum** | 46 | 765 | 16384 |

Of the 11 features in f), 6 are ported to their own branch and 5 need no PR, because somebody else has the same fix open or because they change nothing. One more file, `terminal/tools/hip/gfx1201-hipblaslt-100500.txt`, differs only in its line endings (state g, no hunk here).

State a) has one feature that is in upstream already (gdn_gate). #12825 (STRATA_VERIFY_DEVICE_HITS on by default) is open as well, but it is not in the port branch.

## a) open upstream already, or in upstream

### STRATA_MTP_LOOKUP_SKIP / _FULL

open upstream: #12764.  (25 hunks, 232 lines)

- `engine/include/strata/core/mtp.hpp`: lines 216, 271 (4a96e387b)
- `engine/include/strata/execution/runtime_policy.hpp`: line 17 (4a96e387b)
- `engine/include/strata/program/runtime_config.hpp`: line 124 (4a96e387b)
- `engine/include/strata/spec/draft_policy.hpp`: line 204 (4a96e387b)
- `engine/include/strata/spec/window_rule.hpp`: line 54 (4a96e387b)
- `engine/src/core/mtp.cpp`: lines 3319, 3394, 3436, 3534, 3623 (4a96e387b)
- `engine/src/program/generate.cpp`: line 21506 (bd73c3369); lines 40101, 40255, 41379, 41444, 41793 (4a96e387b); line 41438 (25c0280b2)
- `engine/src/spec/draft_policy.cpp`: lines 629, 680 (4a96e387b); lines 666, 671, 678 (removed)
- `engine/src/spec/draft_policy_test.cpp`: line 53 (4a96e387b)
- `terminal/data/settings-register.json`: line 67345 (4a96e387b,bd73c3369)

### expert tier reset only when repeatable answers are asked for

open upstream: #12802.  (8 hunks, 26 lines)

- `engine/include/strata/core/q4_tier_reset.hpp`: lines 11, 22 (bb7e4652d)
- `engine/src/program/generate.cpp`: lines 34410, 34419 (bb7e4652d)
- `engine/src/spec/draft_policy_test.cpp`: lines 9, 1100 (bb7e4652d)
- `terminal/data/settings-register.json`: lines 90628, 90630 (bb7e4652d)

### the rocBLAS table lookup compiles without hipBLASLt

open upstream: #12728.  (3 hunks, 32 lines)

- `engine/src/prefill/gemm.cu`: lines 94, 440 (97a324c37); line 555 (removed)

### STRATA_INK_GQA_SHARED

open upstream: #11483.  (8 hunks, 342 lines)

- `engine/src/inkling2/hip/CMakeLists.txt`: line 94 (4d20bcbc6)
- `engine/src/inkling2/hip/ink_hip_backend.hip.cpp`: lines 21, 7807, 9843, 12615, 15509 (4d20bcbc6)
- `engine/src/inkling2/hip/ink_hip_gqa.hip.h`: line 1 (4d20bcbc6)
- `terminal/data/settings-register.json`: line 42471 (4d20bcbc6,d14e17aa5)

### STRATA_INK_GFX11_FAST / _CHUNK

open upstream: #11481.  (11 hunks, 90 lines)

- `engine/src/inkling2/hip/ink_hip_backend.hip.cpp`: line 1122 (1c69fed73); line 9100 (removed)
- `engine/src/inkling2/hip/ink_hip_strixhalo_cfg.hpp`: lines 26, 162, 182 (1c69fed73)
- `engine/src/inkling2/hip/ink_hip_strixhalo_decode.hip.h`: line 1953 (1c69fed73)
- `engine/src/inkling2/hip/ink_hip_strixhalo_uma.hip.h`: lines 231, 329, 360, 710 (1c69fed73)
- `terminal/data/settings-register.json`: line 42186 (1c69fed73)

### STRATA_Q36_FA, _ATT_GROUPED, _FA_FAST, _FA_HEAVY_FIRST

open upstream: #11480 (all four names are in its diff).  (7 hunks, 484 lines)

- `engine/src/qwen35/q36_engine.cu`: lines 881, 1959, 2306, 3161, 3226 (da93b94c6)
- `terminal/data/settings-register.json`: lines 85361, 85562 (da93b94c6)

### engine stdin writes under one lock

open upstream: #11478.  (7 hunks, 116 lines)

- `terminal/serve/server.py`: lines 757, 4354, 4489, 4721 (439bd6d88); lines 2161, 4622 (de91be548)
- `terminal/serve/test_engine_stdin_writes.py`: line 1 (de91be548)

### a finished JSON answer retires the disconnect watcher

open upstream: #11391.  (5 hunks, 114 lines)

- `terminal/serve/server.py`: lines 11360, 11547, 11567 (52c92da76); line 11633 (52c92da76,59cf70de0)
- `terminal/serve/test_json_watcher_retirement.py`: line 1 (52c92da76)

### gdn_gate covers every token

SHIPPED in a narrower form: #11393 went in as b699dafc7, only under STRATA_Q4_LITE. Every caller passes one token (layer.cpp:377, sycl layer.cpp:338), so nothing changes for a user. No PR; take upstream's text in the fork.  (14 hunks, 4 lines)

- `engine/src/kernels/cuda/elementwise.cu`: lines 50, 52 (25c0280b2); lines 54, 179, 180 (removed)
- `engine/src/kernels/elementwise_parity.cpp`: lines 117, 141 (removed)
- `engine/sycl/src/kernels/cuda/elementwise.dp.cpp`: lines 82, 87 (25c0280b2); lines 89, 258, 259 (removed)
- `engine/sycl/src/kernels/elementwise_parity.cpp`: lines 149, 174 (removed)

## b) being prepared by others now

### --grammar: tool calls and JSON replies held to their schema

others: up/toolguard-*.  (39 hunks, 1271 lines)

- `engine/CMakeLists.txt`: line 1578 (1a6bd2233)
- `engine/include/strata/core/verify.hpp`: lines 186, 1084 (a2de74120)
- `engine/include/strata/program/grammar/guard.hpp`: line 1 (a2de74120)
- `engine/metal/CMakeLists.txt`: line 397 (7dedf9381)
- `engine/src/core/verify.cpp`: line 1099 (a2de74120); line 11735 (a2de74120,c3edc9f4b)
- `engine/src/program/generate.cpp`: lines 69, 1842, 5348, 12891, 26262, 32052, 32158, 32250, 38153, 39107, 41082, 42050 (a2de74120); lines 39111, 39122 (e2d65175f)
- `engine/src/program/grammar/guard.cpp`: line 1 (a2de74120)
- `engine/tests/program/grammar_guard_test.cpp`: line 1 (a2de74120)
- `terminal/serve/grammar.py`: line 1 (a2de74120)
- `terminal/serve/server.py`: lines 424, 1359, 1402, 1519, 2445, 4362, 4463, 7079, 10016, 10050, 12854, 13128, 13290 (a2de74120)
- `terminal/serve/test_grammar_key.py`: line 1 (55ea5bc05)
- `terminal/tests/split/test_split_gen_keys.py`: line 77 (0eab98fa8)

### setup --install-tier, tier table and tests

others: install tiers.  (11 hunks, 1569 lines)

- `terminal/data/install-tiers.json`: line 1 (3c4c38be4)
- `terminal/serve/server.py`: lines 6385, 6425 (3c4c38be4)
- `terminal/setup.py`: lines 82, 10062, 19913, 19925 (3c4c38be4); line 9858 (3c4c38be4,9323d9cf7)
- `terminal/strata_control/install_tiers.py`: line 1 (3c4c38be4)
- `terminal/tests/terminal/test_install_tiers.py`: line 1 (3c4c38be4)
- `terminal/tests/terminal/test_no_debugger_children.py`: line 198 (8a27a1f6a)

### hipBLASLt table for Qwen4 on gfx1100

others: tab48 measurement.  (1 hunks, 103 lines)

- `terminal/tools/hip/gfx1100-hipblaslt-100500-q4.txt`: line 1 (3c4c38be4)

### STRATA_ADAPT_KMISS, _ADAPT_SWAPS_AUTO, _PROMPT_TAIL, _SWAP_BUDGET_FIX

others: closed-PR list.  (29 hunks, 993 lines)

- `engine/CMakeLists.txt`: line 991 (1a6bd2233)
- `engine/include/strata/program/kmiss_tier.hpp`: line 1 (73140ea3d)
- `engine/include/strata/program/prompt_tail.hpp`: line 1 (78651d16f)
- `engine/include/strata/program/swap_budget.hpp`: line 1 (78651d16f)
- `engine/src/program/generate.cpp`: lines 197, 19328, 19343, 24509, 24522, 24533, 24557, 24654, 24683, 24970, 25024, 25047, 25211, 25218, 25782, 37016, 37806 (91936557c); line 34505 (6b902b14b)
- `engine/tests/program/kmiss_tier_test.cpp`: line 1 (73140ea3d)
- `engine/tests/program/prompt_tail_test.cpp`: line 1 (78651d16f)
- `engine/tests/program/swap_budget_test.cpp`: line 1 (78651d16f)
- `terminal/data/settings-register.json`: lines 1230, 1751, 84957, 110361 (d14e17aa5)

### STRATA_VERIFY_ECAP, _MIN_ROWS

others: up/re-verify-ecap. The idea is jmnargi's (Strata-V100, MIT).  (23 hunks, 435 lines)

- `engine/CMakeLists.txt`: line 238 (1a6bd2233)
- `engine/include/strata/core/expert_source.hpp`: line 451 (4ecd129ea,c642961c4); line 685 (4ecd129ea)
- `engine/include/strata/core/verify.hpp`: lines 306, 872 (4ecd129ea)
- `engine/include/strata/core/verify_ecap.hpp`: line 1 (4ecd129ea)
- `engine/src/core/expert_source.cpp`: lines 4, 6373, 6423, 6820 (4ecd129ea)
- `engine/src/core/verify.cpp`: lines 32, 1613, 7657, 8191, 8198, 10983, 11509, 12056 (4ecd129ea)
- `engine/src/core/verify_ecap_test.cpp`: line 1 (4ecd129ea)
- `engine/src/program/generate.cpp`: lines 40936, 42555 (4ecd129ea); line 45186 (e2d65175f)
- `terminal/data/settings-register.json`: line 116719 (4ecd129ea)

### STRATA_INK_DEC_FUSE

others: up/re-ink-dec-fuse.  (21 hunks, 1097 lines)

- `engine/CMakeLists.txt`: line 423 (032b5673d)
- `engine/src/inkling2/hip/CMakeLists.txt`: line 91 (032b5673d)
- `engine/src/inkling2/hip/ink_hip_backend.hip.cpp`: lines 19, 8965, 9013, 9074, 9085, 9764, 9864, 9898, 10019, 10135, 10147, 10188, 15425, 15513 (032b5673d); line 1168 (032b5673d,4d20bcbc6)
- `engine/src/inkling2/hip/ink_hip_decfuse.hip.h`: line 1 (032b5673d)
- `engine/src/inkling2/hip/ink_hip_decfuse_rules.h`: line 1 (032b5673d)
- `engine/tests/core/ink_hip_decfuse_test.cpp`: line 1 (032b5673d)
- `terminal/data/settings-register.json`: line 40462 (032b5673d)

### expert arena asks for huge pages only when free 2 MiB blocks hold it + 2 GiB

others: #9482. T-2488: no load time gained, no PR.  (6 hunks, 31 lines)

- `engine/include/strata/core/arch_defaults.hpp`: lines 16, 100 (9a295a663)
- `engine/src/core/arch_defaults_test.cpp`: line 622 (9a295a663)
- `engine/src/core/pinned.cu`: lines 618, 623, 630 (9a295a663)

## c) not ours to send

### STRATA_XTX_FUSE and STRATA_GUMBEL_FAST

routhjim (routhjim/Strata, branch xtx-qwen4, d42d663f0..9d8d2ff06, MIT); named in the commit and the register text. His PRs #1480 #1391 #1360 #1281 are closed; none for these switches.  (125 hunks, 3145 lines)

- `engine/cmake/strata_gpu_engine.cmake`: line 1638 (d34e7311d)
- `engine/include/strata/core/mtp.hpp`: lines 22, 504 (d34e7311d)
- `engine/include/strata/core/xtx_fuse.hpp`: line 1 (d34e7311d)
- `engine/include/strata/kernels/elementwise.hpp`: line 128 (d34e7311d)
- `engine/include/strata/kernels/iq_kernels.hpp`: line 109 (d34e7311d)
- `engine/include/strata/kernels/native_mmvq.hpp`: lines 52, 256 (d34e7311d)
- `engine/include/strata/kernels/native_rope.hpp`: line 31 (d34e7311d)
- `engine/include/strata/kernels/verify_kernels.hpp`: lines 216, 260 (d34e7311d)
- `engine/src/core/mtp.cpp`: lines 25, 72, 126, 347, 393, 630, 1429, 1943, 1968, 1978, 1996, 2052, 2069, 2095, 2189, 2192, 2231, 2238, 2255, 2269, 2301, 2325, 2380, 2410, 2423, 2713, 2715 (d34e7311d); line 2467 (d34e7311d,25c0280b2)
- `engine/src/core/verify.cpp`: lines 24, 2719, 3541, 3544, 3568, 3580, 3604, 3720, 3722, 4102, 4199, 4206, 4590, 4659, 4807, 5128, 5294, 5402, 5458, 5495, 5509, 5530, 5620, 5643, 5724, 5771, 5806, 5809, 5983, 6022, 6056, 6069, 6080, 6102, 6306, 6338 (d34e7311d); line 252 (d34e7311d,bd73c3369); line 2223 (bd73c3369); line 2747 (d34e7311d,25c0280b2); lines 4639, 4787 (25c0280b2)
- `engine/src/kernels/cuda/elementwise.cu`: lines 272, 291, 522, 532 (d34e7311d)
- `engine/src/kernels/cuda/iq_kernels.cu`: lines 7, 18, 11373, 11468 (d34e7311d)
- `engine/src/kernels/cuda/iq_xtx_fused.cuh`: line 1 (d34e7311d)
- `engine/src/kernels/cuda/native_mmvq.cu`: lines 55, 100, 255, 5703, 5735, 6416 (d34e7311d)
- `engine/src/kernels/cuda/native_rope.cu`: lines 73, 132, 337 (d34e7311d); line 78 (removed)
- `engine/src/kernels/cuda/rdna_gr.cu`: lines 9, 904, 1262 (d34e7311d)
- `engine/src/kernels/cuda/rdna_mmvq.cu`: lines 14, 21, 41, 47, 419, 644, 862, 993 (d34e7311d)
- `engine/src/kernels/cuda/sampler.cu`: lines 995, 1588 (d34e7311d)
- `engine/src/kernels/cuda/shared_expert.cu`: lines 42, 1946 (d34e7311d)
- `engine/src/kernels/cuda/verify_kernels.cu`: lines 25, 3154, 3267, 4660, 4754, 5735 (d34e7311d)
- `engine/src/kernels/rdna_seg_bench.cpp`: line 1 (d34e7311d)
- `engine/src/kernels/xtx_expert_bench.cpp`: line 1 (d34e7311d)
- `engine/src/kernels/xtx_fuse_parity.cpp`: line 1 (d34e7311d)
- `terminal/data/settings-register.json`: lines 24225, 118575 (d34e7311d,bd73c3369)

### STRATA_XTX_Q4_PF, with the wider guard in xtx_q4.hpp

6Xkljk8Vj7Tk1k4 (752237e19, MIT); named in moe_fused_iq.cu. No PR of his for it; he sends his parts through issue #12090.  (38 hunks, 318 lines)

- `engine/cmake/backends/hip.cmake`: line 100 (df514cd28)
- `engine/include/strata/core/xtx_q4.hpp`: lines 16, 31, 48, 83 (df514cd28)
- `engine/include/strata/core/xtx_q4_pf.hpp`: line 1 (df514cd28)
- `engine/include/strata/prefill/hip_prompt_path.hpp`: lines 67, 131, 181, 191 (df514cd28)
- `engine/src/prefill/moe_fused_iq.cu`: lines 39, 3679, 3715, 3874, 4507, 4531, 4610, 4615, 4627, 4646, 4844, 5025, 5147 (df514cd28); line 4608 (removed); line 5082 (df514cd28,d684006d9)
- `engine/src/prefill/prefill.cpp`: line 50 (df514cd28); lines 925, 963, 967, 6812, 7087, 7274, 8565, 8658 (d684006d9); line 1149 (df514cd28,d684006d9)
- `engine/tests/prefill/hip_prompt_path_test.cpp`: line 2 (df514cd28); line 71 (df514cd28,d684006d9)
- `terminal/data/settings-register.json`: line 118653 (df514cd28,bd73c3369)

### STRATA_PA_PAIRS

6Xkljk8Vj7Tk1k4 (0ee261839, MIT). No PR of his for it.  (16 hunks, 583 lines)

- `engine/cmake/strata_gpu_engine.cmake`: line 797 (da5702dd4,d8fa48d35)
- `engine/include/strata/kernels/qsa_prompt_attn.hpp`: lines 36, 40 (da5702dd4)
- `engine/metal/src/engine/stubs_0291.cpp`: line 16 (da5702dd4)
- `engine/src/kernels/cuda/attn_pf_gfx1100.cuh`: line 1 (da5702dd4)
- `engine/src/kernels/cuda/qsa_prompt_attn.cu`: lines 41, 7914, 7922, 7928, 7932 (da5702dd4)
- `engine/src/prefill/prefill.cpp`: lines 8278, 8295, 13125, 14609 (da5702dd4)
- `engine/tests/hip/attn_pairs.cpp`: line 1 (da5702dd4)
- `terminal/data/settings-register.json`: line 71614 (da5702dd4,bd73c3369)

### STRATA_SELECT_PICK

6Xkljk8Vj7Tk1k4 (MIT). Also failed parity: T-2479.  (8 hunks, 717 lines)

- `engine/include/strata/kernels/qsa_select.hpp`: line 106 (d8fa48d35,4602ef8f5)
- `engine/src/kernels/cuda/qsa_select.cu`: lines 49, 132 (d8fa48d35); line 5709 (d8fa48d35,4602ef8f5)
- `engine/src/kernels/cuda/select_pf_gfx1100.cuh`: line 1 (d8fa48d35)
- `engine/src/prefill/prefill.cpp`: line 7983 (d8fa48d35)
- `engine/tests/hip/select_pick.cpp`: line 1 (d8fa48d35)
- `terminal/data/settings-register.json`: line 103763 (d8fa48d35,bd73c3369,f0b0994bd)

### STRATA_GDN_PP=3

6Xkljk8Vj7Tk1k4 (MIT). Also failed parity: T-2479.  (17 hunks, 340 lines)

- `engine/include/strata/core/gfx11_extra.hpp`: line 49 (9c5872410)
- `engine/src/core/gfx11_extra_test.cpp`: line 67 (9c5872410)
- `engine/src/prefill/gdn_rec_gfx1100.cuh`: line 1 (8df02ee46)
- `engine/src/prefill/kernels.cu`: lines 3807, 7201 (8df02ee46); line 7172 (1597c6177); line 7210 (8df02ee46,9c5872410,1597c6177); line 7229 (removed)
- `engine/tests/hip/gdn_rec_head.cpp`: lines 5, 20, 46, 55, 80, 108, 115 (8df02ee46)
- `terminal/data/settings-register.json`: line 19936 (bd73c3369); line 19949 (f0b0994bd)

### STRATA_HIP_LEVELS

6Xkljk8Vj7Tk1k4 (MIT). Also slower: T-2492, -6 to -7 %.  (12 hunks, 490 lines)

- `engine/CMakeLists.txt`: line 514 (5e2f783fb)
- `engine/include/strata/core/hip_levels.hpp`: line 1 (5e2f783fb)
- `engine/include/strata/hip_compat/cuda_runtime.h`: lines 15, 187, 189, 194 (5e2f783fb)
- `engine/src/core/verify.cpp`: line 9570 (5e2f783fb)
- `engine/src/program/generate.cpp`: line 47 (5e2f783fb); lines 5020, 5631 (b72d4b5f3,5e2f783fb)
- `engine/tests/core/hip_levels_test.cpp`: line 1 (5e2f783fb)
- `terminal/data/settings-register.json`: line 28698 (5e2f783fb,bd73c3369,f0b0994bd)

### STRATA_SH_Q8_REUSE on HIP wave32

Alon-W/Strata 6a705feba (MIT). Also flat: T-2468, -0.1 to +0.3 %.  (4 hunks, 7 lines)

- `engine/src/core/verify.cpp`: lines 329, 5734 (68d083414)
- `terminal/data/settings-register.json`: line 104800 (68d083414,bd73c3369); line 104811 (68d083414)

### STRATA_NH_Q4K

gating from android-imdad/Carnelian 3f5d75803 (Imdad Ismail). Also superseded: T-2471 void; KL 0.158 and top-1 83.3 % on 0.2.44.  (4 hunks, 48 lines)

- `engine/src/prefill/moe_fused_iq.cu`: line 3859 (f002e1d58,b1f0321e9); lines 3882, 4655 (b1f0321e9)
- `terminal/data/settings-register.json`: line 68215 (f002e1d58)

### STRATA_GDN_AB_HIP

AlligatorDan (Patrick), Strata-7900XTX b0c441354 of 2026-12-08 (MIT): the same kernel gdn_ab_hip_w4_kernel and the same dispatch. The fork commit 4c644b70d does not name him. No PR of his has it (open: #11064 to #11067, all Muse-Glimmer).  (3 hunks, 105 lines)

- `engine/src/kernels/cuda/verify_kernels.cu`: lines 270, 2460 (4c644b70d)
- `terminal/data/settings-register.json`: line 18758 (d14e17aa5)

## d) fork only

### workflow action versions

dependency bumps in the fork's CI.  (55 hunks, 56 lines)

- `.github/workflows/backends.yml`: lines 79, 82, 109, 112, 146, 149, 176, 186, 216, 219, 256, 259, 291, 294, 331, 334, 359, 369 (307bacf6a)
- `.github/workflows/check.yml`: lines 86, 89, 111, 114, 119, 131, 158, 161, 166, 196, 218, 221, 226, 238 (307bacf6a)
- `.github/workflows/docker-images.yml`: lines 52, 83 (removed)
- `.github/workflows/docs.yml`: lines 58, 61, 68 (307bacf6a)
- `.github/workflows/intake.yml`: lines 36, 41, 51, 56 (307bacf6a)
- `.github/workflows/intel-runner.yml`: lines 29, 48, 335, 429, 449, 475 (307bacf6a)
- `.github/workflows/metal-build.yml`: line 32 (removed)
- `.github/workflows/reopen.yml`: lines 29, 34 (307bacf6a)
- `.github/workflows/scripts-test.yml`: line 17 (307bacf6a)
- `.github/workflows/snapshot.yml`: lines 70, 73, 78, 92 (307bacf6a)

### Node 26.15.1 instead of 24.24.0, vite 6.4.6

a dependency change needs an issue first (CONTRIBUTING).  (36 hunks, 41 lines)

- `.github/CONTRIBUTING.md`: line 161 (3640b75cd)
- `.github/workflows/check.yml`: lines 122, 169, 229 (82353f0e5)
- `.github/workflows/scripts-test.yml`: line 20 (82353f0e5)
- `.github/workflows/snapshot.yml`: line 80 (82353f0e5)
- `app/desktop/scripts/fetch-node.ps1`: lines 11, 20, 22, 52 (removed)
- `app/desktop/scripts/fetch-node.sh`: lines 18, 21, 27, 32 (removed)
- `app/desktop/src-tauri/src/main.rs`: lines 478, 480 (379a16a31)
- `app/host/README.md`: line 9 (379a16a31)
- `app/host/package-lock.json`: lines 26, 2109 (58623c6ba); line 29 (13105222e); lines 62, 1487, 1504, 1572, 1877, 1940, 2113 (removed)
- `app/host/package.json`: line 44 (58623c6ba); line 47 (379a16a31)
- `app/host/tests/native-gateway.test.mjs`: line 86 (82353f0e5)
- `terminal/tests/desktop/test_fetch_node.py`: line 41 (removed)
- `tools/check`: line 21 (379a16a31)
- `tools/packaging/appimage/README.md`: lines 50, 68 (removed)
- `tools/packaging/appimage/inputs.manifest.json`: line 5 (removed)
- `tools/packaging/mac/entitlements-node.plist`: line 11 (379a16a31)

### one more assertion in test_expert_heat.py

passes on both; not worth a PR.  (2 hunks, 2 lines)

- `terminal/serve/test_expert_heat.py`: lines 132, 137 (removed)

### tools/perf_guard*.py

guards ports into the fork with the fork's own feature ledger; 2,416 lines, no baseline yet.  (3 hunks, 2416 lines)

- `tools/perf_guard.py`: line 1 (e2e3ed09c)
- `tools/perf_guard_core.py`: line 1 (e2e3ed09c)
- `tools/test_perf_guard.py`: line 1 (e2e3ed09c)

### "hy4" in the unchanged list of test_windows_intel_arch_0178.py

passes on both.  (1 hunks, 1 lines)

- `terminal/tools/test_windows_intel_arch_0178.py`: line 97 (6de61439b)

### spawn counts and comments in test_no_debugger_children.py

the test only fails on a count that is too low; upstream's counts are enough.  (4 hunks, 8 lines)

- `terminal/tests/terminal/test_no_debugger_children.py`: line 187 (e2d65175f,5f90c7096); line 200 (8a27a1f6a,6de61439b); lines 207, 219 (e2d65175f)

### arch_defaults_test.cpp: gfx1201 sets STRATA_PF_FUSED

one extra expectation from an earlier merge; upstream tests the same set in gfx12_extra_test. Passes on both.  (1 hunks, 3 lines)

- `engine/src/core/arch_defaults_test.cpp`: line 568 (b63966657)

### settings register: regenerated fields of upstream entries

written by tools/settings_register.py (line numbers, order of doc mentions, "since", guessed parse kinds). It is rebuilt with every PR, so it is no PR of its own.  (125 hunks, 225 lines)

- `terminal/data/settings-register.json`: lines 1968, 3778, 12327, 16524, 31816, 33120, 33271, 33577, 36929, 37014, 55229, 55258, 61989, 65600, 69404, 93058, 93223, 112644, 118271 (25c0280b2); lines 3953, 4954, 5440, 5824, 5828, 5832, 5836, 5840, 8344, 9145, 16937, 17030, 18599, 18890, 19611, 19756, 20930, 22794, 22970, 23144, 23249, 23349, 23947, 25982, 28095, 38946, 50728, 51481, 51526, 59323, 59395, 59398, 59485, 59531, 65096, 65100, 65397, 65402, 66741, 68458, 70364, 73618, 73622, 73948, 73950, 74553, 74555, 76947, 79433, 82268, 83000, 90959, 91403, 91407, 91895, 93257, 95191, 95488, 97186, 97324, 99276, 99392, 99469, 99504, 99701, 99736, 99771, 99806, 99841, 99911, 99952, 100028, 100157, 100778, 101607, 104189, 104424, 106161, 106270, 109104, 109106, 111228, 111269, 111310, 114693, 114695, 115699, 117530, 117839 (d14e17aa5); lines 20928, 25980, 51523, 59321, 59393, 59483, 59529, 79431, 82266, 117837 (removed); lines 30984, 35674 (1a6bd2233); lines 104898, 105046, 105049 (bd73c3369); line 110199 (b473b5ee0,25c0280b2); line 119571 (3c4c38be4,1a6bd2233)

## e) measured without gain

### STRATA_FS_RING

ours, after ideas of Apex, Speculating Experts and radiance. T-2472: median -0.4 / -0.4 / +1.1 / -0.3 % against the served default, dropped.  (49 hunks, 705 lines)

- `engine/cmake/backends/cpu.cmake`: line 232 (c642961c4)
- `engine/include/strata/core/expert_nibble.hpp`: line 291 (c642961c4)
- `engine/include/strata/core/foresight_ring.hpp`: line 1 (c642961c4)
- `engine/include/strata/core/foresight_swap.hpp`: lines 22, 62, 90, 137, 167 (c642961c4)
- `engine/include/strata/core/verify.hpp`: lines 650, 1126 (c642961c4)
- `engine/src/core/expert_source.cpp`: lines 16, 6363, 6514, 6547, 6977, 8317, 8325, 8330, 8332, 8353, 8371, 8378, 8417, 8420, 8429, 8443, 8457, 8463, 8520, 8661, 8689 (c642961c4); line 6467 (c642961c4,bd73c3369)
- `engine/src/core/verify.cpp`: lines 1223, 1936, 5670, 8184, 8683 (c642961c4); line 1670 (c642961c4,2b54e2508)
- `engine/src/program/generate.cpp`: lines 4967, 16459, 16464, 21152, 23714, 23722, 36408 (c642961c4)
- `engine/tests/core/file_expert_source_test.cpp`: lines 1210, 1563 (c642961c4)
- `engine/tests/core/foresight_ring_test.cpp`: line 1 (c642961c4)
- `terminal/data/settings-register.json`: line 18198 (c642961c4,bd73c3369)

## f) ours, missing upstream

### seed -1 takes a random seed

PORTED: up/re-serve-seed 303c894e6.  (1 hunks, 1 lines)

- `terminal/serve/server.py`: line 2356 (648fb234d)

### Hy4.1-Flash rows follow the computer asked about

PORTED: up/re-hy4-rows 8e62798da.  (1 hunks, 4 lines)

- `terminal/tools/strata_mcp.py`: line 651 (0266d451a)

### setup refuses an --effort level Qwen4 does not have

PORTED: up/re-qwen4-effort 1c9404f0b.  (3 hunks, 6 lines)

- `terminal/setup.py`: line 19937 (0266d451a)
- `terminal/tools/test_setup_qwen4.py`: line 110 (1a6bd2233); line 114 (6de61439b)

### the model list reads settings and tables once

PORTED: up/re-catalog-one-look d418cdf11.  (16 hunks, 140 lines)

- `.github/workflows/snapshot.yml`: line 60 (3640b75cd)
- `terminal/strata_cli/launch/catalog.py`: lines 12, 14, 21, 30, 53, 481, 488, 641, 675, 748, 1160 (3640b75cd)
- `terminal/tests/terminal/test_catalog_one_look.py`: line 1 (3640b75cd)
- `tools/check`: lines 436, 473, 616 (3640b75cd)

### tests that no longer match the code

PORTED: up/re-stale-tests 5b04eed99.  (4 hunks, 9 lines)

- `app/host/tests/nemochonk-reserve.test.mjs`: line 101 (6de61439b)
- `terminal/tests/terminal/test_intel_download.py`: line 42 (removed)
- `terminal/tests/terminal/test_ling32_gui.py`: line 200 (removed)
- `terminal/tests/terminal/test_unsloth_gpu_fit_0213.py`: line 56 (6de61439b)

### STRATA_Q6_PACKED_MIN_COLS

PORTED: up/re-q6-packed-min d0dc75247. The fork's own form has a bug, see below.  (5 hunks, 41 lines)

- `engine/src/kernels/cuda/native_mmvq.cu`: lines 4309, 4737, 5120 (b83d55282)
- `engine/src/kernels/cuda/t32_dense_exact.cuh`: line 724 (b83d55282)
- `terminal/data/settings-register.json`: line 90973 (d14e17aa5)

### prompt kernels: no FMA contraction in prefill/kernels.cu

NO PR: likemusic's open #12694 fixes the same failure (odd ldx 10241) at its cause.  (1 hunks, 6 lines)

- `engine/src/prefill/kernels.cu`: line 45 (3c9309878)

### test skips: Q6_K pair off gfx12, wide-64 block on HIP

NO PR: likemusic's open #12660 fixes both guards.  (2 hunks, 10 lines)

- `engine/src/kernels/bf16_gemv_parity.cpp`: line 262 (b63966657)
- `engine/tests/cuda/prefill_fused_iq_test.cpp`: line 1269 (3c9309878)

### a valid picture in test_vision_elastic_http.py

NO PR: matias-casal's open #12026.  (5 hunks, 8 lines)

- `terminal/serve/test_vision_elastic_http.py`: lines 2, 117, 121, 124, 126 (6de61439b)

### quiet_crash_env for the new Control child

NO PR: no effect. cli.py:2472 and runtime.py:1813 already set it in the process, and the child inherits it.  (2 hunks, 2 lines)

- `terminal/strata_control/engine_update.py`: lines 497, 512 (0266d451a)

### Intel route asks for the platform it was given

NO PR: upstream already returns False for a Mac (#12563), and Windows and Linux both ship the engine, so the answer is the same.  (1 hunks, 2 lines)

- `terminal/strata_control/intel_app.py`: line 223 (0266d451a)

## g) an accident

### line endings and unused leftovers

remove in the fork.  (3 hunks, 6 lines)

- `terminal/serve/glimmer_kind.py`: line 9 (0266d451a)
- `terminal/tests/terminal/test_no_acquisition.py`: line 55 (removed)
- `terminal/tools/test_setup_model_pins.py`: line 265 (removed)

## Findings that need a change in the fork

1. **STRATA_Q6_PACKED_MIN_COLS can leave columns uncomputed.** `engine/src/kernels/cuda/native_mmvq.cu:5120` checks the column count inside `q6_packed_mmvq`. That function cuts a window of more than 16 columns into chunks of up to 32 and calls itself for a last chunk of 16 or fewer (line 5148 onwards) without looking at the answer. With N set and a last chunk smaller than N, the call returns false and those columns keep their old contents. It needs STRATA_Q6_PACKED=1, N above 1 and more than 32 columns in one call. Found by reading, not reproduced. The ported version asks in the callers instead.
2. **STRATA_GDN_AB_HIP has no credit.** Commit 4c644b70d and the register entry do not name AlligatorDan (Patrick), whose b0c441354 of 2026-12-08 holds the same kernel. Add the credit.
3. **Take upstream's text for gdn_gate** in elementwise.cu, elementwise.dp.cpp and both elementwise_parity.cpp.
4. **Drop the fork's own fixes when the others land:** the fp-contract pragma in `engine/src/prefill/kernels.cu:45` (#12694), the two test skips (#12660), the picture test (#12026).
5. **Accidents to clean:** line endings of `gfx1201-hipblaslt-100500.txt` and `app/host/package-lock.json`; the unused import in `terminal/serve/glimmer_kind.py:9`; extra lines in test_setup_model_pins.py:265 and test_no_acquisition.py:55, whose tests pass without them.
6. **Two texts name the wrong Node version.** `app/desktop/scripts/fetch-node.ps1:22` says the SHA-256 is of node-v24.12.0 beside the 26.15.1 digest. `tools/packaging/mac/entitlements-node.plist:11` says the measurement was made with 26.15.1; it was made with 24.12.0.

## Not certain

- An outside author's PR was searched by switch name and by author. A PR that uses another name could have been missed.
- Upstream uses a narrower guard (`STRATA_USE_HIP` only) in xtx_q4.hpp, r9700_q4.hpp and halo_q4.hpp than elsewhere. strata_pf_own is compiled without that define. This may be a hidden fault upstream; no wrong result is known. The wider guard is 6Xkljk8Vj7Tk1k4's.
- STRATA_GDN_AB_HIP was measured once, on an older version: long T=0 decode 206.8 to 212.5 tok/s. That number is not valid for 0.2.48.
