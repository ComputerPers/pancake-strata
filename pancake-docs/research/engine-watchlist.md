# Engine watchlist: the standing search list for engine surveys

Last updated 2026-12-29. "Watch": yes = check in the next survey; low = only when passing by; no = skip unless something changes; not found = could not be confirmed. Notes come from reading pages and APIs, not from building or running anything. Stars and dates are as seen on 2026-12-29 and go out of date.

## llama.cpp family and quantization-focused runtimes

| Engine | URL | What it is | Watch |
|---|---|---|---|
| llama.cpp | https://github.com/ggml-org/llama.cpp | Core C/C++ GGUF runtime | yes |
| ik_llama.cpp | https://github.com/ikawrakow/ik_llama.cpp | Fork with custom quants and CPU/GPU split | yes |
| bitnet.cpp | https://github.com/microsoft/BitNet | 1.58-bit (ternary) CPU/GPU inference | low |
| KoboldCpp | https://github.com/LostRuins/koboldcpp | Single-file llama.cpp server (AGPL-3.0, do not copy code) | low (watch through llama.cpp) |
| Ollama | https://github.com/ollama/ollama | Daemon and CLI over llama.cpp and MLX | low |
| hilum-local-llm-engine | https://github.com/hilum-labs/hilum-local-llm-engine | llama.cpp fork with Node.js / React Native wrapper, mobile GPUs | no |
| sr-hpm | https://github.com/Javitax47/sr-hpm | llama.cpp patches: IQ3 CPU expert kernels, chat checkpoints | low |
| tandem.cpp | https://github.com/ewhacc/tandem.cpp | llama.cpp fork for MoE larger than VRAM; publishes RX 7900 XTX numbers | yes |
| SandRunes | https://github.com/KyaniteLabs/SandRunes | Vulkan llama.cpp-based engine, MoE cache with CPU share | low |
| BigCherry | https://github.com/audiagentic/bigcherry | Patch set over Radiance / llama.cpp for RDNA2/3/4 | low |

## GPU and server runtimes

| Engine | URL | What it is | Watch |
|---|---|---|---|
| KTransformers | https://github.com/kvcache-ai/ktransformers | CPU/GPU hybrid MoE runtime | yes |
| vLLM | https://github.com/vllm-project/vllm | PagedAttention serving engine | yes |
| SGLang | https://github.com/sgl-project/sglang | Serving runtime with radix prefix caching | yes |
| TensorRT-LLM | https://github.com/NVIDIA/TensorRT-LLM | NVIDIA kernels and runtime | low (release level) |
| ExLlamaV3 | https://github.com/turboderp-org/exllamav3 | Quantized CUDA/ROCm engine for consumer GPUs | yes |
| ExLlamaV2 | https://github.com/turboderp-org/exllamav2 | Predecessor of ExLlamaV3, dormant | no |
| TabbyAPI | https://github.com/theroyallab/tabbyAPI | OpenAI-compatible server for ExLlama (AGPL-3.0) | low (tool-call parsing only) |
| LMDeploy | https://github.com/InternLM/lmdeploy | TurboMind and PyTorch serving engines | low (GDN, state checkpoints) |
| LightLLM | https://github.com/ModelTC/LightLLM | Python/Triton serving; hybrid radix cache | low |
| Aphrodite Engine (now Sonar) | https://github.com/dphnAI/sonar | vLLM-derived engine (AGPL-3.0); NF12 weights | low |

## MoE-on-consumer-hardware engines

| Engine | URL | What it is | Watch |
|---|---|---|---|
| NInfer | https://github.com/Neroued/ninfer | C++/CUDA engine for a closed model set, host expert cache, DFlash2/MTP | yes |
| Kinetic | https://github.com/Veloresearch/kinetic | Rust GGUF engine, CPU/CUDA/Vulkan/Metal, expert offload | yes |
| Radiance | https://github.com/neilzhao-piee/radiance | AMD-first C++/HIP server with gfx1100 kernels (mirror; upstream codeberg page returned 404) | yes |
| QEngine | https://github.com/bpx03/QEngine | NVIDIA RTX 3000-5000 MoE engine, well documented knobs | yes |
| FreeToken | https://github.com/FlashML-org/FreeToken | MoE on consumer NVIDIA cards, paper arXiv:2608.16157 | yes (paper, residency policy) |
| PolyStrata | https://github.com/VecSzn/PolyStrata | Strata-based downstream project | low |
| Caldera | https://github.com/yassinsolim/caldera | HIP engine for RDNA2/3/3.5/4, gfx11 kernels for Qwen4 | yes |
| LocalMind | https://github.com/BareNative/LocalMind | C++23/Vulkan MoE engine, many decision records (EUPL-1.2, ideas only) | yes |
| Lucebox | https://github.com/Luce-Org/lucebox | RDNA4 + RDNA3.5 and CUDA engine, agent prefix cache | low (cache policy) |
| Ocak | https://github.com/Mechres/ocak | Rust, own Vulkan kernels, RDNA2-4 | low |
| infr | https://github.com/kryptic-sh/infr | Rust Vulkan-first engine, MoE paging | low |
| tqLLM | https://github.com/turbo-tan/tqllm | C++ engine for CUDA, Metal, Vulkan | low |
| Mantiq | https://github.com/dahanco/mantiq | MoE engine with VRAM/RAM/NVMe tiers | low |
| UKA | https://github.com/32x-k/uka | C++/HIP, R9700 plus Strix Halo helper | low |
| yas | https://github.com/Licenser/yas | Self-tuning Rust engine, NVIDIA only | no |
| RustingStrata | https://github.com/RustingStudio/RustingStrata | Rust GGUF MoE engine, CUDA and Vulkan (not examined; non-standard licence) | low |
| raminfer | https://github.com/suyashkrishangarg/raminfer | Windows CPU engine for MoE larger than RAM | no |
| Pulsar | https://github.com/giannisanni/pulsar | SSD-streaming CUDA MoE engine, stale | no |
| Paddock | https://github.com/truespar/paddock | Rust/C++ with CUDA and Metal kernels | low |
| TensorSharp | https://github.com/zhongkaifu/TensorSharp | .NET GGUF engine, CUDA/Metal/Vulkan/CPU | no |
| ds4 (DwarfStar; listed as "ds424") | https://github.com/antirez/ds4 | Metal/CUDA/Strix engine with disk KV. No project named "ds424" was found | low |
| MaClawLLM | https://github.com/RapidAI/MaClawLLMSrv | Only an empty repository was found | not found |

## AMD APU (unified memory)

| Engine | URL | What it is | Watch |
|---|---|---|---|
| Gufo | https://github.com/gufo-org/gufo | HIP engine for Ryzen AI APUs; records kept and rejected experiments on the two target models | yes |
| superroc | https://github.com/kingjones30/superroc | Strix Halo engine, own FP4 packs | low |
| Crucible | https://github.com/jaedync/crucible-strix-halo | C++/HIP and Rust engine for Strix Halo | low |

## Apple Silicon

| Engine | URL | What it is | Watch |
|---|---|---|---|
| MLX | https://github.com/ml-explore/mlx | Apple array framework under most MLX runtimes | low (release level) |
| mlx-lm | https://github.com/ml-explore/mlx-lm | MLX model runtime | low |
| oMLX | https://github.com/jundot/omlx | MLX server, expert offload and draft-tree work | yes |
| mlx-serve | https://github.com/ddalcu/mlx-serve | Zig/Swift server, bundles Splash | low |
| mlx-vlm | https://github.com/Neywa-Labs/mlx-vlm | MLX vision-language runtime | low |
| mlx-dspark | https://github.com/ARahim3/mlx-dspark | DFlash/DFlash2/DSpine drafting with tree verify | low (occasional) |
| vllm-mlx | https://github.com/waybarrios/vllm-mlx | MLX server with Eagle3 drafting and prefix cache | low |
| Inco Splash | https://github.com/incoai/splash | DFlash2 with custom Metal kernels | yes (DFlash2 reference) |
| DeeWaanAI Serve | https://github.com/DeeWaanAI/deewaanai-serve | Research MoE prototype (AGPL-3.0): hot-expert pinning, SSD streaming | no |
| Espetero | https://github.com/JarJarFran/espetero | C++20/Metal server, SSD expert reads | low |
| Kapitsa | https://github.com/nace-ai/kapitsa | Metal and Neural Engine engine, tree speculative decoding | yes |

## Rust, C, Zig, embedded and mobile runtimes

| Engine | URL | What it is | Watch |
|---|---|---|---|
| mullama | https://github.com/local-llm-net/mullama | llama.cpp-based server and bindings | low (serving policy) |
| unillm | https://github.com/local-llm-net/unillm | Rust/Candle runtime, CPU | no |
| rullur | https://github.com/skelf-labs/rullur | Rust host with CUDA/HIP sources, pre-v1 | no |
| zigllm | https://github.com/local-llm-net/zigllm | Educational Zig implementation | no |
| cllm | https://github.com/nanofilm/cllm | C unikernel experiment, inference not linked in | no |
| llamafu | https://github.com/local-llm-net/llamafu | Flutter FFI over llama.cpp | no |
| llmdot | https://github.com/local-llm-net/llmdot | .NET CPU runtime for small models | no |
| clowd | https://github.com/local-llm-net/clowd | Tauri desktop assistant on mullama | no |
| Oktin | https://github.com/oktin-labs/oktin | Rust SafeTensors engine | no |
| NobodyWho | https://github.com/nobodywho-ooo/nobodywho | On-device wrapper over llama.cpp and ONNX Runtime (EUPL-1.2) | low |
| Candle | https://github.com/huggingface/candle | Rust ML framework | no |
| Burn | https://github.com/tracel-ai/burn | Rust deep-learning framework | no |
| MLC LLM | https://github.com/mlc-ai/mlc-llm | TVM-based deployment engine | low |
| ExecuTorch | https://github.com/pytorch/executorch | PyTorch on-device runtime | no |
| ONNX Runtime (and genai) | https://github.com/microsoft/onnxruntime | CUDA+CPU hybrid MoE offload since 1.32 | yes |
| OpenVINO | https://github.com/openvinotoolkit/openvino | Intel toolkit | no |

## Live sweep

Run these at the start of each survey, because web search truncates long lists.

```sh
gh search repos "llm inference engine" --limit 100 --sort updated
gh search repos --topic inference-engine --limit 100
curl -s "https://gitlab.com/api/v4/projects?search=llm%20inference&per_page=100"
```

Seed lists to read:

- https://github.com/sihyeong/Awesome-LLM-Inference-Engine
- https://github.com/SeraphimSerapis/awesome-local-ai
- https://llamaperf.com/engine (also lists Basalt, ds4 and lapilli)

On 2026-12-29 the GitLab query returned only mirrors and toy projects.
