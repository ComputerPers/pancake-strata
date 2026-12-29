# Engine watchlist, part 2 (2026-12-29)

Second part of the standing search list; the first part is `engine-watchlist.md`, and some engines appear in both. "Watch": yes = check in the next survey; no = skip unless something changes; not found = could not be confirmed. Notes come from reading pages and APIs, not from building or running anything, many only at README level. No requested name ended as "not found".

## MoE and expert-streaming engines

| Engine | URL | What it is | Watch |
|---|---|---|---|
| weaver | https://github.com/trowel344/weaver | Rust + CUDA, VRAM/RAM/NVMe expert tiers, NVIDIA and CPU only, batch 1 (Apache-2.0) | yes |
| binarius | https://github.com/binarius-ai/binarius | Repository exists but holds no source, only an "under construction" README | no |
| Krasis | https://github.com/brontoguana/krasis | Rust/CUDA CPU-GPU MoE engine (SSPL v1: ideas only, copy no code) | yes |
| Mantiq | https://github.com/dahanco/mantiq | Strata-derived C++ CUDA/Metal engine with VRAM/RAM/NVMe tiers (MIT) | yes |
| Magnitude | https://github.com/magnitudedev/magnitude | Rust engine with expert streaming, own kernel language; no HIP backend seen (Apache-2.0) | yes |
| PowerInfer | https://github.com/Tiiny-AI/PowerInfer | Hot/cold neuron split, relies on ReLU sparsity (MIT); the SJTU-IPADS URL resolves here | no |
| PowerInfer-2 | https://arxiv.org/abs/2406.06282 | Smartphone paper; no separate public source repository found | no |
| AirLLM | https://github.com/lyogavin/airllm | Python layer-by-layer disk streaming for minimal VRAM (Apache-2.0) | no |
| SR-HPM | https://github.com/Javitax47/sr-hpm | llama.cpp patch set: IQ3 CPU expert kernels, prefill while typing (MIT) | no |
| MacSeek | https://github.com/arnavprabhu/MacSeek | Metal engine for DeepSeek-V4.1-Flash with SSD expert streaming (MIT) | yes |
| Basalt | https://github.com/jesdga95/basalt | Fork of Strata for NVIDIA Blackwell (MIT) | yes |
| Lapilli | https://github.com/chris83-dev/lapilli-v100 | Basalt fork ported to V100; README level only was read (MIT) | no |

## Speculative decoding

| Engine | URL | What it is | Watch |
|---|---|---|---|
| MTPLX | https://github.com/youssofal/MTPLX | Apple Silicon MLX engine with copy lanes and drafting (Apache-2.0) | yes |
| llmash | https://github.com/omgitsbase/llmash | Ollama-compatible front end over a llama.cpp fork (https://github.com/omgitsbase/llama.cpp, branch llmash); CUDA kernels only | yes |

## C and CPU engines

| Engine | URL | What it is | Watch |
|---|---|---|---|
| llama2.c | https://github.com/karpathy/llama2.c | Small single-file C engine, last push 2024 | no |
| llamafile | https://github.com/mozilla-ai/llamafile | Single-file llama.cpp distribution; release notes only were read | no |
| llama-cpp-python | https://github.com/abetlen/llama-cpp-python | Python bindings | no |
| ctransformers | https://github.com/marella/ctransformers | Python bindings, dormant | no |
| smolmaxxing | https://github.com/hyperionaidev/smolmaxxing | llama.cpp patches for ARM devices with 1 GB or less (MIT) | no |
| openset-llm | https://github.com/opensetlabs/openset-llm | Ternary-model CPU patches (MIT) | no |
| hako | https://github.com/mithraeums/hako | From-scratch C CPU engine (GPL-3.0, do not copy code) | no |
| deepseek-v4-flash-0731-in-c | https://github.com/shyringo/deepseek-v4-flash-0731-in-c | C99 CPU engine streaming experts from disk (Apache-2.0) | no |
| kimi-k3-in-c | https://github.com/FareedKhan-dev/kimi-k3-in-c | C99 CPU engine for Kimi K3 (Apache-2.0) | no |
| ggml | https://github.com/ggml-org/llama.cpp/commits/master/ggml | Tensor library under llama.cpp; followed through llama.cpp commits | yes |
| whisper.cpp | https://github.com/ggml-org/whisper.cpp | Speech model engine, perf changes are ggml syncs | no |
| RWKV.cpp | https://github.com/RWKV/rwkv.cpp | RWKV CPU engine | no |

## GPU servers and frameworks

| Engine | URL | What it is | Watch |
|---|---|---|---|
| vLLM Production Stack | https://github.com/vllm-project/production-stack | Kubernetes deployment and routing over vLLM | no |
| TGI | https://github.com/huggingface/text-generation-inference | Archived 2026-03-21 | no |
| xLLM | https://github.com/xLLM-AI/xllm | JD engine for Chinese accelerators, no AMD HIP listed | no |
| DeepSpeed-FastGen | https://arxiv.org/abs/2401.08671 | Serving paper (MII + DeepSpeed-Inference) | no |
| DeepSpeed-MII | https://github.com/deepspeedai/DeepSpeed-MII | CUDA-oriented serving library | no |
| LitGPT | https://github.com/Lightning-AI/litgpt | PyTorch model library | no |
| OpenLLM | https://github.com/bentoml/OpenLLM | Wrapper over vLLM | no |
| Triton Inference Server | https://github.com/triton-inference-server/server | General model server | no |
| MAX Engine | https://github.com/modular/modular | Modular's engine; mixed licence, check per file | yes |
| NeuroBrix | https://github.com/NeuroBrix/neurobrix | PyTorch/Triton engine with per-GPU kernel certificates (Apache-2.0) | no |
| EIE | https://github.com/ELYNE-CORP/EIE | GGUF server on a patched llama.cpp, experimental expert streaming | no |
| Higgs | https://github.com/panbanda/higgs | Rust MLX server; it is not confirmed that this is the Higgs meant | no |

## Research serving systems

| Engine | URL | What it is | Watch |
|---|---|---|---|
| DistServe | https://github.com/LLMServe/DistServe | Prefill/decode on separate GPUs, needs two or more | no |
| NanoFlow | https://github.com/efeslab/Nanoflow | Large-batch overlap scheduling, NVIDIA only | no |
| Sarathi-Serve | https://github.com/microsoft/sarathi-serve | Chunked prefill research prototype | no |
| vAttention | https://github.com/microsoft/vattention | KV growth through CUDA virtual memory | no |
| Lemonade | https://github.com/lemonade-sdk/lemonade | Wrapper over llama.cpp and others; ROCm builds, experimental HRX backend | yes |

## Rust, Go and .NET

| Engine | URL | What it is | Watch |
|---|---|---|---|
| mistral.rs | https://github.com/EricLBuehler/mistral.rs | Rust engine with MTP and DFlash2; no ROCm work seen in release notes and PR search (MIT) | no |
| solomon-cli | https://github.com/Roholevs/solomon-cli | Closed-source freeware, binaries and docs only | no |
| kalosm | https://github.com/floneum/floneum | Rust library with a CPU/WebGPU runtime, not production ready | no |
| llm-rs (rustformers) | https://github.com/rustformers/llm | Archived | no |
| gollama | https://github.com/godeps/gollama | Ambiguous name: a Go binding over llama.cpp; https://github.com/sammcj/gollama is an archived model manager | no |
| gomlx | https://github.com/gomlx/gomlx | Go ML framework | no |
| ONNX Runtime GenAI | https://github.com/microsoft/onnxruntime-genai | Microsoft generate loop with Qwen expert offload and DFlash2 | yes |

## Mobile, NPU and browser

| Engine | URL | What it is | Watch |
|---|---|---|---|
| Core ML | https://machinelearning.apple.com/research/core-ml-on-device-llama | Apple on-device runtime | no |
| RKLLM | https://github.com/airockchip/rknn-llm | Rockchip NPU runtime | no |
| QNN (QAIRT / Genie) | https://docs.qualcomm.com/doc/80-63442-10/topic/general_revision_history.html | Qualcomm SDK, proprietary | no |
| WebLLM | https://github.com/mlc-ai/web-llm | WebGPU engine | no |
| MediaPipe LLM Inference | https://developers.google.com/edge/mediapipe/solutions/genai/llm_inference | Now presented as LiteRT-LM | no |
| MNN | https://github.com/alibaba/MNN | Alibaba mobile engine (Apache-2.0) | no |
| ncnn | https://github.com/Tencent/ncnn | Tencent mobile engine | no |
| FeatherCNN | https://github.com/Tencent/FeatherCNN | ARM CNN library, no LLM support | no |
| Paddle.js | https://github.com/PaddlePaddle/Paddle.js | Browser vision inference, no LLM support found | no |

## Wrappers and applications

| Engine | URL | What it is | Watch |
|---|---|---|---|
| LocalAI | https://github.com/mudler/LocalAI | Orchestrator with own backends, including vllm.cpp (https://github.com/mudler/vllm.cpp, alpha) | no |
| LM Studio | https://lmstudio.ai | Closed app over llama.cpp and an own MLX engine | no |
| Jan | https://github.com/janhq/jan | Wrapper over llama.cpp | no |
| GPT4All | https://github.com/nomic-ai/gpt4all | Wrapper over llama.cpp | no |
| TextGen (was text-generation-webui) | https://github.com/oobabooga/textgen | Front end over several engines (AGPL-3.0) | no |
| AnythingLLM | https://github.com/Mintplex-Labs/anything-llm | RAhttps://github.com/and agent app | no |
| Open WebUI | https://github.com/open-webui/open-webui | UI only | no |
| Msty | https://msty.ai | Commercial app, engine not named | no |
| Unsloth | https://github.com/unslothai/unsloth | Training kernels plus a patched llama.cpp fork (https://github.com/unslothai/llama.cpp) with MoE cache and HIP PRs | yes |
| Ramalama | https://github.com/containers/ramalama | Container launcher | no |
| Docker Model Runner | https://docs.docker.com/ai/model-runner/inference-engines/ | Router over llama.cpp, vLLM, Diffusers | no |
| Locals | https://github.com/Generated-Computers/Locals | Metal batch engine for few requests (Apache-2.0) | no |
