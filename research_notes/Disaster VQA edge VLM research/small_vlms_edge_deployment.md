# Small / Efficient VLMs and Their Real Deployment on Edge Devices (2023 to Nov 2026)

Research date: 2026-11-18. Reading guide for the report writer:

- "Fetched" = I opened the page and extracted the figure. "Snippet" = the figure came from a search-result summary of that page and was not opened; treat as lower confidence and re-check before quoting in a paper.
- Vendor numbers are self-reported unless stated.
- Anything I know only from background knowledge and did not source in this session is in the Gaps sections, never in Cited Findings.

## 1. Which small VLMs exist (under ~4B parameters), and what are their specs?

### Takeaway
The sub-4B field is crowded and has moved a long way since the project's pinned Moondream2 (2024-04-02): there are now credible 0.25B to 0.5B models (SmolVLM-256M/500M, Moondream 0.5B, LFM2-VL-450M, FastVLM-0.5B) and 1B to 3B models (Qwen3-VL-2B, InternVL3/3.5-1B/2B, LFM2-VL-1.6B/3B, MiniCPM-V 4.6, Gemma 3n) with official edge builds. The biggest practical differentiators for edge use are image-token count (64 to 81 tokens per tile for SmolVLM versus 729+ for older designs), licence (Apache/MIT versus Gemma, LFM, BSL and Apple model licences), and whether an official quantized build exists for the target runtime.

### Cited Findings

**Moondream family (M87 Labs / vikhyatk)**
- Moondream 0.5B announced 2024-12-05 as "the world's smallest VLM": 0.5B parameters; download 479 MiB (8-bit) / 375 MiB (4-bit); runtime memory 996 MiB (8-bit) / 816 MiB (4-bit); announced under Apache licence; no device timings given in the post (fetched) — [Moondream blog](https://moondream.ai/blog/introducing-moondream-0-5b)
- The current moondream.ai model page describes 0.5B as a distillation target for extreme edge deployments rather than a standalone product (snippet) — [moondream.ai models](https://moondream.ai/models)
- Moondream2 VRAM about 3.9 GB at batch 1; ChartQA 72.2, MMMU 29.3, as reported in the SmolVLM paper's comparison (fetched; which Moondream2 revision is not stated) — [SmolVLM paper, arXiv 2504.05299](https://arxiv.org/html/2504.05299)
- Moondream 3 Preview: 9B-parameter mixture-of-experts with about 2B active parameters; Business Source License 1.1 with "Additional Use Grant (No Third-Party Service)". Release date conflicts across sources (2025-09-11, 2025-09-18; an OpenRouter listing dated 2026-10) (snippet) — [HF moondream3-preview](https://huggingface.co/moondream/moondream3-preview)
- Moondream 3.1 (9B, "A2B") exists under a separate "Moondream Model License" effective 2026-07-07 which restricts general-purpose hosted inference services (snippet) — [HF moondream3.1-9B-A2B](https://huggingface.co/moondream/moondream3.1-9B-A2B); [licence text](https://moondream.ai/licenses/model/1.0)
- Official llama.cpp-compatible GGUF of Moondream2 exists only for the 2025-04-14 revision (`ggml-org/moondream2-20250414-GGUF`), runnable via `ollama run hf.co/ggml-org/moondream2-20250414-GGUF:F16` (snippet) — [HF ggml-org](https://huggingface.co/ggml-org/moondream2-20250414-GGUF)

**SmolVLM / SmolVLM2 (Hugging Face)** — paper submitted 2025-04-07 (fetched) — [arXiv 2504.05299](https://arxiv.org/html/2504.05299)

| Variant | Vision encoder | LLM | VRAM batch 1 | VRAM batch 64 |
|---|---|---|---|---|
| SmolVLM-256M | SigLIP-B/16 (93M) | SmolLM2-135M | 0.8 GB | 15.0 GB |
| SmolVLM-500M | SigLIP-B/16 (93M) | SmolLM2-360M | 1.2 GB | 16.0 GB |
| SmolVLM-2.2B | SigLIP-SO400M (~400M) | SmolLM2-1.7B | 4.9 GB | 49.9 GB |

- Benchmarks (256M / 500M / 2.2B): OCRBench 52.6 / 61.0 / 72.9; AI2D 46.4 / 59.2 / 70.0; ChartQA 55.6 / 62.8 / 68.7; TextVQA 50.2 / 60.2 / 73.0; DocVQA 58.3 / 70.5 / 80.0; ScienceQA 73.8 / 80.0 / 89.6; MMMU 29.0 / 33.7 / 42.0; MathVista 35.9 / 40.1 / 51.5; MMStar 34.6 / 38.3 / 46.0; Video-MME 33.7 / 42.2 / 52.1 (fetched) — [arXiv 2504.05299](https://arxiv.org/html/2504.05299)
- Paper recommends aggressive pixel-shuffle (r=4) for small VLMs; SmolVLM-256M "uses less than 1GB GPU memory" and outperforms the 80B Idefics model (fetched) — [arXiv 2504.05299](https://arxiv.org/abs/2504.05299)
- SmolVLM encodes each 384x384 patch to 81 tokens; a test prompt plus one image is about 1.2K tokens versus about 16K for Qwen2-VL on the same input (snippet, secondary article, Aug-Sep 2026) — [ai2.work](https://ai2.work/blog/vision-language-models-hit-the-edge-and-run-into-heat-and-latency)
- SmolVLM2-2.2B model card: 5.2 GB GPU RAM for video inference (snippet) — [HF SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct)
- Official GGUF builds for SmolVLM and SmolVLM2 (256M, 500M, 2.2B, video variants) are listed under `ggml-org` in llama.cpp's multimodal docs (snippet) — [llama.cpp docs/multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)
- Community RK3588 NPU port reports total RAM about 0.5 GB (256M), 0.8 GB (500M), 3.4 GB (2.2B) (snippet, community) — [HF Qengineering](https://huggingface.co/Qengineering/smolvlm2-256m-rk3588)

**FastVLM (Apple, CVPR 2025)**
- Variants 0.5B, 1.5B, 7B, each with stage-2 and stage-3 checkpoints; FastViTHD hybrid vision encoder designed to emit fewer tokens at high resolution (fetched) — [apple/ml-fastvlm](https://github.com/apple/ml-fastvlm)
- Smallest variant: 85x faster time-to-first-token than LLaVA-OneVision-0.5B with a 3.4x smaller vision encoder (at 1152x1152 input, per the paper); larger variants beat Cambrian-1-8B with 7.9x faster TTFT; 3.2x TTFT improvement in the LLaVA-1.5 setup (fetched README; paper via snippet) — [apple/ml-fastvlm](https://github.com/apple/ml-fastvlm); [CVPR 2025 paper](https://openaccess.thecvf.com/content/CVPR2025/papers/Vasu_FastVLM_Efficient_Vision_Encoding_for_Vision_Language_Models_CVPR_2025_paper.pdf)
- Apple defines TTFT as vision-encoding time plus LLM prefill time (snippet) — [Apple ML Research](https://machinelearning.apple.com/research/fast-vision-language-models)
- Distribution: PyTorch checkpoints plus Apple-Silicon exports (0.5B fp16, 1.5B int8, 7B int4) and a demo iOS app; code and model weights are under separate licence files (`LICENSE`, `LICENSE_MODEL`) (fetched) — [apple/ml-fastvlm](https://github.com/apple/ml-fastvlm)

**MobileVLM / MobileVLM V2 (Meituan)**
- MobileVLM: 21.5 tokens/s on Snapdragon 888 CPU and 65.3 tokens/s on Jetson Orin GPU (repo headline). MobileVLM V2 1.7B: 51.63 tokens/s on Jetson Orin (attributed to 4-bit quantization by a secondary summary). The two Orin figures are different models/configurations (snippet) — [Meituan-AutoML/MobileVLM](https://github.com/Meituan-AutoML/MobileVLM); [MobileVLM paper arXiv 2312.16886](https://arxiv.org/pdf/2312.16886)
- LDPv2 projector reduces visual tokens from 576 to 144 (snippet, secondary summary) — [Liner review of MobileVLM V2](https://liner.com/review/mobilevlm-v2-faster-and-stronger-baseline-for-vision-language-model)
- Community llama.cpp run on Snapdragon 888 with q4_k: about 14.07 tokens/s, below the paper figure (snippet) — [llama.cpp MobileVLM README mirror](https://git.mitjafelicijan.com/r/llmnpc/blob/llama.cpp/docs/multimodal/MobileVLM.md)

**LFM2-VL (Liquid AI)**
- Released 2025-08-12: LFM2-VL-450M (LFM2-350M + SigLIP2 NaFlex base, 86M) and LFM2-VL-1.6B (LFM2-1.2B + SigLIP2 NaFlex shape-optimized, 400M); 2-layer MLP projector with pixel unshuffle; native resolution up to 512x512, larger images tiled into 512x512 patches; token counts 256x384 -> 96, 384x680 -> 240, 1000x3000 -> 1,020; user-tunable max image tokens (fetched) — [Liquid AI blog](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models)
- Vendor claim: up to 2x faster GPU inference than the fastest comparable model (1024x1024 image, short prompt, 100 generated tokens; GPU not named) (fetched) — [Liquid AI blog](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models)
- Benchmarks (LFM2-VL-1.6B / 450M / InternVL3-2B / InternVL3-1B / SmolVLM2-2.2B / SmolVLM2-500M): RealWorldQA 65.23 / 52.29 / 65.10 / 57.00 / 57.50 / 49.90; OCRBench 742 / 655 / 831 / 798 / 725 / 609; MMStar 49.53 / 40.87 / 61.10 / 52.30 / 46.00 / 38.20; MMMU-val 38.44 / 33.11 / 48.70 / 43.20 / 41.60 / 34.10; MME 1753 / 1239 / 2186 / 1912 / 1793 / 1448 (fetched; vendor table) — [Liquid AI blog](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models)
- Licence: "based on Apache 2.0", free for research and for companies under $10M revenue, commercial licence required above that; HF cards name it "LFM Open License v1.0" (fetched blog; HF via snippet) — [Liquid AI blog](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models); [HF LFM2-VL-1.6B](https://huggingface.co/LiquidAI/LFM2-VL-1.6B)
- LFM2-VL-3B (LFM2-2.6B backbone) published 2025-10-22; 450M and 1.6B are now marked deprecated in favour of LFM2.5-VL-450M / LFM2.5-VL-1.6B (snippet) — [Liquid AI LFM2-VL-3B blog](https://www.liquid.ai/blog/lfm2-vl-3b-a-new-efficient-vision-language-for-the-edge); [HF LFM2-VL-1.6B](https://huggingface.co/LiquidAI/LFM2-VL-1.6B)

**Gemma 3n / Gemma 3 / Gemma 4 (Google)**
- Gemma 3n E2B/E4B: images normalized to 256x256, 512x512 or 768x768 and encoded to 256 tokens each; official LiteRT-LM builds on Hugging Face (snippet) — [HF gemma-3n-E4B-it-litert-lm](https://huggingface.co/google/gemma-3n-E4B-it-litert-lm)
- Gemma 3n: E2B needs about 2 GB RAM, E4B about 3 GB; MobileNet-V5-300M encoder handles up to 768x768 and up to 60 images/s on a Google Pixel (snippet, secondary news report of Google claims) — [The Decoder](https://the-decoder.com/google-launches-gemma-3n-a-multimodal-ai-model-built-for-real-time-use-on-mobile-devices/)
- Gemma 3 is supported in llama.cpp (official `ggml-org/gemma-3-4b-it-GGUF`); the 1B variant has no vision (snippet) — [llama.cpp docs/multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)
- Gemma 4 (E2B, E4B, 12B, 31B) appears in NVIDIA's TensorRT Edge-LLM benchmark tables with 263 image tokens per image, so it is a notable 2026 release (fetched) — [TensorRT Edge-LLM benchmarks](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html)

**Qwen small VLMs (Alibaba)**
- Qwen3-VL-2B: Apache 2.0, 2B parameters, positioned for edge/mobile; about 3 GB minimum system memory in LM Studio (snippet, secondary) — [LM Studio](https://lmstudio.ai/qwen/qwen3-vl-2b); [TechNode 2025-10-22](https://technode.com/2025/10/22/alibabas-new-qwen3-vl-models-bring-visual-language-ai-to-mobile-devices/)
- Qwen2.5-VL 3B/7B/32B/72B and Qwen2-VL have GGUF builds listed in llama.cpp's multimodal docs (snippet) — [llama.cpp docs/multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)
- Qwen3.5 multimodal models at 0.8B, 2B, 4B (and larger) appear in NVIDIA TensorRT Edge-LLM tables and in Moondream Photon's supported list, so they are notable 2026 small VLMs (fetched) — [TensorRT Edge-LLM benchmarks](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html); [Moondream docs](https://docs.moondream.ai/running-locally)
- SmolVLM paper reports 13.7 GB VRAM for Qwen2-VL and 10.5 GB for InternVL2 at the size class it compared (the parameter labels are garbled in the HTML, so the exact size is uncertain) (fetched) — [arXiv 2504.05299](https://arxiv.org/html/2504.05299)

**InternVL (OpenGVLab)**
- InternVL3.5-1B: Apache-2.0; a community LiteRT-LM conversion exists (snippet) — [HF litert-community/InternVL3_5-1B](https://huggingface.co/litert-community/InternVL3_5-1B)
- InternVL3-1B / 2B scores (vendor table by Liquid AI): MMStar 52.30 / 61.10, MMMU-val 43.20 / 48.70, OCRBench 798 / 831 (fetched) — [Liquid AI blog](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models)

**MiniCPM-V (OpenBMB)**
- MiniCPM-V 4.6 released 2026-05-11: 1.3B parameters, SigLIP2-400M + Qwen3.5-0.8B LLM, Apache 2.0, positioned as OpenBMB's most edge-friendly model (snippet, secondary) — [Artificial Analysis](https://www.artificialanalysis.ai/articles/openbmb-launches-minicpm-v-4-6-1-3b-instruct)
- MiniCPM-V 4.5 is listed at 8B parameters (outside the under-4B scope) by one comparison table (snippet, unverified) — [aiidelist](https://aiidelist.com/blog/on-device-vlm-comparison.md)

**PaliGemma / PaliGemma 2 and Florence-2**
- PaliGemma 2 3B = SigLIP-400m + Gemma 2 2B, about 3.0B total; 224/448/896 px inputs yield 256/1024/4096 image tokens (snippet of paper) — [PaliGemma 2 paper, arXiv 2412.03555](https://arxiv.org/html/2412.03555v1)
- PaliGemma 2 is under the Gemma licence (custom, commercial use allowed subject to the prohibited-use policy) (snippet, secondary) — [Ultralytics blog](https://www.ultralytics.com/blog/google-paligemma-2-insights-advanced-vlm-models)
- PaliGemma: ScienceQA 94.3 but ChartQA 33.7 as cited in the SmolVLM paper (fetched) — [arXiv 2504.05299](https://arxiv.org/html/2504.05299)
- Florence-2 (Microsoft): about 0.23B (base) and 0.77B (large), MIT licence (snippet, secondary) — [Roboflow comparison](https://playground.roboflow.com/models/compare/florence-2-vs-paligemma-2)

**Other 2026 items surfaced**
- AuroraEdge-V-2B, "A Faster and Stronger Edge Visual Large Language Model" (arXiv 2601.16615, Jan 2026) (snippet, title only) — [arXiv 2601.16615](https://arxiv.org/html/2601.16615v1)
- Cosmos-Reason2-2B (NVIDIA) is used as the reference 2B VLM in a 2026 Orin Nano benchmark (fetched) — [hokwangchoi/jetson-orin-nano-benchmarks](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)
- Artificial Analysis maintains a live comparison of open models at or under 4B (snippet) — [Artificial Analysis tiny models](https://artificialanalysis.ai/models/open-source/tiny)

### Inferences
- The project's pinned Moondream2 (2024-04-02) is three generations behind: there is a 2025-04-14 revision with an official GGUF, a 0.5B sibling, and Moondream 3/3.1, which moved to a 9B MoE and restrictive licences. For an "edge" claim, Moondream 0.5B (under 1 GB runtime) or SmolVLM-256M/500M (0.8 to 1.2 GB VRAM) are the natural comparison baselines.
- Image-token count is the main driver of time-to-first-token. Models with roughly 64 to 260 tokens per image (SmolVLM, Gemma 3n at 256, MobileVLM V2 at 144, LFM2-VL at 96 to 240 for small images, FastVLM) are structurally better placed for per-frame latency than high-token designs. This matters for aerial imagery, where downscaling loses small objects and tiling multiplies tokens.
- On public general benchmarks InternVL3-1B/2B lead their size class even in a competitor's (Liquid AI's) own table, which makes them a strong accuracy-first comparison; none of these benchmarks is aerial or disaster specific, so fine-tuned ranking on the team's dataset may differ.
- Licence is a real selection criterion: Apache/MIT (SmolVLM family per HF convention, Qwen3-VL-2B, InternVL3.5, MiniCPM-V 4.6, Florence-2, Moondream 0.5B as announced) versus restricted (Gemma terms, LFM Open License revenue cap, Moondream 3 BSL, Apple model licence).

### Gaps
- Not sourced in this session (search returned nothing usable): TinyLLaVA, LLaVA-Phi, Phi-3.5-vision (commonly cited as about 4.2B, MIT), Phi-4-multimodal (commonly cited as about 5.6B, MIT), Qwen2-VL-2B and Qwen2.5-VL-3B card details, InternVL2-1B/2B specifics, MiniCPM-V 2.x. These need a direct read of the Hugging Face model cards before being tabulated.
- SmolVLM / SmolVLM2 weight licence was not stated in the paper; verify on the HF cards (I believe Apache 2.0 but did not confirm).
- FastViTHD parameter count, FastVLM image-token counts and raw TTFT in milliseconds were not on the pages read; they are in the CVPR paper tables. FastVLM licence types were not named on the README; read `LICENSE_MODEL` before any redistribution.
- Vision encoder and exact image-token count for the pinned 2024-04-02 Moondream2 revision were not sourced.
- Moondream 0.5B benchmark scores exist only as an image in the launch post; its current licence status is described inconsistently by third parties.
- Official ONNX / MLX / LiteRT availability per model was confirmed only where listed above; absence in this table means "not checked", not "does not exist".

## 2. Published measurements on edge hardware (latency, tokens/s, TTFT, memory, energy)

### Takeaway
Concrete, protocol-documented numbers exist mainly for NVIDIA Jetson: a 2B-class VLM at INT4 on an Orin Nano 8GB decodes at roughly 30 to 60 tokens/s with image TTFT between about 75 ms and about 1 s depending on runtime, and needs 4.3 to 6.9 GB. Raspberry Pi 5 CPU results for 2B-class VLMs are in the tens of seconds per image and are mostly anecdotal; rigorous energy-per-query studies only appeared in late 2025 to 2026.

### Cited Findings

**Jetson Orin Nano 8GB, community benchmark with protocol (fetched; undated, footer 2026, JetPack 6.2.2, MAXN_SUPER + jetson_clocks)** — [hokwangchoi/jetson-orin-nano-benchmarks](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)

| Runtime | Model / quant | TTFT text | TTFT image | Time per output token | Tokens/s | Peak memory |
|---|---|---|---|---|---|---|
| llama.cpp | Cosmos-Reason2-2B Q4_K_M | 33 ms | 114 ms | 26 ms | 38 | not reported |
| vLLM (Embedl port) | W4A16 AWQ | 61 ms | 75 ms | 17 ms | 56 | 6.9 GB |
| TensorRT Edge-LLM | W4A16 AWQ | 29 ms | 420 ms | 17 ms | 60 | 4.3 GB |

- Protocol: median of 5 streaming runs, each from a fresh boot; 128 output tokens for text, 64 for image; image TTFT for llama.cpp and vLLM is steady state, the first image request takes 0.5 to 3 s because the vision encoder compiles lazily; TensorRT Edge-LLM's visual engine costs about 208 ms per request. Power in watts is not reported — [same repo](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)
- Same repo, for contrast with a CNN: YOLOv8n at 640x640 batch 1 runs 47.9 FPS (PyTorch FP32), 225.3 FPS (TensorRT FP16), 286.2 FPS (TensorRT INT8) on the same board — [same repo](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)

**NVIDIA TensorRT Edge-LLM official tables (fetched, "latest" docs, 2026; batch 1, INT4 AWQ LLM / FP16 vision; COCO images; 10 warm-up runs)** — [NVIDIA TensorRT Edge-LLM benchmarks](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html)

| Platform | Model | Prefill end-to-end (ms) | Decode (tokens/s) |
|---|---|---|---|
| Orin Nano 8GB | Qwen3-VL-2B | 1,017.0 | 32.3 |
| Orin Nano 8GB | Qwen3.5-0.8B | 1,381.5 | 57.4 |
| Orin Nano 8GB | Qwen3.5-2B | 1,885.6 | 29.1 |
| Orin NX 16GB | Qwen3-VL-2B | 760.3 | 52.6 |
| Orin NX 16GB | Qwen3-VL-4B | 1,740.8 | 29.4 |
| Orin NX 16GB | Qwen3.5-0.8B | 787.2 | 94.1 |
| AGX Orin 64GB | Qwen3-VL-2B | 298.4 | 88.7 |
| AGX Orin 64GB | Qwen3-VL-4B | 757.7 | 50.8 |
| AGX Orin 64GB | Qwen3.5-0.8B | 559.9 | 153.3 |

- On Jetson AGX Thor, Qwen3-VL-2B (INT4 AWQ): 265 image tokens, prefill 29.3 ms, 151.1 tokens/s decode, vision encoder 11.7 ms, 916 MB GPU memory; Gemma-4-E2B (INT4 AWQ): 263 image tokens, 47.7 ms prefill, 110.9 tokens/s, 16.7 ms ViT, about 5.0 GB. Thor and Orin rows use different measurement methods and should not be compared directly — [same page](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html)
- Orin is SM87, so it cannot use FP8/NVFP4; Orin rows are INT4 AWQ only — [same page](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html)

**Other Jetson figures (lower confidence)**
- Moondream2 FP16: 12.5 tokens/s on Orin Nano and 45.2 on AGX Orin, about 3.5 GB memory; warns that speed collapses if the system swaps to ZRAM (snippet; unofficial blog dated 2026-02-24, no methodology found) — [n1n blog](https://n1n-blog.pages.dev/blog/deploying-vision-language-models-on-nvidia-jetson-2026-02-24)
- VILA 1.5-3B runs at about 7 FPS on Orin according to an NVIDIA forum reply (snippet; which Orin and which settings unclear) — [NVIDIA forum](https://forums.developer.nvidia.com/t/vlm-refresh-rate/315785/4)
- MobileVLM V2 1.7B: 51.63 tokens/s on Jetson Orin (paper figure; 2024) (snippet) — [Meituan-AutoML/MobileVLM](https://github.com/Meituan-AutoML/MobileVLM)
- PaliGemma-3B: 0.39 s and 14.7 J per inference on Jetson AGX Orin versus 0.15 s and 31.2 J on an RTX A5000 (HoliBench, arXiv 2609.12412, Sep 2026) (snippet) — [arXiv 2609.12412](https://arxiv.org/pdf/2609.12412)
- Embedl maintains an Edge Inference Benchmarks space covering Orin Nano Super with tokens/s, TTFT and end-to-end latency; protocol is vLLM, 256 generated tokens, 10 warm-up runs, mean of 25 runs; TTFT defined to include vision encoding, prompt prefill and KV-cache initialization (snippet) — [HF Space embedl/Edge-Inference-Benchmarks](https://huggingface.co/spaces/embedl/Edge-Inference-Benchmarks/blob/refs%2Fpr%2F5/config.json)
- NVIDIA announced a Jetson Orin Nano 2 (78 TOPS, claimed 2x tokens/s over Orin Nano Super); figures are NVIDIA-reported and availability is expected in 2027 (snippet, secondary) — [JetsonHacks 2026-09-04](https://jetsonhacks.com/2026/09/04/jetson-orin-nano-2/)

**Raspberry Pi 5 and Hailo**
- Moondream 2B on a Pi-based robot: about 37 s to encode an image and about 56 s to answer "What do you see?"; the post is ambiguous between Pi 4 and Pi 5 (snippet, anecdotal) — [Dexter Industries forum](https://forum.dexterindustries.com/t/moondream-vision-language-assistant-on-gopigo3-robot-kilted-dave/10750)
- Core Electronics' Pi 5 Moondream guide recommends 8 or 16 GB; Moondream plus desktop used nearly 7 GB RAM; the author's forum reply says VLMs are not yet efficient enough for real time on a Pi 5 (snippet) — [Core Electronics guide](https://core-electronics.com.au/guides/getting-started-with-moondream-on-the-pi-5-human-like-computer-vision/); [forum thread](https://forum.core-electronics.com.au/t/guide-by-jaryd-getting-started-with-moondream-on-the-pi-5-human-like-computer-vision/23286)
- "Seeing at the Edge" (Liao, Kondle, Liu, Gu; arXiv 2610.20136, 2026-10-14): Qwen2-VL-2B on Raspberry Pi 5 + Hailo-10H NPU versus Jetson Orin Nano Super. The NPU cuts energy per generated token by about two-thirds versus the Pi CPU; Jetson GPU and Pi NPU energy curves cross near 40 output tokens (Jetson cheaper for short answers, Pi NPU for long ones); the image adds fixed and per-token energy but answer generation dominates at typical lengths; total-system energy, latency and thermal throttling measured (fetched abstract only; absolute joules not extracted) — [arXiv 2610.20136](https://arxiv.org/abs/2610.20136)
- Raspberry Pi AI HAT+ 2 (40 TOPS, Hailo) was reviewed with LLM and VLM workloads in Jan 2026 (snippet, numbers not extracted) — [CNX Software 2026-01-20](https://www.cnx-software.com/2026/01/20/raspberry-pi-ai-hat-2-review-a-40-tops-ai-accelerator-tested-with-computer-vision-llm-and-vlm-workloads/?amp=1)
- Raspberry Pi published its own CNN/VLM/SLM low-power workload article (snippet, numbers not extracted) — [raspberrypi.com](https://www.raspberrypi.com/news/seeing-understanding-and-responding-low-power-cnn-vlm-and-slm-workloads-on-raspberry-pi-5/)
- Text-only context: 3B-class LLMs run about 3 to 8 tokens/s on Pi 5 CPU (snippet, secondary, 2026) — [specpicks](https://specpicks.com/reviews/raspberry-pi-5-local-llm-2026); peer-reviewed-style SBC LLM evaluation at [arXiv 2511.07425](https://arxiv.org/html/2511.07425v1)

**Smartphones, Qualcomm NPU, Apple silicon**
- Gemma 3n E2B (LiteRT-LM): 232.5 prefill / 27.6 decode tokens/s on MacBook Pro M3 CPU; 816.4 / 15.6 on Samsung S24 Ultra GPU; 1671.3 / 28.4 on Vivo X300 Pro NPU. Gemma 3n E4B: 548.0 / 9.4 on S24 Ultra GPU, 73.5 / 9.2 on S24 Ultra CPU (snippet of official model cards) — [HF gemma-3n-E2B-it-litert-lm](https://huggingface.co/google/gemma-3n-E2B-it-litert-lm/blob/refs%2Fpr%2F2/README.md); [HF gemma-3n-E4B-it-litert-lm](https://huggingface.co/google/gemma-3n-E4B-it-litert-lm)
- MobileVLM: 21.5 tokens/s on Snapdragon 888 CPU (snippet) — [Meituan-AutoML/MobileVLM](https://github.com/Meituan-AutoML/MobileVLM)
- SmolVLM-256M: up to 80 decode tokens/s in-browser via WebGPU on a 14-inch MacBook Pro M4 Max (fetched) — [arXiv 2504.05299](https://arxiv.org/html/2504.05299)
- Moondream Photon, ChartQA requests/s for Moondream 2 / Moondream 3: MacBook Pro M5 Max 7.3 / 4.6 (batch 4); H100 57 / 53 and B200 94 / 78 (batch 64). A 16 GB M4 Mac mini fits Moondream 2 but not Moondream 3 (fetched) — [Moondream docs](https://docs.moondream.ai/running-locally)
- M5Stack publishes an NPU benchmark page for its AX8850 LLM card (snippet, numbers not extracted) — [M5Stack docs](https://docs.m5stack.com/zh_CN/compute/llm_8850_card/m5_llm_8850_npu_benchmark)

**Server-GPU reference points (for contrast with the team's cloud-GPU numbers)**
- SmolVLM on A100, examples/s at batch 1: 0.8 (256M), 0.7 (500M), 0.6 (2.2B); on L4 peak 2.7 / 1.4 / 0.25 examples/s (fetched) — [arXiv 2504.05299](https://arxiv.org/html/2504.05299)

### Inferences
- On an Orin Nano 8GB, a 2B-class INT4 VLM answering with a short (about 10 to 20 token) VQA reply should land around 0.4 to 1.5 s end to end per image (TTFT 0.1 to 1.0 s plus 17 to 31 ms per token), i.e. roughly 1 to 2 queries/s, not video-rate. This is my derivation from the two Orin Nano tables above, not a published figure.
- Runtime choice changes TTFT by more than 5x on the same board and model (75 ms vLLM versus 420 ms TensorRT Edge-LLM versus about 1,017 ms in NVIDIA's own COCO protocol), mostly because of how the vision encoder and image resolution are handled. A benchmark must therefore state runtime, image resolution and image-token count.
- 8 GB is tight: 4.3 to 6.9 GB peak for a 2B VLM leaves little headroom next to a camera pipeline, and swapping destroys throughput.
- A Raspberry Pi 5 without an NPU is not a credible "real-time" target for a 2B VLM; Moondream 0.5B or SmolVLM-256M/500M are the only plausible Pi candidates, and no rigorous Pi 5 numbers for them were found.

### Gaps
- No primary, protocol-documented measurement of Moondream2 (any revision) on Jetson or Raspberry Pi was found; the only figure is an unsourced blog table. This is an open slot the team could fill with their own measurement.
- No measured FastVLM numbers on non-Apple edge hardware were found.
- The Jetson AI Lab NanoVLM tutorial page with the historical VILA/LLaVA benchmark table returned HTTP 404 at the old URL (https://www.jetson-ai-lab.com/tutorial_nano-vlm.html); the table was not recovered.
- Power in watts and energy per query for VLMs on Jetson are scarce: the Orin Nano repo omits power, and the absolute joule values in arXiv 2610.20136 and 2609.12412 beyond the PaliGemma line were not extracted (full PDFs need reading).
- No Qualcomm-published VLM numbers (AI Hub / QNN) and no Hailo-published VLM numbers were retrieved.
- The remaining 137K characters of NVIDIA's TensorRT Edge-LLM page (Thor batch-8, DGX Spark) were not read.

## 3. Deployment toolchains for VLMs on edge, model support, and pitfalls

### Takeaway
For Jetson the realistic paths in 2026 are llama.cpp (GGUF + mmproj), TensorRT Edge-LLM, a vLLM port, or the vendor engine (Moondream Photon); for phones it is LiteRT-LM; for Apple it is the vendor export/MLX route. Moondream2 is the awkward case: its llama.cpp support is tied to specific revisions, so a LoRA fine-tune of the 2024-04-02 revision has no confirmed GGUF conversion path.

### Cited Findings
- llama.cpp handles multimodal input through `libmtmd`; a VLM needs two GGUF files, the language model and a multimodal projector (`--mmproj`), or `-hf` to fetch both. Supported families listed include Gemma 3 (not 1B), SmolVLM/SmolVLM2, Qwen2-VL, Qwen2.5-VL, MobileVLM, and `moondream2-20250414` (snippet; lists vary by commit) — [llama.cpp docs/multimodal.md](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md)
- Moondream2 pitfall 1: a discussion on the official repo states newer revisions were "not compatible with llama.cpp due to an update to the projection architecture", with users requesting GGUFs for the 2024-05-20 revision (snippet) — [HF vikhyatk/moondream2 discussion 25](https://huggingface.co/vikhyatk/moondream2/discussions/25)
- Moondream2 pitfall 2: a user report (Jan 2025) says Moondream2 "severely underperforms" under llama.cpp versus the transformers implementation (snippet, single anecdote) — [r/LocalLLaMA mirror](https://redlib.hbubli.cc/r/LocalLLaMA/comments/1hxjzol/new_moondream_2b_vision_language_model_release)
- Ollama can pull the newer build directly from Hugging Face (`hf.co/ggml-org/moondream2-20250414-GGUF:F16`) (snippet) — [HF ggml-org](https://huggingface.co/ggml-org/moondream2-20250414-GGUF)
- Moondream's own local engine is Photon (`pip install moondream`): supports NVIDIA Ampere-or-newer GPUs, Apple Silicon (Metal) and Jetson AGX Thor, AGX Orin 32/64 GB, Orin NX 16 GB, Orin Nano 8 GB (JetPack 6.0+, needs `LD_LIBRARY_PATH` changes and NVIDIA's PyTorch wheel). It runs Moondream 2, Moondream 3 Preview, Moondream 3.1, Qwen 3.5/3.6 and Gemma 4. An API key is optional for base models and required for finetuned models. Unsupported hardware falls back to Hugging Face Transformers (fetched) — [Moondream docs](https://docs.moondream.ai/running-locally)
- TensorRT Edge-LLM (NVIDIA) builds separate visual and LLM engines; published VLM coverage is Qwen2.5-VL, Qwen3-VL, Qwen3.5/3.6 and Gemma 4; on Orin NX / Nano the visual engine is capped at 2,048 total image tokens and Orin is limited to INT4 AWQ (fetched) — [TensorRT Edge-LLM benchmarks](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html)
- Cold-start pitfall: with llama.cpp and vLLM the first image request takes 0.5 to 3 s because the vision encoder is compiled lazily; context size and memory differ sharply by runtime (vLLM 6.9 GB versus TensorRT Edge-LLM 4.3 GB for the same 2B model) (fetched) — [hokwangchoi/jetson-orin-nano-benchmarks](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)
- Memory pitfall: if a Jetson starts swapping to ZRAM, inference speed "plummets" (snippet, secondary) — [n1n blog](https://n1n-blog.pages.dev/blog/deploying-vision-language-models-on-nvidia-jetson-2026-02-24)
- Jetson AI Lab's NanoVLM / NanoLLM stack historically supported three families: LLaVA, VILA and Obsidian (snippet; page now 404) — [Jetson AI Lab NanoVLM](https://www.jetson-ai-lab.com/tutorial_nano-vlm.html)
- LiteRT-LM: Google ships official Gemma 3n E2B/E4B builds; a community InternVL3.5-1B conversion exists (snippet) — [HF gemma-3n-E4B-it-litert-lm](https://huggingface.co/google/gemma-3n-E4B-it-litert-lm); [HF litert-community/InternVL3_5-1B](https://huggingface.co/litert-community/InternVL3_5-1B)
- Apple path: FastVLM ships an export tool for Apple Silicon plus prebuilt fp16 / int8 / int4 packages and an iOS demo app (fetched) — [apple/ml-fastvlm](https://github.com/apple/ml-fastvlm)
- Liquid AI distributes LFM2-VL through Hugging Face transformers and its LEAP edge platform (fetched) — [Liquid AI blog](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models)
- Rockchip RK3588 NPU: community ports of SmolVLM2 exist (snippet) — [HF Qengineering](https://huggingface.co/Qengineering/smolvlm2-256m-rk3588)

### Inferences
- The team's adapter is bound to the 2024-04-02 Moondream2 revision, which predates the only officially GGUF-supported revision (2025-04-14) and whose projector architecture changed in between. The lowest-risk edge path for the existing fine-tune is therefore PyTorch/Transformers on Jetson (FP16) with merged LoRA weights; a GGUF or Photon path probably requires re-fine-tuning on a newer revision. This is an inference, and Photon's requirement of an API key for finetuned models is a further obstacle to offline use.
- If the team adds a second model specifically for a clean edge story, SmolVLM/SmolVLM2 (official GGUF, llama.cpp) or Qwen3-VL-2B (official NVIDIA TensorRT Edge-LLM numbers on all three Orin boards) have the best documented toolchain coverage.
- Quantized-runtime accuracy must be re-measured on the task: the anecdote about Moondream2 degrading under llama.cpp shows that speed numbers from one runtime and accuracy numbers from another cannot be combined.

### Gaps
- No sourced information this session on ONNX Runtime, MLC-LLM, ExecuTorch, OpenVINO, MLX / mlx-vlm or MediaPipe support for specific small VLMs. (Background knowledge, unverified here: Moondream has shipped ONNX-based builds through its Python client, mlx-vlm supports many of these models on Apple silicon, and OpenVINO GenAI has a VLM pipeline. Verify before citing.)
- Which Moondream revision the official Ollama library `moondream` tag uses was not confirmed.
- No source found on converting a LoRA-fine-tuned Moondream2 to GGUF/mmproj.
- Whether TensorRT Edge-LLM or Embedl's vLLM port supports Moondream, SmolVLM or FastVLM was not confirmed; the published tables do not include them.

## 4. Papers benchmarking VLMs on drones / UAV onboard computers and constrained robots

### Takeaway
Fully onboard VLM/VLA work on UAVs reports single-digit to low-double-digit Hz on Jetson AGX Orin or Orin NX class hardware, and disaster-response work with large VLMs reports under 2 results per second even with offloading. Several 2025 to 2026 papers conclude that pure onboard execution is not universally best and study split computing instead.

### Cited Findings
- AVERY (UC Irvine and Kookmin University; arXiv 2511.18151v2, 2026-02-02, under review): UAV disaster-response VLM split computing using LISA-7B (FP16, LoRA fine-tuned on a roughly 100-image Flood-ReasonSeg set) on a Jetson AGX Xavier 32 GB in 30 W mode with an RTX 6000 Ada server. Splitting at ViT block 1 cuts on-device energy per frame by 93.98% versus running the SAM backbone fully on the Jetson; on-device energy rises from 3.12 J (split at ViT-1) to 13.81 J (ViT-10); throughput about 0.74 packets/s in accuracy mode and 1.85 packets/s in throughput mode; link 8 to 20 Mbps; average IoU 78 to 84% depending on tier (fetched) — [arXiv 2511.18151](https://arxiv.org/html/2511.18151v2)
- "Cloud, Edge, or Split? Profiling Onboard and Split VLM Deployment for Drone AI" (Azimi, Farahani, Dustdar, Timmerer; arXiv 2609.25415, 2026-09-21, accepted at iEdge 2026): profiles SmolVLM-256M fully onboard, fully cloud and split, measuring latency, resource use, communication overhead and energy across image resolutions and network conditions; concludes "no deployment strategy is universally optimal" (fetched abstract; numbers not extracted) — [arXiv 2609.25415](https://arxiv.org/abs/2609.25415)
- BlabberSeg (arXiv 2410.12979): open-vocabulary aerial segmentation based on CLIPSeg for safe landing; 16.78 Hz on Jetson AGX Orin 64 GB versus 1.81 Hz for original CLIPSeg (snippet) — [arXiv 2410.12979](https://arxiv.org/pdf/2410.12979)
- LiteVLA-H (arXiv 2605.00884, May 2026): dual-rate vision-language-action system for drones on one Jetson AGX Orin; fast action loop about 19.7 Hz, slower semantic perception loop about 6 to 6.7 Hz (snippet) — [arXiv 2605.00884](https://arxiv.org/html/2605.00884v2)
- OpenFlyV2: onboard aerial VLA at 10 Hz on Jetson Orin NX emitting 12-waypoint action chunks, zero-shot sim-to-real on a quadrotor (snippet, secondary coverage only) — [AI Weekly](https://aiweekly.co/alerts/openflyv2-runs-full-vision-language-action-flight-model-on-jetson-orin-nx)
- CoDrone (arXiv 2512.19083): notes cognitive navigation models often exceed 200 ms inference latency, in conflict with UAV real-time needs (snippet) — [arXiv 2512.19083](https://arxiv.org/pdf/2512.19083v1)
- Jetson-PI (arXiv 2607.12659): onboard VLA inference on Jetson Orin for robot control; 8.66x and 5.41x control-frequency gains over naive PyTorch and vla.cpp (snippet) — [alphaXiv 2607.12659](https://www.alphaxiv.org/abs/2607.12659)
- MITE-Net (arXiv 2608.15830): search-and-rescue tiny-target detector (not a VLM) on Jetson AGX Xavier; batch-1 latencies of compared models about 19 to 209 ms (snippet) — [arXiv 2608.15830](https://arxiv.org/pdf/2608.15830)
- HoliBench (arXiv 2609.12412, Sep 2026): cross-platform foundation-model benchmarking toolkit for CPS-IoT including Jetson AGX Orin; PaliGemma-3B 0.39 s / 14.7 J on Jetson versus 0.15 s / 31.2 J on RTX A5000 (snippet) — [arXiv 2609.12412](https://arxiv.org/pdf/2609.12412)
- Gemma 3n was demonstrated on a Jetson Orin based Earth-observation satellite payload processor (SmallSat 2026) (snippet) — [USU Digital Commons](https://digitalcommons.usu.edu/smallsat/2026/all2026/63)
- Surveys: "A Survey on Efficient Vision-Language Models" (Shinde et al., arXiv 2504.09724, v3 2025-07-01) covers compact architectures and performance-memory trade-offs; "Vision-Language Models for Edge Networks: A Comprehensive Survey" (Sharshar et al., arXiv 2502.07855, Feb 2025) covers pruning, quantization, distillation and hardware (snippet, abstracts only) — [arXiv 2504.09724](https://arxiv.org/abs/2504.09724v1); [arXiv 2502.07855](https://pdf.arxiv.org/abs/2502.07855)

### Inferences
- The closest published analogue to the team's project is AVERY (LoRA-tuned VLM, flood imagery, UAV, Jetson), and it reports about 0.7 to 1.9 results per second and treats full onboard execution as the expensive baseline. A 2B model fully onboard at about 1 query/s would be competitive with this literature, but would not be "real-time" in the video sense.
- Onboard rates near 10 to 20 Hz in this literature come from VLA action heads, CLIP-style encoders or action chunking, not from autoregressive VQA text generation. Comparing a VQA model's query rate against those Hz figures would be misleading.
- The team's own claim is under-evidenced relative to the field's norm: every paper above that claims onboard operation names the board, the power mode, and a rate.

### Gaps
- No paper was found that benchmarks Moondream2 specifically on a UAV onboard computer.
- No disaster-VQA (as opposed to segmentation or navigation) paper with onboard latency and power was found; this may be a real gap in the literature or a search limitation (two searches).
- Power draw in watts for onboard VLMs on UAVs was not found in any abstract read; the full texts of arXiv 2609.25415, 2605.00884 and 2610.20136 should be read for watt and joule figures.
- Venue status for most 2026 arXiv items is unverified; several are preprints.

## 5. What "real-time" means, and what a credible edge benchmark reports

### Takeaway
"Real-time" has no fixed meaning in this literature: it ranges from 10 to 20 Hz control loops, through "TTFT under about 0.5 s", to roughly one answer per second. Credible benchmarks avoid the bare phrase and instead report TTFT and decode rate separately, on named hardware in a named power mode, with warm-up, fixed output length, memory and, increasingly, energy per query.

### Cited Findings
- TTFT definitions differ: Apple defines it as vision-encoding time plus LLM prefill time; Embedl defines it as including vision encoding, prompt prefill and KV-cache initialization (snippets) — [Apple ML Research](https://machinelearning.apple.com/research/fast-vision-language-models); [Embedl Edge Inference Benchmarks](https://huggingface.co/spaces/embedl/Edge-Inference-Benchmarks/blob/refs%2Fpr%2F5/config.json)
- Embedl protocol: vLLM, 256 generated tokens, 10 warm-up runs, average over 25 runs; reports tokens/s, TTFT and end-to-end latency (snippet) — [Embedl Edge Inference Benchmarks](https://huggingface.co/spaces/embedl/Edge-Inference-Benchmarks/blob/refs%2Fpr%2F5/config.json)
- NVIDIA TensorRT Edge-LLM protocol: batch 1 on Orin; COCO images for generation and MMMU for accuracy; 10 warm-up runs for `llm_inference`; `llm_bench` uses 3 warm-up runs and 10 iterations, ignores EOS (fixed output length) and disables encoder caches so each request re-runs the vision encoder; reports prefill ms, prefill tokens/s, decode tokens/s, image-token count, ViT ms and GPU memory (fetched) — [TensorRT Edge-LLM benchmarks](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html)
- Community Orin Nano protocol: MAXN_SUPER power mode with `jetson_clocks`, JetPack version stated, median of 5 streaming runs from a pristine boot, fixed output tokens (128 text / 64 image), separate text and image TTFT, time per output token, peak memory, and cold versus steady-state image TTFT reported separately (fetched) — [hokwangchoi/jetson-orin-nano-benchmarks](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks)
- Energy protocol (arXiv 2610.20136): total-system energy, latency and thermal behaviour; splits each request's fixed energy from energy that scales with output length; checks whether sustained CPU load triggers thermal throttling; compares "deployment stacks rather than silicon" because accelerators differ in quantization and serving software; energy per token is computed as a mean of per-prompt ratios, not total energy over total tokens (fetched abstract; last point from snippet) — [arXiv 2610.20136](https://arxiv.org/abs/2610.20136)
- Vendor-style workload disclosure: Liquid AI states its speed test as one 1024x1024 image, a short prompt and 100 generated tokens (fetched) — [Liquid AI blog](https://www.liquid.ai/blog/lfm2-vl-efficient-vision-language-models)
- Usage of "real-time" in practice: UAV VLA papers mean 10 to about 20 Hz loops (OpenFlyV2 10 Hz, LiteVLA-H 19.7 Hz action / about 6 Hz perception); CoDrone treats more than 200 ms latency as conflicting with UAV real-time needs; a Pi 5 Moondream guide author says VLMs are not yet real-time on a Pi 5 (snippets) — [AI Weekly on OpenFlyV2](https://aiweekly.co/alerts/openflyv2-runs-full-vision-language-action-flight-model-on-jetson-orin-nx); [arXiv 2605.00884](https://arxiv.org/html/2605.00884v2); [arXiv 2512.19083](https://arxiv.org/pdf/2512.19083v1); [Core Electronics forum](https://forum.core-electronics.com.au/t/guide-by-jaryd-getting-started-with-moondream-on-the-pi-5-human-like-computer-vision/23286)
- Device energy and latency can trade off in opposite directions: PaliGemma-3B is 2.6x slower on Jetson AGX Orin than on an RTX A5000 but uses less than half the energy per inference (snippet) — [arXiv 2609.12412](https://arxiv.org/pdf/2609.12412)

### Inferences
A defensible protocol for the team, assembled from the practices above (the checklist itself is my synthesis):

1. State the claim operationally (for example "one VQA answer in under X s on device Y at Z W") rather than "real-time"; if a frame-rate claim is made, define a frame as one complete question-answer.
2. Name hardware, memory size, OS/JetPack version, power mode (for example 15 W versus MAXN_SUPER), cooling, runtime and version, precision/quantization, and whether the LoRA is merged.
3. Batch size 1, fixed image resolution and reported image-token count, fixed prompt set drawn from the real dataset, fixed or reported output length.
4. Report cold start (model load, first image request) separately from steady state; use at least 5 to 10 warm-up runs and 25 or more measured runs; give median and p95, not only mean.
5. Report TTFT (state the definition), vision-encoder time, prefill time, decode tokens/s, and end-to-end latency per image-question pair.
6. Report peak RAM / unified memory (Jetson has no separate VRAM), and whether swap/ZRAM was touched.
7. Report average and peak power (tegrastats or an external meter, stating which), energy per query in joules, idle-subtracted if possible.
8. Run a sustained test (10 to 20 minutes) and report temperature and any throttling-induced slowdown.
9. Report task accuracy measured in the same runtime and quantization used for timing, next to the cloud-GPU FP16/FP32 accuracy.

- A cloud-GPU latency number cannot support an edge claim: the same model class shows roughly 3x to 10x spread across Orin Nano, Orin NX, AGX Orin and Thor in NVIDIA's own tables, and server GPUs are faster still.

### Gaps
- No formal, community-agreed definition of "real-time" for VLM inference was found; the statement that usage is inconsistent is my reading of the sources above, not a quoted finding.
- No MLPerf-style standard specific to edge VLMs was identified in this session (MLPerf edge results exist for Jetson but the VLM coverage was not checked).
- Guidance on power-measurement instrumentation (tegrastats versus external meters, sampling rate) was not sourced; the full text of arXiv 2610.20136 and arXiv 2511.11624 (small language model energy on Pi 5 / Jetson, https://arxiv.org/abs/2511.11624) should be read for it.
