# Model compression for VLMs / LLMs: quantization x LoRA, visual token pruning, and study design (2022 - Nov 2026)

Notes on provenance. "Verified" = page fetched this session and the number read from it. "Abstract only" = only the arXiv abstract page was read. "Search snippet" = seen only in a search-result summary, not opened. "Background (not re-verified)" = venue or fact from the researcher's prior knowledge; the URL is the correct primary source but the specific detail was not re-checked this session. Research date: 2026-11-18.

## 1. Quantization plus LoRA: methods, reported accuracy, merged vs unmerged, failure modes

### Takeaway
The literature overwhelmingly studies "quantize first, then train LoRA on the quantized base" (QLoRA family) and reports that it is near-lossless at 4-bit but breaks at 3-bit and below unless the adapter is initialised or trained with quantization in mind. The team's exact configuration (LoRA trained on a full-precision base, then applied unmerged to an NF4/INT8 base) is barely covered by peer-reviewed work: the closest published evidence is QA-LoRA's "QLoRA w/ GPTQ" baseline (merge then PTQ loses 2 to 16 MMLU points as bits drop from 4 to 2) plus practitioner blog posts, so a careful study of it is a real gap.

### Cited Findings

Method summaries
- QLoRA (Dettmers, Pagnoni, Holtzman, Zettlemoyer; University of Washington; NeurIPS 2023 - venue from background, arXiv page says "Extended NeurIPS submission"). Backpropagates through a frozen 4-bit base into LoRA adapters; introduces NF4 (4-bit NormalFloat), double quantization and paged optimizers; fine-tunes a 65B model on one 48 GB GPU; Guanaco reaches 99.3% of ChatGPT on the Vicuna benchmark; more than 1,000 models fine-tuned across 8 instruction datasets (abstract only) - [arXiv 2305.14314](https://arxiv.org/abs/2305.14314)
- Hugging Face's QLoRA launch post claims QLoRA cuts fine-tuning memory "without performance tradeoffs compared to standard 16-bit model finetuning"; weights are stored in 4-bit but computed in a chosen dtype (default float32; 16-bit recommended for speed); double quantization saves about 0.4 bits/parameter (verified) - [HF blog, May 2023](https://huggingface.co/blog/4bit-transformers-bitsandbytes)
- LoftQ (Li et al.; Georgia Tech + Microsoft; ICLR 2024 - venue from background, arXiv page lists none). Jointly quantizes the base and finds a low-rank LoRA initialisation so that Q + AB approximates the full-precision W; "alleviates the discrepancy between the quantized and full-precision model"; gains are largest in 2-bit and mixed 2/4-bit regimes (abstract only) - [arXiv 2310.08659](https://arxiv.org/abs/2310.08659)
- PEFT ships LoftQ: recommended with `target_modules="all-linear"` and NF4; `replace_lora_weights_loftq` does a single LoftQ step on an already bitsandbytes-4bit model (safetensors only, 4-bit bnb only) and "may lead to lower performance" than iterative LoftQ; a per-layer callback "empirically can improve the results quite a lot" (verified) - [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization)
- QA-LoRA (Xu et al.; Huawei; ICLR 2024 - venue from background). Group-wise operators balance the degrees of freedom of quantization and adaptation so the adapter merges into the quantized weights and the result is still INT4, "without accuracy loss" at merge time (verified from HTML) - [arXiv 2309.14717](https://arxiv.org/abs/2309.14717)
- IR-QLoRA (Qin et al.; Beihang + ETH Zurich; ICML 2024 - venue from background). Information-calibrated quantization plus an "information elastic connection" for LoRA; 4-bit LLaMA-7B gains 1.4% MMLU over prior SOTA with about 0.31% extra time; works with NF and integer quantizers, 2 to 4 bits (abstract only) - [arXiv 2402.05445](https://arxiv.org/abs/2402.05445)
- L4Q (Jeon, Kim, Kim; ACL 2025 main - verified on arXiv journal-ref). Integrates quantization-aware training with LoRA using a memory-optimised layer; reports higher accuracy than decoupled "quantize then fine-tune" schemes, particularly at 4-bit and 3-bit, on LLaMA and Mistral (abstract only) - [arXiv 2402.04902](https://arxiv.org/abs/2402.04902)
- LQ-LoRA (Guo, Greengard, Xing, Kim; MIT / CMU; ICLR 2024 - venue from background). Decomposes each W into a quantized part plus a high-precision low-rank part, with an ILP assigning per-matrix bit-widths under a memory budget and optional Fisher weighting; beats QLoRA and GPTQ-LoRA baselines on RoBERTa and LLaMA-2 7B/70B; enables sub-3-bit; a 2.75-bit LLaMA-2-70B is competitive with 16-bit (abstract only) - [arXiv 2311.12023](https://arxiv.org/abs/2311.12023)
- QuAILoRA (Lawton et al.; Amazon; NeurIPS 2024 ENLSP-IV workshop submission). Quantization-aware LoRA initialisation; for 4-bit QLoRA models it recovers on average about 75% of the perplexity gain and 86% of the downstream-accuracy gain that going to 8-bit would give, with no extra GPU memory at training time (abstract only) - [arXiv 2410.14713](https://arxiv.org/abs/2410.14713)
- RA-LoRA (Kim, Lee, Sung, Choi; Findings of ACL 2024, pp. 15773-15786). Argues quantization error works against low-rank adaptation, most severely at very low bits; adapts adapter rank via rank-subspace analysis; reports gains on DeBERTa-V3 and LLaMA-2 at 2-bit (search snippet) - [ACL Anthology](https://aclanthology.org/2024.findings-acl.933/)
- LowRA (Zhou et al.; ICML 2025, PMLR v267). LoRA fine-tuning below 2 bits per parameter using fine-grained (sub-layer / sub-matrix) precision assignment (search snippet) - [PMLR](https://proceedings.mlr.press/v267/zhou25ak.html)
- LoTA-QAF (arXiv May 2025, preprint). Ternary adapters that merge losslessly into quantized weights; claims up to +5.14% MMLU over 16-bit LoRA for performance recovery, but concedes that for task-specific fine-tuning 16-bit LoRA is still better (search snippet) - [arXiv 2505.18724](https://arxiv.org/abs/2505.18724)
- CoA-LoRA (arXiv Sep 2025, preprint). Adjusts one LoRA adapter to arbitrary per-layer bit-width configurations without re-fine-tuning for each (search snippet) - [arXiv 2509.25214](https://arxiv.org/abs/2509.25214)
- LoRAQuant (Mirzaei, Wen, Cao, Mou; arXiv Oct 2025, v3 Aug 2026, preprint). PTQ of the LoRA adapter itself: SVD reparameterisation concentrates information, important components kept at higher precision, the rest at ultra-low bits; tested on LLaMA 2-7B/13B and Mistral 7B (abstract only; no numbers in abstract) - [arXiv 2510.26690](https://arxiv.org/abs/2510.26690)
- Recover-LoRA (arXiv 2606.04238, 2026, preprint). Trains LoRA on a frozen 2-bit student by distillation from the full-precision teacher on synthetic data (search snippet) - [arXiv 2606.04238](https://arxiv.org/pdf/2606.04238)
- A dynamic mixed-precision LoRA preprint (arXiv 2505.03802) claims +4.89% on GSM8K over prior quantized-LoRA methods, but its arXiv listing indicates a later version was withdrawn; treat as unreliable (search snippet) - [arXiv 2505.03802](https://arxiv.org/abs/2505.03802v1)

Evidence on "fine-tune in full precision / merge, then quantize" vs alternatives
- QA-LoRA states that QLoRA's side weights "must be added back" to the quantized weights, "making the final weights W' in FP16 again", and that post-training quantization of the merged weights "can cause a significant loss in accuracy especially when the bit width is low" (verified) - [arXiv 2309.14717 HTML](https://arxiv.org/html/2309.14717v2)
- QA-LoRA Table 1, LLaMA-7B, MMLU average 0-shot / 5-shot, Alpaca fine-tuning (verified): QLoRA with unmerged FP16 adapter on 4-bit base ("4+16") 39.4 / 38.4; QLoRA merged then GPTQ 4-bit 37.1 / 36.0; QA-LoRA 4-bit 38.3 / 39.4; QLoRA+GPTQ 3-bit 32.2 / 34.0 vs QA-LoRA 3-bit 38.3 / 37.4; QLoRA+GPTQ 2-bit 23.2 / 25.8 vs QA-LoRA 2-bit 26.5 / 27.5. With FLAN v2: QLoRA+GPTQ 41.6 / 41.4 (4-bit), 36.5 / 36.9 (3-bit), 23.3 / 25.0 (2-bit) vs QA-LoRA 45.9 / 47.0, 44.4 / 44.7, 35.2 / 33.2 - [arXiv 2309.14717 HTML](https://arxiv.org/html/2309.14717v2)
- The same table is the only peer-reviewed side-by-side found of "unmerged FP adapter on 4-bit base" (39.4 / 38.4) against "merged then re-quantized to 4-bit" (37.1 / 36.0): roughly a 2.3-point gap in favour of leaving the adapter unmerged - [arXiv 2309.14717 HTML](https://arxiv.org/html/2309.14717v2)
- "An Empirical Study of LLaMA3 Quantization: From LLMs to MLLMs" (Huang et al.; HKU, Beihang, ETH Zurich; arXiv v3 Jan 2025; journal venue not shown on page). On LLaMA3-8B MMLU 5-shot: FP16 64.8; 4-bit NormalFloat with no fine-tuning 62.5; QLoRA (Alpaca) 56.7; IR-QLoRA 57.2. CommonSenseQA: 67.3 NF4, 64.5 QLoRA, 64.9 IR-QLoRA. That is, LoRA fine-tuning on the quantized base lowered accuracy relative to plain 4-bit PTQ; the authors write "a new LoRA-FT quantization paradigm is needed in the era of LLaMA3" (verified; note the paper's text cites 57.0 for QLoRA where Table 7 says 56.7) - [arXiv 2404.14047](https://arxiv.org/html/2404.14047v3)
- A 2026 clinical-benchmark preprint reports INT8 GPTQ as safe across benchmarks, while INT4 degraded multiple-choice accuracy by up to 19.7%; the clinically fine-tuned BioMistral-7B showed the worst multiple-choice degradation, and QLoRA recovery traded gains on one benchmark for losses on another (search snippet) - [arXiv 2609.22216](https://arxiv.org/pdf/2609.22216)
- An ICLR 2025 workshop paper finds that under the same data budget, quantization-aware fine-tuning beats PTQ, with the gap largest at very low precision, attributing PTQ's difficulty to a mismatch between layer-wise error minimisation and global loss (search snippet) - [ICLR virtual](https://iclr.cc/virtual/2025/33510)
- An IJCAI 2025 paper concludes that quantization "magnifies a model's inherent weaknesses" and that smaller models can take severe 4-bit accuracy hits (search snippet) - [IJCAI 2025 proceedings](https://www.ijcai.org/proceedings/2025/0902.pdf)
- A LREC-COLING 2024 paper compares fine-tuning before vs after quantization and reports PEFT after quantization can reach good performance at much lower cost (search snippet) - [ACL Anthology](https://aclanthology.org/2024.lrec-main.461.pdf)

Merged vs unmerged (practitioner and documentation evidence)
- Benjamin Marie (The Kaitchup, Nov 2023, blog; results paywalled): merging a QLoRA adapter into a 4-bit model is not lossless because the merged weights are re-quantized, and LoRA parameters "are not quantization-aware" (they only saw de-quantized 16-bit base weights in training); "The decrease in performance is unpredictable, i.e., we might not notice it or it might be significant." Setup: Llama 2 7B, bitsandbytes NF4, LoRA on MLP modules. Numbers not visible - [Kaitchup](https://kaitchup.substack.com/p/dont-merge-your-lora-adapter-into)
- A later Kaitchup post (search snippet) tests Mistral 7B merged at 16-bit then quantized to 4-bit, reports that this "might yield a significant drop", that AWQ (activation-aware) largely preserved the adapter's effect, and that bitsandbytes NF4 should be avoided for post-merge quantization - [Kaitchup](https://kaitchup.substack.com/p/qlora-merging-pitfalls-dont-lose)
- PEFT documentation: adapters on AQLM bases "shall be saved separately, as merging them with AQLM quantized weights is not possible"; with torchao "merging only works correctly with LoRA and with quant_type = int8_weight_only"; `merge()`/`unmerge()` unsupported for INC-quantized and Transformer Engine layers (verified) - [PEFT quantization guide](https://huggingface.co/docs/peft/developer_guides/quantization)
- Transformers docs: "8 and 4-bit training is only supported for training *extra* parameters"; `dequantize()` of a bitsandbytes model "may result in some quality loss" (verified) - [Transformers bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)
- A Hugging Face forum report: an adapter trained on a 4-bit base performed well on that base but poorly on the full-precision base - anecdotal evidence that adapters are tied to the base they were trained against (search snippet) - [HF forum](https://discuss.huggingface.co/t/finetuned-llm-model-conversion-to-gguf-performance-drop/93179)
- A thesis on cross-precision transfer (FP8) reports one case where a high-precision LoRA moved "naively" onto an FP8 base scored 44.6% vs 44.5% full-precision baseline, i.e. no loss at 8-bit (search snippet; single LLM case) - [thesis PDF](https://hps.vi4io.org/_media/research/theses/hasan_marwan_mahmood_aldhahi_optimizing_llm_deployment_via_cross_precision_transfer_a_case_study_in_biomedical_ai_agent_biomni.pdf)

Known failure modes at 4-bit and below
- 2-bit collapse: in the LLaMA3 study, GPTQ and AWQ at 2 bits score zero on all six multimodal benchmarks for LLaVA-Next-8B; 3-bit loses roughly 5 to 20% (worst about 20.75% on MME cognition); 4-bit loses under 2% (verified) - [arXiv 2404.14047](https://arxiv.org/html/2404.14047v3)
- Small models are hit harder: MBQ reports RTN-quantized 7B/8B VLMs lose 9.6% on average vs 1.5% for VLMs above 26B (verified) - [arXiv 2412.19509](https://arxiv.org/html/2412.19509v2)
- SPEED-Q on 1-2B VLMs: MBQ, GPTQ, AWQ and RTN "hold up at 4-bit but collapse at 2-bit" (e.g. MBQ averages 3.81 on InternVL3-1B and 18.52 on Qwen2-VL-2B at 2-bit) (verified) - [arXiv 2511.08914](https://arxiv.org/html/2511.08914v1)
- LLM.int8 outlier handling: bitsandbytes docs say a threshold of 6 is a good default "but a lower threshold may be needed for more unstable models (small models or finetuning)" (verified) - [Transformers bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)
- Catastrophic interaction of fine-tuning and quantized base: fine-tuning on a generic instruction set over a 4-bit base can reduce benchmark accuracy below PTQ alone (LLaMA3 numbers above) - [arXiv 2404.14047](https://arxiv.org/html/2404.14047v3)

### Inferences
- There are four distinct pipelines the team should name explicitly, because papers conflate them: (A) FP fine-tune, adapter unmerged on quantized base [the team's current setup]; (B) FP fine-tune, merge, then PTQ the merged weights; (C) quantize base, then train LoRA on it (QLoRA / LoftQ init); (D) quantization-aware LoRA (QA-LoRA, L4Q). Published head-to-heads exist for B vs C vs D; A vs B appears only in QA-LoRA's "4+16" row (which is technically C's adapter left unmerged) and in blogs.
- In pipeline A the adapter delta BA stays in FP16 and is exact; all the error comes from the base W being replaced by Q(W). The adapter was trained to correct W, not Q(W), so the residual error W - Q(W) is uncorrected. LoftQ's idea (make Q + AB approximate W) suggests a cheap fix worth testing: a brief "re-fit" of the adapter on the quantized base, or continuing training for a few hundred steps on NF4.
- In pipeline B with bitsandbytes NF4 (data-free, per-block absmax scaling), a high-magnitude merged delta can shift the weight distribution; the Kaitchup report that NF4 fares worse than AWQ after merging is consistent with this but is a single non-peer-reviewed source.
- The team's alpha/r = 16/64 = 0.25 scaling means the adapter delta is small relative to W; one would expect merged-then-quantized to lose part of a small delta inside the 4-bit rounding step. This is a hypothesis to test, not a published finding.
- Because Moondream2 is about 2B parameters and the cited evidence says small models degrade more at 4-bit, the team should not assume the "4-bit is near-lossless" result from 7B+ LLMs transfers.

### Gaps
- No peer-reviewed paper was found that isolates "LoRA trained on a full-precision VLM base, then applied unmerged to an NF4 / INT8 base" and compares it with merged-then-quantized on a VLM. This is an open, publishable question.
- Kaitchup's actual perplexity numbers are behind a paywall and could not be read.
- No published results for any of these methods on Moondream2 specifically were found.
- Unverified blog claims of "24% accuracy loss from merging into a quantized base" and "0.5 to 2%" (theneuralbase.com) have no traceable study and should not be cited.
- Venues for LoftQ, QA-LoRA, IR-QLoRA, LQ-LoRA are from background knowledge; arXiv pages fetched did not list them.

## 2. Post-training quantization methods and whether they give speed or only memory

### Takeaway
bitsandbytes INT8/NF4 are storage formats that de-quantize to a float compute path, so they save memory but are documented to be slower than fp16 in most cases; real speedups come from methods with dedicated low-bit kernels or compilation (AWQ+TinyChat, GPTQ with Marlin-style kernels, torchao with torch.compile, llama.cpp GGUF on CPU, MBQ/MQuant custom kernels). For VLMs, dedicated PTQ work (Q-VLM, MBQ, MQuant, SPEED-Q) reports modest wall-clock gains of roughly 1.2 to 1.5x at W4 with large memory savings.

### Cited Findings

bitsandbytes
- LLM.int8 launch post (Belkada and Dettmers, Aug 2022): "BLOOM-176B with LLM.int8() is about 15% to 23% slower than the fp16 version"; "We found larger slowdowns for smaller models, like T5-3B and T5-11B." Table (ms/token, batch 1): T5-11B fp16 on 2xT4 11.7 vs int8 on 1xT4 43.5; T5-3B fp32 45 vs int8 312 (later improved to 173 ms for T5-3B and 25 ms for T5-11B) (verified) - [HF blog](https://huggingface.co/blog/hf-bitsandbytes-integration)
- HF maintainers on a model discussion: "The quantization / de-quantization adds some overhead, making it slower in most cases compared to half-precision models"; default `bnb_4bit_compute_dtype` is float32 (search snippet; default also verified in docs) - [HF discussion](https://huggingface.co/google/flan-t5-large/discussions/17); [Transformers docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)
- bitsandbytes 0.40.0 added 4-bit inference kernels for batch size 1 with projected matmul speedups (e.g. 2.2x on Turing GPUs such as T4) for large inner dimensions; these are projected kernel figures, not end-to-end measurements (search snippet) - [bitsandbytes release 0.40.0](https://github.com/TimDettmers/bitsandbytes/releases/tag/0.40.0)
- Docs: 8-bit halves memory; 4-bit "reduces your memory-usage by 4x"; only `torch.nn.Linear` layers are replaced (`Linear8bitLt`, `Linear4bit`), other modules stay in float; setting `llm_int8_threshold=0.0` "significantly speeds up inference at the potential cost of some accuracy loss"; `llm_int8_skip_modules` lets specific modules stay unquantized; "For inference, the bnb_4bit_quant_type does not have a huge impact on performance"; CPU, Intel XPU and Gaudi backends now supported (verified) - [Transformers bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)
- HF "Choose a method" page recommends bitsandbytes for "least setup" memory fitting and QLoRA, but recommends torchao for "Speed up inference with torch.compile" and GPTQ/AWQ/AutoRound for "best 4-bit accuracy"; its table marks bitsandbytes as not auto-compiled. On Llama 3.1 8B/70B benchmarks: 8-bit methods are "about 2x smaller ... very close to bf16"; 4-bit "about 4x smaller ... High. AWQ and GPTQ often lead but need calibration"; below 4 bits "noticeable drop, especially at 2 bits" (verified) - [Transformers: choose a quantization method](https://huggingface.co/docs/transformers/main/en/quantization/selecting)
- A single blog benchmark claims bnb-int4 runs as fast as fp16 for SDXL on Ampere/Ada GPUs; conflicts with the above and is unverified (search snippet) - [dev.to](https://dev.to/shadbb/quantization-for-the-impatient-why-int4-doesnt-speed-up-image-generation-on-gpu-51cp)
- A search summary attributed to arXiv 2606.22790 the statement that tested bitsandbytes INT8 and NF4 paths were slower than FP32; the abstract page does not contain this and it could not be confirmed - uncertain - [arXiv 2606.22790](https://arxiv.org/abs/2606.22790)

Calibration-based PTQ for LLMs
- GPTQ (Frantar, Ashkboos, Hoefler, Alistarh; IST Austria / ETH Zurich; ICLR 2023). One-shot second-order weight quantization; 175B model in about 4 GPU-hours; 3 to 4 bits with negligible loss; end-to-end speedups over FP16 of about 3.25x (A100) and 4.5x (A6000) (abstract only) - [arXiv 2210.17323](https://arxiv.org/abs/2210.17323)
- AWQ (Lin, Tang, Tang, Yang, ..., Han; MIT Han Lab; MLSys 2024 Best Paper). Protects the ~1% salient weights via activation-aware per-channel scaling, no backprop or reconstruction; TinyChat gives "more than 3x speedup over the Huggingface FP16 implementation on both desktop and mobile GPUs"; first applied to multimodal LMs (abstract only) - [arXiv 2306.00978](https://arxiv.org/abs/2306.00978)
- SmoothQuant (Xiao, Lin, Seznec, Wu, Demouth, Han; MIT + NVIDIA; ICML 2023). W8A8 by migrating activation outliers into weights; up to 1.56x speedup and 2x memory reduction (abstract only) - [arXiv 2211.10438](https://arxiv.org/abs/2211.10438)
- HQQ (Mobius Labs; blog/library, 2023, not peer-reviewed). Calibration-free half-quadratic solver; authors report quantizing Llama-2-70B in minutes, over 50x faster than GPTQ; README reports 195 tokens/s on a 4090 via the torchao kernel; HF docs note HQQ inference speed may lag without torch.compile or a backend (search snippet) - [HQQ GitHub](https://github.com/mobiusml/hqq/blob/master/Readme.md); [Dropbox tech blog mirror](https://dropbox.tech/machine-learning/halfquadratic-quantization-of-large-machine-learning-models)
- AQLM (Egiazarian et al.; Yandex / HSE / IST Austria; ICML 2024 - venue from background). Additive (multi-codebook) quantization: "represents groups of 8-16 weights as a sum of multiple vector codes", down to 2-bit "with considerably low accuracy losses"; quantization is expensive so prequantized models are recommended (verified via PEFT docs) - [arXiv 2401.06118](https://huggingface.co/papers/2401.06118); [PEFT guide](https://huggingface.co/docs/peft/developer_guides/quantization)
- torchao (PyTorch): int8 weight-only, int8 dynamic-activation, int4 weight-only (optionally HQQ-initialised, `use_hqq=True`), float8, int4 + 2:4 sparsity, autoquant; speed comes from `torch.compile` (auto-triggered by `cache_implementation="static"`); a tinygemm kernel is optimised for batch size 1 and gemlite for batch N on A100/H100; per-module configs via `FqnToConfig` allow skipping layers; int4 checkpoints only load on the device they were quantized on (verified) - [Transformers torchao docs](https://huggingface.co/docs/transformers/main/en/quantization/torchao)
- GGUF k-quants and imatrix (llama.cpp): Q4_K_M mixes precisions (attention value / output tensors at higher bits, most others at Q4_K); llama.cpp's quantize help lists Q4_K_M at 4.58 GB and +0.1754 perplexity on Llama-3-8B; the importance matrix is a calibration file from representative text that weights the rounding error and matters most at aggressive bit-widths (search snippet) - [llama.cpp quantize README mirror](https://huggingface.co/OpenTransformer/llama.cpp-prismml/blob/main/tools/quantize/README.md); [Kaitchup GGUF guide](https://kaitchup.substack.com/p/choosing-a-gguf-model-k-quants-i)
- Transformers loads GGUF by de-quantizing to full precision in most cases ("they use as much memory as an unquantized model"), so GGUF benefits require llama.cpp-style runtimes (verified) - [Transformers quantization overview](https://huggingface.co/docs/transformers/main/en/quantization/overview)

VLM-specific PTQ
- Q-VLM (Wang, Wang, Xu, Tang, Zhou, Lu; Tsinghua; NeurIPS 2024 - venue from search snippet / background). Block-wise search using activation entropy as a proxy for cross-layer dependency plus vision-encoder optimisation; compresses 13B LLaVA memory by 2.78x and raises generation speed by 1.44x "without performance degradation" (abstract only) - [arXiv 2410.08119](https://arxiv.org/abs/2410.08119)
- MBQ (Li et al.; Tsinghua, Infinigence-AI, Beihang, HKU, SJTU; CVPR 2025). Uses gradient-based modality sensitivity in the calibration loss; with custom GPU kernels on RTX 4090: W3A16 GEMV kernel 1.2x to 5.0x vs FP16; ViT encoder W4A8 11.2 ms to 9.7 ms (1.15x); LLM prefill W4A8 109.0 to 92.7 ms (1.18x); decode FP16 29.6 ms vs W3A16 21.1 ms (about 1.4x) (verified) - [arXiv 2412.19509](https://arxiv.org/html/2412.19509v2); [CVPR 2025 open access](https://openaccess.thecvf.com/content/CVPR2025/html/Li_MBQ_Modality-Balanced_Quantization_for_Large_Vision-Language_Models_CVPR_2025_paper.html)
- MQuant (Yu et al.; ACM MM 2025). Full static W4A8 quantization of MLLMs with modality-specific static scales for visual vs text tokens (MSQ) and attention-invariant token re-ordering (AIFS); under 1% degradation on five MLLMs (incl. Qwen-VL, MiniCPM-V, CogVLM2); latency reduced by up to 30% (abstract only) - [arXiv 2502.00425](https://arxiv.org/abs/2502.00425)
- SPEED-Q (Guo, Zhao, Zhu, Ma; Ant Group; arXiv Nov 2025; possibly AAAI 2026 - uncertain). Staged (ViT, then projector, then LLM) distillation-enhanced low-bit quantization for 1-2B on-device VLMs. 4-bit averages: InternVL3-1B 62.44 vs 63.67 BF16; InternVL3-2B 69.02 vs 69.97; Qwen2-VL-2B 62.28 vs 62.33. 2-bit: 51.48 / 59.47 / 51.94. File size InternVL3-1B 1789.5 MB to 485.0 MB (4-bit) and 315.0 MB (2-bit); InternVL3-2B 3984.5 MB to 936.1 MB and 661.5 MB (verified) - [arXiv 2511.08914](https://arxiv.org/html/2511.08914v1)
- LLMC+ (Lv et al.; NTU, SenseTime, Beihang, HKUST; arXiv Aug 2025, AAAI 2026 per search listing - venue uncertain). On LLaVA-1.5-7B, GPTQ retains 99.5% and SmoothQuant 99.9% of full-precision accuracy (verified) - [arXiv 2508.09981](https://arxiv.org/html/2508.09981v2)

### Inferences
- For the team's latency table, an "NF4 is slower than fp16" result is the expected, documented behaviour, not a bug; it should be framed as "bitsandbytes trades latency for memory" and contrasted with at least one runtime that has real low-bit kernels (torchao int4/int8 + torch.compile, or a GGUF/llama.cpp export) to make the latency claim meaningful.
- The HF 2022 data suggests the int8 slowdown is proportionally worse for small models (T5-3B was about 7x slower at batch 1 before fixes), so a 2B Moondream2 is in the unfavourable regime for LLM.int8.
- With an unmerged adapter, every adapted Linear does an extra FP16 low-rank matmul on top of the de-quantize step, so pipeline A carries both overheads. Reporting latency for merged-FP16, unmerged-FP16, unmerged-NF4 and merged-then-NF4 separates the adapter overhead from the de-quantization overhead.
- `bnb_4bit_compute_dtype` must be set to fp16/bf16 explicitly; leaving the float32 default would inflate the measured NF4 latency and is a likely confound.

### Gaps
- No head-to-head inference-speed benchmark of HQQ vs AQLM vs EXL2 was found; EXL2 (ExLlamaV2) has no paper and no primary-source numbers were retrieved - [ExLlamaV2 repo](https://github.com/turboderp-org/exllamav2) (URL from background, not fetched).
- No published bitsandbytes latency numbers for a ~2B VLM were found; the team's measurements would be new data.
- MBQ, Q-VLM and MQuant speedups depend on custom kernels or specific deployment stacks; none ships as a drop-in for Moondream2 as far as found.

## 3. Vision encoder vs language model sensitivity; mixed precision

### Takeaway
The best available evidence says the language side is the more quantization-sensitive part for large VLMs (language-token gradients more than 10x vision-token gradients; ViT at W4A8 causes no significant drop), but newer work on 1-2B VLMs argues the ViT's sensitivity has been under-studied and quantizes modules in stages. Evidence on small models is thin and partly conflicting, so a per-module sensitivity ablation on Moondream2 is itself a contribution.

### Cited Findings
- MBQ: on LLaVA-OneVision-7B, the average absolute gradient of language-token features is "over 10x" that of vision-token features at the 13th block (verified) - [arXiv 2412.19509](https://arxiv.org/html/2412.19509v2)
- MBQ Table 6 (LLaVA-OneVision-7B, MMMU / VizWiz): FP16 ViT + FP16 LLM 46.0 / 60.4; FP16 ViT + W4A8 LLM 42.6 / 58.9; W4A8 ViT (SmoothQuant) + W4A8 LLM 43.1 / 60.1; FP16 ViT + W3A16 LLM 42.0 / 60.7; W4A8 ViT + W3A16 LLM 42.6 / 62.8. Authors conclude the ViT encoder "is not particularly sensitive to quantization". Caveat: one model, two benchmarks (verified) - [arXiv 2412.19509](https://arxiv.org/html/2412.19509v2)
- SPEED-Q: LLM average absolute gradients are "significantly higher" than the ViT's during QAT of InternVL2.5-1B (no numbers given); the authors nonetheless argue prior methods (Q-VLM, MQuant, P4Q, QSLAW) focus on the LLM and overlook the ViT, and therefore quantize ViT first, then projector, then LLM (verified) - [arXiv 2511.08914](https://arxiv.org/html/2511.08914v1)
- MQuant identifies "distributional disparities between visual and textual tokens" as a core challenge and uses separate static scales per modality (abstract only) - [arXiv 2502.00425](https://arxiv.org/abs/2502.00425)
- Q-VLM "employs visual encoder optimization to reduce search space while maintaining accuracy" according to a 2025 efficient-VLM survey (search snippet) - [Survey on Efficient VLMs, arXiv 2504.09724](https://arxiv.org/pdf/2504.09724)
- LLaMA3 study: with only the LLM backbone quantized in LLaVA-Next-8B, 4-bit loses under 2% but 2-bit collapses; the authors say the quantized LLM backbone worsens loss on complex visual inputs (verified) - [arXiv 2404.14047](https://arxiv.org/html/2404.14047v3)
- Tooling for mixed precision exists: bitsandbytes `llm_int8_skip_modules` keeps named modules unquantized; torchao `FqnToConfig` assigns per-module (or regex) configs including `None` to skip (verified) - [bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes); [torchao docs](https://huggingface.co/docs/transformers/main/en/quantization/torchao)
- LQ-LoRA and LowRA show per-matrix / sub-matrix bit allocation under a budget beats uniform precision for LLMs (abstract / search snippet) - [arXiv 2311.12023](https://arxiv.org/abs/2311.12023); [PMLR v267](https://proceedings.mlr.press/v267/zhou25ak.html)

### Inferences
- The vision tower in Moondream2 (SigLIP-class, roughly 0.4B parameters) is a minority of the weights, so keeping it and the projector in FP16 costs comparatively little memory while removing one source of error; MBQ's result suggests it may not be necessary for accuracy, but disaster imagery with small objects is exactly the "detail-sensitive" regime where the generic result may not hold. Both configurations should be measured.
- Because the team's LoRA touches both the vision encoder and the text model, a 2x2 design (vision quantized or not) x (text quantized or not) cleanly attributes the loss, and can be crossed with which adapter (vision / text) is active.
- Weight-only quantization (bitsandbytes) leaves activations in float, so the activation-distribution mismatch between visual and text tokens that MQuant targets is not triggered; that issue matters only if the team moves to W4A8-style static quantization.

### Gaps
- No paper was found reporting per-module (vision tower / projector / LLM) bit-width sensitivity for a ~2B VLM with bitsandbytes, nor any explicit study of projector precision alone.
- No evidence found on whether fine-detail tasks (counting, small-object presence) are more sensitive to vision-tower quantization than generic VQA.

## 4. Visual token reduction: methods, trade-offs, training-free status, small VLMs and aerial imagery

### Takeaway
Training-free pruning works well on large LLaVA-style models at moderate ratios (commonly about 95%+ of accuracy at one-third of tokens), but independent benchmarks show random pruning is a strong baseline, no method wins everywhere, and OCR / localization / detail-sensitive tasks degrade sharply. Evidence on 1-2B VLMs is scarce, and remote-sensing work explicitly warns that small foreground objects are what broad pruning throws away.

### Cited Findings

Core methods
- ToMe (Bolya, Fu, Dai, Zhang, Feichtenhofer, Hoffman; Meta AI + Georgia Tech; ICLR 2023 Oral). Bipartite soft matching merges similar tokens inside the ViT; off-the-shelf (no training) it gives 2x throughput on ViT-L@512 and ViT-H@518 with a 0.2 to 0.3% ImageNet accuracy drop; training with ToMe reduces the drop further (abstract only) - [arXiv 2210.09461](https://arxiv.org/abs/2210.09461)
- FastV (Chen et al.; Peking University + Alibaba; ECCV 2024 Oral). Plug-and-play: drops low-attention visual tokens after an early LLM layer (title: half the tokens after layer 2); about 45% FLOPs reduction for LLaVA-1.5-13B (abstract only; percent sign missing in scrape) - [arXiv 2403.06764](https://arxiv.org/abs/2403.06764)
- LLaVA-PruMerge (Shang, Cai, Xu, Lee, Yan; UW-Madison + IIT; ICCV 2025). Adaptive selection via CLS-attention then merging; compresses visual tokens "by 14 times on average" on LLaVA-1.5 with comparable performance (abstract only; training requirement not stated in abstract - background: has training-free and fine-tuned variants, not re-verified) - [arXiv 2403.15388](https://arxiv.org/abs/2403.15388)
- SparseVLM (Zhang et al.; Peking University + UC Berkeley + Panasonic; ICML 2025). Text-guided, training-free sparsification with token recycling; LLaVA: 54% FLOPs reduction, 37% lower CUDA latency, 97% of accuracy retained (abstract only) - [arXiv 2410.04417](https://arxiv.org/abs/2410.04417)
- VisionZip (Yang et al.; CUHK + HKUST; CVPR 2025 - venue from background). Selects dominant tokens and merges the rest at the vision-encoder output, text-agnostic; "at least 5% performance gains" over prior SOTA across nearly all settings; 8x faster prefilling (abstract only) - [arXiv 2412.04467](https://arxiv.org/abs/2412.04467)
- PyramidDrop (Xing et al.; USTC + Shanghai AI Lab + CUHK; CVPR 2025). Staged token dropping across LLM depth; 40% training-time and 55% inference-FLOPs reduction for LLaVA-NeXT with comparable performance; also usable training-free as a plug-in (abstract only) - [arXiv 2410.17247](https://arxiv.org/abs/2410.17247)
- TokenPacker (Li et al.; arXiv July 2024; later IJCV - venue uncertain). A coarse-to-fine visual projector that compresses visual tokens by 75% to 89%; being a projector, it requires training the model with it (training need is from background, not stated in abstract) - [arXiv 2407.02392](https://arxiv.org/abs/2407.02392)
- FasterVLM / VisPruner (Zhang et al.; Peking University; arXiv Dec 2024, v2 May 2025 retitled "Beyond Text-Visual Attention"; ICCV 2025 - venue uncertain). Uses visual-encoder cues ([CLS] attention) instead of text-visual attention; training-free; reduces LLaVA-1.5-7B FLOPs by 91% and latency by 75% with comparable performance (abstract only). Search summary of its tables: on LLaVA-NeXT-7B at 160 tokens (94.4% reduction) VisionZip keeps 82.3% vs FastV 74.7% and SparseVLM 74.5% (search snippet) - [arXiv 2412.01818](https://arxiv.org/abs/2412.01818)
- DART (Wen et al.; SJTU EPIC Lab et al.; arXiv Feb 2025; EMNLP 2025 - venue uncertain). "Stop Looking for Important Tokens ... Duplication Matters More": prunes by duplication relative to pivot tokens, training-free; removes 88.9% of vision tokens with comparable performance; 1.99x total and 2.99x prefill speedup (abstract only) - [arXiv 2502.11494](https://arxiv.org/abs/2502.11494)

Independent benchmarks and critiques
- LLMC+ (LLaVA-1.5-7B, average over seven image benchmarks, vanilla 64.3): VisionZip 62.9 (97.9%) at 192 tokens and 60.5 (94.1%) at 64; ToMe 59.2 (92.1%) at 64; MustDrop 52.0 (80.9%) at 64; DART 63.7 (99.0%) at 192 and 61.4 (95.5%) at 64; FastV 56.8 (88.3%) at 64. On Qwen2.5-VL-7B (vanilla 79.3): VisionZip 77.9 at 33.3% tokens and 70.7 at 11.1% (verified) - [arXiv 2508.09981](https://arxiv.org/html/2508.09981v2)
- LLMC+ on detail-sensitive tasks (LLaVA-NeXT-7B, DocVQA / OCRBench, vanilla 68.5 / 52.1): at about 160 tokens FastV falls to 17.8 / 15.4, VisionZip 28.8 / 29.5, VisPruner 27.4 / 31.7. Stated finding: "Token reduction methods degrade significantly in multi-turn dialogue and detail-sensitive tasks." Text-agnostic methods (VisionZip 0.938, DivPrune 0.929) are more consistent across dialogue turns than text-guided ones (FastV 0.896, SparseVLM 0.882) (verified) - [arXiv 2508.09981](https://arxiv.org/html/2508.09981v2)
- LLMC+ efficiency: on LLaVA-NeXT-7B (RTX 4090), halving visual tokens (2487 to 1243) gives 1.56x speedup "with negligible memory change" (verified) - [arXiv 2508.09981](https://arxiv.org/html/2508.09981v2)
- UniPruneBench (Peng et al.; Shandong Univ., Tongji, USTC, Notre Dame, LMU et al.; arXiv Nov 2025, preprint). Ten methods plus random on LLaVA-1.5-7B, InternVL3-1B/8B, Qwen2.5-VL-3B/7B. Findings: "random pruning is a surprisingly strong baseline"; "no single method consistently outperforms others across scenarios"; "pruning sensitivity varies significantly across tasks, with OCR being most vulnerable"; "pruning ratio is the dominant factor governing performance degradation". Numbers: LLaVA-1.5-7B vanilla 53.2, random at 192 tokens 52.3, VTW 21.6; at 64 tokens DivPrune 47.0, random 42.6, FastV 37.5. InternVL3-8B vanilla 70.02; at 33.3% tokens random 64.68, DivPrune 69.45, GPrune 70.43. Qwen2.5-VL-7B vanilla 69.3; at 33.3% random 57.5, DivPrune 59.8 (verified; the 1B/3B per-model tables were not visible in the fetched portion) - [arXiv 2511.02650](https://arxiv.org/html/2511.02650v2)
- "When Token Pruning is Worse than Random" (arXiv Dec 2025; CVPR 2026 poster). Beyond an "information horizon" in deep layers (e.g. past layer 20) training-free pruning is no better than random; stronger VLMs use visual tokens deeper than weaker ones; DivPrune + random hybrid retains 96.9% on Qwen2.5-VL-7B at 50% pruning (search snippet) - [arXiv 2512.07580](https://arxiv.org/abs/2512.07580v1); [CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/36277)
- "Feather the Throttle" (Endo, Wang, Yeung-Levy; Stanford; ICCV 2025). Early in-LLM pruning (FastV-style) stays strong on many benchmarks but behaves "drastically different" on vision-centric tasks such as localization, because it prunes most tokens from the top of the image; many benchmarks cannot detect this. FEATHER (fixing the criterion + uniform sampling + multi-stage) gives more than 5x improvement on localization at comparable compute (abstract only) - [arXiv 2412.13180](https://arxiv.org/abs/2412.13180)
- A structured survey of visual token pruning for LVLMs appeared at ACL 2026 (vision-side / LLM-side / hybrid taxonomy; prompt-adaptive pruning and hardware-aware design listed as open problems) (search snippet) - [ACL Anthology 2026.acl-long.328](https://aclanthology.org/2026.acl-long.328.pdf)

Small VLMs
- SmolVLM (Marafioti, Zohar, Farre et al.; Hugging Face + Stanford; arXiv Apr 2025). "Small VLMs benefit from more aggressive visual token compression": pixel-shuffle r=4 for small models vs r=2 in InternVL / Idefics3; but higher ratios "collapse larger spatial regions into single tokens, impairing tasks requiring precise localization, such as OCR". Memory at batch 1: 256M 0.8 GB, 500M 1.2 GB, 2.2B 4.9 GB (verified) - [arXiv 2504.05299](https://arxiv.org/html/2504.05299v1)
- SGL "A Stitch in Time Saves Nine" (CVPR 2025 per search listing): uses a 2B VLM's aggregated attention to guide pruning of a 26B VLM, up to 91% visual-token pruning with competitive results on 11 benchmarks; i.e. small models used as guides, not as pruning targets (search snippet) - [arXiv 2412.03324](https://arxiv.org/abs/2412.03324)
- IF-Prune (CVPR 2026): information-bottleneck token scoring in a small guide VLM; claims +7% over prior SOTA across eight benchmarks (search snippet) - [CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/38052)
- SPEED-Q's FastVLM-600M comparison confirms FastVLM (Apple) as a recognised small-VLM baseline with an efficient vision encoder that reduces token count by design (verified mention only) - [arXiv 2511.08914](https://arxiv.org/html/2511.08914v1)

Aerial / remote-sensing and small objects
- LRS-VQA / coarse-to-fine text-guided token pruning (Luo et al.; Wuhan University + Ant Group; ICCV 2025). Region Focus Module + Dynamic Image Pyramid for large remote-sensing images; new benchmark with 7,333 QA pairs in 8 categories, images up to 27,328 px; outperforms existing high-resolution strategies on four datasets and is more efficient than existing token-reduction methods at high resolution (abstract only) - [arXiv 2503.07588](https://arxiv.org/abs/2503.07588); [ICCV 2025](https://iccv.thecvf.com/virtual/2025/poster/400)
- A follow-up remote-sensing preprint (arXiv 2505.21375) argues that key information sits in a few object-centric tokens, prunes background (ocean, forest), and adds "Anchored Token Selection" to stop small foreground objects being discarded; reports 40.3% on a small-object subset vs 34.1% for LLaVA-Next (search snippet, unverified) - [alphaXiv 2505.21375](https://www.alphaxiv.org/abs/2505.21375v2)
- UHR-BAT (arXiv Apr 2026, preprint): budget-aware compression for ultra-high-resolution remote sensing; criticises plain downsampling, dense tiling and global top-k pruning as losing query-critical detail; uses text-guided multi-scale importance with region-wise preserve-and-merge (search snippet) - [arXiv 2604.13565](https://papers.cool/arxiv/2604.13565)

### Inferences
- ToMe in the team's notebook operates inside the SigLIP-style encoder and is training-free, but its published 0.2 to 0.3% drop is for ImageNet classification on large ViTs; it is not evidence for a 2B VLM on small-object VQA. LLMC+ puts ToMe at 92.1% of baseline at 64 tokens on LLaVA-1.5-7B, below VisionZip and DART.
- For disaster imagery where people and small objects matter, the cited evidence (LLMC+ detail-sensitive collapse, UniPruneBench OCR vulnerability, Feather the Throttle localization failure, SmolVLM's localization caveat, remote-sensing anchored-selection work) all point the same way: aggressive pruning is highest-risk exactly on the questions the team cares most about. Results should be broken out by question type (counting / small-object presence vs scene-level), not only overall accuracy.
- A random-pruning and a uniform-grid-subsampling baseline are mandatory; without them reviewers cannot tell whether ToMe adds value (UniPruneBench, CVPR 2026 paper).
- Moondream2 already emits relatively few visual tokens per crop, so headroom for pruning is smaller than in LLaVA-NeXT (2,487 tokens); the expected speedup should be measured as prefill time vs decode time, since most pruning gains are in prefill (DART 2.99x prefill vs 1.99x total).
- Because the LoRA adapter was trained with the full token set, pruning introduces a second train / inference mismatch on top of quantization; fine-tuning with ToMe active (as the ToMe paper recommends for lower drop) is a natural ablation.

### Gaps
- No paper was found applying FastV / VisionZip / DART-style pruning directly to Moondream, SmolVLM or TinyLLaVA; UniPruneBench includes InternVL3-1B and Qwen2.5-VL-3B but their numbers were not visible in the fetched text.
- No work found on token pruning for disaster-response or UAV-scale person detection VQA specifically; the nearest are satellite remote-sensing papers.
- Venues for VisionZip, DART, TokenPacker, VisPruner are from background / uncertain; SGL venue from a search listing.
- The remote-sensing small-object numbers (40.3 vs 34.1) come from a search snippet of an alphaXiv listing and are unverified.

## 5. Other compression and compounding methods

### Takeaway
Combining token reduction with quantization is now an active 2025-2026 topic: a benchmark finds the combination close to additive (GPTQ+FastV about 92.5% vs FastV alone 93.4% on LLaVA-1.5-7B), while method papers argue naive stacking is brittle because pruning changes the activation distribution that quantization was calibrated on. Distillation and layer skipping exist for VLMs but mostly require training or target larger models.

### Cited Findings
- LLMC+ Table 10 (LLaVA-1.5-7B, % of full-precision accuracy): GPTQ 99.5, SmoothQuant 99.9, FastV alone 93.4, GPTQ+FastV 92.5, SmoothQuant+FastV 92.9; 13B: 99.4, 100.0, 93.0, 92.6, 92.8. Stated finding: "Combining token and model compression achieves extreme compression with minimal performance loss." On LLaVA-NeXT-7B, halving tokens gives 1.56x speedup; adding quantization gives 2.54x speedup and 1.64x memory reduction (verified) - [arXiv 2508.09981](https://arxiv.org/html/2508.09981v2)
- QAPruner (Wang et al.; Peking University; arXiv Apr 2026, preprint): semantic pruning "can discard activation outliers that are important for numerical stability"; "'semantically relevant' is not always 'quantization-robust'". ScienceQA, W4A4 via Q-VLM: LLaVA-7B FP 89.43, dense W4A4 80.36, W4A4 + naive prune 79.75 (128 tokens) / 78.61 (32), W4A4 + QAPruner 80.95 / 80.85; LLaVA-1.5-7B FP 67.79, dense W4A4 60.62, naive 60.65 / 61.05, QAPruner 61.24 / 61.59 (verified; note the paper writes "LLaVA-1.3", possibly a typo) - [arXiv 2604.02816](https://arxiv.org/html/2604.02816)
- "Joint Quantization and Token Pruning of VLMs" (arXiv Apr 2026, preprint): unified W4A4 + deterministic pruning pipeline; says naive stage-wise combinations are often brittle due to mismatch between quantization calibration and pruning execution (search snippet) - [arXiv 2604.17320](https://arxiv.org/abs/2604.17320)
- SQAP-VLA (arXiv Sep 2025, preprint): training-free quantization-aware pruning for vision-language-action models; 1.93x speedup and up to 4.5% higher average success rate; argues quantization "profoundly alters" the attention statistics used for pruning (search snippet) - [arXiv 2509.09090](https://arxiv.org/abs/2509.09090v1)
- Distillation: LLaVA-KD (Cai et al.; ICCV 2025) distills multimodal and relational knowledge into small MLLMs (search snippet) - [ICCV 2025 paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Cai_LLaVA-KD_A_Framework_of_Distilling_Multimodal_Large_Language_Models_ICCV_2025_paper.pdf)
- Distillation: "Masters" (Lee, Wang, Hachiuma; NVIDIA; CVPR 2026) masks non-dominant teacher weights and progressively restores them to narrow the teacher-student gap, with offline-RL rewards; reports the student outperforming existing compact VLMs (search snippet) - [NVIDIA Research](https://research.nvidia.com/publication/2026-06_masking-teacher-and-reinforcing-student-distilling-vision-language-models); [arXiv 2512.22238](https://arxiv.org/abs/2512.22238v1)
- SPEED-Q uses distillation inside staged QAT to make 2-bit 1-2B VLMs usable (verified) - [arXiv 2511.08914](https://arxiv.org/html/2511.08914v1)
- Layer skipping: GM-Skip (arXiv Aug 2025) picks transformer blocks to skip using task metrics, deleting in reverse order because removing early blocks collapses performance (search snippet) - [arXiv 2508.18227](https://arxiv.org/html/2508.18227v1)
- Layer skipping theory: "Skip-It?" (arXiv Sep 2025; ICML 2026) gives checkable conditions for safe layer skipping in VLMs, separating early exit and late entry of vision tokens (search snippet) - [ICML 2026](https://icml.cc/virtual/2026/poster/65418)
- HiDrop (arXiv Feb 2026): late injection of vision tokens + concave pyramid pruning + early exit of vision tokens (search snippet) - [HF papers 2602.23699](https://huggingface.co/papers/2602.23699.md)
- POP (Findings of ACL 2026): skips deep layers only during prefill, keeps full model for decoding, for LLMs and VLMs (search snippet) - [ACL Anthology](https://preview.aclanthology.org/ingest-acl/2026.findings-acl.291/)
- SlimVLM (arXiv 2608.03580, 2026): sensitivity-aware dynamic structured pruning with adaptive visual token selection (search snippet, title only) - [arXiv 2608.03580](https://arxiv.org/pdf/2608.03580)
- torchao supports int4 weight-only combined with 2:4 semi-structured sparsity as a single config (verified) - [torchao docs](https://huggingface.co/docs/transformers/main/en/quantization/torchao)

### Inferences
- A three-way compounding study (LoRA fine-tune x quantization x token merging) on a 2B VLM for a domain task is not covered by any single paper found; LLMC+ and QAPruner cover quantization x pruning on 7B+ generic benchmarks without a fine-tuned adapter in the loop. The team already has all three ingredients.
- Ordering matters: the cited method papers imply that calibration (for calibrated quantizers) should be run with pruning active. With data-free bitsandbytes weight-only quantization there is no calibration, so the interaction is expected to be weaker and closer to LLMC+'s near-additive result; this is testable.
- Reporting a compression "interaction term" (accuracy with both, minus sum of individual drops) is a simple, clear contribution.

### Gaps
- No distillation paper targeting Moondream-class students for disaster / aerial VQA was found.
- GM-Skip, Skip-It, HiDrop, POP, SlimVLM and the joint-quantization preprint were seen only in search summaries; their numbers are not reported here.
- No study was found on how LoRA adapters interact with layer skipping.

## 6. Leading universities, labs and key papers

### Takeaway
Quantization x LoRA is led by University of Washington (QLoRA / bitsandbytes), Georgia Tech + Microsoft (LoftQ), Huawei (QA-LoRA), Beihang + ETH Zurich (IR-QLoRA, LLaMA3 study), and MIT (AWQ, SmoothQuant, LQ-LoRA); VLM quantization by Tsinghua (Q-VLM, MBQ); visual token reduction by Meta + Georgia Tech (ToMe), Peking University (FastV, SparseVLM, VisPruner, QAPruner), CUHK (VisionZip), USTC / Shanghai AI Lab (PyramidDrop), SJTU (DART) and Stanford (Feather the Throttle).

### Cited Findings
- University of Washington (Dettmers, Zettlemoyer): QLoRA, bitsandbytes, LLM.int8 - [arXiv 2305.14314](https://arxiv.org/abs/2305.14314); [HF blog](https://huggingface.co/blog/hf-bitsandbytes-integration)
- MIT Han Lab (Song Han): AWQ (MLSys 2024 Best Paper), SmoothQuant (ICML 2023, with NVIDIA) - [arXiv 2306.00978](https://arxiv.org/abs/2306.00978); [arXiv 2211.10438](https://arxiv.org/abs/2211.10438)
- MIT (Yoon Kim) with CMU (Eric Xing): LQ-LoRA - [arXiv 2311.12023](https://arxiv.org/abs/2311.12023)
- Georgia Tech (Tuo Zhao) + Microsoft (Pengcheng He, Weizhu Chen, Karampatziakis): LoftQ (affiliations from background) - [arXiv 2310.08659](https://arxiv.org/abs/2310.08659)
- Georgia Tech (Judy Hoffman, Daniel Bolya) + Meta AI: ToMe (affiliations from background) - [arXiv 2210.09461](https://arxiv.org/abs/2210.09461)
- IST Austria / ETH Zurich (Alistarh, Hoefler, Frantar): GPTQ; ETH Zurich (Magno) with Beihang (Qin, Liu) and HKU: IR-QLoRA and the LLaMA3 quantization study - [arXiv 2210.17323](https://arxiv.org/abs/2210.17323); [arXiv 2402.05445](https://arxiv.org/abs/2402.05445); [arXiv 2404.14047](https://arxiv.org/html/2404.14047v3)
- Huawei (Lingxi Xie, Qi Tian): QA-LoRA - [arXiv 2309.14717](https://arxiv.org/html/2309.14717v2)
- Tsinghua University: Q-VLM (Jiwen Lu group), MBQ (Yu Wang group with Infinigence-AI) - [arXiv 2410.08119](https://arxiv.org/abs/2410.08119); [arXiv 2412.19509](https://arxiv.org/html/2412.19509v2)
- Peking University: FastV (Baobao Chang group, with Alibaba), SparseVLM and VisPruner (Shanghang Zhang group, with UC Berkeley's Kurt Keutzer on SparseVLM), QAPruner (Wangxuan Institute) - [arXiv 2403.06764](https://arxiv.org/abs/2403.06764); [arXiv 2410.04417](https://arxiv.org/abs/2410.04417); [arXiv 2412.01818](https://arxiv.org/abs/2412.01818); [arXiv 2604.02816](https://arxiv.org/html/2604.02816)
- CUHK (Jiaya Jia): VisionZip - [arXiv 2412.04467](https://arxiv.org/abs/2412.04467)
- USTC / Shanghai AI Lab / CUHK (Dahua Lin): PyramidDrop - [arXiv 2410.17247](https://arxiv.org/abs/2410.17247)
- SJTU EPIC Lab (Linfeng Zhang): DART (affiliation from background) - [arXiv 2502.11494](https://arxiv.org/abs/2502.11494)
- UW-Madison (Yong Jae Lee): LLaVA-PruMerge (affiliation from background) - [arXiv 2403.15388](https://arxiv.org/abs/2403.15388)
- Stanford (Serena Yeung-Levy): Feather the Throttle - [arXiv 2412.13180](https://arxiv.org/abs/2412.13180)
- NTU + SenseTime + Beihang + HKUST: LLMC+ benchmark and toolkit - [arXiv 2508.09981](https://arxiv.org/html/2508.09981v2)
- Hugging Face + Stanford: SmolVLM - [arXiv 2504.05299](https://arxiv.org/html/2504.05299v1)
- Ant Group: SPEED-Q; Wuhan University + Ant Group: LRS-VQA remote-sensing token pruning (Wuhan affiliation from background) - [arXiv 2511.08914](https://arxiv.org/html/2511.08914v1); [arXiv 2503.07588](https://arxiv.org/abs/2503.07588)
- Seoul National University (Jae-joon Kim): L4Q; Hanyang University (Jungwook Choi): RA-LoRA (affiliations from background) - [arXiv 2402.04902](https://arxiv.org/abs/2402.04902); [ACL Anthology](https://aclanthology.org/2024.findings-acl.933/)
- Amazon (Alexa AI): QuAILoRA (affiliation from background) - [arXiv 2410.14713](https://arxiv.org/abs/2410.14713)
- NVIDIA Research: Masters VLM distillation (CVPR 2026) - [NVIDIA Research](https://research.nvidia.com/publication/2026-06_masking-teacher-and-reinforcing-student-distilling-vision-language-models)
- PyTorch / Meta: torchao library - [torchao GitHub](https://github.com/pytorch/ao)

### Inferences
- Chinese labs (PKU, Tsinghua, SJTU, Beihang, CUHK) dominate 2024-2026 visual token pruning and VLM quantization; US groups (UW, MIT, Georgia Tech, Stanford) produced most of the foundational quantization / LoRA and critique papers.
- Microsoft Research's role here is mainly via LoftQ; Meta's via ToMe and torchao.

### Gaps
- Several author-affiliation mappings are from background knowledge and were not re-verified on the paper pages.
- No lab was found that specialises in compression of VLMs for disaster response; that intersection appears unoccupied.

## 7. Experimental design for a publishable "does LoRA survive quantization" study

### Takeaway
The publishable version reframes the question as a controlled comparison of four pipelines (unmerged FP adapter on quantized base; merge then PTQ; QLoRA / LoftQ retrain on quantized base; full-precision reference) across bit-widths and quantizers, with per-module sensitivity, paired statistical tests, per-question-type breakdowns, and latency / memory measured on a runtime that can actually speed up. No single published design covers all of this for a small VLM; the recommendations below are the researcher's synthesis, anchored to cited practice.

### Cited Findings
- Precedent for the core comparison: QA-LoRA reports QLoRA (4+16 unmerged), QLoRA merged + GPTQ, and quantization-aware LoRA side by side at 4 / 3 / 2 bits - [arXiv 2309.14717](https://arxiv.org/html/2309.14717v2)
- Precedent for reporting the un-fine-tuned quantized baseline: the LLaMA3 study shows fine-tuning on a quantized base can score below PTQ alone (62.5 vs 56.7), so "base quantized, no adapter" must be in the table - [arXiv 2404.14047](https://arxiv.org/html/2404.14047v3)
- Precedent for per-module mixed precision tables: MBQ Table 6 crosses ViT precision with LLM precision - [arXiv 2412.19509](https://arxiv.org/html/2412.19509v2)
- Precedent for staged ViT / projector / LLM treatment in 1-2B VLMs: SPEED-Q - [arXiv 2511.08914](https://arxiv.org/html/2511.08914v1)
- Mandatory token-pruning baselines: random pruning is a strong baseline and pruning ratio is the dominant factor (UniPruneBench); results must be split for detail-sensitive tasks (LLMC+) and localization (Feather the Throttle) - [arXiv 2511.02650](https://arxiv.org/html/2511.02650v2); [arXiv 2508.09981](https://arxiv.org/html/2508.09981v2); [arXiv 2412.13180](https://arxiv.org/abs/2412.13180)
- Statistical testing: McNemar's test is the standard for comparing two systems on the same items and depends only on discordant items; small test sets leave the minimum detectable effect large ("With Little Power Comes Great Responsibility", Card et al., EMNLP 2020 - venue from background) (search snippet) - [arXiv 2010.06595](https://arxiv.org/pdf/2010.06595)
- Paired bootstrap resampling of the evaluation set works with any metric and is the standard NLP reference (Berg-Kirkpatrick, Burkett, Klein, EMNLP 2012) (search snippet) - [paper PDF](https://nlp.cs.berkeley.edu/pubs/BergKirkpatrick-Burkett-Klein_2012_Significance_paper.pdf)
- Bootstrap intervals are less reliable at very small sample sizes (search snippet) - [arXiv 2205.11134](https://arxiv.org/pdf/2205.11134)
- A Findings of ACL 2023 paper cautions that McNemar-style paired tests understate uncertainty when there is response variance from multiple runs or raters (search snippet) - [ACL Anthology](https://preview.aclanthology.org/fix_video/2023.findings-acl.196.pdf)
- HF docs: "Benchmark accuracy and speed on your own task and hardware before you pick a method"; their benchmarks measure throughput at batch size 1 generating 64 tokens, peak memory in GB, and quantization time, and include torch.compile / Marlin kernels where supported - [Transformers: choose a method](https://huggingface.co/docs/transformers/main/en/quantization/selecting)
- Default `bnb_4bit_compute_dtype` is float32 and must be set to a 16-bit type for a fair latency comparison - [bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)
- torchao recompiles when batch size or `max_new_tokens` changes, so warm-up runs must be excluded from timing - [torchao docs](https://huggingface.co/docs/transformers/main/en/quantization/torchao)

### Inferences
Recommended design (synthesis; not taken from one source)

Conditions (rows)
- Reference: base FP16 zero-shot; base FP16 + LoRA unmerged; base FP16 + LoRA merged (sanity check that merge is lossless in FP16).
- "No adapter" quantized controls: base INT8, base NF4 (with and without double quantization), to separate quantization damage from adapter survival.
- Pipeline A (current): FP-trained adapter, unmerged, on INT8 and NF4 base.
- Pipeline B: merge in FP16, then quantize merged weights with bitsandbytes INT8 / NF4, and with at least one calibrated or kernel-backed quantizer (torchao int8 / int4, or GPTQ / AWQ / HQQ if the Moondream2 custom architecture permits).
- Pipeline C: QLoRA retrain on NF4 base with identical hyper-parameters, data and seeds; optionally LoftQ initialisation (`replace_lora_weights_loftq`) and a "short recovery" variant that continues the FP-trained adapter for a few hundred steps on the NF4 base.
- If feasible, one sub-4-bit point (3-bit or 2-bit HQQ / GPTQ) to locate the cliff the literature predicts for small models.

Ablations
- Per-module sensitivity: 2x2 (vision tower quantized or FP16) x (text decoder quantized or FP16), plus projector precision; crossed with which adapters are loaded (vision-only, text-only, both).
- Adapter properties: rank (e.g. 8 / 16 / 64) and alpha/r scaling, since quantization error is argued to oppose low-rank adaptation (RA-LoRA) and the team's alpha/r is 0.25.
- Token merging: ToMe ratio sweep with random and uniform-subsampling baselines, applied to FP16 and NF4 models, to estimate the quantization x pruning interaction term; optionally fine-tune with ToMe active.
- Compute dtype and double-quant toggles for NF4; `llm_int8_threshold` for INT8.

Metrics
- Task: accuracy per question type (counting, small-object presence, damage level, scene type), using the same strict scoring as the paper baseline; also "gain retention" = (acc_quant+LoRA - acc_quant_base) / (acc_FP+LoRA - acc_FP_base).
- Agreement: per-item prediction flip rate between FP16+LoRA and each compressed variant (flips can be large even when net accuracy is flat).
- Efficiency: peak GPU memory (`torch.cuda.max_memory_allocated`) and on-disk size; latency split into vision encode, prefill and per-token decode; tokens/s at batch 1; report GPU model, library versions, warm-up policy, and mean plus spread over repeated runs. Ideally one edge target (Jetson-class or CPU via GGUF) because bitsandbytes latency on a desktop GPU does not predict edge latency.

Statistics for small validation sets
- Use paired tests on the shared items: exact McNemar for each compressed variant vs FP16+LoRA; paired bootstrap confidence intervals on accuracy differences; Holm or similar correction across the family of comparisons.
- State the minimum detectable effect for the validation-set size; with a few hundred items, differences of 1 to 2 points are usually not resolvable, so claims should be phrased as "no detectable loss larger than X points" (an equivalence / non-inferiority framing) rather than "no loss".
- Repeat fine-tuning over at least 3 seeds for pipelines A and C; seed variance of the adapter is often comparable to the quantization effect, and a single-seed comparison of A vs C is not interpretable.
- Use greedy decoding to remove sampling variance from the comparison.

Positioning
- The novelty claim that is defensible from this literature search: first controlled study of FP-trained LoRA survival under data-free PTQ (unmerged vs merged vs QLoRA retrain) for a ~2B VLM with adapters on both vision and text towers, in a small-object domain task, with compounding token merging.

### Gaps
- No published reporting standard specific to "adapter survival under quantization" was found; the gain-retention and flip-rate metrics are proposals, not established conventions.
- Whether GPTQ / AWQ / torchao tooling works out-of-the-box on Moondream2's custom (trust_remote_code) architecture was not checked.
- The statistical-testing sources were seen only as search summaries; the team should read the two primary references (arXiv 2010.06595 and Berg-Kirkpatrick et al. 2012) before citing specifics.
- No information was found on typical seed-to-seed variance of LoRA fine-tuning for small VLMs; this must be measured.
