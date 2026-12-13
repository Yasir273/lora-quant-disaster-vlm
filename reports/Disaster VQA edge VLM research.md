# Audit labels, measure hardware, own quantization

The strongest recent work shows that our project sits in a real but narrowing gap, and that its current evidence does not yet support its two main claims ("accurate" and "edge"). On the disaster side, the 2025-2026 benchmarks (DisasterM3 from Tokyo/RIKEN, QCRI's DisasterVQA and DisasterVLG, the DisasterBench preprint) all have humans verify their evaluation labels, and one of them already uses the name "DisasterVQA". DisasterBench also proposes a 2B-parameter on-edge disaster model, which makes it our closest competitor. On the efficiency side, credible edge papers name a board, a power mode and a measured rate, and published Jetson measurements put a 2B-class model at roughly one answer per second, not video rate. Three cheap fixes carry most of the value: rename the dataset, hand-verify the 257 validation images, and re-score everything with confidence intervals and baselines. Our 0.957 incident accuracy is otherwise only agreement with GPT-4, and it is at parity with sub-1M-parameter CNNs. The best new contribution is the one we have just started. No peer-reviewed study was found that tests whether a LoRA adapter trained in full precision survives quantization of a roughly 2B vision-language model, and none was found that reports protocol-documented Moondream2 measurements on a Jetson. Throughout, figures marked "snippet", "abstract only" or "recalled" were not confirmed against the full paper and must be re-checked before they enter our paper.

## The name is taken and a 2B edge competitor exists, but the UAV niche is still open

A vision-language model (VLM) takes an image plus a text question and generates a text answer. Visual question answering (VQA) is the task of scoring those answers. The disaster VQA field has two generations. The older perception datasets include AIDER, FloodNet, RescueNet, xBD, LADI and CrisisMMD. A 2025-2026 wave of VLM-era benchmarks followed, and four of them matter for us.

**DisasterM3** (University of Tokyo, RIKEN AIP and collaborators; NeurIPS 2025) is the main satellite benchmark. It has 26,988 before/after image pairs and 123,010 instruction pairs across 36 events. Experts annotated the answers, with expert spot checks on 10-20% of samples ([arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)). On its optical-plus-radar track, even GPT-4o averages only 32.1% and GPT-4.1 35.2%. The remote-sensing-specific models TEOChat and EarthDial score 15.0% and 16.3%, below general models of similar size ([arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)). A July 2026 diagnostic survey reaches the same conclusion from its abstract: general-purpose models match or beat remote-sensing-specific ones on several tasks ([arXiv 2607.20284](https://arxiv.org/abs/2607.20284)). This supports our choice of a small general VLM plus LoRA over a remote-sensing VLM. LoRA is a fine-tuning method that trains small add-on weight matrices and leaves the original model frozen. The choice holds only if we show the size of the fine-tuning gain.

**QCRI's DisasterVQA** (Qatar Computing Research Institute; listed in the ICWSM 2026 proceedings) is a ground-level benchmark of 1,395 images and 4,405 question-answer pairs. GPT-4o drafted the questions, two annotators filtered and corrected them, and two senior researchers did a final pass ([arXiv 2601.13839](https://arxiv.org/html/2601.13839v1); [ICWSM proceedings](https://ojs.aaai.org/index.php/ICWSM/article/view/42776)). **Our dataset shares this name exactly.** Only 4,405 of 12,555 GPT-4o-drafted pairs survived human review, about 35%. That is the retention rate for raw LLM drafts in this domain, although rejection reasons included triviality as well as error ([arXiv 2601.13839](https://arxiv.org/html/2601.13839v1)). The same group's November 2026 preprint, DisasterVLG, scales to 1.24M images with a human-verified test set of 38K images (abstract only) ([arXiv 2611.12144](https://arxiv.org/abs/2611.12144)).

**DisasterBench** (June 2026 preprint) targets low-altitude drone views and proposes DisasterVL, "a lightweight 2B-parameter multimodal model for on-edge reasoning". Its abstract claims accuracy comparable to GPT-4o ([arXiv 2606.06217](https://arxiv.org/abs/2606.06217)). Only the abstract was read, and it contains no numbers, no dataset size and no hardware measurements. We must cite it and read it in full before we claim novelty.

The gap that remains is specific. DisasterM3 is satellite imagery and the QCRI work is ground-level. The researchers found no published paper that fine-tunes or evaluates Moondream2 on disaster imagery, and no disaster VQA paper that reports on-board latency and power. They caution that this rests on a limited number of searches. The systems papers closest to us either offload computation or use a far smaller model. AVERY (UC Irvine) splits a 7B model between a Jetson and a server and reaches about 0.74 to 1.85 results per second ([arXiv 2511.18151](https://arxiv.org/html/2511.18151v2)). A 2026 drone study profiles the 256M-parameter SmolVLM and concludes that "no deployment strategy is universally optimal" (abstract only) ([arXiv 2609.25415](https://arxiv.org/abs/2609.25415)).

The groups to position against are these:

- **Bina Lab** (Rahnemoonfar): FloodNet and RescueNet, which are real drone imagery with VQA annotations.
- **KIOS at the University of Cyprus**: AIDER and the embedded-CNN tradition.
- **Tokyo/RIKEN**: DisasterM3.
- **QCRI**: CrisisMMD, DisasterVQA and DisasterVLG.
- **MBZUAI**: GEOBench-VLM.
- **Stanford's Ermon group**: TEOChat.

A defensible framing for our paper is "bringing a VLM to the KIOS edge-classification setting and testing it on Bina Lab's drone VQA data".

One pattern recurs across four independent benchmarks. Coarse recognition is easy for strong VLMs. Counting and graded severity are hard. GPT-4o's best DisasterM3 task is disaster-type recognition at 73.1%, while its building-damage counting is poor ([arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)). In the GRDisaster study, the small open model InternVL3-8B overestimates damage severity in 62.0% of cases ([arXiv 2610.00302](https://arxiv.org/html/2610.00302v1)). Our five questions mix both kinds, so per-question reporting is the only form comparable with this literature. For the damage question we should also report the direction of errors (over- or under-estimation) alongside accuracy.

## Our 0.957 measures agreement with GPT-4 and ties a 0.8M-parameter CNN

Three problems sit under the headline numbers. All three are cheap to fix.

### Labels are unverified on both sides of the split

GPT-4 wrote both the training and the validation answers. Validation accuracy therefore rewards the model for copying GPT-4's systematic mistakes. GRDisaster has the same weakness and names it a circularity risk, even with 20% human verification ([arXiv 2610.00302](https://arxiv.org/html/2610.00302v1)). The norm in the closest benchmarks is "LLM drafts, humans verify":

| Benchmark | Verification protocol | Status |
|---|---|---|
| VRSBench ([arXiv 2406.12384](https://arxiv.org/html/2406.12384v2)) | Humans verify every annotation | Search summary |
| RSVLM-QA ([arXiv 2508.07918](https://arxiv.org/html/2508.07918v1)) | LLM flags items, experts adjudicate; about 14% of pairs removed | Search summary |
| CoralVQA ([arXiv 2507.10449](https://arxiv.org/pdf/2507.10449)) | Experts audit a 10% sample against a 95% accuracy threshold | Search summary |

The researchers' suggested fix follows from this. Two team members independently label all 257 validation images on the three closed questions, about 771 judgements each. We then report Cohen's kappa, an agreement score corrected for chance, between the two humans and between each human and GPT-4. Disagreements are adjudicated into a gold set, and every model is scored against both the gold set and the raw GPT-4 labels. The QCRI paper reports no inter-annotator agreement, so doing this would put us ahead of the nearest peer on that point.

The incident question also has a free control. AIDER's original folder labels are human-made, so incident accuracy should be computed against them. The GPT-4-versus-folder disagreement rate then becomes an exact label-noise figure we can publish.

### The incident number is not an advance by itself

DiRecNetV2, from the AIDER authors' lab, reports 0.964 weighted F1 on AIDERv2 with 0.80M parameters at 176 frames per second on a Jetson Orin ([arXiv 2410.13663](https://arxiv.org/html/2410.13663)). The roughly 95.7% figure often attributed to EmergencyNet on AIDER is unverified: the researchers saw it only in a search summary, and a secondary source gives a conflicting value. It should not be quoted without opening the paper, and it should not be conflated with our own 0.957.

AIDER has no official split, so the fair baseline is a small CNN that we train on our own split and evaluate on the same 257 images. The honest justification for a VLM is the questions a classifier cannot answer: damage, human presence and description. Those are the questions where our labels and metrics are weakest.

The same DiRecNetV2 paper shows why in-distribution scores mislead. Models scoring 0.85 to 0.96 on the standard test set fall to 0.25 to 0.61 on a separately collected 300-image set ([arXiv 2410.13663](https://arxiv.org/html/2410.13663)).

### The statistics and metrics are too thin for the claims

With 257 images, the researchers' Wilson 95% confidence intervals (their arithmetic, to be recomputed from our raw counts) are:

| Reported accuracy | Approximate 95% interval |
|---|---|
| 0.957 | 0.925 to 0.976 |
| 0.883 | 0.838 to 0.917 |
| 0.739 | 0.682 to 0.789 |

Differences of a few points between unpaired systems are therefore not resolvable on this set. The standard remedies are:

- **Intervals on every number**, as recommended in Anthropic's guidance on evaluation error bars (search summary) ([arXiv 2411.00640](https://arxiv.org/html/2411.00640v1)).
- **McNemar's test for before/after comparisons on the same images.** It looks only at the images where the two systems disagree.
- **Several seeds and splits.** Three to five of each, or 5-fold cross-validation over all 2.5k images, would do.

The random 90/10 split carries a specific risk. AIDER was collected from Google Images, Bing, YouTube and news sites ([Zenodo 3888300](https://zenodo.org/records/3888300)), so frames from the same clip can land in both train and validation. A drone-imagery study found that random hold-outs overestimate performance by up to 28% compared with spatially separated validation (search summary) ([Kattenborn et al. 2022](https://rsc4earth.de/publication/kattenborn-spatially-2022/)). No published duplicate audit of AIDER was found. A perceptual-hash or embedding-similarity check between train and validation is cheap, and reporting the result is new information either way.

For the human-presence question, accuracy alone is the wrong metric. The POPE protocol for yes/no presence questions reports precision, recall, F1 and the "yes ratio", because a model biased toward one answer can score well on an imbalanced set ([arXiv 2305.10355](https://arxiv.org/pdf/2305.10355)). In search and rescue the costly error is a missed person, so recall on the "people present" class is the headline number. We also do not yet know the class balance. If people appear in a minority of images, a 0.739 accuracy on that question could sit at or below an "always answer no" baseline. That must be checked and stated.

The free-text scores of about 0.37 and 0.10 should leave the headline. Overlap metrics against a single GPT-4 reference mostly measure phrasing similarity to GPT-4. The 0.10 figure is probably a baseline-rescaled BERTScore, which is the researchers' inference and should be confirmed against our evaluation configuration. The accepted replacement is an LLM judge validated against humans. LAVE reports a 68.91 Spearman correlation with human judgement, well above the overlap baselines (search summary) ([arXiv 2310.02567](https://arxiv.org/html/2310.02567v2)), and the QCRI benchmark scores its open-ended answers with a GPT-4o judge ([arXiv 2601.13839](https://arxiv.org/html/2601.13839v1)). Because GPT-4 wrote our references, the judge should come from a different model family, and two humans should rate a blind sample of 100 to 150 answers so that judge-human kappa can be reported.

A simpler alternative is to re-pose the free-text questions as closed fields, for example damage in {none, minor, major, destroyed} and people in {yes, no, uncertain}. Every headline number then becomes an exact-match statistic.

One internal discrepancy also needs resolving. Project records from October suggest the paper's "before training" incident figure of 0.767 was produced by scoring the after-training outputs under the lenient rule, with the true lenient baseline nearer 0.685. They also record that the paper states 262 validation images where the local set has 257. This comes from earlier session notes, not from this research, and should be re-verified against `evaluate.py` before any table is finalised.

## Edge claims need a named board, and about one answer per second is the realistic target

Published measurements make our "real-time on edge" wording untenable without hardware. The best-documented reference is a community benchmark on the Jetson Orin Nano 8GB, a roughly palm-sized NVIDIA board. Its test model is a 2B VLM quantized to 4 bits. Quantization means storing weights in fewer bits to save memory.

| Runtime | Time to first token (image) | Decode speed | Peak memory |
|---|---|---|---|
| llama.cpp | 114 ms | 38 tokens/s | not reported |
| vLLM port | 75 ms | 56 tokens/s | 6.9 GB |
| TensorRT Edge-LLM | 420 ms | 60 tokens/s | 4.3 GB |

Source: [Orin Nano benchmarks](https://github.com/hokwangchoi/jetson-orin-nano-benchmarks). Time to first token (TTFT) is the delay before the first word of the answer appears.

NVIDIA's own tables give Qwen3-VL-2B on the same board about 1,017 ms of prefill and 32.3 tokens per second ([TensorRT Edge-LLM benchmarks](https://nvidia.github.io/TensorRT-Edge-LLM/latest/user_guide/performance/performance-benchmarks.html)). From these the researchers derive roughly 0.4 to 1.5 seconds per short VQA answer. That is their inference, not a published figure. Three consequences follow:

- **Runtime choice changes TTFT more than fivefold** on the same board and model.
- **8 GB is tight.** A 2B model peaks at 4.3 to 6.9 GB.
- **"Real-time" has no agreed meaning.** Drone control papers mean 10 to 20 Hz loops, and a VQA model will not reach that.

We should replace the phrase with an operational claim of the form "one answer in under X seconds on device Y at Z watts". For Moondream2 itself, the only Jetson figure found is 12.5 tokens per second on an Orin Nano at about 3.5 GB. It comes from an unofficial blog with no methodology (snippet) and is not citable ([n1n blog](https://n1n-blog.pages.dev/blog/deploying-vision-language-models-on-nvidia-jetson-2026-02-24)). The absence of a documented measurement is an open slot we can fill.

Our pinned model creates a deployment obstacle. The only official conversion of Moondream2 to GGUF, the file format used by the llama.cpp edge runtime, is for the 2025-04-14 revision ([ggml-org GGUF](https://huggingface.co/ggml-org/moondream2-20250414-GGUF)). A discussion on the model repository says the projection architecture changed between revisions (snippet) ([HF discussion](https://huggingface.co/vikhyatk/moondream2/discussions/25)). The researchers infer that our adapter, trained on the 2024-04-02 revision, has no confirmed path to that runtime. The lowest-risk route is plain PyTorch on a Jetson with the adapter merged into the weights at 16-bit precision. Moondream's own Photon engine supports the Orin Nano but requires an API key for fine-tuned models, which undermines an offline story ([Moondream docs](https://docs.moondream.ai/running-locally)).

The model itself is also dated. Since April 2024 there have been several releases:

- **Moondream 0.5B**: under 1 GB of runtime memory ([Moondream blog](https://moondream.ai/blog/introducing-moondream-0-5b)).
- **SmolVLM-256M and SmolVLM-500M**: 0.8 and 1.2 GB of GPU memory ([arXiv 2504.05299](https://arxiv.org/html/2504.05299)).
- **Qwen3-VL-2B**: Apache-licensed, with official NVIDIA Jetson numbers (licence from a snippet).
- **Moondream 3**: a 9B model under a restrictive licence (snippet) ([HF moondream3-preview](https://huggingface.co/moondream/moondream3-preview)).

Adding one modern baseline fine-tuned on the same data would answer the reviewer question "why this model?". SmolVLM-500M has official llama.cpp builds, and Qwen3-VL-2B has the best-documented Jetson toolchain. Our existing FastVLM attempt fits here as a third comparison point, although no measured FastVLM numbers on non-Apple edge hardware were found.

A credible protocol, assembled by the researchers from NVIDIA's, Embedl's and the community benchmark's practice, reports the following:

- hardware, power mode, runtime and precision;
- batch size 1 with a fixed image resolution and the image-token count;
- cold start separately from steady state;
- median and 95th-percentile latency over at least 25 runs after warm-up;
- TTFT and decode speed separately;
- peak memory, and whether swap was touched;
- power and energy per query;
- task accuracy measured in the same runtime and precision used for timing.

Energy matters because it can move opposite to speed. One 2026 benchmark has PaliGemma-3B running 2.6 times slower on a Jetson AGX Orin than on a desktop GPU while using less than half the energy per inference (snippet) ([arXiv 2609.12412](https://arxiv.org/pdf/2609.12412)).

If the team cannot obtain a Jetson, the Colab T4 numbers must be labelled as cloud-GPU measurements, and the paper's claim must be narrowed to "edge-oriented compression study". NVIDIA's tables show a 3 to 10 times spread across Jetson tiers alone, so no T4 figure predicts a board.

## The quantization study is our most publishable result if it is run as a controlled comparison

The literature overwhelmingly studies one recipe: quantize the model first, then train LoRA on the quantized base. This is QLoRA, from the University of Washington ([arXiv 2305.14314](https://arxiv.org/abs/2305.14314)). Our setup is different and barely covered. The adapter was trained on a full-precision base and is then attached, unmerged, to a base quantized to 8 or 4 bits. The adapter learned to correct the original weights, not the rounded ones, so the rounding error is left uncorrected.

The closest peer-reviewed evidence is one table in QA-LoRA, on a 7B language model. An unmerged 16-bit adapter on a 4-bit base scores 39.4 on MMLU. Merging and then re-quantizing to 4 bits scores 37.1, and the loss grows sharply at 3 and 2 bits ([arXiv 2309.14717](https://arxiv.org/html/2309.14717v2)). **The researchers found no peer-reviewed paper that isolates our configuration on a VLM.**

Two findings warn against assuming the "4-bit is nearly lossless" result transfers to us:

- **Small models degrade more.** One VLM quantization paper reports 7-8B models losing 9.6% on average under naive rounding, against 1.5% for models above 26B ([arXiv 2412.19509](https://arxiv.org/html/2412.19509v2)).
- **Fine-tuning on a quantized base can underperform quantization alone.** On LLaMA3-8B, plain 4-bit quantization scored 62.5 and QLoRA scored 56.7 ([arXiv 2404.14047](https://arxiv.org/html/2404.14047v3)). A "quantized base, no adapter" row therefore belongs in our table.

### Design of the comparison

The publishable design compares four pipelines by name, each at 8-bit and 4-bit, with full-precision references:

| Pipeline | What it does |
|---|---|
| A | Our current setup: full-precision-trained adapter, unmerged, on a quantized base |
| B | Merge the adapter in 16-bit, then quantize the merged model |
| C | Retrain LoRA on the 4-bit base (QLoRA), optionally with LoftQ initialisation ([arXiv 2310.08659](https://arxiv.org/abs/2310.08659)) |
| D | A short "recovery" variant: continue our existing adapter for a few hundred steps on the quantized base |

Two metrics proposed by the researchers make the result legible. They are proposals, not established conventions:

- **Gain retention**: the share of the fine-tuning improvement that survives compression.
- **Flip rate**: how many individual answers change even when net accuracy stays flat.

The statistics should be paired, using McNemar's test against the full-precision adapter, with at least three training seeds. Conclusions should be phrased as "no detectable loss larger than X points" because 257 items cannot prove "no loss".

Since our adapter touches both the vision encoder and the text model, a two-by-two ablation attributes the damage: vision quantized or not, crossed with text quantized or not. Evidence on which side is more sensitive is thin for small models. The one detailed study found the vision encoder "not particularly sensitive", but on a single 7B model ([arXiv 2412.19509](https://arxiv.org/html/2412.19509v2)). People who are a few pixels tall in aerial images are the case where that finding is least safe to assume.

### Latency expectations

bitsandbytes, the library we are using, stores weights in low precision but converts them back to floating point for computation. Hugging Face's own launch post measured 8-bit inference as 15 to 23% slower than 16-bit on a very large model, with "larger slowdowns for smaller models" ([HF blog](https://huggingface.co/blog/hf-bitsandbytes-integration)). **If our quantized model turns out slower than the 16-bit one, that is the documented behaviour and not a bug.** It should be framed as a memory-for-latency trade.

Two practical points follow from the documentation ([bitsandbytes docs](https://huggingface.co/docs/transformers/main/en/quantization/bitsandbytes)):

- The 4-bit compute type defaults to 32-bit floats. It must be set to a 16-bit type explicitly, or the latency numbers are inflated.
- A fair latency claim needs at least one runtime with real low-bit kernels, such as torchao with compilation. The researchers did not check whether such tooling works on Moondream2's custom code.

### Token merging

The ToMe notebook fits in as a third compression axis. ToMe merges similar image patches inside the vision encoder so the language model processes fewer tokens. Its published loss of 0.2 to 0.3% is for ImageNet classification on large models ([arXiv 2210.09461](https://arxiv.org/abs/2210.09461)), which is not evidence for small-object VQA. Independent benchmarks are sobering:

- Random pruning is "a surprisingly strong baseline" and no method wins everywhere ([arXiv 2511.02650](https://arxiv.org/html/2511.02650v2)).
- Detail-sensitive tasks collapse under aggressive reduction. Document VQA fell from 68.5 to between 17.8 and 28.8 at about 160 tokens ([arXiv 2508.09981](https://arxiv.org/html/2508.09981v2)).
- Combining quantization with token reduction is close to additive on a 7B model: 92.5% of full accuracy retained, against 93.4% for pruning alone ([arXiv 2508.09981](https://arxiv.org/html/2508.09981v2)).

Our ToMe results therefore need random and uniform-subsampling baselines and a per-question breakdown, with the human-presence question watched most closely. Reporting an interaction term (the loss with both methods minus the sum of the individual losses) would be new for a fine-tuned 2B model.

## Ranked plan: nine cheap fixes first, then four additions that carry the paper

The fixes come first because every later experiment inherits their scoring. A quantization study scored against unverified labels on a possibly leaky split would compound the weakness it is meant to offset. The priority order below is this report's judgement, built on the researchers' suggestions.

| Priority | Action | Effort | Why it matters |
|---|---|---|---|
| 1 | Rename the dataset (for example "AIDER-VQA"); cite and differentiate QCRI DisasterVQA and DisasterBench | Hours | Removes a certain reviewer objection |
| 2 | Human-verify the 257 validation images; report kappa; score against gold and against AIDER folder labels | A few person-days | Turns "agreement with GPT-4" into accuracy |
| 3 | Wilson intervals, McNemar tests, per-question confusion matrices, and precision/recall plus majority-class baselines for human presence | Hours of scripting | Makes every number interpretable |
| 4 | Near-duplicate audit between train and validation; report de-duplicated results | One day | Addresses split leakage |
| 5 | Baselines on the same split: zero-shot Moondream2, a small CNN, one GPT-4o-class model | Colab-days | Shows what fine-tuning and a VLM add |
| 6 | Three to five seeds and splits, or 5-fold cross-validation | Colab-days | Replaces the single run |
| 7 | Replace BLEU/BERTScore headlines with a validated LLM judge, or convert free-text questions to closed fields | Days | Fixes the weakest metrics |
| 8 | Resolve the "before training" scoring discrepancy and the 257/262 count; state the AIDER version and how normal images were subsampled | Hours | Internal consistency |
| 9 | Confirm AIDER's licence terms before releasing derived data (the two research notes disagree: non-commercial academic use versus CC BY 4.0) | Hours | Release hygiene |
| A | Controlled LoRA-under-quantization study (pipelines A to D, per-module ablation, gain retention) | Weeks, feasible on a T4 | Main new contribution; gap in the literature |
| B | Measured on-device results on a named board with the full protocol | Needs hardware (about one Jetson Orin Nano) | Earns the word "edge" |
| C | Cross-dataset and robustness tests | Weeks | Evidence beyond one dataset |
| D | One modern small-VLM comparison; compounding ToMe with quantization | Weeks | Answers "why Moondream2" |

For item C, the candidate tests are:

- **AIDERv2's official test split**, after checking for image overlap with AIDER v1, which the researchers could not confirm.
- **The 300-image multi-label set from DiRecNetV2.**
- **FloodNet-VQA questions that overlap ours.**
- **The held-out traffic-accident class**, as an "unknown disaster" probe.
- **Hard negatives**, such as bonfires and lakes, following the QCRI benchmark.
- **Resolution and JPEG-quality sweeps.** One 2026 preprint finds resampling hurts VLMs more than noise (search summary) ([arXiv 2603.06148](https://arxiv.org/html/2603.06148)).
- **Paraphrased questions.** DisasterM3 reports that small models are prompt-sensitive, and we train on five fixed phrasings.

Two caveats temper the plan. First, the comparison numbers we most need for a FloodNet-VQA table (ZeShot-VQA, ThiFAN-VQA, TinyVQA, DisasterVL) were not retrieved. Only abstracts were read, so someone must open those PDFs. Second, many institutional attributions and venues in the research notes are recalled, not re-verified. This affects GeoChat, EarthDial, LoftQ, QA-LoRA and several token-pruning papers, and each needs a check on its arXiv page before it enters our references.

## Conclusion

The project's centre of gravity should move. As a dataset-and-accuracy paper it is outflanked: larger, human-verified benchmarks exist, a 2B edge model has been announced for the same drone setting, and a classifier three orders of magnitude smaller ties us on our best number. As a compression-under-domain-fine-tuning paper it has few rivals. The intersection of LoRA, quantization and token merging on a 2B VLM for a small-object task appears unoccupied, and the team already holds all three ingredients.

The audit and the compression study also reinforce each other. A human-verified, de-duplicated, properly powered validation set is what lets a claim of "no detectable loss larger than X points at 4-bit" mean something. A negative result is publishable on the same footing: finding that the adapter's gains do not survive, or that human-presence recall is the first casualty, would be a finding the literature predicts for small models but has not measured. The one decision that cannot be deferred is hardware. A single Jetson-class board turns the title's "edge" from an aspiration into a measurement. Without one, the title should change.
