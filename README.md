# Disaster assessment with a small vision-language model

This project teaches a small vision-language model, Moondream2, to answer five
questions about an aerial disaster photo: what the incident is, how bad the
damage is, what is damaged, whether people are visible, and a short
description. Only the three questions with fixed answers are scored for
accuracy: incident type, damage level and human presence. The two free-text
answers (damaged objects and the description) are still asked, and they count
in the timing, but they are not part of any accuracy result. It then tests whether the fine-tuned model can be compressed from
16-bit to 8-bit and 4-bit weights without losing what fine-tuning gained.
All experiment runs were done on a laptop GPU with Docker; see
[Hardware and setup](#hardware-and-setup) and [Results](#results-on-the-laptop-gpu).

It is a course project for CS-878 Deep Learning (NUST SEECS, Fall 2026) by:

| Student Name | Registration Number |
| --- | --- |
| Muhammad Yasir | 493399 |
| Rabia Luqman | 582753 |
| Muhammad Nabeel | 539428 |

## What you can run, and where

| You want to | Needs | Go to |
| --- | --- | --- |
| Run the 16-bit vs 8-bit vs 4-bit experiment on Moondream2 (what we did) | NVIDIA GPU with 8 GB, Docker | [docker/README.md](docker/README.md) |
| Read our results with charts | A browser | `notebooks/quantization_results.html` |
| Try the model on new images, or run the class demo | NVIDIA GPU, Docker | `quant/predict_images.py`, `notebooks/live_demo.ipynb`, `notebooks/demo02.ipynb` |
| Run the same experiment on Colab instead | Colab T4 GPU | [quant/README.md](quant/README.md) |
| Fine-tune FastVLM and run the same experiment on it | Colab T4 GPU, separate session | [quant/README.md](quant/README.md), section "The same experiment for FastVLM" |
| Score saved predictions | Any computer, Python only | Step 4 below |
| Fine-tune the model again | GPU with 16 GB, Hugging Face account | Step 3 below |
| Rebuild the labels from raw images | OpenAI API key, raw AIDER images | Steps 1 and 2 below |

Most people only need the first two rows. The dataset, the labels and the
fine-tuned weights already exist, so steps 1 to 3 are for reproducing the
project from scratch.

## What is in this repository

| Path | What it is |
| --- | --- |
| `Disaster_VQA/` | The dataset: 2,321 training and 257 validation images in four classes, with `train.json` and `val.json` holding the five answers per image |
| `AIDER_VQA_results_GPT4.json` | The raw labels for all 2,578 images, before the split |
| `data_labeling_with_gpt.ipynb` | Step 1: asks an OpenAI vision model the five questions for every image |
| `sample_train_val_set.py` | Step 2: splits images and labels into training and validation sets |
| `fine-tune-moondream-disastervqa.ipynb` | Step 3: fine-tunes Moondream2 on the dataset |
| `before_training.json`, `after_training.json` | The model's answers on the 257 validation images before and after fine-tuning |
| `quant/` | Step 5: the 16-bit vs 8-bit vs 4-bit experiment, with its own README. Also `cpu_timing.py` (CPU-only timing) and `predict_images.py` (any folder of images at 16, 8 and 4 bit) |
| `docker/` | The Dockerfile and step-by-step commands we used to run everything on the laptop GPU |
| `results/` | Our laptop results: predictions (`preds_*.json`), run details with memory and timing (`meta_*.json`), CPU timing (`cpu_*.json`) and the scored tables (`summary.md`, `summary.json`) |
| `human_labels/` | Hand labels for the three scored questions of all 257 validation images by one group member (`human_labels_val.json`), and the raw Label Studio export they came from |
| `results_human/` | The human label check: agreement of the GPT-5.1 labels with the human labels (Cohen's kappa), and every run scored against both, with paired tests (`summary.md`, `summary.json`, chart). Made by `quant/score_human_labels.py` and `quant/plot_human_labels.py` |
| `results_compare/` | FastVLM against Moondream2 on the same images, image by image with McNemar's test (made by `quant/compare_models.py`) |
| `results_ood/` | Images outside the split: the 16-bit fine-tuned Moondream2's answers on 300 unseen `normal` and all 485 `traffic_incident` AIDER images, and the script that picked them (`make_sample.py`) |
| `gguf_cpu_check/` | The llama.cpp GGUF 4-bit CPU side check: scripts, logs and answers on 20 images (no model files), with its own README |
| `notebooks/quantization_results.ipynb` and `.html` | The full results write-up with charts, error analysis and conclusions |
| `notebooks/live_demo.ipynb` | Class demo: runs new images through Moondream2 (16 bit, merge then 8 and 4 bit) and FastVLM (16 bit, merge then 4 bit) side by side, then redraws the final project charts from the saved results |
| `notebooks/demo02.ipynb` | Live demo 02, saved with the outputs of our run on the laptop GPU (18 Dec 2026), so it can be read on GitHub without running anything. Six new disaster photos that are not in the dataset, answered by Moondream2 16 bit and FastVLM (16 bit, merge then 8 bit, merge then 4 bit). On these images FastVLM gave the same short answer as Moondream2 in 15 of 18 cases, its 8-bit and 4-bit versions matched its 16-bit answers in all 18, and FastVLM 4 bit ran 1.8x as fast as Moondream2 16 bit in 20% of the GPU memory. Built by `notebooks/.build_demo02.py` |
| `demo_images/` | The six images used in demo 02 and every version's answers on them, with timing and GPU memory (`predictions_*.json`) |
| `new_images/` | Six unseen aerial disaster photos from Wikimedia Commons and the model's answers on them (`predictions_*.json`) |
| `exploring_moondream.ipynb` | Early tests of Moondream2 on a few images |
| `fastVLM.ipynb`, `finetuning_FastVLM.ipynb` | Trials with Apple's FastVLM as an alternative model |
| `model_pruning_toME/` | Trials with pruning attention heads and weights in the image encoder |
| `eda_disasterM3.ipynb` | A look at the DisasterM3 dataset as a possible second data source |
| `reports/`, `research_notes/` | The project proposal (4 Oct 2026), the literature review, the final project report (full version, and a short IEEE two-column version with its LaTeX source in `reports/ieee-latex/`), and the research notes behind them |
| `Presentation/` | `Final/` holds the presentation we gave: the PowerPoint, the slides as a PDF, and one speech PDF per presenter. `Old drafts/` holds earlier versions |
| `pyproject.toml`, `uv.lock`, `.python-version` | The local Python environment (see below) |

## What is not in this repository

- **Raw AIDER images** (`AIDER/`, `AIDER_RESIZED/`, about 500 MB). They are
  public. Download `AIDER.zip` from https://zenodo.org/records/3888300 and
  unzip it into the project root. They are needed only for step 1.
- **Paper PDFs** used for the literature review. The review's reference list
  links to each one.
- **The DisasterM3 dataset** used by `eda_disasterM3.ipynb`.
- **API keys.** The notebooks contain the placeholders `YOUR_OPENAI_API_KEY`
  and `YOUR_HF_TOKEN`. Put your own key in before running, and never commit it.

## Two Python environments

The project uses two sets of library versions that cannot be mixed.

**Local environment, for steps 1, 2 and 4 and the exploratory notebooks.**
Defined in `pyproject.toml` (Python 3.13, recent `transformers`). With
[uv](https://docs.astral.sh/uv/) installed:

```bash
uv sync
```

**Pinned GPU environment, for step 3 and step 5.** The fine-tuned adapter was
made with an old Moondream2 revision that stops working with newer libraries.
Install these in Colab or Kaggle, not locally:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.36.2 peft==0.7.1 bitsandbytes==0.45.5 accelerate einops opencv-python-headless nltk
```

## The complete process

### Step 1: label the images (optional, costs money)

`data_labeling_with_gpt.ipynb` sends every image in `AIDER/` to an OpenAI
vision model with the five questions and saves the answers to
`image_analysis_results.json`. The saved result of our run is
`AIDER_VQA_results_GPT4.json`.

To rerun it: download the raw images, replace `YOUR_OPENAI_API_KEY`, and run
all cells. It makes one paid API call per image.

It labels four classes (flood, fire, collapsed building, normal). All images
of the three disaster classes are used, and 1,020 of the 4,390 normal images.
The traffic incident class is left out.

### Step 2: split into training and validation (do not rerun)

```bash
python sample_train_val_set.py
```

This puts 10% of each class into validation. The split is random and has no
fixed seed, so running it again produces a different split and makes results
incomparable with everything saved here. The split in `Disaster_VQA/` is the
one all results use.

The script writes `Disaster_VQA_train/` and `Disaster_VQA_val/` at the project
root and then expects them inside `Disaster_VQA/`, so the folders have to be
moved by hand between its two halves.

### Step 3: fine-tune Moondream2 (optional)

`fine-tune-moondream-disastervqa.ipynb` trains the model on
`Disaster_VQA/train.json` for 2 epochs (batch size 4, learning rate 1e-5) and
records its answers before and after training.

Run it on a Kaggle or Colab GPU with the pinned environment. Replace
`YOUR_HF_TOKEN`, and either sign in to Weights and Biases or set
`USE_WANDB = False`.

The copy in this repository is an earlier version that updates the whole
model. The version that produced the published weights uses LoRA and came
with the provided starter material. You do not need to train at all:
the fine-tuned LoRA adapter is public on Hugging Face as
`yasir273/moondream-ft-disaster-VQA`, and step 5 downloads it by itself.

### Step 4: score the saved predictions (any computer)

```bash
python quant/evaluate_plus.py --results_dir results --extra fp16_lora=after_training.json --extra fp16_none=before_training.json
```

This needs no GPU and no extra packages. It prints accuracy tables and writes
`results/summary.md`. For the fine-tuned model you should see 95.7% on
incident class, 88.3% on damage level and 73.9% on human presence, which are
the numbers from the original fine-tuning run.

### Step 5: the 16-bit vs 8-bit vs 4-bit experiment (GPU)

We ran this on a laptop GPU with Docker: follow [docker/README.md](docker/README.md).
On Colab, follow [quant/README.md](quant/README.md). In short:

```bash
python quant/smoke_test.py --precision fp16
python quant/smoke_test.py --precision int8
python quant/predict.py --all
python quant/evaluate_plus.py
```

The last command writes `results/summary.md` with accuracy, gain retention,
memory and speed for every version of the model, and a class-only rule
baseline that needs no model.

The same experiment for FastVLM-0.5B needs its own Colab session with newer
libraries and one training step first:

```bash
python quant/train_fastvlm_lora.py
python quant/predict.py --model fastvlm --all
python quant/evaluate_plus.py --results_dir results_fastvlm
```

## The other notebooks

These are side experiments. None is needed for steps 1 to 5.

- `exploring_moondream.ipynb` loads a newer Moondream2 revision and tries
  captioning, detection and question answering on single images. Uses the
  local environment and the raw AIDER images.
- `fastVLM.ipynb` and `finetuning_FastVLM.ipynb` load Apple's FastVLM-0.5B and
  start adapting the fine-tuning code to it. The second notebook is
  unfinished and still contains cells from the tutorial it was copied from.
  The working FastVLM fine-tuning code is `quant/train_fastvlm_lora.py`.
- `model_pruning_toME/model_pruning.ipynb` removes attention heads and small
  weights from the image encoder and checks the answer on one image. Despite
  the folder name it does not implement token merging.
- `eda_disasterM3.ipynb` sorts DisasterM3 images by disaster type. It needs
  that dataset downloaded separately.

## Hardware and setup

Every result in `results/` and in the results notebook was produced on one
laptop:

| | |
| --- | --- |
| GPU | NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU, 8 GB |
| CPU | Intel Core Ultra 7 255H, 16 threads (used for the CPU-only timing) |
| How it ran | Docker on Windows with GPU access (`docker run --gpus all`), image built from `docker/Dockerfile` |
| Software in the container | Python 3.10.12, PyTorch 2.7.0 with CUDA 12.8, transformers 4.36.2, peft 0.7.1, bitsandbytes 0.45.5, accelerate 1.6.0 |
| Model | `vikhyatk/moondream2` at the pinned revision, with the LoRA adapter `yasir273/moondream-ft-disaster-VQA` |
| Data | the 257 validation images in `Disaster_VQA/val.json`, five questions each, batch size 1 |

PyTorch is 2.7.0 instead of the pinned 2.6.0 because 2.6.0 does not support
Blackwell GPUs. All other versions are the pinned ones. Each run's exact
versions and GPU name are saved in its `results/meta_*.json`.

## Results on the laptop GPU

Accuracy is strict match on the 257 validation images. Time is the median for
all five questions of one image. Full tables, confidence intervals and
significance tests are in `results/summary.md` and the results notebook.

| Run | Incident class % | Damage level % | Human presence % | Weights GB | Peak GPU memory GB | Seconds per image |
| --- | --- | --- | --- | --- | --- | --- |
| 16-bit base, no fine-tuning | 0.0 | 53.7 | 33.5 | 3.55 | 4.17 | 6.0 |
| 16-bit fine-tuned (baseline) | 96.1 | 88.3 | 75.1 | 3.69 | 4.31 | 3.7 |
| 8-bit base (control) | 0.0 | 53.3 | 33.1 | 2.40 | 3.01 | 9.1 |
| 8-bit, adapter kept separate | 96.1 | 88.3 | 74.3 | 2.63 | 3.25 | 9.8 |
| merge adapter, then 8-bit | 95.7 | 88.3 | 74.3 | 2.40 | 3.02 | 5.9 |
| 4-bit NF4, adapter kept separate | 96.1 | 87.9 | 74.3 | 2.06 | 2.75 | 4.5 |
| merge adapter, then 4-bit NF4 | 96.1 | 87.5 | 73.5 | 1.82 | 2.51 | 3.1 |

CPU only (Intel Core Ultra 7 255H, 16 threads, 20 images, merged model):

| Run | Seconds per image | Peak RAM GB | Same answer as GPU 16-bit (incident / damage / human) |
| --- | --- | --- | --- |
| 32-bit | 131.9 | 11.3 | 20/20, 20/20, 20/20 |
| PyTorch dynamic 8-bit | 120.5 | 15.0 | 20/20, 18/20, 13/20 |
| llama.cpp GGUF 4-bit (Q4_K_M), 8 threads | 7.5 | 2.7 (one image) | 20/20, 20/20, 18/20 |

The last row is the side check in `gguf_cpu_check/`.

## What we know so far

- **Fine-tuning helps a lot on short answers.** Scored with
  `quant/evaluate_plus.py` on the 257 validation images, the fine-tuned model
  reaches 95.7% on incident class, 88.3% on damage level and 73.9% on human
  presence.
- **Human presence is the weak spot.** Only 18 validation images are labelled
  "visible". The fine-tuned model finds 17 of them but also answers "visible"
  for 31 others. Always answering "uncertain" would score 47.1%.
- **Damage level is predictable from the incident class alone.** A rule with
  no model, which answers the most common training damage level for the
  image's incident class, scores 91.4%, slightly above the fine-tuned model's
  88.3% (not significant, p = 0.23). So the damage score does not show that
  the model grades damage. On human presence the model clearly beats the same
  kind of rule (75.1% against 58.8%, p < 0.001). See section 7 of
  `results/summary.md` and section 13 of the results notebook.
- **Few duplicates across the split.** `quant/check_data.py` flags 4 of the
  257 validation images as near-identical to a training image.
- **8-bit and 4-bit keep almost all of the fine-tuning gain.** Every 8-bit and
  4-bit fine-tuned run stays within 1.6 points of the 16-bit baseline, and no
  difference is statistically significant (exact McNemar test, all p >= 0.57).
- **Merging the adapter before compressing is what makes it fast.** Keeping
  the adapter separate on an 8-bit model is the slowest setup (9.8 s per
  image). Merging first and then compressing to 4-bit gives the best trade-off:
  half the memory of 16-bit and slightly faster (3.1 s against 3.7 s).
- **4-bit is noisier on human presence.** It changes 11% of those answers
  against 3 to 5% for 8-bit, though accuracy barely moves.
- **A CPU is not enough.** On the laptop CPU one image takes about 2 minutes,
  about 36 times slower than the GPU, so a GPU or accelerator is needed.
- **FastVLM confirms the result.** FastVLM-0.5B was fine-tuned with
  `quant/train_fastvlm_lora.py` (Docker image from `docker/Dockerfile.fastvlm`)
  and scored at 16, 8 and 4 bit; results are in `results_fastvlm/`. As with
  Moondream2, merging the adapter and then compressing to 4-bit is its fastest
  and smallest setup (2.55 s per image, 0.87 GB peak GPU memory) with no
  significant accuracy change. Details are in the final report in `reports/`.

## Things to be careful about

- **The labels were written by a language model.** Scores measure agreement
  with those labels. One group member labelled the three scored questions of
  all 257 validation images by hand (`human_labels/`, `results_human/`).
  GPT-5.1 and the person agree almost fully on incident type (kappa 0.93),
  less on damage level (0.59) and little on the three-way human presence
  answer (0.15), mostly because GPT-5.1 says "uncertain" where the person
  says "none".
- **The labels were written by GPT-5.1.** The labeling notebook calls
  `gpt-5.1`; the label file is still named `..._GPT4.json` from an earlier
  version.
- **AIDER has usage terms.** Its Zenodo page lists CC BY 4.0 and its GitHub
  page says non-commercial academic use. `Disaster_VQA/` is derived from it,
  so keep this repository private unless the authors agree otherwise, and cite
  the two AIDER papers listed on the Zenodo page.
- **Nothing here is measured on an edge device.** All timings come from a
  laptop GPU (RTX PRO 1000, 8 GB) and the laptop's CPU.
