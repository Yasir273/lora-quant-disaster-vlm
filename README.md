# Disaster assessment with a small vision-language model

This project teaches a small vision-language model, Moondream2, to answer five
questions about an aerial disaster photo: what the incident is, how bad the
damage is, what is damaged, whether people are visible, and a short
description. It then tests whether the fine-tuned model can be compressed from
16-bit to 8-bit weights without losing what fine-tuning gained.

It is a course project for CS-878 Deep Learning (NUST SEECS, Fall 2026) by:

| Student Name | Registration Number |
| --- | --- |
| Muhammad Yasir | 493399 |
| Rabia Luqman | 582753 |
| Muhammad Nabeel | 539428 |

## What you can run, and where

| You want to | Needs | Go to |
| --- | --- | --- |
| Run the 16-bit vs 8-bit experiment on Moondream2 | Colab T4 GPU | [quant/README.md](quant/README.md) |
| Fine-tune FastVLM and run the same experiment on it | Colab T4 GPU, separate session | [quant/README.md](quant/README.md), section "The same experiment for FastVLM" |
| Score saved predictions | Any computer, Python only | Step 4 below |
| Fine-tune the model again | GPU with 16 GB, Hugging Face account | Step 3 below |
| Rebuild the labels from raw images | OpenAI API key, raw AIDER images | Steps 1 and 2 below |

Most people only need the first row. The dataset, the labels and the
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
| `quant/` | Step 5: the 16-bit vs 8-bit experiment, with its own README |
| `results/` | Outputs of the scripts in `quant/` |
| `exploring_moondream.ipynb` | Early tests of Moondream2 on a few images |
| `fastVLM.ipynb`, `finetuning_FastVLM.ipynb` | Trials with Apple's FastVLM as an alternative model |
| `model_pruning_toME/` | Trials with pruning attention heads and weights in the image encoder |
| `eda_disasterM3.ipynb` | A look at the DisasterM3 dataset as a possible second data source |
| `reports/`, `research_notes/` | The literature review and the research notes behind it |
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
`HarisAli-007/moondream-ft-disaster-VQA`, and step 5 downloads it by itself.

### Step 4: score the saved predictions (any computer)

```bash
python quant/evaluate_plus.py --results_dir results --extra fp16_lora=after_training.json --extra fp16_none=before_training.json
```

This needs no GPU and no extra packages. It prints accuracy tables and writes
`results/summary.md`. For the fine-tuned model you should see 95.7% on
incident class, 88.3% on damage level and 73.9% on human presence, which are
the numbers from the original fine-tuning run.

### Step 5: the 16-bit vs 8-bit experiment (Colab GPU)

Follow [quant/README.md](quant/README.md). In short:

```bash
python quant/smoke_test.py --precision fp16
python quant/smoke_test.py --precision int8
python quant/predict.py --all
python quant/evaluate_plus.py
```

The last command writes `results/summary.md` with accuracy, gain retention,
memory and speed for five versions of the model.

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

## What we know so far

- **Fine-tuning helps a lot on short answers.** Scored with
  `quant/evaluate_plus.py` on the 257 validation images, the fine-tuned model
  reaches 95.7% on incident class, 88.3% on damage level and 73.9% on human
  presence.
- **Human presence is the weak spot.** Only 18 validation images are labelled
  "visible". The fine-tuned model finds 17 of them but also answers "visible"
  for 31 others. Always answering "uncertain" would score 47.1%.
- **Few duplicates across the split.** `quant/check_data.py` flags 4 of the
  257 validation images as near-identical to a training image.
- **The 8-bit results do not exist yet.** The GPU scripts in `quant/` have not
  been run, for either model. The FastVLM adapter has not been trained.

## Things to be careful about

- **The labels were written by a language model and have not been checked by
  people.** Scores measure agreement with those labels.
- **Which model wrote the labels is unclear.** The label file is named `GPT4`,
  but the labeling notebook as saved calls `gpt-5.1`. Confirm this before
  stating it in a report.
- **AIDER has usage terms.** Its Zenodo page lists CC BY 4.0 and its GitHub
  page says non-commercial academic use. `Disaster_VQA/` is derived from it,
  so keep this repository private unless the authors agree otherwise, and cite
  the two AIDER papers listed on the Zenodo page.
- **Nothing here is measured on an edge device.** All timings come from cloud
  GPUs.
