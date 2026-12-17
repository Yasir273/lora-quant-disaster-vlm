# Running the 16-bit vs 8-bit vs 4-bit experiment

This folder tests one question: when our fine-tuned Moondream2 model is
compressed from 16-bit to 8-bit or 4-bit weights, how much of the accuracy gained by
fine-tuning does it keep, and how do memory and speed change?

You run three commands on a Google Colab T4 GPU and send back one folder. No
training is involved for Moondream2. Nothing here can run on a laptop without
an NVIDIA GPU, except the scoring script in step 4.

The same experiment can also be run for FastVLM-0.5B, which needs a training
step first. That is described near the end, under "The same experiment for
FastVLM". Do the Moondream2 part first.

## What gets run

Five versions of the model answer the same five questions for the same 257
validation images:

| Run name | What it is | Why we need it |
| --- | --- | --- |
| `fp16_none` | 16-bit base model, no fine-tuning | Lower anchor |
| `fp16_lora` | 16-bit fine-tuned model | The baseline everything is compared with |
| `int8_none` | 8-bit base model | Control: shows what 8-bit costs by itself |
| `int8_lora` | 8-bit base with our adapter attached, not merged | Pipeline A, the main result |
| `int8_merged` | Adapter merged into the weights first, then 8-bit | Pipeline B |

"Adapter" means the LoRA weights from fine-tuning. "8-bit" is done with the
bitsandbytes library. In every 8-bit run the image encoder stays at 16-bit and
only the language part is compressed.

## Before you start

You need a Google account for Colab and access to this repository. Everything
else is included: the scripts are in `quant/` and the images and labels are in
`Disaster_VQA/`. The model and the adapter download by themselves from Hugging
Face; no login or token is needed.

## Step 1: set up Colab

1. Open a new notebook at colab.research.google.com.
2. Menu **Runtime**, then **Change runtime type**, choose **T4 GPU**, save.
3. Get the repository into Colab:

```bash
!git clone https://github.com/Yasir273/lora-quant-disaster-vlm.git project
%cd project
```

If the repository is private, GitHub will refuse this. In that case download
it from the GitHub page with **Code**, then **Download ZIP**, upload the zip
with the folder icon on the left, and run:

```bash
!unzip -q -o lora-quant-disaster-vlm-main.zip
%cd lora-quant-disaster-vlm-main
```

4. Check that you are in the right place:

```bash
!ls quant Disaster_VQA
```

You should see the `.py` files, and under `Disaster_VQA`:
`Disaster_VQA_train  Disaster_VQA_val  train.json  val.json`. Every command
below is run from this folder.

5. Install the pinned libraries:

```bash
!pip -q install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
!pip -q install transformers==4.36.2 peft==0.7.1 bitsandbytes==0.45.5 accelerate einops opencv-python-headless nltk
```

If the first line fails on your Colab image, skip it and keep Colab's own
torch. Do not change the `transformers` version: this model revision stops
working with `transformers` 4.50 or newer.

After installing, use **Runtime**, then **Restart session**, so the new
versions are the ones loaded.

## Step 2: smoke test (about 20 images)

```bash
!python quant/smoke_test.py --precision fp16
!python quant/smoke_test.py --precision int8
```

Each command prints the model's five answers next to the expected answers for
20 images, then a summary like this:

```
=== smoke test summary ===
  precision=int8 adapter=lora images=20 failures=0 ...
  exact match incident_class   19/20
```

It worked if both commands end with `failures=0` and the 8-bit match counts
are close to the 16-bit ones. If loading fails, the script prints
`MODEL LOADING FAILED` and a traceback. Stop there and send the whole
traceback back; do not go on to step 3.

Note the `s/image` figure in each summary. Multiply it by 257 to estimate how
long each full run in step 3 will take. Expect 8-bit to be slower than 16-bit.
That is normal for this library and is one of the things we are measuring.

## Step 3: the five full runs

```bash
!python quant/predict.py --all
```

This runs the five versions one after another and prints progress every 10
images with the time left. The `int8_merged` run first builds a merged copy of
the model in a folder called `merged_fp16` (about 3.7 GB, built once).

Colab sessions sometimes disconnect. To protect against losing work, save the
results to Google Drive instead:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
!python quant/predict.py --all --out_dir /content/drive/MyDrive/quant_results
```

If the session dies, reconnect, repeat steps 1.3 and 1.5, and run the same
`predict.py` command again. Finished runs are skipped and an interrupted run
continues from the image where it stopped.

It worked if the last line is
`All five runs finished. Next: python quant/evaluate_plus.py`
and the output folder holds five `preds_*.json` and five `meta_*.json` files.

To run a single version, for example after a failure:

```bash
!python quant/predict.py --precision int8 --adapter lora
```

## Step 4: score the runs

```bash
!python quant/evaluate_plus.py
```

Add `--results_dir /content/drive/MyDrive/quant_results` if you saved to Drive.

This prints six tables and writes `summary.md` and `summary.json` into the
results folder. It needs no GPU and takes a few seconds.

How to read the tables:

- **Table 1, accuracy.** Share of exactly correct answers for incident class,
  damage level and human presence, with a 95% interval. On the 16-bit
  fine-tuned row you should see about 95.7, 88.3 and 73.9. Those are the
  numbers from the original fine-tuning run, so a match means the setup is right.
- **Table 2, gain retention.** The main result. 100 means the 8-bit run keeps
  all of the improvement that fine-tuning gave; lower means some was lost.
- **Table 3, paired comparison.** For each 8-bit run, how many images it got
  wrong that the baseline got right ("lost") and the reverse ("gained"). A
  p value below 0.05 means the difference is unlikely to be chance.
- **Table 4, human presence.** Precision and recall for each answer. Recall on
  `visible` matters most, because a missed person is the costly error.
- **Table 5, free-text fields.** The two text metrics from the original run.
- **Table 6, memory and speed.** Measured on the Colab GPU. These are not
  edge-device numbers and must not be reported as such.

## Step 5: send back

Zip and download the results folder:

```bash
!zip -q -r quant_results.zip results
```

Use the Drive folder path instead of `results` if you saved there. Do not
include `merged_fp16`; it is large and can be rebuilt.

Send `quant_results.zip`, plus the printed output of the two smoke tests.

## Optional extras

**Check that merging did not change the model.** A merged 16-bit model should
answer almost exactly like the un-merged one. This run is not part of `--all`:

```bash
!python quant/predict.py --precision fp16 --adapter merged
```

After scoring, the `16-bit merged` row should be very close to the baseline
row. If it is far off, the merged checkpoint is wrong and `int8_merged` cannot
be trusted.

**Compress the image encoder too.** By default it stays at 16-bit. To test
compressing it as well:

```bash
!python quant/predict.py --precision int8 --adapter lora --quantize_vision
```

The run is saved as `int8_lora_qvis` and appears as an extra row in step 4.

**Score against corrected labels.** The expected answers were written by
GPT-5.1. The human label check we did is scored by `score_human_labels.py`
(results in `results_human/`). To score against any other corrected labels,
put them in a JSON file with the same layout as `val.json` (only changed
images are needed) and run:

```bash
!python quant/evaluate_plus.py --labels verified_val.json
```

Layout of that file:

```json
{
  "flood/flood_image0214.jpg": {"incident_class": "flood", "damage_level": "high", "human_presence": "none"}
}
```

**Look for duplicate images across the split.** Runs on any computer:

```bash
python quant/check_data.py
```

This has already been run once. It flagged 4 of the 257 validation images as
near-identical to a training image, all in the `normal` class.

## The same experiment for FastVLM

Everything above is for Moondream2. The same five runs can be done for Apple's
FastVLM-0.5B, with one extra step first: FastVLM has no fine-tuned adapter for
this dataset, so you train one.

FastVLM needs newer libraries than Moondream2 and the two cannot share a
session. Start a **new Colab notebook** for this part.

### F1: set up

Repeat steps 1.1 to 1.4 above (GPU runtime, get the repository, check the
folders). Then install these versions instead of the ones in step 1.5:

```bash
!pip -q install transformers==4.57.1 peft bitsandbytes==0.49.0 accelerate==1.12.0 timm==1.0.22 einops opencv-python-headless nltk
```

Keep Colab's own torch. Then **Runtime**, **Restart session**.

### F2: train the adapter

Try 50 images first to see that training runs and how fast it is:

```bash
!python quant/train_fastvlm_lora.py --max_images 50 --out_dir checkpoints/trial
```

It prints the loss, the speed and the time left every 200 examples, and at the
end the model's answers for three validation images. The loss should fall
during the run. Then train on everything:

```bash
!python quant/train_fastvlm_lora.py
```

This makes one pass over 2,321 images times five questions, 11,605 examples.
The adapter is saved to `checkpoints/fastvlm-lora`. An interrupted training
run cannot be continued, so for safety write it to Google Drive with
`--out_dir /content/drive/MyDrive/fastvlm-lora` and pass the same path as
`--adapter_path` to the commands below.

### F3: smoke test, full runs, scoring

```bash
!python quant/smoke_test.py --model fastvlm --precision fp16
!python quant/smoke_test.py --model fastvlm --precision int8
!python quant/predict.py --model fastvlm --all
!python quant/evaluate_plus.py --results_dir results_fastvlm
```

These behave like steps 2 to 4 above. Results go to `results_fastvlm`, so they
never mix with the Moondream2 results. Send back `results_fastvlm`, the
`checkpoints/fastvlm-lora` folder and the printed output of training.

### What is different from the Moondream2 runs

- **The adapter is ours and new.** It uses LoRA rank 16 on the language model
  only, trained for one pass. The Moondream2 adapter has rank 64 and also
  covers the image encoder. Compare 16-bit with 8-bit within each model; do
  not read differences between the two models as caused by the model alone.
- **These settings are a first guess, not tuned.** If the trained model's
  answers are poor, try `--epochs 2` before changing anything else.
- **This code has been run.** FastVLM was trained and scored on the laptop GPU
  with Docker (`docker/Dockerfile.fastvlm`); the results are in
  `results_fastvlm/`.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `A CUDA GPU is required` | The runtime is not on GPU. Redo step 1.2. |
| `MODEL LOADING FAILED` with a traceback | Send the full traceback. Check that `pip show transformers` says 4.36.2. |
| `CUDA out of memory` | Use **Runtime**, then **Restart session**, and rerun. Only one run fits on the GPU at a time. |
| Session disconnected mid-run | Rerun the same `predict.py` command. It continues where it stopped. |
| Error while loading from `merged_fp16` | Delete the folder with `!rm -rf merged_fp16`, rerun, and send the traceback if it repeats. |
| `has N predictions but val.json has 257 images` | That run was made with `--limit`. Rerun it without `--limit` and add `--overwrite`. |
| Colab runs out of system RAM while loading | Add `--skip_size` to the `predict.py` command. It skips one optional size measurement. |

## Settings that must not change

These match the original fine-tuning work. Changing any of them makes the
results incomparable with the original run.

| Item | Value |
| --- | --- |
| Base model | `vikhyatk/moondream2`, revision `2024-04-02` |
| Adapter | `yasir273/moondream-ft-disaster-VQA` (LoRA rank 64, on the text model and the image encoder) |
| Questions | The five questions in `common.py`, in that order |
| Decoding | The model's defaults: greedy, up to 512 new tokens |
| Libraries | `transformers==4.36.2`, `peft==0.7.1`, `bitsandbytes==0.45.5`, `torch==2.6.0` |

## What this does not cover

- **Retraining an adapter on the 8-bit model.** Both adapters are trained on
  the uncompressed model only.
- **4-bit on Colab.** We ran the 4-bit NF4 runs on the laptop with Docker
  (`docker/README.md`, "Extra runs"); they are not part of the Colab steps.
- **Real edge hardware.** Everything here was measured on a laptop GPU, not on edge hardware.

## Files in this folder

| File | Purpose |
| --- | --- |
| `common.py` | Moondream2 loading, plus the questions and data helpers both models share |
| `fastvlm.py` | FastVLM loading and inference, same interface as `common.py` |
| `train_fastvlm_lora.py` | Step F2: trains the FastVLM adapter |
| `smoke_test.py` | Step 2: quick check on 20 images |
| `predict.py` | Step 3: full runs, answers, timing and memory |
| `evaluate_plus.py` | Step 4: scoring and tables |
| `check_data.py` | Optional: near-duplicate search between train and validation images |
