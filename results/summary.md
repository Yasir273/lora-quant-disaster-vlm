# Quantization results: 16-bit vs 8-bit

Validation images: 257. Labels: GPT-5.1 labels from val.json. Baseline for comparisons: `fp16_lora`. Lower anchor: `fp16_none`.

Model: vikhyatk/moondream2.

## 1. Accuracy (strict match, % with 95% Wilson interval)

| Run | Incident class | Damage level | Human presence | Incident, lenient | Incident vs AIDER folder |
| --- | --- | --- | --- | --- | --- |
| 16-bit base | 0.0 (0.0 to 1.5) | 53.7 (47.6 to 59.7) | 33.5 (28.0 to 39.4) | 68.5 | 0.0 |
| 16-bit fine-tuned (baseline) | 96.1 (93.0 to 97.9) | 88.3 (83.8 to 91.7) | 75.1 (69.5 to 80.0) | 77.0 | 99.2 |
| 8-bit base (control) | 0.0 (0.0 to 1.5) | 53.3 (47.2 to 59.3) | 33.1 (27.6 to 39.0) | 69.3 | 0.0 |
| 8-bit, adapter un-merged (A) | 96.1 (93.0 to 97.9) | 88.3 (83.8 to 91.7) | 74.3 (68.6 to 79.3) | 77.0 | 99.2 |
| merge, then 8-bit (B) | 95.7 (92.5 to 97.6) | 88.3 (83.8 to 91.7) | 74.3 (68.6 to 79.3) | 76.7 | 98.8 |
| 4-bit NF4, adapter un-merged | 96.1 (93.0 to 97.9) | 87.9 (83.4 to 91.4) | 74.3 (68.6 to 79.3) | 77.0 | 99.2 |
| merge, then 4-bit NF4 | 96.1 (93.0 to 97.9) | 87.5 (83.0 to 91.0) | 73.5 (67.8 to 78.6) | 77.0 | 99.2 |

## 2. Gain retention (% of the fine-tuning gain that is kept)

100 means the run keeps the whole gain of the 16-bit fine-tuned model over the 16-bit base. For incident class the base anchor is its lenient score.

| Run | Incident class | Damage level | Human presence |
| --- | --- | --- | --- |
| 16-bit fine-tuned (baseline) | 100.0 | 100.0 | 100.0 |
| 8-bit base (control) | -247.9 | -1.1 | -0.9 |
| 8-bit, adapter un-merged (A) | 100.0 | 100.0 | 98.1 |
| merge, then 8-bit (B) | 98.6 | 100.0 | 98.1 |
| 4-bit NF4, adapter un-merged | 100.0 | 98.9 | 98.1 |
| merge, then 4-bit NF4 | 100.0 | 97.8 | 96.3 |

## 3. Paired comparison with `fp16_lora` (same images)

lost = baseline right and run wrong, gained = the opposite. p is the exact McNemar test. changed = share of images whose answer text differs from the baseline.

| Run | Field | Lost | Gained | p | Answers changed % |
| --- | --- | --- | --- | --- | --- |
| 16-bit base | incident_class | 247 | 0 | 0.000 | 100.0 |
| 16-bit base | damage_level | 92 | 3 | 0.000 | 43.2 |
| 16-bit base | human_presence | 124 | 17 | 0.000 | 66.1 |
| 8-bit base (control) | incident_class | 247 | 0 | 0.000 | 100.0 |
| 8-bit base (control) | damage_level | 93 | 3 | 0.000 | 43.6 |
| 8-bit base (control) | human_presence | 127 | 19 | 0.000 | 67.7 |
| 8-bit, adapter un-merged (A) | incident_class | 0 | 0 | 1.000 | 0.0 |
| 8-bit, adapter un-merged (A) | damage_level | 0 | 0 | 1.000 | 0.0 |
| 8-bit, adapter un-merged (A) | human_presence | 5 | 3 | 0.727 | 3.1 |
| merge, then 8-bit (B) | incident_class | 1 | 0 | 1.000 | 0.4 |
| merge, then 8-bit (B) | damage_level | 0 | 0 | 1.000 | 0.4 |
| merge, then 8-bit (B) | human_presence | 7 | 5 | 0.774 | 5.4 |
| 4-bit NF4, adapter un-merged | incident_class | 0 | 0 | 1.000 | 0.0 |
| 4-bit NF4, adapter un-merged | damage_level | 3 | 2 | 1.000 | 5.4 |
| 4-bit NF4, adapter un-merged | human_presence | 8 | 6 | 0.791 | 6.6 |
| merge, then 4-bit NF4 | incident_class | 0 | 0 | 1.000 | 0.0 |
| merge, then 4-bit NF4 | damage_level | 4 | 2 | 0.688 | 5.8 |
| merge, then 4-bit NF4 | human_presence | 16 | 12 | 0.572 | 11.3 |

## 4. Human presence in detail

Label mix: {'uncertain': 121, 'none': 118, 'visible': 18}. Always answering `uncertain` would score 47.1%.

| Run | Class | Support | Predicted | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 16-bit base | none | 118 | 0 | 0.0 | 0.0 | 0.0 |
| 16-bit base | uncertain | 121 | 182 | 47.3 | 71.1 | 56.8 |
| 16-bit base | visible | 18 | 0 | 0.0 | 0.0 | 0.0 |
| 16-bit base | macro F1 18.9, answers outside the label set: 75 | | | | | |
| 16-bit fine-tuned (baseline) | none | 118 | 101 | 88.1 | 75.4 | 81.3 |
| 16-bit fine-tuned (baseline) | uncertain | 121 | 108 | 80.6 | 71.9 | 76.0 |
| 16-bit fine-tuned (baseline) | visible | 18 | 48 | 35.4 | 94.4 | 51.5 |
| 16-bit fine-tuned (baseline) | macro F1 69.6, answers outside the label set: 0 | | | | | |
| 8-bit base (control) | none | 118 | 0 | 0.0 | 0.0 | 0.0 |
| 8-bit base (control) | uncertain | 121 | 184 | 46.2 | 70.2 | 55.7 |
| 8-bit base (control) | visible | 18 | 0 | 0.0 | 0.0 | 0.0 |
| 8-bit base (control) | macro F1 18.6, answers outside the label set: 73 | | | | | |
| 8-bit, adapter un-merged (A) | none | 118 | 94 | 89.4 | 71.2 | 79.2 |
| 8-bit, adapter un-merged (A) | uncertain | 121 | 116 | 77.6 | 74.4 | 75.9 |
| 8-bit, adapter un-merged (A) | visible | 18 | 47 | 36.2 | 94.4 | 52.3 |
| 8-bit, adapter un-merged (A) | macro F1 69.2, answers outside the label set: 0 | | | | | |
| merge, then 8-bit (B) | none | 118 | 93 | 89.2 | 70.3 | 78.7 |
| merge, then 8-bit (B) | uncertain | 121 | 120 | 75.8 | 75.2 | 75.5 |
| merge, then 8-bit (B) | visible | 18 | 44 | 38.6 | 94.4 | 54.8 |
| merge, then 8-bit (B) | macro F1 69.7, answers outside the label set: 0 | | | | | |
| 4-bit NF4, adapter un-merged | none | 118 | 99 | 86.9 | 72.9 | 79.3 |
| 4-bit NF4, adapter un-merged | uncertain | 121 | 112 | 78.6 | 72.7 | 75.5 |
| 4-bit NF4, adapter un-merged | visible | 18 | 46 | 37.0 | 94.4 | 53.1 |
| 4-bit NF4, adapter un-merged | macro F1 69.3, answers outside the label set: 0 | | | | | |
| merge, then 4-bit NF4 | none | 118 | 78 | 94.9 | 62.7 | 75.5 |
| merge, then 4-bit NF4 | uncertain | 121 | 133 | 72.9 | 80.2 | 76.4 |
| merge, then 4-bit NF4 | visible | 18 | 46 | 39.1 | 100.0 | 56.2 |
| merge, then 4-bit NF4 | macro F1 69.4, answers outside the label set: 0 | | | | | |

## 5. Free-text fields (original metrics)

| Run | Damaged objects found in description % | Scene analysis BLEU |
| --- | --- | --- |
| 16-bit base | 21.6 | 0.0171 |
| 16-bit fine-tuned (baseline) | 37.1 | 0.1042 |
| 8-bit base (control) | 22.2 | 0.0169 |
| 8-bit, adapter un-merged (A) | 38.3 | 0.1027 |
| merge, then 8-bit (B) | 38.3 | 0.1017 |
| 4-bit NF4, adapter un-merged | 38.8 | 0.0992 |
| merge, then 4-bit NF4 | 37.6 | 0.0980 |

## 6. Memory and speed (GPU, batch size 1)

GPU: NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU. Time is for the five questions of one image. These are not edge-device measurements.

| Run | Weights MB | GPU after load MB | GPU peak MB | Median s/image | p95 s/image | Tokens/s |
| --- | --- | --- | --- | --- | --- | --- |
| 16-bit base | 3548.9 | 3560.0 | 4172.3 | 6.021 | 8.965 | 28.34 |
| 16-bit fine-tuned (baseline) | 3690.8 | 3701.9 | 4314.2 | 3.659 | 4.243 | 30.32 |
| 8-bit base (control) | 2396.9 | 2409.2 | 3014.4 | 9.137 | 12.795 | 18.96 |
| 8-bit, adapter un-merged (A) | 2634.8 | 2648.2 | 3253.6 | 9.84 | 11.32 | 11.46 |
| merge, then 8-bit (B) | 2396.9 | 2418.2 | 3016.3 | 5.912 | 7.063 | 18.99 |
| 4-bit NF4, adapter un-merged | 2058.8 | 2144.6 | 2746.9 | 4.511 | 5.628 | 24.13 |
| merge, then 4-bit NF4 | 1820.9 | 1904.1 | 2506.9 | 3.136 | 3.888 | 35.85 |

## 7. Class-only rule baseline (no model)

Each image gets the most common training answer for its incident class. `label class` uses the labelled incident class (the best any class-only rule can do); `model class` uses the incident class the fine-tuned model answered. If the fine-tuned model is not above the rule, that question adds nothing beyond the incident class.

Rule learned from train.json: damage_level: collapsed building -> high, fire -> high, flood -> high, normal -> none, traffic incident -> medium; human_presence: collapsed building -> none, fire -> none, flood -> uncertain, normal -> none, traffic incident -> uncertain

| Rule | Field | Rule % (95% interval) | `fp16_lora` % | Model only right | Rule only right | p |
| --- | --- | --- | --- | --- | --- | --- |
| label class | damage_level | 91.4 (87.4 to 94.3) | 88.3 | 13 | 21 | 0.229 |
| label class | human_presence | 58.8 (52.7 to 64.6) | 75.1 | 71 | 29 | 0.000 |
| model class | damage_level | 90.7 (86.5 to 93.6) | 88.3 | 11 | 17 | 0.345 |
| model class | human_presence | 59.9 (53.8 to 65.7) | 75.1 | 68 | 29 | 0.000 |
