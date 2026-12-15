# Quantization results: 16-bit vs 8-bit

Validation images: 257. Labels: GPT-5.1 labels from val.json. Baseline for comparisons: `fp16_lora`. Lower anchor: `fp16_none`.

Model: apple/FastVLM-0.5B.

## 1. Accuracy (strict match, % with 95% Wilson interval)

| Run | Incident class | Damage level | Human presence | Incident, lenient | Incident vs AIDER folder |
| --- | --- | --- | --- | --- | --- |
| 16-bit base | 0.0 (0.0 to 1.5) | 0.0 (0.0 to 1.5) | 0.0 (0.0 to 1.5) | 80.5 | 0.0 |
| 16-bit fine-tuned (baseline) | 95.3 (92.0 to 97.3) | 89.5 (85.1 to 92.7) | 80.5 (75.3 to 84.9) | 76.3 | 98.4 |
| 8-bit, adapter un-merged (A) | 94.9 (91.5 to 97.0) | 89.5 (85.1 to 92.7) | 80.2 (74.9 to 84.6) | 75.9 | 98.1 |
| merge, then 8-bit (B) | 95.3 (92.0 to 97.3) | 89.5 (85.1 to 92.7) | 80.2 (74.9 to 84.6) | 76.3 | 98.4 |
| 4-bit NF4, adapter un-merged | 95.3 (92.0 to 97.3) | 89.9 (85.6 to 93.0) | 80.5 (75.3 to 84.9) | 76.3 | 98.4 |
| merge, then 4-bit NF4 | 94.9 (91.5 to 97.0) | 90.3 (86.0 to 93.3) | 78.6 (73.2 to 83.2) | 76.3 | 98.1 |

## 2. Gain retention (% of the fine-tuning gain that is kept)

100 means the run keeps the whole gain of the 16-bit fine-tuned model over the 16-bit base. For incident class the base anchor is its lenient score.

| Run | Incident class | Damage level | Human presence |
| --- | --- | --- | --- |
| 16-bit fine-tuned (baseline) | 100.0 | 100.0 | 100.0 |
| 8-bit, adapter un-merged (A) | 97.4 | 100.0 | 99.5 |
| merge, then 8-bit (B) | 100.0 | 100.0 | 99.5 |
| 4-bit NF4, adapter un-merged | 100.0 | 100.4 | 100.0 |
| merge, then 4-bit NF4 | 97.4 | 100.9 | 97.6 |

## 3. Paired comparison with `fp16_lora` (same images)

lost = baseline right and run wrong, gained = the opposite. p is the exact McNemar test. changed = share of images whose answer text differs from the baseline.

| Run | Field | Lost | Gained | p | Answers changed % |
| --- | --- | --- | --- | --- | --- |
| 16-bit base | incident_class | 245 | 0 | 0.000 | 100.0 |
| 16-bit base | damage_level | 230 | 0 | 0.000 | 100.0 |
| 16-bit base | human_presence | 207 | 0 | 0.000 | 100.0 |
| 8-bit, adapter un-merged (A) | incident_class | 1 | 0 | 1.000 | 0.4 |
| 8-bit, adapter un-merged (A) | damage_level | 0 | 0 | 1.000 | 0.0 |
| 8-bit, adapter un-merged (A) | human_presence | 1 | 0 | 1.000 | 0.4 |
| merge, then 8-bit (B) | incident_class | 0 | 0 | 1.000 | 0.0 |
| merge, then 8-bit (B) | damage_level | 0 | 0 | 1.000 | 0.0 |
| merge, then 8-bit (B) | human_presence | 2 | 1 | 1.000 | 1.2 |
| 4-bit NF4, adapter un-merged | incident_class | 1 | 1 | 1.000 | 0.8 |
| 4-bit NF4, adapter un-merged | damage_level | 0 | 1 | 1.000 | 0.4 |
| 4-bit NF4, adapter un-merged | human_presence | 2 | 2 | 1.000 | 1.6 |
| merge, then 4-bit NF4 | incident_class | 2 | 1 | 1.000 | 1.2 |
| merge, then 4-bit NF4 | damage_level | 0 | 2 | 0.500 | 0.8 |
| merge, then 4-bit NF4 | human_presence | 7 | 2 | 0.180 | 3.5 |

## 4. Human presence in detail

Label mix: {'uncertain': 121, 'none': 118, 'visible': 18}. Always answering `uncertain` would score 47.1%.

| Run | Class | Support | Predicted | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 16-bit base | none | 118 | 0 | 0.0 | 0.0 | 0.0 |
| 16-bit base | uncertain | 121 | 0 | 0.0 | 0.0 | 0.0 |
| 16-bit base | visible | 18 | 0 | 0.0 | 0.0 | 0.0 |
| 16-bit base | macro F1 0.0, answers outside the label set: 257 | | | | | |
| 16-bit fine-tuned (baseline) | none | 118 | 121 | 82.6 | 84.7 | 83.7 |
| 16-bit fine-tuned (baseline) | uncertain | 121 | 106 | 84.9 | 74.4 | 79.3 |
| 16-bit fine-tuned (baseline) | visible | 18 | 30 | 56.7 | 94.4 | 70.8 |
| 16-bit fine-tuned (baseline) | macro F1 77.9, answers outside the label set: 0 | | | | | |
| 8-bit, adapter un-merged (A) | none | 118 | 121 | 82.6 | 84.7 | 83.7 |
| 8-bit, adapter un-merged (A) | uncertain | 121 | 105 | 84.8 | 73.6 | 78.8 |
| 8-bit, adapter un-merged (A) | visible | 18 | 31 | 54.8 | 94.4 | 69.4 |
| 8-bit, adapter un-merged (A) | macro F1 77.3, answers outside the label set: 0 | | | | | |
| merge, then 8-bit (B) | none | 118 | 121 | 82.6 | 84.7 | 83.7 |
| merge, then 8-bit (B) | uncertain | 121 | 105 | 84.8 | 73.6 | 78.8 |
| merge, then 8-bit (B) | visible | 18 | 31 | 54.8 | 94.4 | 69.4 |
| merge, then 8-bit (B) | macro F1 77.3, answers outside the label set: 0 | | | | | |
| 4-bit NF4, adapter un-merged | none | 118 | 118 | 83.9 | 83.9 | 83.9 |
| 4-bit NF4, adapter un-merged | uncertain | 121 | 109 | 84.4 | 76.0 | 80.0 |
| 4-bit NF4, adapter un-merged | visible | 18 | 30 | 53.3 | 88.9 | 66.7 |
| 4-bit NF4, adapter un-merged | macro F1 76.9, answers outside the label set: 0 | | | | | |
| merge, then 4-bit NF4 | none | 118 | 129 | 79.1 | 86.4 | 82.6 |
| merge, then 4-bit NF4 | uncertain | 121 | 99 | 84.8 | 69.4 | 76.4 |
| merge, then 4-bit NF4 | visible | 18 | 29 | 55.2 | 88.9 | 68.1 |
| merge, then 4-bit NF4 | macro F1 75.7, answers outside the label set: 0 | | | | | |

## 5. Free-text fields (original metrics)

| Run | Damaged objects found in description % | Scene analysis BLEU |
| --- | --- | --- |
| 16-bit base | 26.5 | 0.0246 |
| 16-bit fine-tuned (baseline) | 40.5 | 0.1229 |
| 8-bit, adapter un-merged (A) | 40.1 | 0.1254 |
| merge, then 8-bit (B) | 39.6 | 0.1258 |
| 4-bit NF4, adapter un-merged | 41.2 | 0.1242 |
| merge, then 4-bit NF4 | 41.3 | 0.1218 |

## 6. Memory and speed (GPU, batch size 1)

GPU: NVIDIA RTX PRO 1000 Blackwell Generation Laptop GPU. Time is for the five questions of one image. These are not edge-device measurements.

| Run | Weights MB | GPU after load MB | GPU peak MB | Median s/image | p95 s/image | Tokens/s |
| --- | --- | --- | --- | --- | --- | --- |
| 16-bit base | 1187.7 | 1199.1 | 1369.2 | 11.219 | 14.575 | 50.27 |
| 16-bit fine-tuned (baseline) | 1204.5 | 1215.9 | 1386.0 | 3.024 | 3.949 | 20.89 |
| 8-bit, adapter un-merged (A) | 863.2 | 871.2 | 1041.9 | 9.965 | 12.389 | 6.47 |
| merge, then 8-bit (B) | 846.5 | 863.2 | 1025.8 | 8.425 | 10.188 | 7.68 |
| 4-bit NF4, adapter un-merged | 692.6 | 717.9 | 888.0 | 4.153 | 5.095 | 15.61 |
| merge, then 4-bit NF4 | 675.8 | 700.4 | 871.1 | 2.553 | 3.205 | 24.39 |

## 7. Class-only rule baseline (no model)

Each image gets the most common training answer for its incident class. `label class` uses the labelled incident class (the best any class-only rule can do); `model class` uses the incident class the fine-tuned model answered. If the fine-tuned model is not above the rule, that question adds nothing beyond the incident class.

Rule learned from train.json: damage_level: collapsed building -> high, fire -> high, flood -> high, normal -> none, traffic incident -> medium; human_presence: collapsed building -> none, fire -> none, flood -> uncertain, normal -> none, traffic incident -> uncertain

| Rule | Field | Rule % (95% interval) | `fp16_lora` % | Model only right | Rule only right | p |
| --- | --- | --- | --- | --- | --- | --- |
| label class | damage_level | 91.4 (87.4 to 94.3) | 89.5 | 2 | 7 | 0.180 |
| label class | human_presence | 58.8 (52.7 to 64.6) | 80.5 | 72 | 16 | 0.000 |
| model class | damage_level | 89.1 (84.7 to 92.4) | 89.5 | 1 | 0 | 1.000 |
| model class | human_presence | 59.1 (53.0 to 65.0) | 80.5 | 70 | 15 | 0.000 |
