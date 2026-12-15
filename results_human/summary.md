# Human label check

One group member labelled the three closed questions of all 257 validation images. Made by `quant/score_human_labels.py`.

## 1. Human labels against GPT-5.1 labels

| Question | Agreement % | Cohen's kappa |
| --- | --- | --- |
| incident_class | 94.6 | 0.93 |
| damage_level | 74.3 | 0.59 |
| human_presence | 51.4 | 0.15 |
| human_presence_visible_vs_not | 98.1 | 0.85 |

Damage level within one level: 95.3%. Incident class against the AIDER folder name: human 98.1%, GPT-5.1 96.5%.

- incident_class: GPT-5.1 {'flood': 51, 'collapsed building': 52, 'normal': 96, 'fire': 55, 'traffic incident': 3}, human {'flood': 54, 'fire': 50, 'normal': 101, 'collapsed building': 52}. GPT-5.1 -> human: {'collapsed building -> collapsed building': 49, 'collapsed building -> flood': 1, 'collapsed building -> normal': 2, 'fire -> collapsed building': 2, 'fire -> fire': 49, 'fire -> flood': 3, 'fire -> normal': 1, 'flood -> fire': 1, 'flood -> flood': 50, 'normal -> collapsed building': 1, 'normal -> normal': 95, 'traffic incident -> normal': 3}
- damage_level: GPT-5.1 {'high': 139, 'medium': 21, 'none': 97}, human {'high': 94, 'medium': 56, 'none': 107}. GPT-5.1 -> human: {'high -> high': 87, 'high -> medium': 47, 'high -> none': 5, 'medium -> high': 7, 'medium -> medium': 8, 'medium -> none': 6, 'none -> medium': 1, 'none -> none': 96}
- human_presence: GPT-5.1 {'uncertain': 121, 'none': 118, 'visible': 18}, human {'none': 231, 'uncertain': 7, 'visible': 19}. GPT-5.1 -> human: {'none -> none': 113, 'none -> uncertain': 4, 'none -> visible': 1, 'uncertain -> none': 116, 'uncertain -> uncertain': 3, 'uncertain -> visible': 2, 'visible -> none': 2, 'visible -> visible': 16}

## 2. Accuracy against GPT-5.1 labels and against human labels (%)

| Run | Incident GPT / human | Damage GPT / human | Presence GPT / human | Presence visible vs not (human) | Visible found / answered visible |
| --- | --- | --- | --- | --- | --- |
| moondream2, 16 bit base | 0.0 / 0.0 | 53.7 / 36.6 | 33.5 / 1.6 | 92.6 | 0 of 19 / 0 |
| moondream2, 8 bit base | 0.0 / 0.0 | 53.3 / 36.6 | 33.1 / 1.9 | 92.6 | 0 of 19 / 0 |
| moondream2, 16 bit fine tuned | 96.1 / 97.3 | 88.3 / 70.4 | 75.1 / 46.3 | 87.9 | 18 of 19 / 48 |
| moondream2, 8 bit, adapter separate | 96.1 / 97.3 | 88.3 / 70.4 | 74.3 / 43.6 | 88.3 | 18 of 19 / 47 |
| moondream2, merge, then 8 bit | 95.7 / 96.9 | 88.3 / 70.4 | 74.3 / 43.6 | 89.5 | 18 of 19 / 44 |
| moondream2, 4 bit, adapter separate | 96.1 / 97.3 | 87.9 / 70.4 | 74.3 / 45.1 | 88.7 | 18 of 19 / 46 |
| moondream2, merge, then 4 bit | 96.1 / 97.3 | 87.5 / 70.0 | 73.5 / 39.3 | 89.5 | 19 of 19 / 46 |
| fastvlm, 16 bit base | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 92.6 | 0 of 19 / 0 |
| fastvlm, 16 bit fine tuned | 95.3 / 96.5 | 89.5 / 75.5 | 80.5 / 55.3 | 94.2 | 17 of 19 / 30 |
| fastvlm, 8 bit, adapter separate | 94.9 / 96.1 | 89.5 / 75.5 | 80.2 / 55.3 | 93.8 | 17 of 19 / 31 |
| fastvlm, merge, then 8 bit | 95.3 / 96.5 | 89.5 / 75.5 | 80.2 / 55.3 | 93.8 | 17 of 19 / 31 |
| fastvlm, 4 bit, adapter separate | 95.3 / 96.5 | 89.9 / 75.9 | 80.5 / 54.9 | 94.9 | 18 of 19 / 30 |
| fastvlm, merge, then 4 bit | 94.9 / 96.1 | 90.3 / 75.9 | 78.6 / 57.6 | 94.6 | 17 of 19 / 29 |

Always answering not visible would score 92.6% on visible vs not, so read that column with the visible counts beside it.

## 3. Paired tests on the human labels (lost / gained, exact McNemar p)

| Comparison | Incident | Damage | Presence | Presence visible vs not |
| --- | --- | --- | --- | --- |
| moondream2: 16 bit fine tuned vs 8 bit, adapter separate | 0 / 0, p = 1 | 0 / 0, p = 1 | 7 / 0, p = 0.0156 | 0 / 1, p = 1 |
| moondream2: 16 bit fine tuned vs merge, then 8 bit | 1 / 0, p = 1 | 0 / 0, p = 1 | 9 / 2, p = 0.0654 | 0 / 4, p = 0.125 |
| moondream2: 16 bit fine tuned vs 4 bit, adapter separate | 0 / 0, p = 1 | 2 / 2, p = 1 | 7 / 4, p = 0.549 | 2 / 4, p = 0.688 |
| moondream2: 16 bit fine tuned vs merge, then 4 bit | 0 / 0, p = 1 | 3 / 2, p = 1 | 21 / 3, p = 0.000277 | 1 / 5, p = 0.219 |
| fastvlm: 16 bit fine tuned vs 8 bit, adapter separate | 1 / 0, p = 1 | 0 / 0, p = 1 | 0 / 0, p = 1 | 1 / 0, p = 1 |
| fastvlm: 16 bit fine tuned vs merge, then 8 bit | 0 / 0, p = 1 | 0 / 0, p = 1 | 1 / 1, p = 1 | 1 / 0, p = 1 |
| fastvlm: 16 bit fine tuned vs 4 bit, adapter separate | 1 / 1, p = 1 | 0 / 1, p = 1 | 2 / 1, p = 1 | 0 / 2, p = 0.5 |
| fastvlm: 16 bit fine tuned vs merge, then 4 bit | 2 / 1, p = 1 | 0 / 1, p = 1 | 1 / 7, p = 0.0703 | 0 / 1, p = 1 |
| moondream2 vs fastvlm, 16 bit fine tuned | 3 / 1, p = 0.625 | 6 / 19, p = 0.0146 | 7 / 30, p = 0.000191 | 5 / 21, p = 0.00249 |
| moondream2 vs fastvlm, 8 bit, adapter separate | 4 / 1, p = 0.375 | 6 / 19, p = 0.0146 | 6 / 36, p = 2.83e-06 | 6 / 20, p = 0.00936 |
| moondream2 vs fastvlm, merge, then 8 bit | 3 / 2, p = 1 | 6 / 19, p = 0.0146 | 8 / 38, p = 9.25e-06 | 7 / 18, p = 0.0433 |
| moondream2 vs fastvlm, 4 bit, adapter separate | 3 / 1, p = 0.625 | 4 / 18, p = 0.00434 | 8 / 33, p = 0.000112 | 4 / 20, p = 0.00154 |
| moondream2 vs fastvlm, merge, then 4 bit | 4 / 1, p = 0.375 | 3 / 18, p = 0.00149 | 5 / 52, p = 6.4e-11 | 6 / 19, p = 0.0146 |

For model comparisons, lost = Moondream2 right and FastVLM wrong.
