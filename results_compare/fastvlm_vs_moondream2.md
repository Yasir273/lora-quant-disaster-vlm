# FastVLM vs Moondream2, paired on the same 257 validation images

Made with `quant/compare_models.py` (scoring and exact McNemar test from `quant/evaluate_plus.py`, GPT-5.1 labels).
A = Moondream2, B = FastVLM. 'Only A right' = images Moondream2 got right and FastVLM got wrong.

| Setting | Question | Moondream2 % | FastVLM % | Only Moondream2 right | Only FastVLM right | McNemar p |
|---|---|---|---|---|---|---|
| 16 bit, fine tuned | incident_class | 96.1 | 95.3 | 2 | 0 | 0.5 |
| 16 bit, fine tuned | damage_level | 88.3 | 89.5 | 12 | 15 | 0.701 |
| 16 bit, fine tuned | human_presence | 75.1 | 80.5 | 16 | 30 | 0.0541 |
| 8 bit, adapter separate | incident_class | 96.1 | 94.9 | 3 | 0 | 0.25 |
| 8 bit, adapter separate | damage_level | 88.3 | 89.5 | 12 | 15 | 0.701 |
| 8 bit, adapter separate | human_presence | 74.3 | 80.2 | 18 | 33 | 0.0489 |
| Merge, then 8 bit | incident_class | 95.7 | 95.3 | 2 | 1 | 1 |
| Merge, then 8 bit | damage_level | 88.3 | 89.5 | 12 | 15 | 0.701 |
| Merge, then 8 bit | human_presence | 74.3 | 80.2 | 20 | 35 | 0.0581 |
| 4 bit, adapter separate | incident_class | 96.1 | 95.3 | 2 | 0 | 0.5 |
| 4 bit, adapter separate | damage_level | 87.9 | 89.9 | 10 | 15 | 0.424 |
| 4 bit, adapter separate | human_presence | 74.3 | 80.5 | 17 | 33 | 0.0328 |
| Merge, then 4 bit | incident_class | 96.1 | 94.9 | 3 | 0 | 0.25 |
| Merge, then 4 bit | damage_level | 87.5 | 90.3 | 8 | 15 | 0.21 |
| Merge, then 4 bit | human_presence | 73.5 | 78.6 | 25 | 38 | 0.13 |

No p-value is corrected for multiple tests (15 tests in this table).
