"""Paired image-by-image comparison of two models on the same validation images.

Uses the scoring of quant/evaluate_plus.py (same normalisation, exact match,
exact McNemar test). Example, from the repo root:

    python quant/compare_models.py \
        --a results/preds_fp16_lora.json --a_name moondream2_fp16 \
        --b results_fastvlm/preds_fp16_lora.json --b_name fastvlm_fp16
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_plus as ep  # noqa: E402


def compare(keys, gt, preds_a, preds_b):
    ra, rb = ep.score_run(keys, gt, preds_a), ep.score_run(keys, gt, preds_b)
    out = {}
    for field in ep.CLOSED_FIELDS:
        ca, cb = ra["correct"][field], rb["correct"][field]
        a_only = sum(1 for x, y in zip(ca, cb) if x and not y)
        b_only = sum(1 for x, y in zip(ca, cb) if y and not x)
        both = sum(1 for x, y in zip(ca, cb) if x and y)
        out[field] = {
            "a_acc": sum(ca) / len(ca), "b_acc": sum(cb) / len(cb),
            "both_right": both, "a_only_right": a_only, "b_only_right": b_only,
            "neither_right": len(ca) - both - a_only - b_only,
            "mcnemar_p": ep.mcnemar_exact(a_only, b_only),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="Disaster_VQA")
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--a_name", default="a")
    ap.add_argument("--b_name", default="b")
    args = ap.parse_args()
    keys, gt, _ = ep.load_ground_truth(args.data_dir, None)
    res = compare(keys, gt, ep.load_predictions(args.a, keys), ep.load_predictions(args.b, keys))
    print(f"{args.a_name} (A) vs {args.b_name} (B), {len(keys)} images")
    for field, r in res.items():
        print(f"  {field:15s} A {100*r['a_acc']:.1f}%  B {100*r['b_acc']:.1f}%  "
              f"only A right {r['a_only_right']:3d}  only B right {r['b_only_right']:3d}  "
              f"p = {r['mcnemar_p']:.3g}")
    print(json.dumps({"a": args.a_name, "b": args.b_name, "n": len(keys), "fields": res}))


if __name__ == "__main__":
    main()
