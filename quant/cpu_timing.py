"""
CPU-only timing for the fine-tuned Moondream2: the closest this project gets to
an edge-device measurement without edge hardware.

Two configurations, both from the merged fine-tuned checkpoint (merged_fp16/,
built by `predict.py --precision int8 --adapter merged`):

  fp32         the whole model in 32-bit floats on the CPU
  dynint8      the language model's nn.Linear layers converted with PyTorch
               dynamic int8 quantization (torch.ao.quantization.quantize_dynamic);
               the vision encoder stays fp32. This is a CPU 8-bit path:
               bitsandbytes 8-bit only runs on a GPU.

    python quant/cpu_timing.py                      # both configs, 20 images, all CPU threads
    python quant/cpu_timing.py --threads 4          # mimic a 4-core edge CPU
    python quant/cpu_timing.py --configs dynint8 --n_images 5

Writes results/cpu_<config>_t<threads>.json with per-image seconds, answers,
exact-match counts on the sampled images and peak process memory.
Nothing here uses the GPU, and no GPU is needed.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

CLOSED = ["incident_class", "damage_level", "human_presence"]


def peak_rss_mb() -> float:
    # ru_maxrss is in kilobytes on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def sample_keys(keys, n):
    """Every k-th validation image, so all four classes are represented."""
    step = max(1, len(keys) // n)
    return keys[::step][:n]


def run_config(config: str, args, keys, gt, img_root) -> dict:
    import torch
    from evaluate_plus import strict_match

    print(f"\n=== {config} on CPU, {torch.get_num_threads()} threads ===")
    t0 = time.time()
    model, tokenizer, info = common.load_model("fp16", "merged", device="cpu",
                                               merged_dir=args.merged_dir, verbose=False)
    if config == "dynint8":
        model.text_model = torch.ao.quantization.quantize_dynamic(
            model.text_model, {torch.nn.Linear}, dtype=torch.qint8)
    load_s = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded in {load_s:.1f}s, peak RAM so far {peak_rss_mb():.0f} MB")

    per_image, preds = [], {}
    correct = {f: 0 for f in CLOSED}
    with torch.inference_mode():
        for i, k in enumerate(keys, 1):
            img = common.load_image(os.path.join(img_root, k))
            t = time.time()
            ans = common.answer_all(model, tokenizer, img)
            sec = time.time() - t
            per_image.append({"key": k, "seconds": round(sec, 3)})
            preds[k] = ans
            for f in CLOSED:
                correct[f] += int(strict_match(gt[k][f], ans.get(f, "")))
            print(f"[{i}/{len(keys)}] {k}: {sec:.1f}s  "
                  f"({ans.get('incident_class')}, {ans.get('damage_level')}, {ans.get('human_presence')})")
            sys.stdout.flush()

    timed = sorted(p["seconds"] for p in per_image[1:]) or [per_image[0]["seconds"]]  # first image = warm-up
    out = {
        "config": config, "device": "cpu", "threads": torch.get_num_threads(),
        "cpu_model": _cpu_name(), "n_images": len(keys),
        "load_s": round(load_s, 1), "params": n_params,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "median_s_per_image": timed[len(timed) // 2],
        "mean_s_per_image": round(sum(timed) / len(timed), 3),
        "exact_match": {f: f"{correct[f]}/{len(keys)}" for f in CLOSED},
        "versions": common.library_versions(),
        "per_image": per_image, "predictions": preds,
    }
    print(f"=== {config}: median {out['median_s_per_image']}s/image, peak RAM {out['peak_rss_mb']} MB, "
          f"exact match {out['exact_match']}")
    return out


def _cpu_name() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", choices=("fp32", "dynint8"), default=["fp32", "dynint8"])
    ap.add_argument("--n_images", type=int, default=20)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = all)")
    ap.add_argument("--data_dir", default="Disaster_VQA")
    ap.add_argument("--merged_dir", default=common.MERGED_DIR)
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    if not os.path.isdir(args.merged_dir):
        print(f"!!! {args.merged_dir}/ not found. Build it first on the GPU with:\n"
              f"    python quant/predict.py --precision int8 --adapter merged")
        return 2

    common.print_versions()
    common.set_seed(0)
    keys, gt, img_root = common.load_val(args.data_dir)
    keys = sample_keys(keys, args.n_images)
    os.makedirs(args.out_dir, exist_ok=True)

    # each config in a fresh process would give cleaner peak-RAM numbers; run
    # them one at a time with --configs if that matters
    for config in args.configs:
        out = run_config(config, args, keys, gt, img_root)
        path = os.path.join(args.out_dir, f"cpu_{config}_t{out['threads']}.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
