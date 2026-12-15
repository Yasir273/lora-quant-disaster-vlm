"""
Ask a fine-tuned model (Moondream2 by default, or FastVLM with --model fastvlm)
the five project questions about your own images (any folder of .jpg/.jpeg/.png
files), at one or more precisions, and compare.

    python quant/predict_images.py --images new_images
    python quant/predict_images.py --images new_images --precisions fp16 int4
    python quant/predict_images.py --model fastvlm --images new_images --precisions fp16 int4

FastVLM needs its own Docker image (dlproject-fastvlm, newer transformers); the
FastVLM adapter is read from checkpoints/fastvlm-lora.

Default setups (the best pipeline of each precision):
    fp16  16-bit fine-tuned (adapter attached)          = the baseline
    int8  adapter merged, then 8-bit (Pipeline B)
    int4  adapter merged, then 4-bit NF4

Each precision runs in its own process so GPU memory is freed in between.
Writes <images>/predictions_<precision>.json (Moondream2) or
<images>/predictions_fastvlm_<precision>.json (FastVLM) and prints a side-by-side table of
the short answers. There are no labels for new images, so nothing is scored.
The merged setups need the merged_fp16/ folder (built by the 8-bit merged run).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

DEFAULT_ADAPTER = {"fp16": "lora", "int8": "merged", "int4": "merged"}
MODELS = ("moondream", "fastvlm")


def get_backend(model_name):
    """common (Moondream2) or fastvlm; both expose load_model and answer_all."""
    if model_name == "fastvlm":
        import fastvlm
        return fastvlm
    return common


def out_name(model_name, precision):
    prefix = "" if model_name == "moondream" else model_name + "_"
    return f"predictions_{prefix}{precision}.json"
SHORT = ["incident_class", "damage_level", "human_presence"]


@contextmanager
def ticker(label, every=10):
    """Print '<label>... Ns' every few seconds while a slow step runs, so a live demo always shows progress."""
    stop = threading.Event()
    t0 = time.time()

    def beat():
        while not stop.wait(every):
            print(f"    {label}... {time.time() - t0:.0f}s", flush=True)

    th = threading.Thread(target=beat, daemon=True)
    th.start()
    try:
        yield
    finally:
        stop.set()
        th.join()


def list_images(folder):
    exts = (".jpg", ".jpeg", ".png")
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(exts))


def run_one(precision, folder, model_name="moondream"):
    import torch
    backend = get_backend(model_name)
    adapter = DEFAULT_ADAPTER[precision]
    print(f"\n=== {model_name} {precision} / adapter={adapter} ===", flush=True)
    print(f"loading the {precision} model onto the GPU...", flush=True)
    t0 = time.time()
    with ticker("still loading"):
        model, tokenizer, _ = backend.load_model(precision, adapter, device="cuda", verbose=False)
    load_s = round(time.time() - t0, 1)
    print(f"model loaded in {load_s}s, GPU memory {torch.cuda.memory_allocated() / 2**20:.0f} MB")
    sys.stdout.flush()
    out = {"model": model_name, "precision": precision, "adapter": adapter, "load_s": load_s,
           "gpu_after_load_mb": round(torch.cuda.memory_allocated() / 2**20, 1), "answers": {}, "seconds": {}}
    names = list_images(folder)
    for i, name in enumerate(names, 1):
        print(f"\n[{model_name} {precision} {i}/{len(names)}] {name}: answering 5 questions...", flush=True)
        img = common.load_image(os.path.join(folder, name))
        t = time.time()
        with ticker("still answering"):
            ans = backend.answer_all(model, tokenizer, img)
            torch.cuda.synchronize()
        out["answers"][name] = ans
        out["seconds"][name] = round(time.time() - t, 2)
        print(f"  done in {out['seconds'][name]}s")
        for field, q in zip(common.FIELDS, common.QUESTIONS):
            print(f"  {field:<16} {ans[field]}")
        sys.stdout.flush()
    out["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    with open(os.path.join(folder, out_name(model_name, precision)), "w") as f:
        json.dump(out, f, indent=1)
    return 0


def compare(folder, precisions, model_name="moondream"):
    runs = {}
    for p in precisions:
        path = os.path.join(folder, out_name(model_name, p))
        if os.path.exists(path):
            with open(path) as f:
                runs[p] = json.load(f)
    if not runs:
        return
    print("\n" + "=" * 90 + "\nShort answers side by side\n" + "=" * 90)
    for name in list_images(folder):
        print(f"\n{name}")
        for field in SHORT:
            vals = {p: common_norm(r["answers"].get(name, {}).get(field, "-")) for p, r in runs.items()}
            flag = "" if len(set(vals.values())) == 1 else "   <- differs"
            print(f"  {field:<16} " + "  ".join(f"{p}: {v:<12}" for p, v in vals.items()) + flag)
    print("\nseconds per image: " + ", ".join(
        f"{p} {sum(r['seconds'].values()) / max(1, len(r['seconds'])):.1f}" for p, r in runs.items()))
    print("peak GPU memory MB: " + ", ".join(f"{p} {r['peak_gpu_mb']:.0f}" for p, r in runs.items()))


def common_norm(text):
    text = str(text).strip()
    return text if len(text) <= 24 else text[:21] + "..."


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder with your images")
    ap.add_argument("--model", choices=MODELS, default="moondream")
    ap.add_argument("--precisions", nargs="+", choices=("fp16", "int8", "int4"), default=["fp16", "int8", "int4"])
    ap.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if not os.path.isdir(args.images) or not list_images(args.images):
        print(f"!!! no .jpg/.jpeg/.png images found in {args.images}")
        return 2
    if args._child:
        return run_one(args.precisions[0], args.images, args.model)

    print(f"{len(list_images(args.images))} images in {args.images}: {', '.join(list_images(args.images))}")
    failed = []
    for p in args.precisions:
        code = subprocess.call([sys.executable, os.path.abspath(__file__), "--images", args.images,
                                "--model", args.model, "--precisions", p, "--_child"])
        if code:
            failed.append(p)
    compare(args.images, args.precisions, args.model)
    if failed:
        print(f"\n!!! failed: {failed}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
