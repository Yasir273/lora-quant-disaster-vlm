"""
Step 2: run one model configuration over the whole validation set and save its
answers, timings and memory use.

    python quant/predict.py --precision fp16 --adapter none      # 16-bit base            (lower anchor)
    python quant/predict.py --precision fp16 --adapter lora      # 16-bit fine-tuned      (the baseline)
    python quant/predict.py --precision int8 --adapter none      # 8-bit base             (control)
    python quant/predict.py --precision int8 --adapter lora      # 8-bit, adapter un-merged (pipeline A)
    python quant/predict.py --precision int8 --adapter merged    # merge, then 8-bit      (pipeline B)

    python quant/predict.py --all                                # the five runs above, one after another

    python quant/predict.py --model fastvlm --all                # the same five runs for FastVLM-0.5B

--model moondream (default) uses the pinned Moondream2 revision and the
published adapter, and writes to results/. --model fastvlm uses
apple/FastVLM-0.5B with the adapter trained by train_fastvlm_lora.py, and
writes to results_fastvlm/. The two models need different library versions,
so run them in separate Colab sessions.

Each run writes, under --out_dir:

    preds_<tag>.json            list of 257 dicts in val.json order (same format as after_training.json)
    meta_<tag>.json             versions, load info, memory and per-image timings
    preds_<tag>.partial.jsonl   progress file; lets an interrupted run continue where it stopped

<tag> is "<precision>_<adapter>", e.g. int8_lora. With --quantize_vision the
vision tower is quantized too and the tag gets the suffix "_qvis".

A run that already has its preds_<tag>.json is skipped unless --overwrite is given.
"""
import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

# The five planned runs, in the order they should be executed.
PLANNED_RUNS = [
    ("fp16", "none"),
    ("fp16", "lora"),
    ("int8", "none"),
    ("int8", "lora"),
    ("int8", "merged"),
]
WARMUP_IMAGES = 3   # first images are excluded from the timing statistics


def get_backend(model_name: str):
    """common (Moondream) or fastvlm; both expose the same functions."""
    if model_name == "fastvlm":
        import fastvlm
        return fastvlm
    return common


def resolve_defaults(args) -> None:
    backend = get_backend(args.model)
    if args.out_dir is None:
        args.out_dir = "results" if args.model == "moondream" else f"results_{args.model}"
    if args.merged_dir is None:
        args.merged_dir = backend.MERGED_DIR


def run_tag(precision: str, adapter: str, quantize_vision: bool) -> str:
    return f"{precision}_{adapter}" + ("_qvis" if quantize_vision else "")


def read_partial(path: str) -> dict:
    """Read the progress file into {image key: record}. Broken last lines
    (from a run killed mid-write) are ignored."""
    done = {}
    if not os.path.exists(path):
        return done
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "key" in rec and "answers" in rec:
                done[rec["key"]] = rec
    return done


def run_one(args) -> int:
    import torch

    backend = get_backend(args.model)
    tag = run_tag(args.precision, args.adapter, args.quantize_vision)
    os.makedirs(args.out_dir, exist_ok=True)
    preds_path = os.path.join(args.out_dir, f"preds_{tag}.json")
    meta_path = os.path.join(args.out_dir, f"meta_{tag}.json")
    partial_path = os.path.join(args.out_dir, f"preds_{tag}.partial.jsonl")

    if os.path.exists(preds_path) and not args.overwrite:
        print(f"[skip] {preds_path} already exists (use --overwrite to redo it)")
        return 0
    if args.overwrite and os.path.exists(partial_path):
        os.remove(partial_path)

    versions = backend.print_versions()
    backend.set_seed(args.seed)

    keys, gt, img_root = backend.load_val(args.data_dir)
    if args.limit:
        keys = keys[: args.limit]
    done = read_partial(partial_path)
    todo = [k for k in keys if k not in done]
    print(f"\nrun {args.model} / {tag}: {len(keys)} images, {len(done)} already done, {len(todo)} to go")

    if args.precision not in backend.PRECISIONS:
        print(f"!!! {args.model} supports only {backend.PRECISIONS}")
        return 2
    if args.precision == "fp16" and args.quantize_vision:
        print("!!! --quantize_vision has no effect in fp16; drop the flag.")
        return 2
    skip_modules = ["lm_head"] if args.quantize_vision else None

    print(f"\n=== loading {args.precision} / adapter={args.adapter} ===")
    try:
        model, tokenizer, info = backend.load_model(
            args.precision, args.adapter, device="cuda",
            skip_modules=skip_modules, merged_dir=args.merged_dir,
            adapter_path=args.adapter_path,
        )
    except Exception:
        print("\n!!! MODEL LOADING FAILED. Full traceback follows; report this verbatim.")
        traceback.print_exc()
        return 1
    print(json.dumps(info, indent=2))

    weights = backend.model_size_mb(model) if not args.skip_size else {}
    torch.cuda.synchronize()
    mem_after_load_mb = torch.cuda.memory_allocated() / 2**20
    torch.cuda.reset_peak_memory_stats()
    print(f"weights: {weights}")
    print(f"GPU memory after load: {mem_after_load_mb:.0f} MB allocated")

    failures = 0
    t_run = time.time()
    with open(partial_path, "a") as fout:
        for i, key in enumerate(todo):
            image = backend.load_image(os.path.join(img_root, key))
            torch.cuda.synchronize()
            t0 = time.time()
            try:
                out = backend.answer_all(model, tokenizer, image)
                error = None
            except Exception as e:
                failures += 1
                print(f"!!! inference failed on {key}:")
                traceback.print_exc()
                out = {f: "" for f in backend.FIELDS}
                error = repr(e)[:300]
            torch.cuda.synchronize()
            dt = time.time() - t0
            n_tokens = sum(len(tokenizer(a, add_special_tokens=False).input_ids) for a in out.values())
            rec = {"key": key, "answers": out, "seconds": round(dt, 3), "tokens": n_tokens}
            if error:
                rec["error"] = error
            else:
                # failed images are not written to the progress file, so a rerun retries them
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
            done[key] = rec
            if (i + 1) % 10 == 0 or i + 1 == len(todo):
                elapsed = time.time() - t_run
                rate = elapsed / (i + 1)
                print(f"  [{i + 1}/{len(todo)}] {rate:.1f}s/image, about {rate * (len(todo) - i - 1) / 60:.0f} min left")
                sys.stdout.flush()

    peak_mb = torch.cuda.max_memory_allocated() / 2**20

    if failures:
        print(f"\n!!! {failures} images failed. Final files NOT written; fix the error and rerun "
              f"(finished images are kept in {partial_path}).")
        return 1

    # Final prediction file: plain list in val.json order, as evaluate.py expects.
    preds = [done[k]["answers"] for k in keys]
    with open(preds_path, "w") as f:
        json.dump(preds, f, indent=2)

    timed = [done[k] for k in keys][WARMUP_IMAGES:] or [done[k] for k in keys]
    secs = sorted(r["seconds"] for r in timed)
    toks = [r["tokens"] for r in timed]
    p95 = secs[min(len(secs) - 1, int(round(0.95 * (len(secs) - 1))))]
    meta = {
        "tag": tag,
        "model": args.model,
        "model_id": backend.MODEL_ID,
        "precision": args.precision,
        "adapter": args.adapter,
        "quantize_vision": bool(args.quantize_vision),
        "n_images": len(keys),
        "limit": args.limit,
        "seed": args.seed,
        "versions": versions,
        "load_info": info,
        "weights_mb": weights,
        "gpu_mem_after_load_mb": round(mem_after_load_mb, 1),
        "gpu_peak_mem_inference_mb": round(peak_mb, 1),
        "timing": {
            "note": f"seconds for all 5 questions of one image, batch size 1, first {WARMUP_IMAGES} images excluded",
            "images_timed": len(secs),
            "median_s_per_image": round(statistics.median(secs), 3),
            "mean_s_per_image": round(statistics.fmean(secs), 3),
            "p95_s_per_image": round(p95, 3),
            "mean_generated_tokens_per_image": round(statistics.fmean(toks), 1),
            "generated_tokens_per_s": round(sum(toks) / max(sum(secs), 1e-9), 2),
        },
        "per_image": [{"key": k, "seconds": done[k]["seconds"], "tokens": done[k]["tokens"]} for k in keys],
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n=== run {tag} finished ===")
    print(f"  answers : {preds_path}")
    print(f"  meta    : {meta_path}")
    print(f"  median {meta['timing']['median_s_per_image']}s/image, "
          f"peak GPU memory {peak_mb:.0f} MB, {meta['timing']['generated_tokens_per_s']} tokens/s")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return 0


def run_all(args) -> int:
    """Run the five planned configurations, each in its own Python process so
    GPU memory is fully released between runs."""
    failed = []
    for precision, adapter in PLANNED_RUNS:
        cmd = [sys.executable, os.path.abspath(__file__),
               "--model", args.model,
               "--precision", precision, "--adapter", adapter,
               "--data_dir", args.data_dir, "--out_dir", args.out_dir,
               "--merged_dir", args.merged_dir, "--seed", str(args.seed)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        if args.overwrite:
            cmd.append("--overwrite")
        if args.skip_size:
            cmd.append("--skip_size")
        if args.adapter_path:
            cmd += ["--adapter_path", args.adapter_path]
        print("\n" + "=" * 78 + f"\n>>> {precision} / {adapter}\n" + "=" * 78)
        sys.stdout.flush()
        code = subprocess.call(cmd)
        if code != 0:
            failed.append(f"{precision}_{adapter} (exit {code})")
    if failed:
        print(f"\n!!! runs that did not finish: {failed}")
        return 1
    print(f"\nAll five runs finished. Next: python quant/evaluate_plus.py --results_dir {args.out_dir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("moondream", "fastvlm"), default="moondream")
    ap.add_argument("--precision", choices=("fp16", "int8", "int4"), default="int8",
                    help="int4 = NF4 via bitsandbytes (Moondream only); not part of --all")
    ap.add_argument("--adapter", choices=common.ADAPTERS, default="lora")
    ap.add_argument("--all", action="store_true", help="run the five planned configurations in sequence")
    ap.add_argument("--data_dir", default="Disaster_VQA")
    ap.add_argument("--out_dir", default=None,
                    help="default: results for moondream, results_fastvlm for fastvlm")
    ap.add_argument("--merged_dir", default=None,
                    help="where the merged fp16 checkpoint is stored (built once; default depends on the model)")
    ap.add_argument("--adapter_path", default=None,
                    help="LoRA adapter to use. Default: the published adapter for moondream, "
                         "checkpoints/fastvlm-lora for fastvlm")
    ap.add_argument("--limit", type=int, default=0, help="only the first N validation images (0 = all)")
    ap.add_argument("--quantize_vision", action="store_true",
                    help="ablation: also quantize the vision tower (only lm_head stays fp16)")
    ap.add_argument("--overwrite", action="store_true", help="redo a run even if its output exists")
    ap.add_argument("--skip_size", action="store_true",
                    help="skip the serialized weight-size measurement (saves about a minute and some RAM)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    resolve_defaults(args)
    return run_all(args) if args.all else run_one(args)


if __name__ == "__main__":
    sys.exit(main())
