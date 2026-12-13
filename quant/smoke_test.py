"""
Step 1 smoke test: Moondream 2B (revision 2024-04-02) in 8-bit (bitsandbytes
LLM.int8) with the vision encoder kept in fp16, LoRA adapter attached,
answering the 5 questions for the first N validation images.

    python quant/smoke_test.py                      # int8 + lora, 20 images (the required check)
    python quant/smoke_test.py --precision fp16     # 16-bit baseline on the same images
    python quant/smoke_test.py --adapter merged     # int8 after merging the adapter (builds the merged checkpoint)
    python quant/smoke_test.py --adapter none       # base model only
    python quant/smoke_test.py --model fastvlm      # the same check for FastVLM-0.5B (after training its adapter)

It prints each answer next to the ground truth and a quick exact-match tally on
the three single-label questions, then exits non-zero if anything failed so a
Colab cell shows the failure clearly.
"""
import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=("moondream", "fastvlm"), default="moondream")
    ap.add_argument("--adapter_path", default=None, help="LoRA adapter to use instead of the default one")
    ap.add_argument("--precision", choices=common.PRECISIONS, default="int8")
    ap.add_argument("--adapter", choices=common.ADAPTERS, default="lora")
    ap.add_argument("--n_images", type=int, default=20)
    ap.add_argument("--data_dir", default="Disaster_VQA")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", default=None,
                    help="optional path to dump the answers as JSON (same list-of-dicts format as evaluate.py)")
    args = ap.parse_args()

    if args.model == "fastvlm":
        import fastvlm as backend
        if args.precision not in backend.PRECISIONS:
            print(f"!!! FastVLM supports only {backend.PRECISIONS}")
            return 2
    else:
        backend = common

    backend.print_versions()
    backend.set_seed(args.seed)
    import torch

    # ---- data -------------------------------------------------------------
    keys, gt, img_root = backend.load_val(args.data_dir)
    keys = keys[: args.n_images]
    print(f"\nvalidation images: {len(gt)} total, using first {len(keys)}")

    # ---- model ------------------------------------------------------------
    print(f"\n=== loading {args.precision} / adapter={args.adapter} ===")
    try:
        model, tokenizer, info = backend.load_model(args.precision, args.adapter, device="cuda",
                                                    adapter_path=args.adapter_path)
    except Exception:
        print("\n!!! MODEL LOADING FAILED. Full traceback follows; report this verbatim.")
        traceback.print_exc()
        return 1
    print(json.dumps(info, indent=2))
    print("weights:", backend.model_size_mb(model))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        print(f"GPU memory after load: {torch.cuda.memory_allocated() / 2**20:.0f} MB allocated")

    # ---- inference --------------------------------------------------------
    n_ok = {"incident_class": 0, "damage_level": 0, "human_presence": 0}
    preds = []
    failures = 0
    t_start = time.time()
    for i, key in enumerate(keys):
        image = backend.load_image(os.path.join(img_root, key))
        print(f"\n[{i + 1}/{len(keys)}] {key}")
        try:
            t0 = time.time()
            out = backend.answer_all(model, tokenizer, image)
            dt = time.time() - t0
        except Exception:
            failures += 1
            print("!!! inference failed on this image:")
            traceback.print_exc()
            out = {f: "" for f in common.FIELDS}
            dt = float("nan")
        preds.append(out)
        for field, q in zip(common.FIELDS, common.QUESTIONS):
            g = gt[key][field]
            if isinstance(g, list):
                g = ", ".join(g)
            print(f"  Q: {q}")
            print(f"     GT   : {g}")
            print(f"     model: {out[field]}")
            if field in n_ok and out[field].strip().lower() == str(g).strip().lower():
                n_ok[field] += 1
        print(f"  ({dt:.1f}s for 5 questions)")
        sys.stdout.flush()

    total = time.time() - t_start
    print("\n=== smoke test summary ===")
    print(f"  model={args.model} precision={args.precision} adapter={args.adapter} images={len(keys)} "
          f"failures={failures} wall={total:.0f}s ({total / max(len(keys), 1):.1f}s/image)")
    for field, c in n_ok.items():
        print(f"  exact match {field:<16} {c}/{len(keys)}")
    if torch.cuda.is_available():
        print(f"  peak GPU memory: {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")

    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w") as f:
            json.dump(preds, f, indent=2)
        print(f"  answers saved to {args.save}")

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
