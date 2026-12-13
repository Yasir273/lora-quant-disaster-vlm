"""
Fine-tune apple/FastVLM-0.5B on the DisasterVQA training set with LoRA.

    python quant/train_fastvlm_lora.py                    # 1 epoch over all training images
    python quant/train_fastvlm_lora.py --max_images 50    # short trial run first
    python quant/train_fastvlm_lora.py --epochs 2 --out_dir /content/drive/MyDrive/fastvlm-lora

What it does
  * Loads the base model unquantized (float32) and freezes it.
  * Adds LoRA weights to the attention and MLP Linear layers of the language
    model only. The vision tower and the projector are not trained.
  * Builds one training example per image and question: the same prompt that
    is used at inference, followed by the label as the answer. Only the answer
    tokens contribute to the loss.
  * Trains with batch size 1 and gradient accumulation, in mixed precision.
  * Saves the adapter (a few tens of MB) to --out_dir, again every
    --save_every examples, with a train_log.json beside it.

The adapter is trained on the UNQUANTIZED base on purpose: the experiment asks
whether such an adapter still works after the base is quantized to 8-bit.

Needs a GPU and the FastVLM environment (see quant/README.md). An interrupted
run is not resumed; rerun it, ideally with --out_dir on Google Drive so the
last saved adapter survives a disconnect.
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastvlm  # noqa: E402


def answer_text(value) -> str:
    """Label as the text the model should produce. Lists (damaged objects)
    become a comma-separated string."""
    if isinstance(value, list):
        return ", ".join(str(v) for v in value)
    return str(value)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="Disaster_VQA")
    ap.add_argument("--out_dir", default=fastvlm.DEFAULT_ADAPTER_DIR)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--grad_accum", type=int, default=8, help="examples per optimizer step")
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--max_images", type=int, default=0, help="use only the first N training images (0 = all)")
    ap.add_argument("--save_every", type=int, default=2000, help="save the adapter every N examples")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    versions = fastvlm.print_versions()
    if not torch.cuda.is_available():
        print("!!! A CUDA GPU is required for training.")
        return 1
    fastvlm.set_seed(args.seed)

    # ---- data -------------------------------------------------------------
    with open(os.path.join(args.data_dir, "train.json"), "r") as f:
        train = json.load(f)[0]
    img_root = os.path.join(args.data_dir, "Disaster_VQA_train")
    keys = list(train.keys())
    if args.max_images:
        keys = keys[: args.max_images]
    missing = [k for k in keys if not os.path.exists(os.path.join(img_root, k))]
    if missing:
        print(f"!!! {len(missing)} training images are missing under {img_root}, e.g. {missing[:3]}")
        return 1
    examples = [(k, i) for k in keys for i in range(len(fastvlm.FIELDS))]
    print(f"\ntraining images: {len(keys)}   examples (image x question): {len(examples)}")

    # ---- model ------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(fastvlm.MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        fastvlm.MODEL_ID, trust_remote_code=True, torch_dtype=torch.float32, device_map={"": 0},
    )
    base_commit = getattr(model.config, "_commit_hash", None)
    for p in model.parameters():
        p.requires_grad_(False)

    targets = fastvlm.lora_target_names(model)
    lora_cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                          target_modules=targets, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]
    stray = [n for n, p in model.named_parameters()
             if p.requires_grad and ("vision_tower" in n or "mm_projector" in n)]
    if stray:
        print(f"!!! LoRA reached the vision side, which is not intended: {stray[:3]}")
        return 1
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"LoRA on {len(targets)} language-model layers; trainable parameters: "
          f"{n_train:,} of {n_total:,} ({100 * n_train / n_total:.2f}%)")

    device = fastvlm.model_device(model)
    prompt_ids = [fastvlm.build_prompt_ids(tokenizer, q)[0] for q in fastvlm.QUESTIONS]
    stop_ids = fastvlm.stop_token_ids(tokenizer)
    end_id = stop_ids[0]          # <|im_end|> when the tokenizer has it, otherwise EOS

    # ---- optimisation -----------------------------------------------------
    total_examples = len(examples) * args.epochs
    total_steps = max(1, math.ceil(total_examples / args.grad_accum))
    warmup_steps = max(1, int(args.warmup_ratio * total_steps))

    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda")

    os.makedirs(args.out_dir, exist_ok=True)
    log = {"args": vars(args), "versions": versions, "model_id": fastvlm.MODEL_ID,
           "base_commit": base_commit, "n_images": len(keys), "n_examples_per_epoch": len(examples),
           "trainable_parameters": n_train, "lora_layers": len(targets), "loss_curve": []}

    def save(tag: str) -> None:
        model.save_pretrained(args.out_dir)
        log["last_saved"] = tag
        with open(os.path.join(args.out_dir, "train_log.json"), "w") as f:
            json.dump(log, f, indent=2)

    # ---- training loop ----------------------------------------------------
    model.train()
    seen, running, running_n = 0, 0.0, 0
    t_start = time.time()
    optimizer.zero_grad(set_to_none=True)
    rng = random.Random(args.seed)
    for epoch in range(args.epochs):
        order = examples[:]
        rng.shuffle(order)
        for key, qi in order:
            image = fastvlm.load_image(os.path.join(img_root, key))
            px = fastvlm.preprocess_image(model, image)

            answer = answer_text(train[key][fastvlm.FIELDS[qi]])
            ans_ids = tokenizer(answer, add_special_tokens=False).input_ids + [end_id]
            ans = torch.tensor(ans_ids, dtype=torch.long)
            prompt = prompt_ids[qi]
            input_ids = torch.cat([prompt, ans]).unsqueeze(0).to(device)
            labels = torch.cat([torch.full_like(prompt, -100), ans]).unsqueeze(0).to(device)
            attention_mask = torch.ones_like(input_ids)

            with torch.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=input_ids, attention_mask=attention_mask, images=px, labels=labels)
            loss = out.loss
            if not torch.isfinite(loss):
                print(f"!!! non-finite loss at example {seen} ({key}, question {qi}); stopping.")
                save(f"stopped at example {seen}")
                return 1
            scaler.scale(loss / args.grad_accum).backward()
            seen += 1
            running += float(loss)
            running_n += 1

            if seen % args.grad_accum == 0 or seen == total_examples:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

            if seen % 200 == 0 or seen == total_examples:
                elapsed = time.time() - t_start
                rate = elapsed / seen
                mean_loss = running / max(running_n, 1)
                log["loss_curve"].append({"example": seen, "mean_loss": round(mean_loss, 4)})
                print(f"  epoch {epoch + 1}/{args.epochs}  example {seen}/{total_examples}  "
                      f"loss {mean_loss:.4f}  lr {scheduler.get_last_lr()[0]:.2e}  "
                      f"{1 / rate:.1f} ex/s  about {rate * (total_examples - seen) / 60:.0f} min left")
                sys.stdout.flush()
                running, running_n = 0.0, 0

            if seen % args.save_every == 0:
                save(f"example {seen}")

    log["train_minutes"] = round((time.time() - t_start) / 60, 1)
    save("finished")
    print(f"\nadapter saved to {args.out_dir} after {log['train_minutes']} minutes")

    # ---- quick look at the result ----------------------------------------
    model.eval()
    try:
        val_keys, gt, val_root = fastvlm.load_val(args.data_dir)
        print("\n=== answers of the trained model on 3 validation images ===")
        for key in val_keys[:3]:
            image = fastvlm.load_image(os.path.join(val_root, key))
            with torch.autocast("cuda", dtype=torch.float16):
                out = fastvlm.answer_all(model, tokenizer, image)
            print(f"\n{key}")
            for field in fastvlm.FIELDS:
                print(f"  {field:<16} label: {answer_text(gt[key][field])[:70]}")
                print(f"  {'':<16} model: {out[field][:70]}")
    except Exception as e:
        print(f"[note] the quick check after training failed ({e!r}); the adapter is saved regardless.")

    print("\nNext: python quant/predict.py --model fastvlm --all")
    return 0


if __name__ == "__main__":
    sys.exit(main())
