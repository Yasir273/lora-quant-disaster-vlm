"""
FastVLM backend for the quantization experiments: the same interface as
common.py (load_model, answer_all, ...) so predict.py and smoke_test.py can run
either model with --model.

  * base model : apple/FastVLM-0.5B (custom code from the hub, LLaVA-style:
                 FastViTHD vision tower + projector + Qwen2-0.5B language model)
  * adapter    : a LoRA adapter trained by quant/train_fastvlm_lora.py and saved
                 locally (default checkpoints/fastvlm-lora). There is no
                 published FastVLM adapter for this dataset.
  * inference  : the recipe from the FastVLM model card, as used in
                 fastVLM.ipynb: render the chat template, splice the image
                 placeholder id (-200) in, pass pixel values as `images=`.
                 Greedy decoding so runs are repeatable.
  * 8-bit      : bitsandbytes LLM.int8 on the language model only; the vision
                 tower, the projector and lm_head stay fp16.

FastVLM needs recent libraries (it ran with transformers 4.57.1 in this
project's uv.lock). It cannot share an environment with the pinned Moondream
setup, which needs transformers 4.36.2.
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Optional

import common  # data helpers, questions and fields are shared with Moondream
from common import (FIELDS, QUESTIONS, load_image, load_val, model_size_mb,  # noqa: F401  (re-exported)
                    set_seed)

MODEL_ID = "apple/FastVLM-0.5B"
IMAGE_TOKEN_INDEX = -200            # placeholder id the model code replaces with image features
DEFAULT_ADAPTER_DIR = "checkpoints/fastvlm-lora"
MERGED_DIR = "merged_fastvlm_fp16"
MAX_NEW_TOKENS = 160                # the longest answer asked for is about 50 words

# Kept in fp16 when quantizing. bitsandbytes matches these as substrings of the
# dotted module names, e.g. "model.vision_tower....".
DEFAULT_SKIP_MODULES = ["vision_tower", "mm_projector", "lm_head"]

PRECISIONS = ("fp16", "int8")
ADAPTERS = ("none", "lora", "merged")

# Linear layers of the Qwen2 language model that receive LoRA weights.
LORA_TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def print_versions() -> Dict[str, str]:
    v = common.library_versions()
    try:
        v["timm"] = __import__("timm").__version__
    except Exception:
        v["timm"] = "not installed"
    print("=== environment ===")
    for k, val in v.items():
        print(f"  {k:<13} {val}")
    print(f"  model         {MODEL_ID}")
    sys.stdout.flush()
    return v


# --------------------------------------------------------------------------- #
# Prompt and image handling
# --------------------------------------------------------------------------- #
def build_prompt_ids(tokenizer, question: str):
    """Token ids of the chat prompt for one question, with the image
    placeholder id spliced in where the image belongs. Shape [1, L], on CPU."""
    import torch

    messages = [{"role": "user", "content": f"<image>\n{question}"}]
    rendered = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    pre, post = rendered.split("<image>", 1)
    pre_ids = tokenizer(pre, return_tensors="pt", add_special_tokens=False).input_ids
    post_ids = tokenizer(post, return_tensors="pt", add_special_tokens=False).input_ids
    img_tok = torch.tensor([[IMAGE_TOKEN_INDEX]], dtype=pre_ids.dtype)
    return torch.cat([pre_ids, img_tok, post_ids], dim=1)


def model_device(model):
    return next(model.parameters()).device


def vision_dtype(model):
    """dtype the vision tower expects. With an 8-bit language model,
    model.dtype is not a reliable guide, so ask the tower itself."""
    tower = model.get_vision_tower()
    for p in tower.parameters():
        if p.is_floating_point():
            return p.dtype
    import torch
    return torch.float16


def preprocess_image(model, image):
    px = model.get_vision_tower().image_processor(images=image, return_tensors="pt")["pixel_values"]
    return px.to(model_device(model), dtype=vision_dtype(model))


def stop_token_ids(tokenizer) -> List[int]:
    """Ids that end an assistant turn: the chat end marker and the plain EOS."""
    ids = []
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end != tokenizer.unk_token_id:
        ids.append(im_end)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in ids:
        ids.append(tokenizer.eos_token_id)
    return ids


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def answer(model, tokenizer, pixel_values, question: str) -> str:
    import torch

    input_ids = build_prompt_ids(tokenizer, question).to(model_device(model))
    attention_mask = torch.ones_like(input_ids)
    with torch.no_grad():
        out = model.generate(
            inputs=input_ids,
            attention_mask=attention_mask,
            images=pixel_values,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            eos_token_id=stop_token_ids(tokenizer),
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
    # The model code generates from embeddings, so `out` holds only the new tokens.
    return tokenizer.decode(out[0], skip_special_tokens=True).strip()


def answer_all(model, tokenizer, image) -> Dict[str, str]:
    px = preprocess_image(model, image)
    return {field: answer(model, tokenizer, px, q) for field, q in zip(FIELDS, QUESTIONS)}


# --------------------------------------------------------------------------- #
# LoRA helpers
# --------------------------------------------------------------------------- #
def lora_target_names(model) -> List[str]:
    """Full names of the language-model Linear layers that get LoRA weights.
    Using full names keeps LoRA out of the vision tower and the projector even
    if they happen to contain layers with the same short names."""
    import torch

    names = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if "vision_tower" in name or "mm_projector" in name:
            continue
        if name.split(".")[-1] in LORA_TARGET_SUFFIXES:
            names.append(name)
    if not names:
        raise RuntimeError(
            f"No Linear layers named {LORA_TARGET_SUFFIXES} were found outside the vision tower. "
            "The model code may have changed; print model.named_modules() to see the layer names."
        )
    return names


def cast_lora_to(model, dtype) -> int:
    """LoRA weights are trained in float32; cast them to the base precision so
    half-precision inference does not mix dtypes."""
    n = 0
    for name, p in model.named_parameters():
        if "lora_" in name and p.is_floating_point() and p.dtype != dtype:
            p.data = p.data.to(dtype)
            n += 1
    return n


def require_adapter(adapter_path: Optional[str]) -> str:
    path = adapter_path or DEFAULT_ADAPTER_DIR
    if not os.path.exists(os.path.join(path, "adapter_config.json")):
        raise FileNotFoundError(
            f"No FastVLM adapter found in '{path}'. Train one first:\n"
            f"    python quant/train_fastvlm_lora.py --out_dir {path}"
        )
    return path


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def ensure_merged_checkpoint(merged_dir: str = MERGED_DIR, verbose: bool = True,
                             adapter_path: Optional[str] = None) -> str:
    """Create (once) a local fp16 FastVLM checkpoint with the LoRA adapter
    folded into the weights, and return its path."""
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    adapter_dir = require_adapter(adapter_path)
    cfg_path = os.path.join(merged_dir, "config.json")
    done_flag = os.path.join(merged_dir, "MERGED_OK")
    if os.path.exists(cfg_path) and os.path.exists(done_flag):
        with open(done_flag, "r") as f:
            recorded = f.read()
        if f"adapter={os.path.abspath(adapter_dir)}\n" in recorded:
            if verbose:
                print(f"merged checkpoint found at {merged_dir}")
            return merged_dir
        print(f"[note] {merged_dir} was built from a different adapter; rebuilding it")

    if not torch.cuda.is_available():
        raise RuntimeError("Building the merged checkpoint needs a GPU")
    if verbose:
        print(f"=== building merged fp16 checkpoint in {merged_dir} (one-off) ===")
        sys.stdout.flush()

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, trust_remote_code=True, torch_dtype=torch.float16, device_map={"": 0},
    )
    peft_model = PeftModel.from_pretrained(base, adapter_dir)
    cast_lora_to(peft_model, torch.float16)
    n_lora = sum(1 for n, _ in peft_model.named_parameters() if "lora_" in n)
    merged = peft_model.merge_and_unload()
    left = [n for n, _ in merged.named_parameters() if "lora_" in n]
    if left:
        raise RuntimeError(f"merge_and_unload left {len(left)} LoRA tensors behind, e.g. {left[:3]}")
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir)
    common.point_auto_map_at_hub(cfg_path, MODEL_ID)

    with open(done_flag, "w") as f:
        f.write(f"base={MODEL_ID}\nadapter={os.path.abspath(adapter_dir)}\nlora_tensors_merged={n_lora}\n")
    if verbose:
        print(f"  merged {n_lora} LoRA tensors; checkpoint saved")
        sys.stdout.flush()

    del merged, peft_model, base
    gc.collect()
    torch.cuda.empty_cache()
    return merged_dir


def summarize_quantization(model) -> Dict[str, Dict[str, int]]:
    """Count plain vs 8-bit Linear layers per part of the model: a sanity
    check that only the language model was quantized."""
    counts: Dict[str, Dict[str, int]] = {}
    for name, m in model.named_modules():
        cls = type(m).__name__
        if cls not in ("Linear", "Linear8bitLt", "Linear4bit"):
            continue
        if "lora_" in name:
            part = "lora adapter"
        elif "vision_tower" in name:
            part = "vision tower"
        elif "mm_projector" in name:
            part = "projector"
        elif name.split(".")[-1] == "lm_head":
            part = "lm_head"
        else:
            part = "language model"
        counts.setdefault(part, {}).setdefault(cls, 0)
        counts[part][cls] += 1
    print("=== linear layer types per part ===")
    for part, d in counts.items():
        print(f"  {part:<16} {d}")
    sys.stdout.flush()
    return counts


def load_model(precision: str = "fp16", adapter: str = "none", device: str = "cuda",
               skip_modules: Optional[List[str]] = None, verbose: bool = True,
               merged_dir: str = MERGED_DIR, adapter_path: Optional[str] = None):
    """Load FastVLM in the requested precision.

    adapter="none"   base model only
    adapter="lora"   locally trained LoRA adapter attached un-merged
    adapter="merged" adapter folded into the fp16 weights first, then loaded
                     in the requested precision

    Returns (model, tokenizer, info dict).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert precision in PRECISIONS, precision
    assert adapter in ADAPTERS, adapter
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required (bitsandbytes needs one)")
    info: Dict[str, object] = {"model_id": MODEL_ID, "precision": precision,
                               "adapter": adapter, "device": device}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    if adapter == "merged":
        source = ensure_merged_checkpoint(merged_dir, verbose=verbose, adapter_path=adapter_path)
    else:
        source = MODEL_ID
    info["weights_from"] = source

    qconf, skip = None, []
    if precision == "int8":
        from transformers import BitsAndBytesConfig
        skip = list(skip_modules) if skip_modules is not None else list(DEFAULT_SKIP_MODULES)
        qconf = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
    info["skip_modules"] = skip

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        source, trust_remote_code=True, torch_dtype=torch.float16,
        device_map={"": 0}, quantization_config=qconf,
    )
    info["load_base_s"] = round(time.time() - t0, 1)
    info["base_commit"] = getattr(model.config, "_commit_hash", None)

    if adapter == "lora":
        from peft import PeftModel
        adapter_dir = require_adapter(adapter_path)
        t0 = time.time()
        model = PeftModel.from_pretrained(model, adapter_dir)
        cast_lora_to(model, torch.float16)
        info["adapter_path"] = adapter_dir
        info["load_adapter_s"] = round(time.time() - t0, 1)
        info["lora_params"] = int(sum(p.numel() for n, p in model.named_parameters() if "lora_" in n))

    model.eval()
    if verbose:
        summarize_quantization(model)
    return model, tokenizer, info
