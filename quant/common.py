"""
Shared helpers for the DisasterVQA quantization experiments (Moondream 2B + LoRA).

Everything that must stay identical to the provided starter work
lives here so that every run uses the same model revision, adapter, questions,
prompt format and decoding settings:

  * base model  : vikhyatk/moondream2, revision 2024-04-02 (pinned, custom code)
  * adapter     : yasir273/moondream-ft-disaster-VQA (PEFT LoRA r=64, alpha=16,
                  target_modules = proj, fc1, fc2, Wqkv, out_proj -> the text model
                  AND the vision encoder both carry LoRA weights)
  * inference   : model.answer_question(model.encode_image(img), question, tokenizer=tokenizer)
                  -> prompt "<image>\n\nQuestion: {q}\n\nAnswer:", greedy decoding,
                     max_new_tokens=512 (defaults of the custom code; nothing overridden)
  * questions   : the five questions of the original notebook, in the same order
  * prediction  : list of dicts in val.json key order with the five answer fields,
                  exactly what evaluate.py zips against Disaster_VQA/val.json

The study compares 16-bit (fp16) with 8-bit (int8, bitsandbytes LLM.int8).
int4 is still accepted by the loaders but is not part of the planned runs.

Nothing in here changes training, prompts or scoring.
"""
from __future__ import annotations

import json
import os
import platform
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

MODEL_ID = "vikhyatk/moondream2"
MD_REVISION = "2024-04-02"          # same revision as the fine-tuning notebook
ADAPTER_ID = "yasir273/moondream-ft-disaster-VQA"

# Order matters: index i of QUESTIONS maps to index i of FIELDS, exactly as the
# original DisasterVQA Dataset class enumerates the annotation dict.
QUESTIONS = [
    "Classify the incident out of possible classes (collapsed_building, fire, flood, normal, traffic_incident) happening in the scene?",
    "Damage level? (none / low / medium / high)",
    "Identify damaged objects?",
    "Human presence? (none / visible / uncertain)",
    "Give a small 50 words analysis of scene?",
]
FIELDS = ["incident_class", "damage_level", "damaged_objects", "human_presence", "scene_analysis"]

# Modules that stay in fp16 when quantizing: the whole vision tower (encoder +
# projection) and the LM head. transformers' bitsandbytes integration matches
# these names as *substrings* of the dotted module path, so "vision_encoder"
# covers vision_encoder.encoder.* and vision_encoder.projection.*.
# discover_vision_modules() re-derives this list from model.named_modules().
DEFAULT_SKIP_MODULES = ["vision_encoder", "lm_head"]

PRECISIONS = ("fp16", "int8", "int4")
# none   : base model only
# lora   : adapter attached and left un-merged (the original inference setup)
# merged : adapter folded into the fp16 weights first, then loaded in the
#          requested precision ("merge, then quantize")
ADAPTERS = ("none", "lora", "merged")
MERGED_DIR = "merged_fp16"          # local folder holding the merged fp16 checkpoint


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def library_versions() -> Dict[str, str]:
    import torch
    v = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "none",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }
    for name in ("transformers", "peft", "bitsandbytes", "accelerate", "torchvision", "numpy"):
        try:
            v[name] = __import__(name).__version__
        except Exception:
            v[name] = "not installed"
    return v


def print_versions() -> Dict[str, str]:
    v = library_versions()
    print("=== environment ===")
    for k, val in v.items():
        print(f"  {k:<13} {val}")
    print(f"  model         {MODEL_ID} @ {MD_REVISION}")
    print(f"  adapter       {ADAPTER_ID}")
    sys.stdout.flush()
    return v


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_val(data_dir: str = "Disaster_VQA") -> Tuple[List[str], Dict[str, dict], str]:
    """Returns (ordered image keys, gt dict, image root) for the validation split.

    val.json is a one-element list holding {"<class>/<file>.jpg": {5 fields}}.
    Key order is preserved because evaluate.py pairs predictions by position.
    """
    val_json = os.path.join(data_dir, "val.json")
    with open(val_json, "r") as f:
        gt = json.load(f)[0]
    keys = list(gt.keys())
    img_root = os.path.join(data_dir, "Disaster_VQA_val")
    missing = [k for k in keys if not os.path.exists(os.path.join(img_root, k))]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(keys)} validation images are missing under {img_root}, "
            f"e.g. {missing[:3]}"
        )
    return keys, gt, img_root


def load_image(path: str):
    """Load an RGB PIL image the way the fine-tuning notebook did (cv2, BGR->RGB),
    falling back to PIL if OpenCV is not installed."""
    try:
        import cv2
        from PIL import Image
        arr = cv2.imread(path)
        if arr is None:
            raise ValueError(f"cv2 could not read {path}")
        return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    except ImportError:
        from PIL import Image
        return Image.open(path).convert("RGB")


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def discover_vision_modules(verbose: bool = True) -> List[str]:
    """Instantiate the architecture on the meta device (downloads only the
    config + custom code, no weights) and derive the module names to keep
    unquantized from model.named_modules().

    Returns the top-level child names containing 'vision' plus 'lm_head'.
    """
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(MODEL_ID, revision=MD_REVISION, trust_remote_code=True)
    with init_empty_weights():
        skeleton = AutoModelForCausalLM.from_config(config, trust_remote_code=True, code_revision=MD_REVISION)

    top = [name for name, _ in skeleton.named_children()]
    vision = [n for n in top if "vision" in n.lower()]

    def under_vision(n: str) -> bool:
        return any(n == v or n.startswith(v + ".") for v in vision)

    n_vis_linear = sum(1 for n, m in skeleton.named_modules()
                       if isinstance(m, torch.nn.Linear) and under_vision(n))
    n_txt_linear = sum(1 for n, m in skeleton.named_modules()
                       if isinstance(m, torch.nn.Linear) and not under_vision(n))
    if verbose:
        print("=== model.named_modules() (top level) ===")
        for n in top:
            print(f"  {n}: {type(getattr(skeleton, n)).__name__}")
        print(f"  -> vision modules kept in fp16: {vision}  ({n_vis_linear} nn.Linear layers)")
        print(f"  -> language-model nn.Linear layers eligible for quantization: {n_txt_linear}")
        print("  -> also skipping 'lm_head' (output head stays fp16, standard bnb practice)")
        sys.stdout.flush()
    skip = list(vision) + ["lm_head"]
    if not vision:
        print(f"  [warn] no module with 'vision' in its name found; using {DEFAULT_SKIP_MODULES}")
        skip = list(DEFAULT_SKIP_MODULES)
    del skeleton
    return skip


def build_quant_config(precision: str, skip_modules: List[str]):
    import torch
    from transformers import BitsAndBytesConfig

    if precision == "int4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,   # T4 has no bfloat16
            llm_int8_skip_modules=list(skip_modules),
        )
    if precision == "int8":
        return BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=list(skip_modules),
        )
    return None


def point_auto_map_at_hub(cfg_path: str, repo_id: str) -> None:
    """A model saved with save_pretrained() after loading custom code from the
    hub must keep pointing at that hub repo for its code; otherwise
    transformers looks for the .py files inside the local folder."""
    with open(cfg_path, "r") as f:
        cfg = json.load(f)
    auto_map = cfg.get("auto_map", {})
    changed = False
    for k, v in list(auto_map.items()):
        if isinstance(v, str) and "--" not in v:
            auto_map[k] = f"{repo_id}--{v}"
            changed = True
    if changed:
        cfg["auto_map"] = auto_map
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)


def ensure_merged_checkpoint(merged_dir: str = MERGED_DIR, verbose: bool = True,
                             adapter_path: Optional[str] = None) -> str:
    """Create (once) a local fp16 checkpoint with the LoRA adapter folded into
    the base weights, and return its path.

    This is the first half of "merge, then quantize": the merged weights are
    saved in fp16 and later loaded through bitsandbytes like any other model.
    The folder is about 3.7 GB and is reused on later calls.
    """
    import gc
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    cfg_path = os.path.join(merged_dir, "config.json")
    done_flag = os.path.join(merged_dir, "MERGED_OK")
    if os.path.exists(cfg_path) and os.path.exists(done_flag):
        if verbose:
            print(f"merged checkpoint found at {merged_dir}")
        return merged_dir

    if not torch.cuda.is_available():
        raise RuntimeError("Building the merged checkpoint needs a GPU")
    if verbose:
        print(f"=== building merged fp16 checkpoint in {merged_dir} (one-off) ===")
        sys.stdout.flush()

    base = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MD_REVISION, trust_remote_code=True,
        torch_dtype=torch.float16, device_map={"": 0},
    )
    adapter_src = adapter_path or ADAPTER_ID
    peft_model = PeftModel.from_pretrained(base, adapter_src)
    n_lora = sum(1 for n, _ in peft_model.named_parameters() if "lora_" in n)
    merged = peft_model.merge_and_unload()
    left = [n for n, _ in merged.named_parameters() if "lora_" in n]
    if left:
        raise RuntimeError(f"merge_and_unload left {len(left)} LoRA tensors behind, e.g. {left[:3]}")
    os.makedirs(merged_dir, exist_ok=True)
    merged.save_pretrained(merged_dir)
    point_auto_map_at_hub(cfg_path, MODEL_ID)

    with open(done_flag, "w") as f:
        f.write(f"base={MODEL_ID}@{MD_REVISION}\nadapter={adapter_src}\nlora_tensors_merged={n_lora}\n")
    if verbose:
        print(f"  merged {n_lora} LoRA tensors; checkpoint saved")
        sys.stdout.flush()

    del merged, peft_model, base
    gc.collect()
    torch.cuda.empty_cache()
    return merged_dir


def load_model(precision: str = "fp16", adapter: str = "none", device: str = "cuda",
               skip_modules: Optional[List[str]] = None, verbose: bool = True,
               merged_dir: str = MERGED_DIR, adapter_path: Optional[str] = None):
    """Load Moondream at the pinned revision in the requested precision.

    adapter="none"   base model only
    adapter="lora"   LoRA adapter attached un-merged (the original inference cell)
    adapter="merged" weights with the adapter already folded in (see
                     ensure_merged_checkpoint), loaded in the requested precision

    Returns (model, tokenizer, info dict).

    GPU: fp16 | int8 (LLM.int8) | int4 (NF4) via bitsandbytes. By default the
         vision tower and lm_head stay fp16; pass skip_modules=["lm_head"] to
         quantize the vision tower as well.
    CPU: fp32 weights only.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert precision in PRECISIONS, precision
    assert adapter in ADAPTERS, adapter
    info: Dict[str, object] = {"precision": precision, "adapter": adapter, "device": device}

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MD_REVISION)

    if adapter == "merged":
        source = ensure_merged_checkpoint(merged_dir, verbose=verbose, adapter_path=adapter_path)
        # weights come from the local folder, model code from the pinned hub revision
        src_kwargs = {"trust_remote_code": True, "code_revision": MD_REVISION}
    else:
        source = MODEL_ID
        src_kwargs = {"trust_remote_code": True, "revision": MD_REVISION}
    info["weights_from"] = source

    t0 = time.time()
    if device == "cpu":
        model = AutoModelForCausalLM.from_pretrained(source, torch_dtype=torch.float32, **src_kwargs)
        info["skip_modules"] = []
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for fp16/int8/int4 runs (bitsandbytes needs a GPU)")
        if precision == "fp16":
            qconf, skip = None, []
        else:
            skip = skip_modules if skip_modules is not None else discover_vision_modules(verbose=verbose)
            qconf = build_quant_config(precision, skip)
        info["skip_modules"] = skip
        if precision == "int4":
            # accelerate >= 0.33 assumes a 4-bit model can be moved with .to()
            # (true from bitsandbytes 0.43.2 with newer transformers), but the
            # pinned transformers 4.36.2 refuses .to() on any bitsandbytes model.
            # Make accelerate attach device hooks instead, as it does for 8-bit.
            import accelerate.big_modeling as _big_modeling
            _big_modeling.is_bnb_available = lambda *a, **k: False
        model = AutoModelForCausalLM.from_pretrained(
            source,
            torch_dtype=torch.float16,
            device_map={"": 0},
            quantization_config=qconf,
            **src_kwargs,
        )
    info["load_base_s"] = round(time.time() - t0, 1)

    if adapter == "lora":
        from peft import PeftModel
        t0 = time.time()
        model = PeftModel.from_pretrained(model, adapter_path or ADAPTER_ID)
        info["load_adapter_s"] = round(time.time() - t0, 1)
        info["lora_params"] = int(sum(p.numel() for n, p in model.named_parameters() if "lora_" in n))

    model.eval()                       # disables the adapter's LoRA dropout (0.1)
    if verbose:
        summarize_quantization(model)
    return model, tokenizer, info


def summarize_quantization(model) -> Dict[str, Dict[str, int]]:
    """Count nn.Linear vs bitsandbytes layers per top-level block: a sanity
    check that only the language model was quantized."""
    counts: Dict[str, Dict[str, int]] = {}
    for name, m in model.named_modules():
        cls = type(m).__name__
        if cls in ("Linear", "Linear8bitLt", "Linear4bit"):
            parts = name.split(".")
            if parts[:2] == ["base_model", "model"]:      # strip PEFT wrapper prefix
                parts = parts[2:]
            top = parts[0] if parts else "?"
            counts.setdefault(top, {}).setdefault(cls, 0)
            counts[top][cls] += 1
    print("=== linear layer types per top-level module ===")
    for top, d in counts.items():
        print(f"  {top:<16} {d}")
    sys.stdout.flush()
    return counts


def model_size_mb(model) -> Dict[str, float]:
    """Weight size in MB: transformers' get_memory_footprint (params + buffers
    as stored, so 4-bit packed tensors count as uint8) and the serialized
    state_dict size (robust for dynamically-quantized CPU models)."""
    import io
    import torch
    out: Dict[str, float] = {}
    try:
        out["get_memory_footprint_mb"] = round(model.get_memory_footprint() / 2**20, 1)
    except Exception as e:
        out["get_memory_footprint_mb"] = float("nan")
        out["get_memory_footprint_error"] = str(e)[:200]
    try:
        buf = io.BytesIO()
        torch.save(model.state_dict(), buf)
        out["state_dict_mb"] = round(buf.getbuffer().nbytes / 2**20, 1)
    except Exception as e:
        out["state_dict_mb"] = float("nan")
        out["state_dict_error"] = str(e)[:200]
    return out


# --------------------------------------------------------------------------- #
# Inference (identical call to the original notebook)
# --------------------------------------------------------------------------- #
def encode_image(model, image):
    return model.encode_image(image)


def answer(model, tokenizer, image_embeds, question: str) -> str:
    # No extra kwargs on purpose: the custom code's defaults are greedy decoding
    # with max_new_tokens=512, which is what produced the original numbers.
    return model.answer_question(image_embeds, question, tokenizer=tokenizer)


def answer_all(model, tokenizer, image) -> Dict[str, str]:
    emb = encode_image(model, image)
    return {field: answer(model, tokenizer, emb, q) for field, q in zip(FIELDS, QUESTIONS)}
