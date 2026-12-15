# Throwaway: split the merged fine-tuned Moondream2 (2024-04-02) into
#  text/  -> HF-style Phi-1.5 folder for convert_hf_to_gguf.py
#  mmproj-moondream-ft-f16.gguf -> SigLIP + MLP projector for llama.cpp (llava "mlp" graph)
import json, os, sys, glob, shutil, struct
import numpy as np
sys.path.insert(0, os.environ.get("GGUF_PY", "/app/gguf-py"))
import gguf

SRC, TOK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]   # model.safetensors, hf_cache root, out dir
DT = {"F16": np.float16, "F32": np.float32, "BF16": None}

def read_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    def get(k):
        h = hdr[k]; a, b = h["data_offsets"]; raw = mm[a:b]
        if h["dtype"] == "BF16":
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(h["shape"])
        return raw.view(DT[h["dtype"]]).reshape(h["shape"])
    return hdr, get, mm

hdr, get, MM = read_st(SRC)
names = sorted(hdr)
print("tensors:", len(names), " dtypes:", sorted({hdr[k]['dtype'] for k in names}))
lora_left = [k for k in names if "lora" in k]
assert not lora_left, f"LoRA tensors left in merged file: {lora_left[:3]}"

# ---------------- text model ----------------
txt = [k for k in names if k.startswith("text_model.")]
print("text tensors:", len(txt), "e.g.", txt[:3])
os.makedirs(f"{OUT}/text", exist_ok=True)
meta, off = {}, 0
for k in txt:
    nb = int(np.prod(hdr[k]["shape"])) * (2 if hdr[k]["dtype"] in ("F16", "BF16") else 4)
    meta[k[len("text_model."):]] = {"dtype": hdr[k]["dtype"], "shape": hdr[k]["shape"], "data_offsets": [off, off + nb]}
    off += nb
hb = json.dumps(meta).encode(); hb += b" " * (-len(hb) % 8)
with open(f"{OUT}/text/model.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(hb))); f.write(hb)
    for k in txt:
        h = hdr[k]; a, b = h["data_offsets"]
        f.write(MM[a:b].tobytes())
wte = hdr["text_model.transformer.embd.wte.weight"]["shape"]
nl = 1 + max(int(k.split(".")[3]) for k in txt if k.startswith("text_model.transformer.h."))
cfg = {"architectures": ["PhiForCausalLM"], "model_type": "phi", "vocab_size": wte[0], "hidden_size": wte[1],
       "intermediate_size": 4 * wte[1], "num_hidden_layers": nl, "num_attention_heads": 32,
       "partial_rotary_factor": 0.5, "rope_theta": 10000.0, "layer_norm_eps": 1e-5,
       "max_position_embeddings": 2048, "torch_dtype": "float16", "bos_token_id": 50256, "eos_token_id": 50256}
json.dump(cfg, open(f"{OUT}/text/config.json", "w"), indent=1)
print("text config:", cfg)
ref = glob.glob(f"{TOK}/hub/models--vikhyatk--moondream2/refs/2024-04-02")
snap = f"{TOK}/hub/models--vikhyatk--moondream2/snapshots/" + open(ref[0]).read().strip() if ref else None
cands = ([snap] if snap else []) + glob.glob(f"{TOK}/hub/models--vikhyatk--moondream2/snapshots/*")
snap = next(s for s in cands if os.path.exists(f"{s}/tokenizer.json"))
for fn in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json"):
    if os.path.exists(f"{snap}/{fn}"):
        shutil.copy(f"{snap}/{fn}", f"{OUT}/text/{fn}")
print("tokenizer from", snap, os.listdir(f"{OUT}/text"))

# ---------------- vision encoder + projector -> mmproj ----------------
vp = next(k[:-len("blocks.0.attn.qkv.weight")] for k in names if k.endswith("blocks.0.attn.qkv.weight"))
pp = next(k[:-len("fc1.weight")] for k in names if k.endswith("fc1.weight") and "projection" in k)
print("vision prefix:", vp, " projector prefix:", pp)
f16 = lambda a: np.ascontiguousarray(a, dtype=np.float16)
f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
pe_w = get(vp + "patch_embed.linear.weight")          # (1152, 588) = (c p1 p2)
D = pe_w.shape[0]; P = int(round((pe_w.shape[1] / 3) ** 0.5))
pos = get(vp + "pos_embed").reshape(-1, D); grid = int(round(pos.shape[0] ** 0.5))
nb = 1 + max(int(k[len(vp):].split(".")[1]) for k in names if k.startswith(vp + "blocks."))
ff = hdr[vp + "blocks.0.mlp.fc1.weight"]["shape"][0]
proj_out = hdr[pp + "fc2.weight"]["shape"][0]
print(f"vision: dim {D}, patch {P}, grid {grid} -> image {grid*P}, blocks {nb}, ffn {ff}, proj -> {proj_out}")
w = gguf.GGUFWriter(f"{OUT}/mmproj-moondream-ft-f16.gguf", "clip")
w.add_bool("clip.has_text_encoder", False); w.add_bool("clip.has_vision_encoder", True)
w.add_bool("clip.has_llava_projector", True); w.add_string("clip.projector_type", "mlp")
w.add_file_type(1); w.add_name("moondream2-2024-04-02-disaster-ft-merged")
w.add_uint32("clip.vision.image_size", grid * P); w.add_uint32("clip.vision.patch_size", P)
w.add_uint32("clip.vision.embedding_length", D); w.add_uint32("clip.vision.feed_forward_length", ff)
w.add_uint32("clip.vision.projection_dim", proj_out); w.add_uint32("clip.vision.attention.head_count", 16)
w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6); w.add_uint32("clip.vision.block_count", nb)
w.add_array("clip.vision.feature_layer", [nb])        # use every block (llava default drops the last one)
w.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5]); w.add_array("clip.vision.image_std", [0.5, 0.5, 0.5])
w.add_bool("clip.use_gelu", True)
w.add_tensor("v.patch_embd.weight", f16(pe_w.reshape(D, 3, P, P)))
w.add_tensor("v.patch_embd.bias", f32(get(vp + "patch_embed.linear.bias")))
w.add_tensor("v.position_embd.weight", f32(pos))
for i in range(nb):
    b = f"{vp}blocks.{i}."
    qkv_w, qkv_b = get(b + "attn.qkv.weight"), get(b + "attn.qkv.bias")
    for j, n in enumerate("qkv"):
        w.add_tensor(f"v.blk.{i}.attn_{n}.weight", f16(qkv_w[j * D:(j + 1) * D]))
        w.add_tensor(f"v.blk.{i}.attn_{n}.bias", f32(qkv_b[j * D:(j + 1) * D]))
    for src, dst in (("attn.proj", "attn_out"), ("mlp.fc1", "ffn_up"), ("mlp.fc2", "ffn_down")):
        w.add_tensor(f"v.blk.{i}.{dst}.weight", f16(get(b + src + ".weight")))
        w.add_tensor(f"v.blk.{i}.{dst}.bias", f32(get(b + src + ".bias")))
    for src, dst in (("norm1", "ln1"), ("norm2", "ln2")):
        w.add_tensor(f"v.blk.{i}.{dst}.weight", f32(get(b + src + ".weight")))
        w.add_tensor(f"v.blk.{i}.{dst}.bias", f32(get(b + src + ".bias")))
w.add_tensor("v.post_ln.weight", f32(get(vp + "norm.weight"))); w.add_tensor("v.post_ln.bias", f32(get(vp + "norm.bias")))
for src, dst in (("fc1", "mm.0"), ("fc2", "mm.2")):
    w.add_tensor(dst + ".weight", f16(get(pp + src + ".weight"))); w.add_tensor(dst + ".bias", f32(get(pp + src + ".bias")))
used = {k for k in names if k.startswith("text_model.") or k.startswith(vp) or k.startswith(pp)}
print("tensors not used:", [k for k in names if k not in used])
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print("DONE prep")
