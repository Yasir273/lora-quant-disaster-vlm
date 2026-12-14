"""Score the llama.cpp GGUF CPU run against the labels and against the GPU runs.

From the repo root:  python gguf_cpu_check/compare.py
Uses the scoring of quant/evaluate_plus.py on the same 20 images as quant/cpu_timing.py.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "quant"))
import evaluate_plus as ep  # noqa: E402

keys, gt, _ = ep.load_ground_truth(os.path.join(ROOT, "Disaster_VQA"), None)
runs = {
    "GGUF Q4_K_M, CPU, 8 threads": os.path.join(ROOT, "gguf_cpu_check", "results", "result_q4km_t8.json"),
    "PyTorch 32 bit, CPU, 16 threads": os.path.join(ROOT, "results", "cpu_fp32_t16.json"),
    "PyTorch dynamic 8 bit, CPU, 16 threads": os.path.join(ROOT, "results", "cpu_dynint8_t16.json"),
}
gpu = {name: ep.load_predictions(os.path.join(ROOT, "results", f"preds_{name}.json"), keys)
       for name in ("fp16_lora", "int4_merged")}

print(f"{'run':40s} {'s/img':>6s} {'RAM GB':>7s}  vs labels   vs GPU 16 bit  vs GPU merge+4 bit")
for name, path in runs.items():
    r = json.load(open(path))
    p = r["predictions"]
    ks = list(p)
    def agree(ref):
        return "/".join(str(sum(ep.strict_match(ref[k].get(f, ""), p[k].get(f, "")) for k in ks))
                        for f in ep.CLOSED_FIELDS)
    lab = agree({k: gt[k] for k in ks})
    print(f"{name:40s} {r['median_s_per_image']:6.1f} {r['peak_rss_mb']/1000:7.1f}  {lab:10s}  "
          f"{agree(gpu['fp16_lora']):13s}  {agree(gpu['int4_merged'])}")
print("Fields: incident class / damage level / human presence, out of", len(ks), "images.")
