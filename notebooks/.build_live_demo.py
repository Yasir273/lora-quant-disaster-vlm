"""Builds notebooks/live_demo.ipynb (no outputs; it is meant to be run live)."""
import json, sys

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# CS-878 Deep Learning — Group Project, Live Demo
## Disaster assessment with a fine-tuned Moondream2: 16-bit vs 8-bit vs 4-bit on images you choose

**Presented by:** Muhammad Yasir (493399), on behalf of the project group
**Group members:** Muhammad Yasir (493399), Rabia Luqman (582753), Muhammad Nabeel (539428)
**Program / Section:** MS(IT) 2K24
**Instructor:** Dr. Hashir Kiani

**How this notebook runs:** the project's Docker image `dlproject-gpu` (PyTorch 2.7 + CUDA 12.8, transformers 4.36.2,
bitsandbytes 0.45.5) with JupyterLab, on an NVIDIA RTX PRO 1000 Blackwell laptop GPU (8 GB). Steps that use the GPU are
marked **[GPU]**. Every step prints `STEP i/6` so you can follow it live. Total time is about 3 to 5 minutes for 4 images.

**What happens**
1. Environment and GPU check
2. The audience picks images: paste Wikimedia links (or drop files into a folder)
3. Download and show the chosen images
4. **[GPU]** The fine-tuned model answers five questions about each image, at 16-bit, 8-bit and 4-bit
5. Answers side by side, with differences highlighted
6. Speed and memory of the three versions, next to our full validation results
""")

md(r"""
## 1. Environment and GPU check
""")

code(r"""
print("STEP 1/6: checking the environment and the GPU...", flush=True)
import os, sys, re, json, time, shutil, subprocess, urllib.request, urllib.parse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from IPython.display import display, Markdown

ROOT = Path.cwd() if (Path.cwd() / "quant").exists() else Path.cwd().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "quant"))
import torch, transformers, peft, bitsandbytes
print(f"project folder : {ROOT}")
print(f"python {sys.version.split()[0]} | torch {torch.__version__} | transformers {transformers.__version__} | "
      f"peft {peft.__version__} | bitsandbytes {bitsandbytes.__version__}")
assert torch.cuda.is_available(), "No GPU visible: start the container with --gpus all"
print(f"GPU            : {torch.cuda.get_device_name(0)}, "
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
print("merged model   :", "found" if (ROOT / "merged_fp16" / "MERGED_OK").exists()
      else "NOT FOUND (8-bit and 4-bit will build it first, about 2 extra minutes)")

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False})
PREC = ["fp16", "int8", "int4"]
PREC_LABEL = {"fp16": "16-bit (baseline)", "int8": "8-bit (merged)", "int4": "4-bit NF4 (merged)"}
PREC_COLOR = {"fp16": "#f47230", "int8": "#ee7fac", "int4": "#6a4ce2"}
print("STEP 1/6 done.")
""")

md(r"""
## 2. Pick the images

**Audience choice.** Go to Wikimedia Commons (for example the categories *Aerial photographs of floods*,
*Aerial photographs of wildfires*, *Buildings collapsed by earthquakes*) and paste up to 4 links below. Any of these work:

* the file page, e.g. `https://commons.wikimedia.org/wiki/File:Haiti_earthquake_damage.jpg`
* just the file name, e.g. `File:Haiti_earthquake_damage.jpg`
* the direct image link (`https://upload.wikimedia.org/...jpg`) or any other direct `.jpg` / `.png` link

**Fallback (no internet, or Wikimedia says "too many requests"):** right-click the image, *Save image as*, into the
`demo_images` folder of the project, and run the next cell anyway: every image already in that folder is used.
Set `USE_BACKUP = True` to use the 6 images we tested before (`new_images`).
""")

code(r"""
IMAGE_LINKS = [
    # paste the audience's choices here, one per line, in quotes, e.g.
    # "https://commons.wikimedia.org/wiki/File:Haiti_earthquake_damage.jpg",
]
USE_BACKUP = False            # True = also use the 6 images from new_images/
MAX_IMAGES = 6                # keeps the demo short
""")

md(r"""
## 3. Download and show the chosen images
""")

code(r"""
print("STEP 2/6: downloading the chosen images...", flush=True)
DEMO = ROOT / "demo_images"
DEMO.mkdir(exist_ok=True)
for old in DEMO.glob("predictions_*.json"):        # results from a previous run
    old.unlink()
UA = {"User-Agent": "CS878-class-demo/1.0 (educational use)"}

def file_title(link):
    # Return 'File:Name.jpg' for Wikimedia file pages or bare names, else None
    link = link.strip()
    m = re.search(r"/wiki/(File:[^?#]+)", link)
    if m:
        return urllib.parse.unquote(m.group(1)).replace("_", " ")
    if link.lower().startswith("file:"):
        return "File:" + link[5:].replace("_", " ")
    return None

def wikimedia_info(title):
    # Ask the Wikipedia API (it serves Commons files) for a 1280-px copy, the licence and the author
    q = urllib.parse.urlencode({"action": "query", "format": "json", "prop": "imageinfo", "titles": title,
                                "iiprop": "url|extmetadata", "iiurlwidth": "1280",
                                "iiextmetadatafilter": "LicenseShortName|Artist"})
    req = urllib.request.Request("https://en.wikipedia.org/w/api.php?" + q, headers=UA)
    page = next(iter(json.load(urllib.request.urlopen(req, timeout=30))["query"]["pages"].values()))
    if "imageinfo" not in page:
        raise ValueError(f"{title} not found on Wikimedia")
    ii = page["imageinfo"][0]; meta = ii.get("extmetadata", {})
    clean = lambda k: re.sub("<[^>]+>", "", meta.get(k, {}).get("value", "")).strip()[:80]
    url = (ii.get("thumburl") or ii["url"]).split("?")[0]
    url = url.replace("https://thumb.wikimedia.org/", "https://upload.wikimedia.org/")
    return url, clean("LicenseShortName"), clean("Artist")

def download(url, dest, tries=4):
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            data = urllib.request.urlopen(req, timeout=60).read()
            if not data[:3] == b"\xff\xd8\xff" and not data[:8] == b"\x89PNG\r\n\x1a\n":
                raise ValueError("not a JPEG/PNG (probably an error page)")
            dest.write_bytes(data); return True
        except Exception as e:
            wait = 5 * 2 ** attempt
            code_ = getattr(e, "code", "")
            print(f"   attempt {attempt + 1} failed ({code_ or e}); waiting {wait}s...", flush=True)
            time.sleep(wait)
    return False

credits = {}
for i, link in enumerate(IMAGE_LINKS[:MAX_IMAGES], 1):
    title = file_title(link)
    try:
        if title:
            url, lic, artist = wikimedia_info(title)
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", title[5:])[:60]
        else:
            url, lic, artist = link.strip(), "", ""
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(urllib.parse.urlparse(url).path).name)[:60] or f"image{i}.jpg"
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            name += ".jpg"
        dest = DEMO / name
        print(f"[{i}/{len(IMAGE_LINKS[:MAX_IMAGES])}] {name}", flush=True)
        if dest.exists() or download(url, dest):
            credits[name] = f"{artist} ({lic})" if lic else "own choice"
            print("   ok", flush=True)
        else:
            print(f"   !!! could not download. Save it by hand into {DEMO} (right-click, Save image as) and rerun.")
        time.sleep(2)                                   # be gentle with Wikimedia (avoids error 429)
    except Exception as e:
        print(f"   !!! {link}: {e}. Save it by hand into {DEMO} and rerun this cell.")

if USE_BACKUP and (ROOT / "new_images").exists():
    for p in (ROOT / "new_images").glob("*.jpg"):
        if not (DEMO / p.name).exists():
            shutil.copy(p, DEMO / p.name)
    print("added the backup images from new_images/")

IMAGES = sorted(p.name for p in DEMO.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:MAX_IMAGES]
assert IMAGES, f"No images yet: paste links above, or save images into {DEMO}, then rerun."
print(f"STEP 2/6 done: {len(IMAGES)} images ready in {DEMO.name}/")
""")

code(r"""
print("STEP 3/6: the images the model will see", flush=True)
n = len(IMAGES); cols = min(n, 3); rows = int(np.ceil(n / cols))
fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows), squeeze=False)
for ax in axes.flat: ax.axis("off")
for ax, name in zip(axes.flat, IMAGES):
    im = Image.open(DEMO / name).convert("RGB")
    ax.imshow(im); ax.set_title(f"{name}\n{im.width}x{im.height}  {credits.get(name, '')}", fontsize=8.5)
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. The model answers  **[GPU]**

The same five questions the model was fine-tuned on are asked for every image:
1. incident class (collapsed_building / fire / flood / normal / traffic_incident), 2. damage level (none / low / medium / high),
3. damaged objects, 4. human presence (none / visible / uncertain), 5. a short scene analysis.

Each precision is loaded in its own process (so GPU memory is freed in between), and progress is streamed below:
`16-bit` is the fine-tuned model with its adapter; `8-bit` and `4-bit` use the adapter merged into the weights first,
the best pipelines from our experiments.
""")

code(r"""
print("STEP 4/6: running the model at 16-bit, 8-bit and 4-bit [GPU]", flush=True)
STEP_T = {}
for k, p in enumerate(PREC, 1):
    print(f"\n{'=' * 25} ({k}/3) {PREC_LABEL[p]} {'=' * 25}", flush=True)
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, "-u", "quant/predict_images.py", "--images", str(DEMO),
                             "--precisions", p, "--_child"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT)
    for line in proc.stdout:
        if "Warning" in line or "warnings.warn" in line or "_register_pytree_node" in line:
            continue                                      # hide library deprecation noise
        print(line, end="", flush=True)
    proc.wait()
    STEP_T[p] = time.time() - t0
    print(f"--> {PREC_LABEL[p]} finished in {STEP_T[p]:.0f}s (exit code {proc.returncode})", flush=True)
print("\nSTEP 4/6 done.")
""")

md(r"""
## 5. Answers side by side
""")

code(r"""
print("STEP 5/6: comparing the answers", flush=True)
RUN = {p: json.loads((DEMO / f"predictions_{p}.json").read_text()) for p in PREC if (DEMO / f"predictions_{p}.json").exists()}
missing = [p for p in PREC if p not in RUN]
if missing: print("!!! no results for", missing, "- see the messages in step 4")
SHORT = ["incident_class", "damage_level", "human_presence"]
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9_\s]", " ", str(s).lower())).strip()

rows = []
for name in IMAGES:
    for f in SHORT:
        vals = {PREC_LABEL[p]: norm(RUN[p]["answers"].get(name, {}).get(f, "-")) for p in RUN}
        rows.append({"image": name, "question": f, **vals, "all agree": len(set(vals.values())) == 1})
side = pd.DataFrame(rows).set_index(["image", "question"])

def mark(row):
    return ["" if row["all agree"] else "background-color: #fde2e1"] * len(row)
display(side.style.apply(mark, axis=1))
agree = side["all agree"].mean() * 100
print(f"The three precisions give the same short answer in {agree:.0f}% of cases "
      f"({side['all agree'].sum()} of {len(side)}). Red rows differ.")
""")

code(r"""
# Every image with all five answers from each precision
for name in IMAGES:
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.imshow(Image.open(DEMO / name).convert("RGB")); ax.axis("off"); ax.set_title(name, fontsize=9)
    plt.show()
    t = pd.DataFrame({PREC_LABEL[p]: {f: RUN[p]["answers"].get(name, {}).get(f, "") for f in
                      ["incident_class", "damage_level", "damaged_objects", "human_presence", "scene_analysis"]}
                      for p in RUN})
    with pd.option_context("display.max_colwidth", 300):
        display(t)
""")

md(r"""
## 6. Speed and memory

Measured just now on these images (batch size 1, all five questions per image). For comparison, the last chart shows
what we measured on the full 257-image validation set in the main experiment.
""")

code(r"""
print("STEP 6/6: speed and memory", flush=True)
perf = pd.DataFrame({PREC_LABEL[p]: {
    "load time s": RUN[p].get("load_s"),
    "mean s/image": round(np.mean(list(RUN[p]["seconds"].values())), 2),
    "GPU memory after load MB": RUN[p].get("gpu_after_load_mb"),
    "peak GPU memory MB": RUN[p]["peak_gpu_mb"]} for p in RUN}).T
base = perf.iloc[0]
perf["speed vs 16-bit"] = (base["mean s/image"] / perf["mean s/image"]).map(lambda v: f"{v:.2f}x")
perf["memory vs 16-bit"] = (perf["peak GPU memory MB"] / base["peak GPU memory MB"]).map(lambda v: f"{v:.2f}x")
display(perf)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
names = list(perf.index); cols_ = [PREC_COLOR[p] for p in RUN]
for ax, col, ttl, fmt in [(axes[0], "mean s/image", "Time per image (s), this demo", "{:.1f}"),
                          (axes[1], "peak GPU memory MB", "Peak GPU memory (MB), this demo", "{:,.0f}")]:
    ax.barh(names, perf[col], color=cols_, height=0.6)
    for y, v in enumerate(perf[col]): ax.text(v, y, " " + fmt.format(v), va="center", fontsize=9)
    ax.invert_yaxis(); ax.set_title(ttl); ax.set_xlim(0, perf[col].max() * 1.25)
plt.tight_layout(); plt.show()
""")

code(r"""
# Context: accuracy of the same three versions on the full 257-image validation set (main experiment)
S = ROOT / "results" / "summary.json"
if S.exists():
    summ = json.loads(S.read_text())
    tag = {"fp16": "fp16_lora", "int8": "int8_merged", "int4": "int4_merged"}
    acc = pd.DataFrame({PREC_LABEL[p]: {k: round(100 * summ["runs"][tag[p]]["fields"][k]["strict_acc"], 1)
                        for k in SHORT} for p in PREC if tag[p] in summ["runs"]}).T
    acc.columns = ["incident class %", "damage level %", "human presence %"]
    display(Markdown("**Accuracy on the 257 validation images (main experiment):**")); display(acc)
    fig, ax = plt.subplots(figsize=(9, 3)); w = 0.25; x = np.arange(3)
    for i, p in enumerate([p for p in PREC if PREC_LABEL[p] in acc.index]):
        v = acc.loc[PREC_LABEL[p]].values
        ax.bar(x + (i - 1) * w, v, w * 0.9, color=PREC_COLOR[p], label=PREC_LABEL[p])
    ax.set_xticks(x, ["Incident class", "Damage level", "Human presence"]); ax.set_ylim(0, 105)
    ax.set_ylabel("%"); ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("Validation accuracy: compression keeps the fine-tuned accuracy"); plt.tight_layout(); plt.show()
print("STEP 6/6 done. Demo complete.")
""")

md(r"""
## Takeaways

* The fine-tuned model names the disaster type and the damage level in one or two words, at every precision.
* 8-bit and 4-bit mostly give the **same answers** as 16-bit; where they differ it is usually human presence, where
  the model is least sure (in our full experiment the compressed versions kept 96 to 100% of the fine-tuning gain).
* **Merged, then 4-bit** is the best trade-off: about half the memory of 16-bit and no slower.
* Images chosen by the audience can look quite different from the AIDER training images (angle, resolution, region),
  so mistakes here are a fair test of how well the model generalises.

## References
[1] Vikhyat Korrapati, *Moondream2* (revision 2024-04-02), https://huggingface.co/vikhyatk/moondream2
[2] T. Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*, NeurIPS 2022.
[3] T. Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (NF4), NeurIPS 2023.
[4] C. Kyrkou and T. Theocharides, *EmergencyNet / AIDER dataset*, https://zenodo.org/records/3888300
Images: Wikimedia Commons; author and licence are shown above each image when available.

### AI-use declaration
I used an AI assistant (Claude, Anthropic) to help write the code of this notebook. The group chose the experiments,
ran every cell, checked the outputs and wrote the conclusions.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"d{i:02d}"
json.dump(nb, open(sys.argv[1], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("wrote", sys.argv[1], len(cells), "cells")
