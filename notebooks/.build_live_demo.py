"""Builds notebooks/live_demo.ipynb (no outputs; it is meant to be run live)."""
import json

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# CS-878 Deep Learning — Group Project, Live Demo
## Disaster assessment on images you choose: Moondream2 and FastVLM, 16-bit against merge-then-4-bit

**Presented by:** Muhammad Yasir (493399), on behalf of the project group
**Group members:** Muhammad Yasir (493399), Rabia Luqman (582753), Muhammad Nabeel (539428)
**Program / Section:** MS(IT) 2K24
**Instructor:** Dr. Hashir Kiani

**The final project's result in one line:** merging the LoRA adapter and then quantizing to 4 bits is the best setting for
both models, and FastVLM 0.5B with this setting uses the fewest resources at similar accuracy, which makes it the
strongest candidate for edge devices. This demo shows that on new images, live.

**How this notebook runs:** in the project's Docker image `dlproject-gpu` (Moondream2: PyTorch 2.7 + CUDA 12.8,
transformers 4.36.2, bitsandbytes 0.45.5) with JupyterLab, on an NVIDIA RTX PRO 1000 Blackwell laptop GPU (8 GB).
FastVLM needs newer libraries, so step 5 runs it in the second image `dlproject-fastvlm` with one command in another
PowerShell window; the notebook waits and picks up its answers. Steps that use the GPU are marked **[GPU]**. Every step
prints `STEP i/8`. Total time is about 6 to 10 minutes for 4 to 6 images.

**What happens**
1. Environment and GPU check
2. The audience picks images: paste Wikimedia links (or drop files into a folder)
3. Download and show the chosen images
4. **[GPU]** Moondream2 1.86B answers five questions about each image: 16-bit, merge-then-8-bit, merge-then-4-bit
5. **[GPU]** FastVLM 0.5B answers the same questions: 16-bit and merge-then-4-bit (second container)
6. All answers side by side, with differences highlighted
7. Speed and memory of every version on these images
8. The final project's charts, rebuilt from our saved results (accuracy, speed and memory, training loss, CPU check)
""")

md(r"""
## 1. Environment and GPU check
""")

code(r"""
print("STEP 1/8: checking the environment and the GPU...", flush=True)
import warnings                                   # hide library deprecation notices (not errors) in the demo
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=".*IProgress not found.*")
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
# Every version shown in the demo: (model, precision). 8-bit is kept for Moondream2 to show the
# finding that bitsandbytes 8-bit is slower than 16-bit; set SHOW_8BIT = False to skip it.
SHOW_8BIT = True
MD_PREC = ["fp16", "int8", "int4"] if SHOW_8BIT else ["fp16", "int4"]
FV_PREC = ["fp16", "int4"]
RUNS = [("moondream", p) for p in MD_PREC] + [("fastvlm", p) for p in FV_PREC]
MODEL_NAME = {"moondream": "Moondream2", "fastvlm": "FastVLM"}
PREC_NAME = {"fp16": "16-bit", "int8": "merge, 8-bit", "int4": "merge, 4-bit"}
LABEL = {r: f"{MODEL_NAME[r[0]]} {PREC_NAME[r[1]]}" for r in RUNS}
# the project's chart colours (navy / teal / green / coral / plum)
COLOR = {("moondream", "fp16"): "#1F3A5F", ("moondream", "int8"): "#3E8558", ("moondream", "int4"): "#6E2A5E",
         ("fastvlm", "fp16"): "#0E8A87", ("fastvlm", "int4"): "#D2603E"}
def pred_file(model, p):
    return f"predictions_{p}.json" if model == "moondream" else f"predictions_{model}_{p}.json"
print("STEP 1/8 done.")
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

# FastVLM (step 5) runs in a second Docker container that the notebook cannot start itself.
FASTVLM_LIVE = True           # True  = step 5 waits for the FastVLM command you paste into a 2nd PowerShell window
                              # False = no waiting: use FastVLM's saved answers on the 6 backup images
FASTVLM_WAIT_MIN = 5          # how long step 5 waits before falling back to the saved answers
""")

md(r"""
## 3. Download and show the chosen images
""")

code(r"""
print("STEP 2/8: downloading the chosen images...", flush=True)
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
print(f"STEP 2/8 done: {len(IMAGES)} images ready in {DEMO.name}/")
""")

code(r"""
print("STEP 3/8: the images the model will see", flush=True)
n = len(IMAGES); cols = min(n, 3); rows = int(np.ceil(n / cols))
fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows), squeeze=False)
for ax in axes.flat: ax.axis("off")
for ax, name in zip(axes.flat, IMAGES):
    im = Image.open(DEMO / name).convert("RGB")
    ax.imshow(im); ax.set_title(f"{name}\n{im.width}x{im.height}  {credits.get(name, '')}", fontsize=8.5)
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. Moondream2 answers  **[GPU]**

The same five questions the models were fine-tuned on are asked for every image:
1. incident class (collapsed_building / fire / flood / normal / traffic_incident), 2. damage level (none / low / medium / high),
3. damaged objects, 4. human presence (none / visible / uncertain), 5. a short scene analysis.

Each version is loaded in its own process, so GPU memory is freed in between. `16-bit` is the fine-tuned model with its
adapter attached (the baseline); `merge, 8-bit` and `merge, 4-bit` fold the adapter into the weights first and then
quantize, as recommended by our experiments.
""")

code(r"""
print("STEP 4/8: running Moondream2 [GPU]", flush=True)
STEP_T = {}
for k, p in enumerate(MD_PREC, 1):
    r = ("moondream", p)
    print(f"\n{'=' * 25} ({k}/{len(MD_PREC)}) {LABEL[r]} {'=' * 25}", flush=True)
    print("   starting a fresh Python process for this version (importing PyTorch takes about 10 s)...", flush=True)
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, "-u", "quant/predict_images.py", "--images", str(DEMO),
                             "--model", "moondream", "--precisions", p, "--_child"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT)
    for line in proc.stdout:
        if "Warning" in line or "warnings.warn" in line or "_register_pytree_node" in line:
            continue                                      # hide library deprecation noise
        print(line, end="", flush=True)
    proc.wait()
    STEP_T[r] = time.time() - t0
    print(f"--> {LABEL[r]} finished in {STEP_T[r]:.0f}s (exit code {proc.returncode})", flush=True)
print(f"\nSTEP 4/8 done: {len(MD_PREC)} Moondream2 versions in {sum(STEP_T.values()):.0f}s.")
""")

md(r"""
## 5. FastVLM answers  **[GPU, second container]**

FastVLM needs transformers 4.57, which cannot share this container with Moondream2 (transformers 4.36). Run the command
printed below in a **second PowerShell window**, from the project folder (`C:\Projects\dl_project-main`). It answers the
same questions at 16-bit and merge-then-4-bit and writes its answers into `demo_images/`. This cell waits for them
(up to `FASTVLM_WAIT_MIN` minutes, printing a line every 15 seconds). If they do not arrive, or if
`FASTVLM_LIVE = False` in step 2, it uses FastVLM's saved answers on the 6 backup images instead, so Run All never stalls.
""")

code(r"""
print("STEP 5/8: FastVLM in its own container [GPU]", flush=True)
SAVED = ROOT / "new_images"                       # FastVLM's saved answers on the 6 backup images
FV_SOURCE = {}                                    # precision -> "live" or "saved"
needed = {p: DEMO / pred_file("fastvlm", p) for p in FV_PREC}

def use_saved(p):
    # Copy FastVLM's saved answers for the images shown today (only the backup images have them)
    src = SAVED / pred_file("fastvlm", p)
    if not src.exists():
        return False
    j = json.loads(src.read_text())
    keep = [n for n in IMAGES if n in j["answers"]]
    if not keep:
        return False
    j["answers"] = {n: j["answers"][n] for n in keep}
    j["seconds"] = {n: j["seconds"][n] for n in keep if n in j.get("seconds", {})}
    needed[p].write_text(json.dumps(j, indent=1))
    FV_SOURCE[p] = "saved"
    print(f"   using saved FastVLM {PREC_NAME[p]} answers for {len(keep)} of {len(IMAGES)} images", flush=True)
    return True

if FASTVLM_LIVE:
    cmd = ('docker run --rm --gpus all --shm-size 8g -v "${PWD}:/work" -v hf_cache:/hf_cache dlproject-fastvlm '
           f'python quant/predict_images.py --model fastvlm --images {DEMO.name} --precisions {" ".join(FV_PREC)}')
    display(Markdown("**Paste this into a second PowerShell window, in `C:\\Projects\\dl_project-main`:**\n\n"
                     "```powershell\n" + cmd + "\n```"))
    print(f"   waiting up to {FASTVLM_WAIT_MIN} min. To stop waiting now: Kernel > Interrupt, set "
          "FASTVLM_LIVE = False in step 2 and run from step 5 again.", flush=True)
    t0 = time.time(); last_beat = -1e9
    while not all(f.exists() for f in needed.values()):
        el = time.time() - t0
        if el > FASTVLM_WAIT_MIN * 60:
            print("   FastVLM did not finish in time.", flush=True); break
        if el - last_beat >= 15:                    # a progress line every 15 s
            done = sum(f.exists() for f in needed.values())
            print(f"   [{int(el) // 60}:{int(el) % 60:02d} / {FASTVLM_WAIT_MIN}:00]  FastVLM versions finished: "
                  f"{done}/{len(needed)}", flush=True)
            last_beat = el
        time.sleep(1)
    for p, f in needed.items():
        if f.exists():
            FV_SOURCE[p] = "live"
else:
    print("   FASTVLM_LIVE = False: not waiting for the second container.", flush=True)

for p, f in needed.items():                         # anything not run live falls back to the saved answers
    if p not in FV_SOURCE and not use_saved(p):
        print(f"   no FastVLM {PREC_NAME[p]} answers for these images; the demo continues without them", flush=True)
print(f"STEP 5/8 done: FastVLM " + (", ".join(f"{PREC_NAME[p]} ({s})" for p, s in FV_SOURCE.items()) or "not available"))
""")

md(r"""
## 6. All answers side by side
""")

code(r"""
print("STEP 6/8: comparing the answers", flush=True)
RUN = {r: json.loads((DEMO / pred_file(*r)).read_text()) for r in RUNS if (DEMO / pred_file(*r)).exists()}
missing = [LABEL[r] for r in RUNS if r not in RUN]
if missing: print("!!! no results for", missing, "- see the messages in steps 4 and 5")
if any(s == "saved" for s in FV_SOURCE.values()):
    print("Note: the FastVLM answers below are saved answers from an earlier run on the same backup images, not live.")
SHORT = ["incident_class", "damage_level", "human_presence"]
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9_\s]", " ", str(s).lower())).strip()

rows = []
for name in IMAGES:
    for f in SHORT:
        vals = {LABEL[r]: norm(RUN[r]["answers"].get(name, {}).get(f, "-")) for r in RUN}
        rows.append({"image": name, "question": f, **vals, "all agree": len(set(vals.values())) == 1})
side = pd.DataFrame(rows).set_index(["image", "question"])

def mark(row):
    return ["" if row["all agree"] else "background-color: #fde2e1"] * len(row)
print("   building the side-by-side table...", flush=True)
display(side.style.apply(mark, axis=1))
agree = side["all agree"].mean() * 100
print(f"All {len(RUN)} versions give the same short answer in {agree:.0f}% of cases "
      f"({side['all agree'].sum()} of {len(side)}). Red rows differ.")
for model in MODEL_NAME:
    cols = [LABEL[r] for r in RUN if r[0] == model]
    if len(cols) > 1:
        same = (side[cols].nunique(axis=1) == 1).mean() * 100
        print(f"  {MODEL_NAME[model]}: its compressed versions agree with its 16-bit answer in {same:.0f}% of cases")
""")

code(r"""
# Every image with all five answers from each version
print("Each image with all five answers from every version:", flush=True)
for k, name in enumerate(IMAGES, 1):
    print(f"\n[{k}/{len(IMAGES)}] {name}", flush=True)
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.imshow(Image.open(DEMO / name).convert("RGB")); ax.axis("off"); ax.set_title(name, fontsize=9)
    plt.show()
    t = pd.DataFrame({LABEL[r]: {f: RUN[r]["answers"].get(name, {}).get(f, "") for f in
                      ["incident_class", "damage_level", "damaged_objects", "human_presence", "scene_analysis"]}
                      for r in RUN})
    with pd.option_context("display.max_colwidth", 300):
        display(t)
print("STEP 6/8 done.", flush=True)
""")

md(r"""
## 7. Speed and memory on these images

Measured just now (batch size 1, all five questions per image). The first image of each run includes some warm-up.
""")

code(r"""
print("STEP 7/8: speed and memory", flush=True)
perf = pd.DataFrame({LABEL[r]: {
    "load time s": RUN[r].get("load_s"),
    "mean s/image": round(np.mean(list(RUN[r]["seconds"].values())), 2),
    "peak GPU memory MB": RUN[r]["peak_gpu_mb"]} for r in RUN}).T
display(perf)
print("   drawing the speed and memory charts...", flush=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 0.6 * len(perf) + 1.2))
names = list(perf.index); cols_ = [COLOR[r] for r in RUN]
for ax, col, ttl, fmt in [(axes[0], "mean s/image", "Time per image (s), this demo", "{:.1f}"),
                          (axes[1], "peak GPU memory MB", "Peak GPU memory (MB), this demo", "{:,.0f}")]:
    ax.barh(names, perf[col], color=cols_, height=0.6)
    for y, v in enumerate(perf[col]): ax.text(v, y, " " + fmt.format(v), va="center", fontsize=9)
    ax.invert_yaxis(); ax.set_title(ttl, fontweight="bold"); ax.set_xlim(0, perf[col].max() * 1.25)
plt.tight_layout(); plt.show()
print("STEP 7/8 done.")
""")

md(r"""
## 8. The final project's charts, rebuilt from our saved results

These charts are drawn here from the files in the repository (`results/`, `results_fastvlm/`, `gguf_cpu_check/`), the same
data as the final report: every setting of both models on the full 257-image validation set, the FastVLM training loss,
and the CPU runs. Each chart is drawn under the table it comes from.
""")

code(r"""
print("STEP 8/8: final project charts from the saved results", flush=True)
SET = [("fp16_lora", "16 bit"), ("int8_lora", "8 bit, separate"), ("int8_merged", "Merge, then 8 bit"),
       ("int4_lora", "4 bit, separate"), ("int4_merged", "Merge, then 4 bit")]
SET_COLOR = ["#1F3A5F", "#0E8A87", "#3E8558", "#D2603E", "#6E2A5E"]
FIELDS3 = ["incident_class", "damage_level", "human_presence"]
DIRS = {"Moondream2 (1.86B)": ROOT / "results", "FastVLM (0.5B)": ROOT / "results_fastvlm"}

def style(ax):
    ax.set_facecolor("#F6F7F9"); ax.grid(axis="y", ls="--", color="#C9CED6", lw=.8); ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)

acc_rows, cost_rows = [], []
for model, d in DIRS.items():
    summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {"runs": {}}
    for tag, nm in SET:
        run = summ["runs"].get(tag)
        meta_p = d / f"meta_{tag}.json"
        if run:
            acc_rows.append({"model": model, "setting": nm,
                             **{f: round(100 * run["fields"][f]["strict_acc"], 1) for f in FIELDS3}})
        if meta_p.exists():
            m = json.loads(meta_p.read_text())
            cost_rows.append({"model": model, "setting": nm,
                              "peak GPU memory GB": round(m["gpu_peak_mem_inference_mb"] / 1000, 2),
                              "median s/image": round(m["timing"]["median_s_per_image"], 2)})
ACC = pd.DataFrame(acc_rows); COST = pd.DataFrame(cost_rows)
print(f"   loaded {len(ACC)} accuracy rows and {len(COST)} speed/memory rows from results/ and results_fastvlm/", flush=True)

# --- accuracy: table, then chart
if len(ACC):
    print("   (1/4) accuracy table and chart...", flush=True)
    display(Markdown("**Exact match accuracy on 257 validation images, %**"))
    display(ACC.set_index(["model", "setting"]))
    models = [m for m in DIRS if m in set(ACC["model"])]
    fig, axes = plt.subplots(1, len(models), figsize=(13, 5.6), sharey=True, squeeze=False)
    x = np.arange(3); w = .14; sp = .165
    for ax, model in zip(axes[0], models):
        style(ax); sub = ACC[ACC.model == model].set_index("setting")
        for i, (tag, nm) in enumerate(SET):
            if nm in sub.index:
                b = ax.bar(x + (i - 2) * sp, sub.loc[nm, FIELDS3].values, w, color=SET_COLOR[i], label=nm)
                ax.bar_label(b, fmt="%.1f", fontsize=8, rotation=90, padding=3)
        ax.set_xticks(x, ["Incident class", "Damage level", "Human presence"], fontweight="bold")
        ax.set_ylim(0, 107); ax.set_title(model, fontweight="bold")
    axes[0][0].set_ylabel("Accuracy (%)", fontweight="bold")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=True, edgecolor="#C9CED6")
    fig.suptitle("Accuracy Across Model Settings (257 Validation Images)", fontweight="bold", fontsize=15)
    plt.tight_layout(rect=(0, .08, 1, .95)); plt.show()

# --- speed and memory: table, then chart
if len(COST):
    print("   (2/4) speed and memory table and chart...", flush=True)
    display(Markdown("**Peak GPU memory and median time per image, laptop GPU, batch size 1**"))
    display(COST.set_index(["model", "setting"]))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), squeeze=False)
    models = [m for m in DIRS if m in set(COST["model"])]; x = np.arange(len(models)); w = .14; sp = .165
    for ax, col, ttl in [(axes[0][0], "median s/image", "Time per Image (lower is faster)"),
                         (axes[0][1], "peak GPU memory GB", "Peak GPU Memory, GB (lower is smaller)")]:
        style(ax)
        for i, (tag, nm) in enumerate(SET):
            v = [COST[(COST.model == m) & (COST.setting == nm)][col].sum() for m in models]
            b = ax.bar(x + (i - 2) * sp, v, w, color=SET_COLOR[i], label=nm)
            ax.bar_label(b, fmt="%.2f", fontsize=8, rotation=90, padding=3)
        ax.set_xticks(x, models, fontweight="bold"); ax.set_title(ttl, fontweight="bold")
        ax.set_ylim(0, COST[col].max() * 1.2)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=True, edgecolor="#C9CED6")
    fig.suptitle("Every Configuration: Speed and Memory (Laptop GPU)", fontweight="bold", fontsize=15)
    plt.tight_layout(rect=(0, .08, 1, .95)); plt.show()
""")

code(r"""
# --- FastVLM training loss
log_p = next((p for p in [ROOT / "results_fastvlm" / "train_log.json", ROOT / "checkpoints" / "fastvlm-lora" / "train_log.json"]
              if p.exists()), None)
print("   (3/4) FastVLM training loss...", flush=True)
if log_p:
    log = json.loads(log_p.read_text())
    lc = pd.DataFrame(log["loss_curve"])
    a = log["args"]
    display(Markdown(f"**FastVLM LoRA training:** rank {a['rank']}, alpha {a['alpha']}, lr {a['lr']}, "
                     f"{a['epochs']} epoch, {log['n_examples_per_epoch']:,} examples, {log['train_minutes']} min"))
    fig, ax = plt.subplots(figsize=(11, 4.2)); style(ax)
    ax.plot(lc["example"], lc["mean_loss"], color="#0E8A87", lw=2.2, marker="o", ms=3.5)
    ax.set_xlabel("Training examples seen", fontweight="bold"); ax.set_ylabel("Mean training loss", fontweight="bold")
    ax.set_ylim(0, max(4, lc["mean_loss"].max() * 1.05))
    ax.set_title("FastVLM 0.5B LoRA Training Loss", fontweight="bold", fontsize=14); plt.tight_layout(); plt.show()
else:
    print("FastVLM training log not found (results_fastvlm/train_log.json)")

# --- CPU runs (Moondream2, 20 images): table, then chart
print("   (4/4) CPU-only runs...", flush=True)
cpu = []
for f, nm in [("results/cpu_fp32_t16.json", "PyTorch 32-bit"), ("results/cpu_dynint8_t16.json", "PyTorch dynamic 8-bit"),
              ("gguf_cpu_check/results/result_q4km_t8.json", "llama.cpp GGUF 4-bit")]:
    p = ROOT / f
    if p.exists():
        j = json.loads(p.read_text())
        cpu.append({"CPU run": nm, "threads": j.get("threads"), "median s/image": round(j["median_s_per_image"], 1),
                    "peak RAM GB (whole run)": round(j["peak_rss_mb"] / 1000, 1)})
if cpu:
    CPU = pd.DataFrame(cpu).set_index("CPU run")
    display(Markdown("**Moondream2 on the laptop CPU only, 20 validation images**")); display(CPU)
    fig, ax = plt.subplots(figsize=(9, 0.6 * len(CPU) + 1.4)); style(ax)
    ax.barh(CPU.index, CPU["median s/image"], color=["#1F3A5F", "#3E8558", "#6E2A5E"][:len(CPU)], height=.6)
    for y, v in enumerate(CPU["median s/image"]): ax.text(v, y, f" {v:.1f} s", va="center")
    ax.invert_yaxis(); ax.set_xlim(0, CPU["median s/image"].max() * 1.2); ax.grid(axis="x", ls="--", color="#C9CED6")
    ax.set_title("CPU only: Time per Image", fontweight="bold"); plt.tight_layout(); plt.show()
print("STEP 8/8 done. Demo complete.")
""")

md(r"""
## Takeaways

* Fine-tuning is what makes both models usable: untuned, neither names the disaster type in one word.
* **Merge, then 4-bit** is the best setting for both models: fastest and smallest, with no significant accuracy loss on
  the 257 validation images. 8-bit (bitsandbytes) saves memory but is *slower* than 16-bit.
* **FastVLM 0.5B with merge-then-4-bit** has the lowest resource use of everything we tested (about 2.6 s per image and
  0.9 GB of GPU memory in the main experiment) at accuracy similar to Moondream2, so it is the strongest candidate for edge
  devices. Caveats: the laptop GPU only stands in for an edge device, and the two adapters were trained differently.
* Where versions disagree it is usually human presence, the question the models are least sure about. Damage level
  should not be trusted beyond the incident class.
* Images chosen by the audience can look quite different from the AIDER training images, so mistakes here are a fair
  test of how well the models generalise.

## References
[1] Vikhyat Korrapati, *Moondream2* (revision 2024-04-02), https://huggingface.co/vikhyatk/moondream2
[2] P. K. A. Vasu et al., *FastVLM: Efficient Vision Encoding for Vision Language Models*, CVPR 2025.
[3] T. Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*, NeurIPS 2022.
[4] T. Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (NF4), NeurIPS 2023.
[5] C. Kyrkou and T. Theocharides, *EmergencyNet / AIDER dataset*, https://zenodo.org/records/3888300
Images: Wikimedia Commons; author and licence are shown above each image when available.

### AI-use declaration
I used an AI assistant (Claude, Anthropic) to help write the code of this notebook. The group chose the experiments,
ran every cell, checked the outputs and wrote the conclusions.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("notebooks/live_demo.ipynb", "w"), indent=1, ensure_ascii=False)
print("wrote notebooks/live_demo.ipynb")
