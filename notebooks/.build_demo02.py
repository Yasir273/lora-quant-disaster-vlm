"""Builds notebooks/demo02.ipynb: live demo 02, FastVLM (16/8/4-bit) against Moondream2 16-bit (no outputs; run live).

Unlike notebooks/live_demo.ipynb, this notebook runs entirely inside the dlproject-fastvlm image. Moondream2 needs
the older transformers 4.36.2 / peft 0.7.1, so step 1 installs those into a side folder (/opt/mdlibs) that only the
Moondream2 subprocess sees (PYTHONPATH). If that run fails, step 4 falls back to the dlproject-gpu image in a
second PowerShell window and waits for its answers.
"""
import json

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md(r"""
# CS-878 Deep Learning — Group Project, Live Demo 02
## FastVLM 0.5B against Moondream2 1.86B on images you choose
### FastVLM at 16-bit, merge-then-8-bit and merge-then-4-bit, compared with Moondream2 at 16-bit

**Presented by:** Muhammad Yasir (493399), on behalf of the project group
**Group members:** Muhammad Yasir (493399), Rabia Luqman (582753), Muhammad Nabeel (539428)
**Program / Section:** MS(IT) 2K24
**Instructor:** Dr. Hashir Kiani

**The final project's result in one line:** merging the LoRA adapter and then quantizing to 4 bits is the best setting,
and FastVLM 0.5B with this setting uses the fewest resources of everything we tested at accuracy similar to Moondream2,
which makes it the strongest candidate for edge devices. This demo tests both models on new images, live, and compares
their answers, speed and memory.

**How this notebook runs:** fully inside the project's FastVLM Docker image `dlproject-fastvlm` (PyTorch 2.7 + CUDA 12.8,
transformers 4.57.1, bitsandbytes 0.49) with JupyterLab, on an NVIDIA RTX PRO 1000 Blackwell laptop GPU (8 GB).
Moondream2 needs older libraries (transformers 4.36.2, peft 0.7.1); step 1 installs them into a side folder that only
the Moondream2 run uses, so both models run from this one notebook. Steps that use the GPU are marked **[GPU]**. Every
step prints `STEP i/8`, and every image prints its own progress line. Total time is about 5 to 8 minutes for 4 to 6 images.

**What happens**
1. Environment and GPU check
2. The audience picks images: paste Wikimedia links (or drop files into a folder)
3. Download and show the chosen images
4. **[GPU]** Moondream2 1.86B answers five questions about each image at 16-bit (the reference)
5. **[GPU]** FastVLM 0.5B answers the same questions: 16-bit, merge-then-8-bit, merge-then-4-bit
6. All answers side by side, with differences highlighted, and how often the two models agree
7. Speed and memory of every version on these images
8. Both models' charts from the final project, rebuilt from our saved results (accuracy, speed and memory, training loss)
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
assert int(transformers.__version__.split(".")[1]) >= 50 or int(transformers.__version__.split(".")[0]) > 4, (
    "FastVLM needs transformers 4.57: start JupyterLab from the dlproject-fastvlm image, not dlproject-gpu")
assert torch.cuda.is_available(), "No GPU visible: start the container with --gpus all"
print(f"GPU            : {torch.cuda.get_device_name(0)}, "
      f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
print("FastVLM adapter:", "found" if (ROOT / "checkpoints" / "fastvlm-lora").exists()
      else "NOT FOUND (checkpoints/fastvlm-lora is needed)")
print("FastVLM merged :", "found" if (ROOT / "merged_fastvlm_fp16" / "MERGED_OK").exists()
      else "NOT FOUND (8-bit and 4-bit will build it first, about 1 extra minute)")

# Moondream2 needs transformers 4.36.2 + peft 0.7.1. Install them into a side folder that only the Moondream2
# run sees, so FastVLM keeps its own newer libraries. About 20 s, once per container start.
MD_LIBS = Path("/opt/mdlibs")
MD_ENV = {**os.environ, "PYTHONPATH": str(MD_LIBS)}
if not (MD_LIBS / "transformers").exists():
    print("installing Moondream2's libraries (transformers 4.36.2, tokenizers 0.15.2, peft 0.7.1) into /opt/mdlibs...",
          flush=True)
    pip = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--target", str(MD_LIBS),
                          "transformers==4.36.2", "tokenizers==0.15.2", "peft==0.7.1"], capture_output=True, text=True)
    print("   done" if pip.returncode == 0 else "   !!! install failed:\n" + pip.stderr[-800:], flush=True)
chk = subprocess.run([sys.executable, "-W", "ignore", "-c",
                      "import transformers, peft; print(transformers.__version__, peft.__version__)"],
                     env=MD_ENV, capture_output=True, text=True)
MD_LIBS_OK = chk.returncode == 0 and chk.stdout.startswith("4.36.2")
print("Moondream2 libs:", f"transformers/peft {chk.stdout.strip()} (side folder, Moondream2 run only)" if MD_LIBS_OK
      else "NOT AVAILABLE: step 4 will ask for the dlproject-gpu fallback window")

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False})
# Every version shown in the demo: (model, precision). Moondream2 runs at 16-bit as the reference.
# 8-bit is kept for FastVLM to show the finding that bitsandbytes 8-bit is slower than 16-bit;
# set SHOW_8BIT = False to skip it and save about a minute.
SHOW_8BIT = True
FV_PREC = ["fp16", "int8", "int4"] if SHOW_8BIT else ["fp16", "int4"]
RUNS = [("moondream", "fp16")] + [("fastvlm", p) for p in FV_PREC]
MODEL_NAME = {"moondream": "Moondream2", "fastvlm": "FastVLM"}
PREC_NAME = {"fp16": "16-bit", "int8": "merge, 8-bit", "int4": "merge, 4-bit"}
LABEL = {r: f"{MODEL_NAME[r[0]]} {PREC_NAME[r[1]]}" for r in RUNS}
# the project's chart colours (navy / teal / green / coral)
COLOR = {("moondream", "fp16"): "#1F3A5F", ("fastvlm", "fp16"): "#0E8A87", ("fastvlm", "int8"): "#3E8558",
         ("fastvlm", "int4"): "#D2603E"}
def pred_file(model, p):
    return f"predictions_{p}.json" if model == "moondream" else f"predictions_{model}_{p}.json"

def run_version(r, env=None):
    # Run one (model, precision) in a fresh process and stream its per-image progress here
    print(f"   starting a fresh Python process for {LABEL[r]} (importing PyTorch takes about 10 s)...", flush=True)
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, "-u", "quant/predict_images.py", "--images", str(DEMO),
                             "--model", r[0], "--precisions", r[1], "--_child"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT, env=env)
    for line in proc.stdout:
        if "Warning" in line or "warnings.warn" in line or "_register_pytree_node" in line:
            continue                                      # hide library deprecation noise
        print(line, end="", flush=True)
    proc.wait()
    STEP_T[r] = time.time() - t0
    print(f"--> {LABEL[r]} finished in {STEP_T[r]:.0f}s (exit code {proc.returncode})", flush=True)
    return proc.returncode
STEP_T = {}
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

# Fallback only: if Moondream2 cannot run inside this container, step 4 prints a command for a 2nd PowerShell
# window (the dlproject-gpu image) and waits this long for its answers before going on without Moondream2.
MD_WAIT_MIN = 5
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
    for p in sorted((ROOT / "new_images").glob("*.jpg")):
        if not (DEMO / p.name).exists():
            shutil.copy(p, DEMO / p.name)
            print(f"   added backup image {p.name}", flush=True)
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
for k, (ax, name) in enumerate(zip(axes.flat, IMAGES), 1):
    print(f"   [{k}/{n}] {name}", flush=True)
    im = Image.open(DEMO / name).convert("RGB")
    ax.imshow(im); ax.set_title(f"{name}\n{im.width}x{im.height}  {credits.get(name, '')}", fontsize=8.5)
plt.tight_layout(); plt.show()
print("STEP 3/8 done.")
""")

md(r"""
## 4. Moondream2 answers at 16-bit  **[GPU]**

The same five questions both models were fine-tuned on are asked for every image:
1. incident class (collapsed_building / fire / flood / normal / traffic_incident), 2. damage level (none / low / medium / high),
3. damaged objects, 4. human presence (none / visible / uncertain), 5. a short scene analysis.

Moondream2 runs first, at 16-bit with its fine-tuned adapter attached: this is the reference FastVLM is compared with.
It runs in its own process with its older libraries, so GPU memory is freed afterwards. Every image prints its own
progress line and its five answers. If it cannot run here, the cell prints one command for a second PowerShell window
and waits up to `MD_WAIT_MIN` minutes (a line every 15 s), so Run All never stalls.
""")

code(r"""
print("STEP 4/8: running Moondream2 16-bit [GPU]", flush=True)
MD_RUN = ("moondream", "fp16")
md_out = DEMO / pred_file(*MD_RUN)
MD_SOURCE = "not run"
if MD_LIBS_OK and run_version(MD_RUN, env=MD_ENV) == 0 and md_out.exists():
    MD_SOURCE = "this notebook"
else:
    cmd = ('docker run --rm --gpus all --shm-size 8g -v "${PWD}:/work" -v hf_cache:/hf_cache dlproject-gpu '
           f'python quant/predict_images.py --model moondream --images {DEMO.name} --precisions fp16')
    display(Markdown("**Moondream2 could not run in this container. Paste this into a second PowerShell window, in "
                     "`C:\\Projects\\dl_project-main`:**\n\n```powershell\n" + cmd + "\n```"))
    t0 = time.time(); last_beat = -1e9
    while not md_out.exists():
        el = time.time() - t0
        if el > MD_WAIT_MIN * 60:
            print("   Moondream2 did not finish in time; the demo continues with FastVLM only.", flush=True); break
        if el - last_beat >= 15:
            print(f"   [{int(el) // 60}:{int(el) % 60:02d} / {MD_WAIT_MIN}:00]  waiting for Moondream2's answers...",
                  flush=True)
            last_beat = el
        time.sleep(1)
    if md_out.exists():
        MD_SOURCE = "second window"
print(f"STEP 4/8 done: Moondream2 16-bit {'ran in ' + MD_SOURCE if md_out.exists() else 'not available'}.")
""")

md(r"""
## 5. FastVLM answers  **[GPU]**

Each version is loaded in its own process, so GPU memory is freed in between. `16-bit` is the fine-tuned model with its
adapter attached (the baseline); `merge, 8-bit` and `merge, 4-bit` fold the adapter into the weights first and then
quantize, as recommended by our experiments. Every image prints its own progress line and its five answers.
""")

code(r"""
print("STEP 5/8: running FastVLM [GPU]", flush=True)
for k, p in enumerate(FV_PREC, 1):
    r = ("fastvlm", p)
    print(f"\n{'=' * 25} ({k}/{len(FV_PREC)}) {LABEL[r]} {'=' * 25}", flush=True)
    run_version(r)
print(f"\nSTEP 5/8 done: {len(FV_PREC)} FastVLM versions in "
      f"{sum(t for r, t in STEP_T.items() if r[0] == 'fastvlm'):.0f}s.")
""")

md(r"""
## 6. All answers side by side
""")

code(r"""
print("STEP 6/8: comparing the answers", flush=True)
RUN = {r: json.loads((DEMO / pred_file(*r)).read_text()) for r in RUNS if (DEMO / pred_file(*r)).exists()}
missing = [LABEL[r] for r in RUNS if r not in RUN]
if missing: print("!!! no results for", missing, "- see the messages in steps 4 and 5")
print(f"   loaded answers from {len(RUN)} of {len(RUNS)} versions", flush=True)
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
def agree_pct(a, b):
    return (side[LABEL[a]] == side[LABEL[b]]).mean() * 100

md16, fv16 = ("moondream", "fp16"), ("fastvlm", "fp16")
if md16 in RUN:
    print("\nFastVLM against Moondream2 16-bit (the two models, same short answer):")
    for r in RUN:
        if r[0] == "fastvlm":
            print(f"  {LABEL[r]:<24} agrees with Moondream2 16-bit in {agree_pct(r, md16):3.0f}% of cases")
    if fv16 in RUN:
        per_q = side.groupby(level="question").apply(lambda g: (g[LABEL[md16]] == g[LABEL[fv16]]).mean() * 100)
        print("  16-bit against 16-bit, per question: " + ", ".join(f"{q} {v:.0f}%" for q, v in per_q.items()))
if fv16 in RUN:
    print("\nFastVLM's compressed versions against FastVLM 16-bit:")
    for r in RUN:
        if r[0] == "fastvlm" and r != fv16:
            print(f"  {LABEL[r]:<24} agrees with FastVLM 16-bit in {agree_pct(r, fv16):3.0f}% of cases")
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
if md16 in RUN:
    ref = perf.loc[LABEL[md16]]
    print("Compared with Moondream2 16-bit on these images:")
    for r in RUN:
        if r[0] == "fastvlm":
            row = perf.loc[LABEL[r]]
            print(f"  {LABEL[r]:<24} {ref['mean s/image'] / row['mean s/image']:4.1f}x the speed, "
                  f"{row['peak GPU memory MB'] / ref['peak GPU memory MB'] * 100:3.0f}% of the GPU memory")
print("STEP 7/8 done.")
""")

md(r"""
## 8. Both models' charts from the final project, rebuilt from our saved results

These charts are drawn here from the files in the repository (`results/` for Moondream2, `results_fastvlm/` for FastVLM),
the same data as the final report: every setting of both models on the full 257-image validation set, and the FastVLM
training loss. Each chart is drawn under the table it comes from.
""")

code(r"""
print("STEP 8/8: both models' charts from the saved results", flush=True)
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
    print("   (1/3) accuracy table and chart...", flush=True)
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
    print("   (2/3) speed and memory table and chart...", flush=True)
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
print("   (3/3) FastVLM training loss...", flush=True)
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
print("STEP 8/8 done. Demo complete.")
""")

md(r"""
## Takeaways

* Fine-tuning is what makes both models usable: untuned, neither names the disaster type in one word.
* **Merge, then 4-bit** is FastVLM's best setting: fastest and smallest, with no significant accuracy loss on the
  257 validation images. 8-bit (bitsandbytes) saves memory but is *slower* than 16-bit.
* **FastVLM 0.5B with merge-then-4-bit** has the lowest resource use of everything we tested (about 2.6 s per image and
  0.9 GB of GPU memory in the main experiment) at accuracy similar to Moondream2, so it is the strongest candidate for edge
  devices. Caveat: the laptop GPU only stands in for an edge device.
* FastVLM is about a quarter of Moondream2's size and, on the validation set, about as accurate. Where the two models
  disagree on new images, neither is necessarily right: these images have no labels.
* Where versions disagree it is usually human presence, the question the models are least sure about. Damage level
  should not be trusted beyond the incident class.
* Images chosen by the audience can look quite different from the AIDER training images, so mistakes here are a fair
  test of how well the models generalise.

## References
[1] P. K. A. Vasu et al., *FastVLM: Efficient Vision Encoding for Vision Language Models*, CVPR 2025.
[2] Vikhyat Korrapati, *Moondream2* (revision 2024-04-02), https://huggingface.co/vikhyatk/moondream2
[3] T. Dettmers et al., *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*, NeurIPS 2022.
[4] T. Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (NF4), NeurIPS 2023.
[5] C. Kyrkou and T. Theocharides, *EmergencyNet / AIDER dataset*, https://zenodo.org/records/3888300
Images: the photos in `demo_images/`, chosen for this run from the web. They are not from AIDER or our training data. When an image is given as a Wikimedia Commons link, its author and licence are shown above it.

### AI-use declaration
I used an AI assistant (Claude, Anthropic) to help write the code of this notebook. The group chose the experiments,
ran every cell, checked the outputs and wrote the conclusions.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("notebooks/demo02.ipynb", "w"), indent=1, ensure_ascii=False)
print("wrote notebooks/demo02.ipynb")
