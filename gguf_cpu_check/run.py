# Throwaway: answer the 5 project questions on 20 images with llama-server on CPU.
import base64, json, os, subprocess, sys, time, urllib.request
MODEL, MMPROJ, IMGS, OUT, THREADS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
LIMIT = int(sys.argv[6]) if len(sys.argv) > 6 else 20
QUESTIONS = [
    "Classify the incident out of possible classes (collapsed_building, fire, flood, normal, traffic_incident) happening in the scene?",
    "Damage level? (none / low / medium / high)",
    "Identify damaged objects?",
    "Human presence? (none / visible / uncertain)",
    "Give a small 50 words analysis of scene?",
]
FIELDS = ["incident_class", "damage_level", "damaged_objects", "human_presence", "scene_analysis"]
URL = "http://127.0.0.1:8080"

def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=1800))

def clean(s):
    s = s.strip()
    for tail in ("<END>", "<END", "<"):
        if s.endswith(tail):
            s = s[: -len(tail)].strip()
    return s

t0 = time.time()
log = open(os.path.join(os.path.dirname(OUT), "server.log"), "w")
srv = subprocess.Popen([os.environ.get("LLAMA_SERVER", "/app/llama-server"), "-m", MODEL, "--mmproj", MMPROJ, "-t", THREADS, "-c", "2048", "-np", "1",
                        "--host", "127.0.0.1", "--port", "8080", "--no-warmup"], stdout=log, stderr=subprocess.STDOUT,
                       env=dict(os.environ, LLAMA_MEDIA_MARKER="<__media__>"))
while True:
    try:
        if urllib.request.urlopen(URL + "/health", timeout=5).status == 200:
            break
    except Exception:
        if srv.poll() is not None:
            sys.exit("llama-server exited, see server.log")
        time.sleep(1)
load_s = time.time() - t0
print(f"server up in {load_s:.1f}s", flush=True)

keys = json.load(open(os.path.join(IMGS, "keys.json")))[:LIMIT]
per_image, preds = [], {}
try:
    for i, k in enumerate(keys):
        b64 = base64.b64encode(open(os.path.join(IMGS, f"{i:02d}.png"), "rb").read()).decode()
        t = time.time(); ans = {}; ntok = 0
        for f, q in zip(FIELDS, QUESTIONS):
            r = post("/completion", {
                "prompt": {"prompt_string": f"<|endoftext|><__media__>\n\nQuestion: {q}\n\nAnswer:", "multimodal_data": [b64]},
                "n_predict": 512, "temperature": 0, "top_k": 1, "stop": ["<END>", "<|endoftext|>"],
                "cache_prompt": True})
            ans[f] = clean(r["content"]); ntok += r.get("tokens_predicted", 0)
        sec = time.time() - t
        per_image.append({"key": k, "seconds": round(sec, 3), "tokens": ntok}); preds[k] = ans
        print(f"[{i+1}/{len(keys)}] {k}: {sec:.1f}s ({ans['incident_class'][:40]!r}, {ans['damage_level'][:40]!r}, {ans['human_presence'][:40]!r})", flush=True)
finally:
    with open(f"/proc/{srv.pid}/status") as fh:
        st = {l.split(":")[0]: l.split(":")[1].strip() for l in fh if ":" in l}
    srv.terminate()
timed = sorted(p["seconds"] for p in per_image[1:]) or [per_image[0]["seconds"]]
out = {"config": "gguf_" + os.path.basename(MODEL), "threads": int(THREADS), "n_images": len(per_image),
       "load_s": round(load_s, 1), "peak_rss_mb": round(int(st["VmHWM"].split()[0]) / 1024, 1),
       "median_s_per_image": timed[len(timed) // 2], "mean_s_per_image": round(sum(timed) / len(timed), 3),
       "model_mb": round(os.path.getsize(MODEL) / 2**20, 1), "mmproj_mb": round(os.path.getsize(MMPROJ) / 2**20, 1),
       "per_image": per_image, "predictions": preds}
json.dump(out, open(OUT, "w"), indent=1)
print(f"=== median {out['median_s_per_image']}s/image, mean {out['mean_s_per_image']}s, peak RAM {out['peak_rss_mb']} MB, "
      f"model {out['model_mb']} MB + mmproj {out['mmproj_mb']} MB. wrote {OUT}")
