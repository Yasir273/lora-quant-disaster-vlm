import json, os, random, shutil
used = set()
for f in ["Disaster_VQA/train.json", "Disaster_VQA/val.json"]:
    used |= {os.path.basename(k) for k in json.load(open(f))[0]}
def find(name):
    for d, subs, _ in os.walk("AIDER"):
        for s in subs:
            if name in s.lower(): return os.path.join(d, s)
    raise SystemExit("folder not found: " + name)
imgs = lambda p: sorted(x for x in os.listdir(p) if x.lower().endswith((".jpg", ".jpeg", ".png")))
normal, traffic = find("normal"), find("traffic")
unused = [x for x in imgs(normal) if x not in used]
print("unused normal images:", len(unused))
random.seed(0)
for sub, src, names in [("normal", normal, random.sample(unused, 300)), ("traffic", traffic, imgs(traffic))]:
    os.makedirs(f"ood/{sub}", exist_ok=True)
    for x in names: shutil.copy(os.path.join(src, x), f"ood/{sub}")
    print(sub, len(names), "images copied")
