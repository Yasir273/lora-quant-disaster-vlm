"""Human label check: compare the GPT-5.1 labels and every model run with human labels.

One group member labelled the three closed questions (incident class, damage
level, human presence) of all 257 validation images in Label Studio. This
script, from the repo root:

    python quant/score_human_labels.py

Reads   human_labels/human_labels_val.json   (image key -> three human answers)
        Disaster_VQA/val.json                (GPT-5.1 labels)
        results/preds_*.json                 (Moondream2 runs)
        results_fastvlm/preds_*.json         (FastVLM runs)
Writes  results_human/summary.md and results_human/summary.json

It reports
  1. agreement between the human and GPT-5.1 labels (% and Cohen's kappa, with
     the confusion table), plus agreement with the AIDER folder name;
  2. each run's exact match accuracy against GPT-5.1 and against the human
     labels, with 95% Wilson intervals, plus human presence collapsed to
     "visible" against "not visible" (none or uncertain);
  3. paired exact McNemar tests on the human labels: each compressed run against
     its model's 16-bit fine-tuned run, and FastVLM against Moondream2.

Scoring uses the normalisation and exact match of quant/evaluate_plus.py.
Needs no GPU and no extra packages.
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_plus as ep  # noqa: E402

FIELDS = ep.CLOSED_FIELDS
MODELS = {"moondream2": "results", "fastvlm": "results_fastvlm"}
RUN_NAMES = {
    "fp16_none": "16 bit base", "int8_none": "8 bit base",
    "fp16_lora": "16 bit fine tuned", "int8_lora": "8 bit, adapter separate",
    "int8_merged": "merge, then 8 bit", "int4_lora": "4 bit, adapter separate",
    "int4_merged": "merge, then 4 bit",
}
ORDER = list(RUN_NAMES)


def n(x):
    return ep.normalize_text(x)


def visible(x):
    return "visible" if n(x) == "visible" else "not visible"


def kappa(a, b):
    total = len(a)
    po = sum(x == y for x, y in zip(a, b)) / total
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in set(a) | set(b)) / (total * total)
    return po, (po - pe) / (1 - pe) if pe < 1 else 1.0


def paired(keys, truth, pa, pb, field, key_fn=n):
    """lost = A right and B wrong, gained = A wrong and B right."""
    ra = [key_fn(pa[k].get(field, "")) == key_fn(truth[k][field]) for k in keys]
    rb = [key_fn(pb[k].get(field, "")) == key_fn(truth[k][field]) for k in keys]
    lost = sum(x and not y for x, y in zip(ra, rb))
    gained = sum(y and not x for x, y in zip(ra, rb))
    return {"lost": lost, "gained": gained, "p": ep.mcnemar_exact(lost, gained)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="Disaster_VQA")
    ap.add_argument("--human", default="human_labels/human_labels_val.json")
    ap.add_argument("--out_dir", default="results_human")
    args = ap.parse_args()

    keys, gpt, _ = ep.load_ground_truth(args.data_dir, None)
    with open(args.human) as f:
        human = json.load(f)
    missing = [k for k in keys if k not in human]
    extra = [k for k in human if k not in gpt]
    bad = [k for k in human if sorted(human[k]) != sorted(FIELDS)]
    if missing or extra or bad:
        raise SystemExit(f"label file problem: {len(missing)} missing, {len(extra)} unknown, {len(bad)} incomplete")

    total = len(keys)
    out = {"n_images": total, "agreement": {}, "runs": {}, "paired": {}}

    # 1. human against GPT-5.1
    for field in FIELDS:
        g = [n(gpt[k][field]) for k in keys]
        h = [n(human[k][field]) for k in keys]
        po, kap = kappa(g, h)
        conf = Counter(zip(g, h))
        out["agreement"][field] = {
            "agree": po, "kappa": kap,
            "gpt_counts": dict(Counter(g)), "human_counts": dict(Counter(h)),
            "confusion_gpt_to_human": {f"{a} -> {b}": c for (a, b), c in sorted(conf.items())},
        }
    g = [visible(gpt[k]["human_presence"]) for k in keys]
    h = [visible(human[k]["human_presence"]) for k in keys]
    po, kap = kappa(g, h)
    out["agreement"]["human_presence_visible_vs_not"] = {"agree": po, "kappa": kap}
    level = {"none": 0, "low": 1, "medium": 2, "high": 3}
    out["agreement"]["damage_within_one_level"] = sum(
        abs(level[n(gpt[k]["damage_level"])] - level[n(human[k]["damage_level"])]) <= 1
        for k in keys) / total
    folder = {k: n(k.split("/")[0]) for k in keys}
    out["agreement"]["incident_vs_folder"] = {
        "human": sum(folder[k] == n(human[k]["incident_class"]) for k in keys) / total,
        "gpt": sum(folder[k] == n(gpt[k]["incident_class"]) for k in keys) / total,
    }

    # 2. every run against both label sets
    preds = {}
    for model, folder_name in MODELS.items():
        for path in sorted(glob.glob(os.path.join(folder_name, "preds_*.json"))):
            tag = os.path.basename(path)[len("preds_"):-len(".json")]
            p = ep.load_predictions(path, keys)
            preds[(model, tag)] = p
            row = {}
            for field in FIELDS:
                kg = sum(ep.strict_match(gpt[k][field], p[k].get(field, "")) for k in keys)
                kh = sum(ep.strict_match(human[k][field], p[k].get(field, "")) for k in keys)
                row[field] = {"gpt": kg / total, "human": kh / total,
                              "human_ci": ep.wilson_interval(kh, total)}
            kv = sum(visible(p[k].get("human_presence", "")) == visible(human[k]["human_presence"]) for k in keys)
            tp = sum(n(p[k].get("human_presence", "")) == "visible" and n(human[k]["human_presence"]) == "visible" for k in keys)
            said = sum(n(p[k].get("human_presence", "")) == "visible" for k in keys)
            truly = sum(n(human[k]["human_presence"]) == "visible" for k in keys)
            row["human_presence_visible_vs_not"] = {
                "human": kv / total, "human_ci": ep.wilson_interval(kv, total),
                "visible_recall": tp / truly if truly else None,
                "visible_precision": tp / said if said else None, "visible_found": tp,
                "visible_answers": said, "visible_in_labels": truly}
            row["errors_that_repeat_gpt"] = {
                field: sum(n(p[k].get(field, "")) != n(human[k][field]) and n(p[k].get(field, "")) == n(gpt[k][field])
                           for k in keys)
                for field in FIELDS}
            out["runs"][f"{model}/{tag}"] = row

    # 3. paired tests on the human labels
    def add(name, a, b):
        res = {f: paired(keys, human, preds[a], preds[b], f) for f in FIELDS}
        res["human_presence_visible_vs_not"] = paired(keys, human, preds[a], preds[b], "human_presence", visible)
        out["paired"][name] = res

    for model in MODELS:
        for tag in ("int8_lora", "int8_merged", "int4_lora", "int4_merged"):
            if (model, tag) in preds:
                add(f"{model}: 16 bit fine tuned vs {RUN_NAMES[tag]}", (model, "fp16_lora"), (model, tag))
    for tag in ("fp16_lora", "int8_lora", "int8_merged", "int4_lora", "int4_merged"):
        add(f"moondream2 vs fastvlm, {RUN_NAMES[tag]}", ("moondream2", tag), ("fastvlm", tag))

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(args.out_dir, "summary.md"), "w") as f:
        f.write(markdown(out))
    print(markdown(out))


def markdown(s):
    pc = lambda x: f"{100 * x:.1f}"
    L = ["# Human label check", "",
         f"One group member labelled the three closed questions of all {s['n_images']} validation images. "
         "Made by `quant/score_human_labels.py`.", "",
         "## 1. Human labels against GPT-5.1 labels", "",
         "| Question | Agreement % | Cohen's kappa |", "| --- | --- | --- |"]
    for field in FIELDS + ["human_presence_visible_vs_not"]:
        a = s["agreement"][field]
        L.append(f"| {field} | {pc(a['agree'])} | {a['kappa']:.2f} |")
    L += ["", f"Damage level within one level: {pc(s['agreement']['damage_within_one_level'])}%. "
          f"Incident class against the AIDER folder name: human {pc(s['agreement']['incident_vs_folder']['human'])}%, "
          f"GPT-5.1 {pc(s['agreement']['incident_vs_folder']['gpt'])}%.", ""]
    for field in FIELDS:
        a = s["agreement"][field]
        L.append(f"- {field}: GPT-5.1 {a['gpt_counts']}, human {a['human_counts']}. "
                 f"GPT-5.1 -> human: {a['confusion_gpt_to_human']}")
    L += ["", "## 2. Accuracy against GPT-5.1 labels and against human labels (%)", "",
          "| Run | Incident GPT / human | Damage GPT / human | Presence GPT / human | Presence visible vs not (human) | Visible found / answered visible |",
          "| --- | --- | --- | --- | --- | --- |"]
    for model in MODELS:
        for tag in ORDER:
            r = s["runs"].get(f"{model}/{tag}")
            if not r:
                continue
            cells = [f"{pc(r[f]['gpt'])} / {pc(r[f]['human'])}" for f in FIELDS]
            L.append(f"| {model}, {RUN_NAMES[tag]} | " + " | ".join(cells)
                     + f" | {pc(r['human_presence_visible_vs_not']['human'])}"
                     + f" | {r['human_presence_visible_vs_not']['visible_found']} of {r['human_presence_visible_vs_not']['visible_in_labels']}"
                     + f" / {r['human_presence_visible_vs_not']['visible_answers']} |")
    L += ["", "Always answering not visible would score "
          f"{pc(1 - s['runs']['moondream2/fp16_lora']['human_presence_visible_vs_not']['visible_in_labels'] / s['n_images'])}% "
          "on visible vs not, so read that column with the visible counts beside it.", "",
          "## 3. Paired tests on the human labels (lost / gained, exact McNemar p)", "",
          "| Comparison | Incident | Damage | Presence | Presence visible vs not |",
          "| --- | --- | --- | --- | --- |"]
    for name, r in s["paired"].items():
        cells = [f"{r[f]['lost']} / {r[f]['gained']}, p = {r[f]['p']:.3g}"
                 for f in FIELDS + ["human_presence_visible_vs_not"]]
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "For model comparisons, lost = Moondream2 right and FastVLM wrong."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
