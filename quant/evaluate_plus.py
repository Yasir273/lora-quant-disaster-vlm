"""
Step 3: score every run in results/ and write one summary.

    python quant/evaluate_plus.py
    python quant/evaluate_plus.py --labels verified_val.json        # score against human-verified labels
    python quant/evaluate_plus.py --extra original=after_training.json  # also score an existing predictions file

Reads   results/preds_<tag>.json and results/meta_<tag>.json (written by predict.py)
Writes  results/summary.md   (tables, ready to paste into the report)
        results/summary.json (every number, for plotting or further analysis)

Needs no GPU and no extra packages (BLEU is added only if nltk is installed).

Scoring rules. The matching rules for the five fields are ported unchanged from
the original evaluate.py of the provided starter code, so numbers stay
comparable with the original run:

  strict   normalised exact match (lower-case, punctuation removed, one trailing
           "s" dropped). Used for incident class, damage level and human presence.
  lenient  incident class only: answers of up to two words must contain the label
           as a word; longer answers must contain the label or a listed variant.
           This is what the original run used for the model before fine-tuning, which
           answers in full sentences.

On top of that this script adds confidence intervals, a paired test against the
16-bit fine-tuned model, gain retention, a per-class breakdown for human
presence, the memory and timing figures, and a class-only rule baseline
(section 7: answer damage level and human presence with the most common
training answer for the image's incident class, no model involved).
"""
import argparse
import glob
import json
import math
import os
import re
import sys
from collections import Counter
from typing import Dict, List, Optional

CLOSED_FIELDS = ["incident_class", "damage_level", "human_presence"]


# --------------------------------------------------------------------------- #
# Matching rules ported from the original evaluate.py (do not change)
# --------------------------------------------------------------------------- #
def normalize_text(text) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if text.endswith("s"):          # simple plural handling, as in the original
        text = text[:-1]
    return text


def _normalize_plain(text) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


INCIDENT_VARIANTS = {
    "flood": ["flood", "flooding", "flooded"],
    "fire": ["fire", "burning", "burnt"],
    "earthquake": ["earthquake", "quake"],
    "cyclone": ["cyclone", "hurricane", "typhoon"],
    "landslide": ["landslide", "mudslide"],
    "traffic": ["traffic", "accident", "collision"],
}


def strict_match(gt_value, pred_value) -> bool:
    return normalize_text(gt_value) == normalize_text(pred_value)


def lenient_incident_match(gt_value, pred_value) -> Optional[bool]:
    """Original incident_prediction_accuracy rule. Returns None when either side
    is empty, because the original leaves such images out of the average."""
    gt_incident = _normalize_plain(gt_value)
    pred_text = _normalize_plain(pred_value)
    if not gt_incident or not pred_text:
        return None
    pred_words = pred_text.split()
    if len(pred_words) <= 2:
        return gt_incident in pred_words
    variants = INCIDENT_VARIANTS.get(gt_incident, [gt_incident])
    return any(v in pred_text for v in variants)


def damaged_objects_score(gt: Dict, preds: Dict) -> float:
    scores = []
    for key, g in gt.items():
        objects = g.get("damaged_objects", [])
        sentence = preds[key].get("scene_analysis", "")
        if not objects or not sentence:
            continue
        pred_norm = normalize_text(sentence)
        found = sum(1 for o in objects if normalize_text(o) in pred_norm)
        scores.append(found / len(objects))
    return sum(scores) / len(scores) if scores else 0.0


def bleu_score(gt: Dict, preds: Dict) -> Optional[float]:
    try:
        from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
    except Exception:
        return None
    smoothie = SmoothingFunction().method4
    scores = []
    for key, g in gt.items():
        ref = normalize_text(g.get("scene_analysis", "")).split()
        hyp = normalize_text(preds[key].get("scene_analysis", "")).split()
        if ref and hyp:
            scores.append(sentence_bleu([ref], hyp, smoothing_function=smoothie))
    return sum(scores) / len(scores) if scores else 0.0


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def wilson_interval(k: int, n: int, z: float = 1.96):
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar test on the discordant pairs.
    b = reference right and run wrong, c = reference wrong and run right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def per_class_prf(y_true: List[str], y_pred: List[str]) -> Dict[str, dict]:
    out = {}
    for cls in sorted(set(y_true)):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[cls] = {"support": tp + fn, "predicted": tp + fp,
                    "precision": prec, "recall": rec, "f1": f1}
    return out


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_ground_truth(data_dir: str, labels_path: Optional[str]):
    with open(os.path.join(data_dir, "val.json"), "r") as f:
        gt = json.load(f)[0]
    keys = list(gt.keys())
    n_overridden = 0
    if labels_path:
        with open(labels_path, "r") as f:
            verified = json.load(f)
        if isinstance(verified, list):
            verified = verified[0]
        unknown = [k for k in verified if k not in gt]
        if unknown:
            raise KeyError(f"{len(unknown)} keys in {labels_path} are not in val.json, e.g. {unknown[:3]}")
        for key, fields in verified.items():
            for field, value in fields.items():
                if field in CLOSED_FIELDS and gt[key].get(field) != value:
                    gt[key][field] = value
                    n_overridden += 1
    return keys, gt, n_overridden


def load_predictions(path: str, keys: List[str]) -> Dict[str, dict]:
    with open(path, "r") as f:
        preds = json.load(f)
    if isinstance(preds, dict):
        missing = [k for k in keys if k not in preds]
        if missing:
            raise ValueError(f"{path}: {len(missing)} validation images have no prediction")
        return {k: preds[k] for k in keys}
    if len(preds) != len(keys):
        raise ValueError(
            f"{path} has {len(preds)} predictions but val.json has {len(keys)} images. "
            f"Was this run made with --limit? Rerun it on the full set."
        )
    return dict(zip(keys, preds))


# --------------------------------------------------------------------------- #
# Scoring one run
# --------------------------------------------------------------------------- #
def score_run(keys: List[str], gt: Dict, preds: Dict) -> dict:
    n = len(keys)
    res = {"n": n, "fields": {}, "correct": {}, "answers": {}}

    for field in CLOSED_FIELDS:
        correct = [strict_match(gt[k].get(field, ""), preds[k].get(field, "")) for k in keys]
        k_ok = sum(correct)
        lo, hi = wilson_interval(k_ok, n)
        res["fields"][field] = {"strict_acc": k_ok / n, "strict_correct": k_ok,
                                "ci95_low": lo, "ci95_high": hi}
        res["correct"][field] = correct
        res["answers"][field] = [normalize_text(preds[k].get(field, "")) for k in keys]

    # incident class, lenient rule (the original rule for the un-tuned model)
    len_flags = [lenient_incident_match(gt[k].get("incident_class", ""), preds[k].get("incident_class", ""))
                 for k in keys]
    counted = [f for f in len_flags if f is not None]
    res["fields"]["incident_class"]["lenient_acc"] = sum(counted) / len(counted) if counted else 0.0
    res["fields"]["incident_class"]["lenient_counted"] = len(counted)

    # incident class against the AIDER folder name (a human-made label)
    folder = [k.split("/")[0] for k in keys]
    folder_ok = [strict_match(f, preds[k].get("incident_class", "")) for f, k in zip(folder, keys)]
    lo, hi = wilson_interval(sum(folder_ok), n)
    res["incident_vs_folder"] = {"strict_acc": sum(folder_ok) / n, "ci95_low": lo, "ci95_high": hi}

    # human presence: per-class precision / recall / F1 and the answer mix
    y_true = [normalize_text(gt[k].get("human_presence", "")) for k in keys]
    y_pred = res["answers"]["human_presence"]
    classes = set(y_true)
    res["human_presence"] = {
        "per_class": per_class_prf(y_true, y_pred),
        "label_distribution": dict(Counter(y_true)),
        "prediction_distribution": dict(Counter(p if p in classes else "(other answer)" for p in y_pred)),
        "majority_class": Counter(y_true).most_common(1)[0][0],
        "majority_baseline_acc": Counter(y_true).most_common(1)[0][1] / n,
    }
    prf = res["human_presence"]["per_class"]
    res["human_presence"]["macro_f1"] = sum(v["f1"] for v in prf.values()) / len(prf)

    res["damaged_objects"] = damaged_objects_score(gt, preds)
    res["scene_analysis_bleu"] = bleu_score(gt, preds)
    return res


def compare_to_reference(run: dict, ref: dict) -> dict:
    out = {}
    for field in CLOSED_FIELDS:
        r, q = ref["correct"][field], run["correct"][field]
        b = sum(1 for x, y in zip(r, q) if x and not y)     # reference right, run wrong
        c = sum(1 for x, y in zip(r, q) if not x and y)     # reference wrong, run right
        changed = sum(1 for x, y in zip(ref["answers"][field], run["answers"][field]) if x != y)
        out[field] = {"lost": b, "gained": c, "mcnemar_p": mcnemar_exact(b, c),
                      "answers_changed": changed, "answers_changed_share": changed / len(r)}
    return out


def gain_retention(run: dict, base: dict, ref: dict) -> dict:
    """(run - base) / (fine-tuned - base). For incident class the base anchor
    is its lenient score, because the un-tuned model answers in sentences."""
    out = {}
    for field in CLOSED_FIELDS:
        acc_run = run["fields"][field]["strict_acc"]
        acc_ref = ref["fields"][field]["strict_acc"]
        if field == "incident_class":
            acc_base = base["fields"][field]["lenient_acc"]
        else:
            acc_base = base["fields"][field]["strict_acc"]
        gain = acc_ref - acc_base
        out[field] = {"base_anchor": acc_base, "fine_tuned": acc_ref, "run": acc_run,
                      "retention": (acc_run - acc_base) / gain if gain > 1e-9 else None}
    return out


# --------------------------------------------------------------------------- #
# Class-only rule baseline
# --------------------------------------------------------------------------- #
RULE_FIELDS = ["damage_level", "human_presence"]


def class_rule_baseline(data_dir: str, keys: List[str], gt: Dict, runs: Dict, reference: str) -> dict:
    """Answer damage level and human presence with the most common training
    answer for the image's incident class. Two versions:
      label class  the incident class from the labels (the best a class-only rule can do)
      model class  the incident class the reference model answered (deployable)
    If the model scores no higher than this rule, the question adds nothing
    beyond the incident class."""
    with open(os.path.join(data_dir, "train.json"), "r") as f:
        train = json.load(f)[0]
    table = {}
    for field in RULE_FIELDS:
        by_class = {}
        for v in train.values():
            by_class.setdefault(normalize_text(v.get("incident_class", "")), Counter())[
                normalize_text(v.get(field, ""))] += 1
        table[field] = {c: cnt.most_common(1)[0][0] for c, cnt in sorted(by_class.items())}

    n = len(keys)
    sources = {"label class": [normalize_text(gt[k].get("incident_class", "")) for k in keys]}
    if reference in runs:
        sources["model class"] = runs[reference]["answers"]["incident_class"]
    out = {"table": table, "versions": {}}
    for version, classes in sources.items():
        res = {}
        for field in RULE_FIELDS:
            correct = [table[field].get(c) == normalize_text(gt[k].get(field, "")) for c, k in zip(classes, keys)]
            k_ok = sum(correct)
            lo, hi = wilson_interval(k_ok, n)
            res[field] = {"strict_acc": k_ok / n, "strict_correct": k_ok, "ci95_low": lo, "ci95_high": hi}
            if reference in runs:
                r = runs[reference]["correct"][field]
                b = sum(1 for x, y in zip(r, correct) if x and not y)   # model right, rule wrong
                c = sum(1 for x, y in zip(r, correct) if not x and y)   # model wrong, rule right
                res[field].update({"model_only_right": b, "rule_only_right": c,
                                   "mcnemar_p": mcnemar_exact(b, c),
                                   "model_acc": runs[reference]["fields"][field]["strict_acc"]})
        out["versions"][version] = res
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
ROW_NAMES = {
    "fp16_none": "16-bit base",
    "fp16_lora": "16-bit fine-tuned (baseline)",
    "fp16_merged": "16-bit merged",
    "int8_none": "8-bit base (control)",
    "int8_lora": "8-bit, adapter un-merged (A)",
    "int8_merged": "merge, then 8-bit (B)",
    "int4_none": "4-bit NF4 base",
    "int4_lora": "4-bit NF4, adapter un-merged",
    "int4_merged": "merge, then 4-bit NF4",
}
ORDER = ["fp16_none", "fp16_lora", "fp16_merged", "int8_none", "int8_lora", "int8_merged",
         "int4_none", "int4_lora", "int4_merged"]


def pct(x, digits=1):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.{digits}f}"


def build_markdown(summary: dict) -> str:
    runs, tags = summary["runs"], summary["order"]
    name = lambda t: ROW_NAMES.get(t, t)
    L = []
    L.append("# Quantization results: 16-bit vs 8-bit\n")
    L.append(f"Validation images: {summary['n_images']}. Labels: {summary['labels']}. "
             f"Baseline for comparisons: `{summary['reference']}`. Lower anchor: `{summary['base']}`.\n")

    models = sorted({runs[t]["meta"].get("model_id", "") for t in tags if runs[t].get("meta")} - {""})
    if models:
        L.append(f"Model: {', '.join(models)}.\n")

    L.append("## 1. Accuracy (strict match, % with 95% Wilson interval)\n")
    L.append("| Run | Incident class | Damage level | Human presence | Incident, lenient | Incident vs AIDER folder |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    for t in tags:
        f = runs[t]["fields"]
        cells = [f"{pct(f[x]['strict_acc'])} ({pct(f[x]['ci95_low'])} to {pct(f[x]['ci95_high'])})" for x in CLOSED_FIELDS]
        L.append(f"| {name(t)} | {cells[0]} | {cells[1]} | {cells[2]} | "
                 f"{pct(f['incident_class']['lenient_acc'])} | {pct(runs[t]['incident_vs_folder']['strict_acc'])} |")
    L.append("")

    if summary.get("retention"):
        L.append("## 2. Gain retention (% of the fine-tuning gain that is kept)\n")
        L.append("100 means the run keeps the whole gain of the 16-bit fine-tuned model over the 16-bit base. "
                 "For incident class the base anchor is its lenient score.\n")
        L.append("| Run | Incident class | Damage level | Human presence |")
        L.append("| --- | --- | --- | --- |")
        for t in tags:
            if t in summary["retention"]:
                r = summary["retention"][t]
                L.append(f"| {name(t)} | " + " | ".join(pct(r[x]["retention"]) for x in CLOSED_FIELDS) + " |")
        L.append("")

    if summary.get("vs_reference"):
        L.append(f"## 3. Paired comparison with `{summary['reference']}` (same images)\n")
        L.append("lost = baseline right and run wrong, gained = the opposite. p is the exact McNemar test. "
                 "changed = share of images whose answer text differs from the baseline.\n")
        L.append("| Run | Field | Lost | Gained | p | Answers changed % |")
        L.append("| --- | --- | --- | --- | --- | --- |")
        for t in tags:
            if t in summary["vs_reference"]:
                for field in CLOSED_FIELDS:
                    c = summary["vs_reference"][t][field]
                    L.append(f"| {name(t)} | {field} | {c['lost']} | {c['gained']} | {c['mcnemar_p']:.3f} | "
                             f"{pct(c['answers_changed_share'])} |")
        L.append("")

    L.append("## 4. Human presence in detail\n")
    any_run = runs[tags[0]]["human_presence"]
    L.append(f"Label mix: {any_run['label_distribution']}. Always answering "
             f"`{any_run['majority_class']}` would score {pct(any_run['majority_baseline_acc'])}%.\n")
    L.append("| Run | Class | Support | Predicted | Precision | Recall | F1 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    for t in tags:
        hp = runs[t]["human_presence"]
        for cls, v in hp["per_class"].items():
            L.append(f"| {name(t)} | {cls} | {v['support']} | {v['predicted']} | "
                     f"{pct(v['precision'])} | {pct(v['recall'])} | {pct(v['f1'])} |")
        other = hp["prediction_distribution"].get("(other answer)", 0)
        L.append(f"| {name(t)} | macro F1 {pct(hp['macro_f1'])}, answers outside the label set: {other} | | | | | |")
    L.append("")

    L.append("## 5. Free-text fields (original metrics)\n")
    L.append("| Run | Damaged objects found in description % | Scene analysis BLEU |")
    L.append("| --- | --- | --- |")
    for t in tags:
        bleu = runs[t]["scene_analysis_bleu"]
        L.append(f"| {name(t)} | {pct(runs[t]['damaged_objects'])} | "
                 f"{'nltk not installed' if bleu is None else f'{bleu:.4f}'} |")
    L.append("")

    if any(runs[t].get("meta") for t in tags):
        L.append("## 6. Memory and speed (GPU, batch size 1)\n")
        gpus = sorted({runs[t]["meta"]["versions"].get("gpu", "?") for t in tags if runs[t].get("meta")})
        L.append(f"GPU: {', '.join(gpus)}. Time is for the five questions of one image. "
                 "These are not edge-device measurements.\n")
        L.append("| Run | Weights MB | GPU after load MB | GPU peak MB | Median s/image | p95 s/image | Tokens/s |")
        L.append("| --- | --- | --- | --- | --- | --- | --- |")
        for t in tags:
            m = runs[t].get("meta")
            if not m:
                L.append(f"| {name(t)} | no meta file | | | | | |")
                continue
            tm = m["timing"]
            L.append(f"| {name(t)} | {m.get('weights_mb', {}).get('get_memory_footprint_mb', 'n/a')} | "
                     f"{m['gpu_mem_after_load_mb']} | {m['gpu_peak_mem_inference_mb']} | "
                     f"{tm['median_s_per_image']} | {tm['p95_s_per_image']} | {tm['generated_tokens_per_s']} |")
        L.append("")

    if summary.get("class_rule"):
        cr = summary["class_rule"]
        L.append("## 7. Class-only rule baseline (no model)\n")
        L.append("Each image gets the most common training answer for its incident class. "
                 "`label class` uses the labelled incident class (the best any class-only rule can do); "
                 "`model class` uses the incident class the fine-tuned model answered. "
                 "If the fine-tuned model is not above the rule, that question adds nothing beyond the incident class.\n")
        L.append("Rule learned from train.json: " + "; ".join(
            f"{field}: " + ", ".join(f"{c} -> {a}" for c, a in cr["table"][field].items()) for field in RULE_FIELDS) + "\n")
        L.append(f"| Rule | Field | Rule % (95% interval) | `{summary['reference']}` % | Model only right | Rule only right | p |")
        L.append("| --- | --- | --- | --- | --- | --- | --- |")
        for version, res in cr["versions"].items():
            for field in RULE_FIELDS:
                v = res[field]
                L.append(f"| {version} | {field} | {pct(v['strict_acc'])} ({pct(v['ci95_low'])} to {pct(v['ci95_high'])}) | "
                         f"{pct(v.get('model_acc'))} | {v.get('model_only_right', 'n/a')} | "
                         f"{v.get('rule_only_right', 'n/a')} | "
                         f"{'n/a' if v.get('mcnemar_p') is None else format(v['mcnemar_p'], '.3f')} |")
        L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--data_dir", default="Disaster_VQA")
    ap.add_argument("--labels", default=None,
                    help="JSON with human-verified labels, same layout as val.json; only the three "
                         "closed fields are read and they replace the GPT-5.1 labels")
    ap.add_argument("--reference", default="fp16_lora", help="run every other run is compared with")
    ap.add_argument("--base", default="fp16_none", help="run used as the lower anchor for gain retention")
    ap.add_argument("--extra", action="append", default=[], metavar="NAME=PATH",
                    help="also score a predictions file from elsewhere, e.g. original=after_training.json")
    args = ap.parse_args()

    keys, gt, n_overridden = load_ground_truth(args.data_dir, args.labels)
    labels_desc = "GPT-5.1 labels from val.json"
    if args.labels:
        labels_desc = f"{args.labels} ({n_overridden} label values differ from val.json)"

    sources = {}
    for path in sorted(glob.glob(os.path.join(args.results_dir, "preds_*.json"))):
        tag = os.path.basename(path)[len("preds_"):-len(".json")]
        sources[tag] = path
    for item in args.extra:
        if "=" not in item:
            print(f"--extra expects NAME=PATH, got {item!r}")
            return 2
        nm, path = item.split("=", 1)
        sources[nm] = path
    if not sources:
        print(f"No preds_*.json found in {args.results_dir}. Run quant/predict.py first.")
        return 1

    runs = {}
    for tag, path in sources.items():
        try:
            preds = load_predictions(path, keys)
        except Exception as e:
            print(f"[skip] {tag}: {e}")
            continue
        runs[tag] = score_run(keys, gt, preds)
        meta_path = os.path.join(args.results_dir, f"meta_{tag}.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r") as f:
                meta = json.load(f)
            meta.pop("per_image", None)
            runs[tag]["meta"] = meta
    if not runs:
        print("No run could be scored.")
        return 1

    order = [t for t in ORDER if t in runs] + sorted(t for t in runs if t not in ORDER)
    summary = {"n_images": len(keys), "labels": labels_desc, "reference": args.reference,
               "base": args.base, "order": order, "runs": runs}

    if args.reference in runs:
        summary["vs_reference"] = {t: compare_to_reference(runs[t], runs[args.reference])
                                   for t in order if t != args.reference}
        if args.base in runs:
            summary["retention"] = {t: gain_retention(runs[t], runs[args.base], runs[args.reference])
                                    for t in order if t not in (args.base,)}
        else:
            print(f"[note] base run '{args.base}' not found: gain retention is left out")
    else:
        print(f"[note] reference run '{args.reference}' not found: paired tests and retention are left out")
    summary["class_rule"] = class_rule_baseline(args.data_dir, keys, gt, runs, args.reference)

    md = build_markdown(summary)
    os.makedirs(args.results_dir, exist_ok=True)
    md_path = os.path.join(args.results_dir, "summary.md")
    json_path = os.path.join(args.results_dir, "summary.json")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md)
    slim = json.loads(json.dumps(summary))        # deep copy
    for r in slim["runs"].values():               # per-image vectors are not needed in the file
        r.pop("correct", None)
        r.pop("answers", None)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(slim, f, indent=2)

    print(md)
    print(f"\nwritten: {md_path}\n         {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
