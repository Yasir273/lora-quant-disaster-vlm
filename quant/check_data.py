"""
Data check (no GPU): look for validation images that are near-identical to a
training image. AIDER is largely made of video frames, so a random split can
put almost the same frame on both sides, which inflates validation scores.

    python quant/check_data.py                    # default threshold
    python quant/check_data.py --max_distance 6   # looser match, more pairs

Method: a 64-bit difference hash (dHash) per image, compared by Hamming
distance. Distance 0 means the hashes are identical; small distances usually
mean the same scene with tiny changes. Pairs are candidates only: open a few
and look before deciding to drop them.

Writes results/near_duplicates.json and results/val_keys_no_duplicates.json
(the validation keys with no close training match).
Needs only Pillow.
"""
import argparse
import json
import os
import sys
from collections import Counter


def dhash(path: str, size: int = 8) -> int:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("L").resize((size + 1, size), Image.LANCZOS)
        px = list(im.tobytes())      # mode "L": one byte per pixel, row by row
    bits = 0
    for row in range(size):
        for col in range(size):
            left = px[row * (size + 1) + col]
            right = px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return bits


def list_images(root: str):
    out = []
    for cls in sorted(os.listdir(root)):
        d = os.path.join(root, cls)
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                out.append(f"{cls}/{name}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="Disaster_VQA")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--max_distance", type=int, default=4,
                    help="largest Hamming distance (out of 64 bits) still reported as a near-duplicate")
    args = ap.parse_args()

    train_root = os.path.join(args.data_dir, "Disaster_VQA_train")
    val_root = os.path.join(args.data_dir, "Disaster_VQA_val")
    with open(os.path.join(args.data_dir, "val.json"), "r") as f:
        val_keys = list(json.load(f)[0].keys())
    train_keys = list_images(train_root)
    print(f"train images: {len(train_keys)}   validation images: {len(val_keys)}")

    print("hashing ...")
    train_hash = {k: dhash(os.path.join(train_root, k)) for k in train_keys}
    val_hash = {k: dhash(os.path.join(val_root, k)) for k in val_keys}

    pairs = []
    for vk, vh in val_hash.items():
        best_key, best_d = None, 65
        for tk, th in train_hash.items():
            d = bin(vh ^ th).count("1")
            if d < best_d:
                best_key, best_d = tk, d
        if best_d <= args.max_distance:
            pairs.append({"val": vk, "closest_train": best_key, "distance": best_d,
                          "same_class": vk.split("/")[0] == best_key.split("/")[0]})
    pairs.sort(key=lambda p: (p["distance"], p["val"]))

    flagged = {p["val"] for p in pairs}
    clean = [k for k in val_keys if k not in flagged]
    by_dist = Counter(p["distance"] for p in pairs)
    by_class = Counter(p["val"].split("/")[0] for p in pairs)

    print(f"\nvalidation images with a training image at distance <= {args.max_distance}: "
          f"{len(pairs)} of {len(val_keys)} ({100 * len(pairs) / len(val_keys):.1f}%)")
    print(f"  by distance : {dict(sorted(by_dist.items()))}")
    print(f"  by class    : {dict(by_class)}")
    for p in pairs[:15]:
        print(f"  d={p['distance']}  {p['val']}  ~  {p['closest_train']}")
    if len(pairs) > 15:
        print(f"  ... {len(pairs) - 15} more in the output file")

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "near_duplicates.json"), "w") as f:
        json.dump({"max_distance": args.max_distance, "n_val": len(val_keys),
                   "n_flagged": len(pairs), "pairs": pairs}, f, indent=2)
    with open(os.path.join(args.out_dir, "val_keys_no_duplicates.json"), "w") as f:
        json.dump(clean, f, indent=2)
    print(f"\nwritten: {os.path.join(args.out_dir, 'near_duplicates.json')}")
    print(f"         {os.path.join(args.out_dir, 'val_keys_no_duplicates.json')} ({len(clean)} keys)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
