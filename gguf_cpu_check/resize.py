# Throwaway: the 20 validation images used by quant/cpu_timing.py, resized to
# 378x378 exactly like Moondream2's own preprocessing (PIL bicubic), saved as PNG.
import json, os, sys
import cv2
from PIL import Image
KEYS = ['flood/flood_image0214.jpg', 'flood/flood_image0088.jpg', 'flood/flood_image0136.jpg', 'flood/flood_image0357.jpg', 'flood/flood_image0185.jpg', 'normal/normal_image0665.jpg', 'normal/normal_image1585.jpg', 'normal/normal_image0074.jpg', 'normal/normal_image0129.jpg', 'normal/normal_image2312.jpg', 'normal/normal_image2935.jpg', 'normal/normal_image0892.jpg', 'normal/normal_image3433.jpg', 'collapsed_building/collapsed_building_image0421.jpg', 'collapsed_building/collapsed_building_image0340.jpg', 'collapsed_building/collapsed_building_image0480.jpg', 'collapsed_building/collapsed_building_image0268.jpg', 'collapsed_building/collapsed_building_image0014.jpg', 'fire/fire_image0482.jpg', 'fire/fire_image0433.jpg']
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for i, k in enumerate(KEYS):
    arr = cv2.imread(os.path.join(src, k))
    img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)).resize((378, 378), Image.BICUBIC)
    img.save(os.path.join(out, f"{i:02d}.png"))
json.dump(KEYS, open(os.path.join(out, "keys.json"), "w"), indent=1)
print("resized", len(KEYS), "images to", out)
