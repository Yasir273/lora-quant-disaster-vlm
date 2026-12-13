import os
import random
import json
from pathlib import Path
from shutil import copy

with open('AIDER_VQA_results_GPT4.json', 'r') as file:
    annotations = json.load(file)

images_list = list(annotations.keys())
data_dict = {
    "flood": [],
    "normal": [],
    "collapsed_building": [],
    "fire": []
}
for image_path in images_list:
    classname = image_path.split('/')[1]
    data_dict[classname].append(image_path)

train_dir = "Disaster_VQA_train"
val_dir = "Disaster_VQA_val"

for each_class in data_dict.keys():
    images_per_class = data_dict[each_class]
    samples_to_pick = 0.1 * len(images_per_class)
    val_samples = random.sample(images_per_class, int(samples_to_pick))
    for imagepath in images_per_class:
        if imagepath in val_samples:
            imagename = imagepath.split('/')[-1]
            save_dir = f"{val_dir}/{each_class}"
            Path(save_dir).mkdir(exist_ok=True, parents=True)
            save_path = f"{save_dir}/{imagename}"
            copy(imagepath, save_path)
        else:
            imagename = imagepath.split('/')[-1]
            save_dir = f"{train_dir}/{each_class}"
            Path(save_dir).mkdir(exist_ok=True, parents=True)
            save_path = f"{save_dir}/{imagename}"
            copy(imagepath, save_path)

new_annotations = {}
imagelist = list(annotations.keys())
for imagepath in imagelist:
    imagename = imagepath.split('/')[-1]
    new_annotations[imagename] = annotations[imagepath]

val_annotations = {}
train_annotations = {}

for classname in data_dict.keys():
    files = os.listdir(f"Disaster_VQA/Disaster_VQA_val/{classname}")
    # prepare val annotations
    for filename in files:
        val_annotations[f"{classname}/{filename}"] = new_annotations[filename]

for classname in data_dict.keys():
    files = os.listdir(f"Disaster_VQA/Disaster_VQA_train/{classname}")
    # prepare val annotations
    for filename in files:
        train_annotations[f"{classname}/{filename}"] = new_annotations[filename]


with open('train.json', 'w') as file:
    json.dump([train_annotations], file)

with open('val.json', 'w') as file:
    json.dump([val_annotations], file)

len(train_annotations)