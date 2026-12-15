"""Draw results_human/fig_human_labels.png: accuracy against GPT-5.1 labels and against human labels.

    python quant/plot_human_labels.py results_human/summary.json results_human/fig_human_labels.png
"""
import json, sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from matplotlib.patches import Patch
s = json.load(open(sys.argv[1])); out = sys.argv[2]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
F = ["incident_class","damage_level","human_presence"]; Q = ["Incident class","Damage level","Human presence"]
S = [("fp16_lora","16 bit","#1F3A5F","#9DB0C9"),("int4_merged","Merge, then 4 bit","#6E2A5E","#C9A3C0")]
x = np.arange(3); w = .19
f, ax = plt.subplots(1,2,figsize=(13,7),sharey=True)
for a,(m,name) in zip(ax,[("moondream2","Moondream2 (1.86B)"),("fastvlm","FastVLM (0.5B)")]):
    a.set_facecolor("#F6F7F9"); a.grid(axis="y",ls="--",color="#C9CED6",lw=.8); a.set_axisbelow(True)
    i = 0
    for tag,lab,dark,light in S:
        r = s["runs"][f"{m}/{tag}"]
        for src,col in (("gpt",dark),("human",light)):
            v = [100*r[q][src] for q in F]
            b = a.bar(x+(i-1.5)*(w+.02), v, w, color=col, edgecolor=dark, lw=1.2)
            a.bar_label(b, fmt="%.1f", fontsize=9, rotation=90, padding=3, color="#1F2A37"); i += 1
    a.set_xticks(x,Q,fontweight="bold",fontsize=11); a.set_ylim(0,110)
    a.set_title(name,fontweight="bold",fontsize=13,color="#1F2A37")
    for sp in ("left","bottom"): a.spines[sp].set_color("#1F2A37")
ax[0].set_ylabel("Accuracy (%)",fontweight="bold",fontsize=11)
f.suptitle("Accuracy Against GPT-5.1 Labels and Against Human Labels",fontweight="bold",fontsize=17,color="#1F2A37",y=.985)
f.text(.5,.925,"Same 257 validation images and answers; only the reference labels change",ha="center",fontsize=12,color="#6B7280")
H=[Patch(facecolor=d,edgecolor=d,label=f"{l}, GPT-5.1 labels") for _,l,d,_ in S[:1]]+[Patch(facecolor=li,edgecolor=d,label=f"{l}, human labels") for _,l,d,li in S[:1]]+[Patch(facecolor=d,edgecolor=d,label=f"{l}, GPT-5.1 labels") for _,l,d,_ in S[1:]]+[Patch(facecolor=li,edgecolor=d,label=f"{l}, human labels") for _,l,d,li in S[1:]]
leg=f.legend(handles=H,loc="lower center",ncol=4,fontsize=10,title="Model setting and reference labels:",bbox_to_anchor=(.5,.01),frameon=True,edgecolor="#C9CED6"); leg._legend_box.align="left"
f.tight_layout(rect=(0,.08,1,.93)); f.savefig(out,dpi=150)
