# Vision-Language Models and VQA for Disaster Response and Aerial / UAV / Remote-Sensing Damage Assessment (2023 - Nov 2026)

Reading conventions used in these notes:
- **[verified]** = I opened the source (or a search result quoting it) in this session and the fact is stated there.
- **[recalled, not re-verified]** = widely known bibliographic fact from my background knowledge with the canonical URL given, but I did not re-open the paper this session. Treat numbers with this tag as needing a quick check before they go into a report.
- Most arXiv fetches returned the abstract page only, so many papers have no result numbers below. Where that is the case it is stated; nothing has been filled in by guesswork.

---

## Key Question 1: What are the main disaster / aerial VQA and captioning datasets and benchmarks?

### Takeaway
The field has two generations: classic 2018-2023 perception datasets (AIDER, FloodNet, RescueNet, xBD, LADI, CrisisMMD, Incidents1M) and a 2025-2026 wave of VLM-era instruction benchmarks (DisasterM3, QCRI DisasterVQA, DisasterBench, DisasterVLG, WildFireVQA / FlameVQA, GEOBench-VLM). Two things matter directly for the student team: (1) the name "DisasterVQA" is now taken by a QCRI benchmark published at ICWSM 2026, and (2) DisasterBench (June 2026) already proposes a 2B-parameter on-edge disaster VLM, which is the closest direct competitor to a LoRA-tuned Moondream2.

### Cited Findings

#### AIDER / AIDERv2 (the team's source data) - UAV / aerial, classification
- AIDER comes from the KIOS Research and Innovation Center of Excellence, University of Cyprus (Christos Kyrkou, Theocharis Theocharides). Images were manually collected for four disaster events: Fire/Smoke, Flood, Collapsed Building/Rubble, Traffic Accidents, plus a Normal class. [verified] — [GitHub ckyrkou/AIDER](https://github.com/ckyrkou/AIDER)
- AIDER is deliberately imbalanced: around 500 images per disaster class and over 4,000 normal images. Released for non-commercial / academic use. [verified via search summary of Zenodo record] — [Zenodo 3888300](https://zenodo.org/records/3888300)
- Original papers: Kyrkou and Theocharides, "Deep-Learning-Based Aerial Image Classification for Emergency Response Applications Using Unmanned Aerial Vehicles", CVPR Workshops 2019. [verified] — [arXiv 1906.08716](https://arxiv.org/abs/1906.08716); and "EmergencyNet" (IEEE JSTARS 2020), a lightweight CNN for embedded drone platforms. [verified via search summary] — [GitHub ckyrkou/AIDER](https://github.com/ckyrkou/AIDER)
- AIDERv2: 16,723 aerial images in 4 classes (earthquake / collapsed buildings, flood, wildfire / fire, normal), resized to 224x224x3; record published March 2024; authors ask users to cite Shianios, Kyrkou and Kolios (2023) and a 2024 DiRecNetV2 paper. [verified via search summary] — [Zenodo 10891054](https://zenodo.org/records/10891054)
- Note for the team: the original AIDER has 5 classes including Traffic Accident; the team's 4-class description (flood, fire, collapsed building, normal) matches the AIDERv2 class set, or AIDER with the traffic class dropped. Worth stating explicitly in the write-up which version was used. (Class lists per the two sources above.)

#### FloodNet and FloodNet-VQA - UAV, segmentation + classification + VQA
- FloodNet (Rahnemoonfar et al., IEEE Access 2021) is a high-resolution UAV dataset collected after Hurricane Harvey with DJI Mavic Pro quadcopters; its VQA part is described by the authors as the first VQA dataset focused on UAV imagery for disaster damage assessment. Baselines: Stacked Attention Network and MFB with co-attention. [verified via search summary] — [arXiv 2012.02951](https://arxiv.org/abs/2012.02951)
- A later study reports FloodNet-VQA scale as 2,348 images and 10,480 QA pairs with seven question categories: Simple Counting, Complex Counting, Road Condition Recognition, Density Estimation, Risk Assessment, Building Condition Recognition, Entire Image Condition. [verified via search summary; the figure comes from a secondary paper, not the original] — [TinyVQA, arXiv 2404.03574](https://arxiv.org/pdf/2404.03574)
- "An Efficient Modern Baseline for FloodNet VQA" (2022) re-split the labelled data so no image appears in both train and test, leaving 4,511 QA pairs over 1,448 images. [verified via search summary] — [arXiv 2205.15025](https://arxiv.org/abs/2205.15025)
- Data availability: BinaLab GitHub repository FloodNet-Supervised_v1.0. [verified via search summary] — [arXiv 2012.02951](https://arxiv.org/abs/2012.02951)

#### RescueNet, HurMic-VQA and RescueNet-VQA - UAV, Hurricane Michael
- RescueNet is a UAV dataset of post-Hurricane Michael imagery with pixel-level annotation (buildings, roads, pools, trees, etc.); image count grew from 1,973 in the earlier HRUD release to 4,494. [verified via search summary] — [arXiv 2202.12361](https://arxiv.org/abs/2202.12361)
- VQA-Aid (Sarkar and Rahnemoonfar, 2021; presented at the ICML 2021 Climate Change AI workshop) introduced HurMic-VQA, a VQA dataset from UAV imagery of Hurricane Michael, with baseline VQA model comparisons. [verified via search summary] — [arXiv 2106.10548](https://arxiv.org/abs/2106.10548)
- RescueNet-VQA is used as one of two UAV benchmarks (with FloodNet) in ThiFAN-VQA (Karimi, Le, Rahnemoonfar, Nov 2025), described as covering hurricane-affected regions. [verified] — [arXiv 2511.19557](https://arxiv.org/abs/2511.19557)
- Do not confuse with "RescueNet: Joint Building Segmentation and Damage Assessment from Satellite Imagery" (2020), an unrelated satellite model evaluated on xBD. [verified via search summary] — [arXiv 2004.07312](https://arxiv.org/abs/2004.07312)

#### xBD / xView2 and BRIGHT - satellite, bi-temporal building damage
- xBD: 850,736 building annotations across 45,362 km2 of imagery, covering 19 disaster events (floods, volcanic eruptions, earthquakes, hurricanes, etc.); described at release as the largest building damage assessment dataset. [verified via search summary] — [arXiv 1911.09296](https://arxiv.org/abs/1911.09296)
- xBD and BRIGHT are the source of 26 of the 36 events in DisasterM3, so they now sit underneath the main satellite VLM benchmark. [verified] — [DisasterM3, arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)

#### DisasterM3 (NeurIPS 2025) - satellite, bi-temporal optical + SAR, the main 2025 VLM benchmark
- Authors: Junjue Wang, Weihao Xuan, Heli Qi, Zhihao Liu, Kunyi Liu, Yuhan Wu, Hongruixuan Chen, Jian Song, Junshi Xia, Zhuo Zheng, Naoto Yokoya (corresponding). Affiliations listed: The University of Tokyo, RIKEN AIP, Waseda University, Stony Brook University, Stanford University. NeurIPS 2025 poster. [verified] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2); [NeurIPS page](https://neurips.cc/virtual/2025/poster/121427)
- Size: 26,988 bi-temporal images (22,214 optical, 4,774 SAR) and 123,010 instruction pairs; 36 historical events over 5 continents, 10 disaster types. Split into Instruct (92,968 pairs) and Bench (30,042 pairs). 10 new events come from Maxar Open Data; optical is WorldView-series at 0.8 m; SAR from Capella Space and Umbra. [verified] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- Nine tasks: disaster scene recognition, disaster type recognition, bearing-body recognition, building damage counting, damaged road estimation, object relational reasoning, disaster referring segmentation, disaster caption, restoration advice. Building damage follows a three-level intact / damaged / destroyed scheme based on FEMA guidelines. [verified] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- Label construction: GPT-4o generated prompt variants and distractors while disaster experts annotated correct answers; counts derived from annotated damage masks with distractors at +/-20% and +/-40%; experts drafted reports using UNITAR and FEMA guidance and GPT-4o polished the wording; QC included expert checks on 10-20% of samples and GPT-4.1 consistency checks. [verified] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- Headline results from the abstract: 14 generic, commercial and remote-sensing VLMs struggle; fine-tuning four VLMs on the dataset gives gains of up to 10.4% on QA, 2.1 points on report generation, and 40.8% on referring segmentation. [verified via search summary] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v1)
- Optical-SAR track: GPT-4o 32.1% average accuracy, GPT-4.1 35.2%; disaster type recognition is GPT-4o's best task at 73.1%; fine-tuned InternVL3-8B reaches 34.1% and fine-tuned Qwen2.5-VL-7B 29.9%; TEOChat 15.0% and EarthDial 16.3%. [verified; the two GPT figures were corroborated by two independent reads] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- Referring segmentation (optical-optical mIoU): LISA-7B 27.5, GeoPixel-7B 14.3, PSALM-1.3B 9.7; after fine-tuning LISA-7B 44.8 and PSALM-1.3B 50.5. [verified] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- Building damage counting is close to floor for all zero-shot models on the optical track (reported accuracies in the single digits to about 11%, for example GPT-4o 10.6, Qwen2.5-VL-32B 11.6), rising to 21.5 (Qwen2.5-VL-7B) and 23.9 (InternVL3-8B) after fine-tuning. [verified, but UNCERTAIN column alignment: the HTML table extraction was ambiguous for some rows and the AVG column did not match a simple mean, so check Table 2 in the PDF before quoting any optical-track number] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- Code and data: github.com/Junjue-Wang/DisasterM3. The arXiv paper is under CC BY-NC-SA 4.0; a separate dataset licence was not found in the text read. [verified] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)

#### DisasterVQA (QCRI, ICWSM 2026) - ground-level / social media. NAME COLLISION with the team's dataset
- "DisasterVQA: A Visual Question Answering Benchmark Dataset for Disaster Scenes" by Aisha Al-Mohannadi, Ayisha Firoz, Yin Yang, Muhammad Imran, Ferda Ofli (Qatar Computing Research Institute and College of Science and Engineering, Hamad Bin Khalifa University; Qatar University). Published at AAAI ICWSM 2026. [verified] — [arXiv 2601.13839](https://arxiv.org/html/2601.13839v1); [ICWSM proceedings](https://ojs.aaai.org/index.php/ICWSM/article/view/42776)
- 1,395 real-world images and 4,405 QA pairs: 2,153 binary, 1,693 multiple-choice, 559 open-ended. Images are ground-level, drawn from CrisisMMD, Incidents1M and MEDIC (not aerial). Questions are mapped to humanitarian frameworks FEMA ESF and OCHA MIRA. [verified] — [arXiv 2601.13839](https://arxiv.org/html/2601.13839v1)
- Annotation: GPT-4o generated candidate questions (three per type per image); two annotators filtered and corrected; two senior researchers did final QA. That is, LLM-drafted but human-verified, unlike a pure GPT-4 labelling pipeline. [verified] — [arXiv 2601.13839](https://arxiv.org/html/2601.13839v1)
- Seven VLMs evaluated: Molmo-7B-D, LLaMA-3.2-11B, Pixtral-12B, Mistral-Small-3.1-24B, Qwen2.5-VL-32B (4-bit AWQ), GPT-4o-mini, GPT-4.1-mini. Best overall is GPT-4.1-mini: binary 0.91, open-ended 0.83, multiple-choice F1 0.85. [verified] — [arXiv 2601.13839](https://arxiv.org/html/2601.13839v1)
- Availability: code at github.com/qcri/DisasterVQA; data on Zenodo and Hugging Face. [verified via search] — [GitHub qcri/DisasterVQA](https://github.com/qcri/DisasterVQA); [Hugging Face QCRI/DisasterVQA](https://huggingface.co/datasets/QCRI/DisasterVQA); [Zenodo 18365212](https://zenodo.org/records/18365212)

#### DisasterBench + DisasterVL (June 2026 preprint) - low-altitude UAV, with a 2B edge model. Closest competitor
- "DisasterBench: A Multimodal Benchmark for UAV-Based Disaster Response in Complex Environments" (Tan Zhang, Quanyou Li, Lu Zhang, Jun Liu, Xiaofeng Zhu, Ping Hu), arXiv, 4 June 2026. Covers 14 disaster-related scene types, 9 response-critical tasks, and pre- / during- / post-disaster stages, with tasks on causal attribution, propagation prediction, damage analysis and decision-oriented reasoning, on noisy low-altitude UAV views. [verified, abstract only] — [arXiv 2606.06217](https://arxiv.org/abs/2606.06217)
- It proposes DisasterVL, "a lightweight 2B-parameter multimodal model for on-edge reasoning", trained in three stages (domain instruction tuning, chain-of-thought-guided multimodal alignment, reinforcement-learning-based policy optimisation). 21 MLLMs are evaluated; the abstract claims DisasterVL beats all evaluated open-source models and reaches "GPT-4o-comparable reasoning accuracy with superior efficiency". No numbers are in the abstract. Code: github.com/TanmouTT/DisasterBench. [verified, abstract only] — [arXiv 2606.06217](https://arxiv.org/abs/2606.06217)

#### DisasterVLG (Nov 2026 preprint) - very large scale grounded disaster VQA
- "DisasterVLG: Vision-Language Grounding and Evidence-Based Reasoning for Disaster Scene Understanding" (Ali Diba, Aisha Al-Mohannadi, Yin Yang, Muhammad Imran, Ferda Ofli; same QCRI group as DisasterVQA by authorship), arXiv v1 9 Nov 2026. 1.24M disaster images from 142 countries with 33M structured annotations; human-verified test set of 38K images and 1.15M annotations. Tasks: dense captioning with localisation, incident assessment, relational scene description, crisis-grounded VQA with evidence text, positive / negative question pairs and difficulty labels. CC BY 4.0 paper licence; dataset, models and code promised. [verified, abstract only] — [arXiv 2611.12144](https://arxiv.org/abs/2611.12144)
- A search snippet of the same paper gives 1,235,605 images across 29 canonical hazard types, 1.2M evidence-grounded captions and more than 23M question annotations. [verified via search snippet] — [arXiv 2611.12144](https://arxiv.org/pdf/2611.12144)

#### Wildfire VQA benchmarks (2026 preprints) - UAV, RGB + thermal
- WildFireVQA: "A Large-Scale Radiometric Thermal VQA Benchmark for Aerial Wildfire Monitoring"; built on FLAME 3 imagery; argues that existing remote-sensing VQA benchmarks are RGB-centric and lack thermal reasoning and smoke-observability evaluation. [verified via search snippet] — [arXiv 2604.20190](https://arxiv.org/pdf/2604.20190)
- FlameVQA: described as the first UAV wildfire VQA benchmark pairing RGB imagery with radiometric thermal supervision. [verified via search snippet] — [arXiv 2606.27128](https://arxiv.org/pdf/2606.27128)

#### LADI v2 (2024) - low-altitude aerial, multi-label
- LADI v2 (Samuel Scheele, Katherine Picchione, Jeffrey Liu; arXiv June 2024): about 10,000 aerial disaster images taken in the United States by the Civil Air Patrol in response to federally declared emergencies 2015-2023, from small manned and unmanned aircraft; multi-label annotation by trained CAP volunteers; two pretrained baseline classifiers released; data and code public; paper CC BY 4.0. [verified] — [arXiv 2406.02780](https://arxiv.org/abs/2406.02780)
- The paper compares its classifiers with VLMs; a search snippet reports that GPT-4o broadly outperforms the open LLaVA-NeXT model, with the caveat that the closed model is hard to build on. [verified via search snippet only; exact mAP not retrieved] — [arXiv 2406.02780](https://arxiv.org/pdf/2406.02780)

#### CrisisMMD, Incidents1M, MEDIC - ground-level / social media
- CrisisMMD (Firoj Alam, Ferda Ofli, Muhammad Imran, QCRI; ICWSM 2018): multimodal Twitter data from seven natural disasters in 2017, three annotation types; release v2.0 has 16,058 tweets and 18,082 images. [verified via search] — [CrisisNLP CrisisMMD page](https://crisisnlp.qcri.org/crisismmd); [arXiv 1805.00713](https://ar5iv.labs.arxiv.org/html/1805.00713)
- Licences as reported by the DisasterVQA paper: CrisisMMD and MEDIC are CC BY-NC-SA 4.0, Incidents1M is MIT. [verified] — [arXiv 2601.13839](https://arxiv.org/html/2601.13839v1)

#### GEOBench-VLM (ICCV 2025) and other general EO benchmarks with disaster content
- GEOBench-VLM (Danish, Munir, Shah, Kuckreja, F. S. Khan, Fraccaro, Lacoste, S. Khan): over 10,000 manually verified instructions across scene understanding, counting, localisation, fine-grained categorisation, segmentation and temporal analysis. Best model LLaVA-OneVision reaches only 41.7% on multiple-choice questions, slightly above GPT-4o and about twice random. Public on GitHub under The-AI-Alliance. [verified] — [arXiv 2411.19325](https://arxiv.org/abs/2411.19325); [ICCV 2025 paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Danish_GEOBench-VLM_Benchmarking_Vision-Language_Models_for_Geospatial_Tasks_ICCV_2025_paper.pdf)
- A search snippet of the ICCV paper says GPT-4o was the top performer in disaster classification but ranked lowest on earthquake impact estimation. [verified via search snippet only] — [ICCV 2025 paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Danish_GEOBench-VLM_Benchmarking_Vision-Language_Models_for_Geospatial_Tasks_ICCV_2025_paper.pdf)
- "Good at captioning, bad at counting: Benchmarking GPT-4V on Earth observation data" (Chenhui Zhang, Sherrie Wang; arXiv Jan 2024): tasks span scene understanding, localisation and counting, and change detection, with disaster relief as one scenario. GPT-4V is strong on open-ended captioning and location understanding but weak on localisation and counting. [verified] — [arXiv 2401.17600](https://arxiv.org/abs/2401.17600)

#### Other flood VQA data
- FFD-IQA (Sun, Wang, Peng, Dec 2023): 2,058 images and 22,422 question / ground-truth pairs for flood damage assessment, introduced with the zero-shot ZFDDA model. [verified via search summary] — [arXiv 2312.01882](https://arxiv.org/abs/2312.01882)
- Flood-ReasonSeg (in AVERY, Nov 2025): about 100 flood images (70/30 split, augmented to about 300 training samples) targeting people needing rescue and vehicles stranded by water. [verified] — [arXiv 2511.18151](https://arxiv.org/html/2511.18151v1)
- GRDisaster / PhotoMappers (Sep 2026 preprint): 26,340 images in 8,780 human-validated triplets of crowdsourced (VGI), street-view (SVI) and remote-sensing (RSI) images from 2018-2024 events; 7,024 training groups and 1,756 test groups. [verified] — [arXiv 2610.00302](https://arxiv.org/html/2610.00302v1)

### Inferences
- The team's dataset (about 2.5k AIDER images x 5 fixed questions, GPT-4-generated answers) is small and single-source next to the 2025-2026 benchmarks, and its labels are not human-verified. Every comparable recent benchmark read here (DisasterM3, QCRI DisasterVQA, DisasterVLG test set) includes an explicit human verification step, so a human-audited validation subset would be the cheapest credibility upgrade.
- Because QCRI's DisasterVQA is peer-reviewed under the same name and is ground-level rather than aerial, the team should rename or always qualify their dataset (for example "AIDER-VQA") to avoid reviewers assuming it is the QCRI benchmark.
- The aerial UAV niche with fixed operational questions (incident type, damage level, human presence) is not directly covered by DisasterM3 (satellite) or QCRI DisasterVQA (ground-level); DisasterBench is the only benchmark found that targets low-altitude UAV reasoning, and it is a preprint with no numbers in its abstract. That leaves room for a clearly scoped UAV contribution.
- FloodNet-VQA and RescueNet-VQA are the natural out-of-distribution test sets for a model trained on AIDER-derived QA, since both are real UAV imagery with human-made answers.

### Gaps
- RescueNet-VQA original paper: I could not locate its primary source this session. My recollection is Sarkar and Rahnemoonfar, "RescueNet-VQA: A Large-Scale Visual Question Answering Benchmark for Damage Assessment", IGARSS 2023, but this is **not verified**, and no image / QA counts were found. Whether it is an extension of HurMic-VQA was also not established.
- RescueNet journal venue: I recall publication in Scientific Data (2023), but the search only confirmed the arXiv record (2202.12361, revised Oct 2023). Unverified.
- FloodNet original image and QA counts: the 2,348 images / 10,480 QA pairs figure is from a secondary paper; the original paper's own counts were not re-read.
- Incidents1M (I recall 977,088 images, 43 incident and 49 place categories, MIT-led with QCRI co-authors, https://arxiv.org/abs/2201.04236) and MEDIC: no source retrieved this session, so sizes and institutions are unverified.
- LADI v2 affiliation (I recall MIT Lincoln Laboratory) and exact classifier-vs-GPT-4o numbers: not on the abstract page; the PDF fetch returned unreadable binary.
- xView2 challenge leaderboard and current supervised state of the art on xBD: not researched.
- DisasterBench dataset size, annotation method and all result numbers; DisasterVLG result numbers and whether it includes aerial imagery; WildFireVQA and FlameVQA sizes and institutions: abstracts or snippets only.
- State-of-the-art supervised accuracy on FloodNet-VQA: not retrieved (the 2022 "Efficient Modern Baseline" claims SOTA but I did not obtain the figure).
- No published paper was found that fine-tunes or evaluates Moondream2 on disaster imagery.

---

## Key Question 2: What remote-sensing VLMs exist, who built them, and how do they do on disaster tasks versus general VLMs?

### Takeaway
There are a dozen-plus remote-sensing VLMs (MBZUAI, Stanford, Zhejiang Lab and several Chinese universities dominate), but on the one benchmark that tests them on disaster tasks (DisasterM3) they trail larger general-purpose models: TEOChat and EarthDial score about 15-16% on the optical-SAR track against 32-35% for GPT-4o / GPT-4.1. A 2026 diagnostic survey reaches the same general conclusion: RS-specific models do not consistently beat general ones.

### Cited Findings

#### Model roster
- GeoChat (MBZUAI; CVPR 2024): grounded LLaVA-style RS assistant. [recalled, not re-verified] — [arXiv 2311.15826](https://arxiv.org/abs/2311.15826)
- EarthGPT (Beijing Institute of Technology; IEEE TGRS 2024). [recalled, not re-verified; cited as Zhang et al. 2024 in a survey] — [arXiv 2401.16822](https://arxiv.org/abs/2401.16822)
- RSGPT (2023; introduces RSICap / RSIEval). [recalled, not re-verified] — [arXiv 2307.15266](https://arxiv.org/abs/2307.15266)
- RS-LLaVA: Yakoub Bazi, Laila Bashmal, Mohamad Mahmoud Al Rahhal, Riccardo Ricci, Farid Melgani; Remote Sensing 2024, 16, 1477; applies LoRA fine-tuning to LLaVA for RS captioning and VQA. The PDF is hosted on the University of Trento repository. [verified via search; my recollection that the other affiliation is King Saud University is not re-verified] — [RS-LLaVA PDF, Univ. Trento IRIS](https://iris.unitn.it/retrieve/8bf98872-67b2-4977-8387-b76b61e13eb6/2024_Remote%20Sensing-RSLLAVA.pdf)
- SkyEyeGPT (Zhan et al.; based on MiniGPT-v2; unifies RS vision-language tasks by instruction tuning). [verified via search; institution, which I recall as Northwestern Polytechnical University, not re-verified] — [arXiv 2401.09712](https://arxiv.org/pdf/2401.09712)
- LHRS-Bot (Muhtar et al.; ECCV 2024; I recall Nanjing University). [cited in survey; institution and venue recalled, not re-verified] — [arXiv 2402.02544](https://arxiv.org/abs/2402.02544)
- TEOChat (Jeremy Irvin, Emily Ruoyu Liu, Joyce Chuyi Chen, Ines Dormoy, Jinyoung Kim, Samar Khanna, Zhuo Zheng, Stefano Ermon; ICLR 2025): first assistant for temporal sequences of EO data; its instruction dataset includes building change and damage assessment, semantic change detection and temporal scene classification; reported to outperform GPT-4o and Gemini 1.5 Pro on multiple temporal tasks. [verified; Stanford affiliation is recalled, not on the page] — [arXiv 2410.06234](https://arxiv.org/abs/2410.06234)
- EarthDial (CVPR 2025; MBZUAI-led with IBM Research and others): multi-sensor, multi-temporal conversational model. [recalled, not re-verified; evaluated as "EarthDial-4B" in DisasterM3] — [arXiv 2412.15190](https://arxiv.org/abs/2412.15190)
- GeoPixel (MBZUAI; ICML 2025): pixel-grounding RS model. [recalled, not re-verified; evaluated as "GeoPixel-7B" in DisasterM3] — [arXiv 2501.13925](https://arxiv.org/abs/2501.13925)
- Falcon (Zhejiang Lab; arXiv March 2025): described as the first RS VLM with image-, region- and pixel-level understanding, supporting 14 tasks in a unified architecture. [verified via search; author e-mails at zhejianglab.org] — [arXiv 2503.11070](https://arxiv.org/abs/2503.11070)

#### Disaster evaluations of RS VLMs
- DisasterM3 optical-SAR average accuracy: TEOChat 15.0%, EarthDial 16.3%, versus LLaVA-OV-7B 19.8%, InternVL3-8B 21.5%, Qwen2.5-VL-7B 22.6%, InternVL3-78B 31.8%, GPT-4o 32.1%, GPT-4.1 35.2%. [verified] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- DisasterM3 referring segmentation: the RS-specific GeoPixel-7B (14.3 mIoU optical-optical, 4.0 optical-SAR) is below the general LISA-7B (27.5 and 10.9). [verified] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- DisasterM3 authors attribute weak performance to the lack of a disaster-specific corpus, the cross-sensor gap, and insensitivity to damaged-object counting. [verified via search summary of abstract] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v1)
- A small general model in the same table: Qwen2.5-VL-3B scores 15.0% on optical-SAR, roughly level with the RS-specific 7B and 4B models. [verified] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- "Multimodal Large Language Models for Remote Sensing Image Understanding: Domain-Specific or General-Purpose?" (Qiwei Ma, Chunping Qiu, Xinjun Cheng, Xiaoyu Zhang, Puhong Duan, Ke Yang, Xudong Kang, Shutao Li; arXiv July 2026): general-purpose MLLMs can match or outperform RS-specific ones on several tasks without RS fine-tuning; RS models keep an edge mainly in visual grounding and high-resolution VQA. [verified, abstract only] — [arXiv 2607.20284](https://arxiv.org/abs/2607.20284)
- GEOBench-VLM: the best model overall is a general one (LLaVA-OneVision, 41.7% MCQ accuracy). [verified] — [arXiv 2411.19325](https://arxiv.org/abs/2411.19325)

#### Surveys to cite
- "Vision-Language Modeling Meets Remote Sensing: Models, Datasets and Perspectives" (2025). — [arXiv 2505.14361](https://arxiv.org/pdf/2505.14361)
- "Towards Vision-Language Geo-Foundation Model: A Survey" (2024). — [arXiv 2406.09385](https://arxiv.org/abs/2406.09385)
- "Remote Sensing SpatioTemporal Vision-Language Models: A Comprehensive Survey" (2024-2025). — [arXiv 2412.02573](https://arxiv.org/html/2412.02573v3)
- "Remote Sensing Image Intelligent Interpretation with the Language-Centered Perspective" (2025); its benchmark table includes a disaster column in which GeoChat appears to score about 1.7 / 5 (UNCERTAIN: table hard to parse). — [arXiv 2508.06832](https://arxiv.org/pdf/2508.06832)
- "Vision-Language Models in Remote Sensing: Current Progress and Future Trends" (2023). — [arXiv 2305.05726](https://arxiv.org/html/2305.05726v2)

### Inferences
- For a disaster project, starting from an RS-specific VLM is not obviously better than starting from a general small VLM: the evidence read here shows domain fine-tuning on disaster data matters far more than generic RS pre-training (fine-tuned 7-8B general models overtake all zero-shot RS models on DisasterM3). This supports the team's choice of a general small VLM plus LoRA, provided they show the fine-tuning delta.
- All RS VLMs listed are 4B-7B or larger and trained mostly on satellite / high-altitude imagery; none targets sub-3B edge deployment on oblique low-altitude drone views, which is where Moondream2 on AIDER sits.

### Gaps
- Institutions and venues tagged "recalled" above (GeoChat, EarthGPT, RSGPT, LHRS-Bot, EarthDial, GeoPixel, SkyEyeGPT, RS-LLaVA second affiliation) were not re-opened; check each arXiv page before printing.
- I found no evaluation of EarthGPT, RS-LLaVA, RSGPT, SkyEyeGPT, LHRS-Bot or Falcon on any disaster benchmark.
- TEOChat's own xBD damage numbers and EarthDial's disaster-task numbers were not retrieved (abstract only).
- GeoChat's row in the DisasterM3 optical table was only partly extractable; do not quote a GeoChat number without checking the PDF.
- Newer 2026 RS VLMs beyond Falcon were not surveyed systematically.

---

## Key Question 3: Recent papers applying VLMs / LLMs to disaster damage assessment, flood / wildfire understanding, search and rescue, or UAV onboard scene understanding

### Takeaway
The literature splits into (a) zero-shot / prompting pipelines on FloodNet-style UAV VQA from Rahnemoonfar's group and others, (b) zero-shot benchmarking of GPT-4o-class models, which consistently shows good incident-type recognition but poor counting and severity grading, and (c) a small systems literature on running VLMs on or near the drone (split computing, SmolVLM profiling, TinyVQA). Almost nobody reports a fine-tuned sub-3B VLM on aerial disaster VQA with on-device latency, which is the team's exact niche, with DisasterBench's DisasterVL as the one exception found.

### Cited Findings

#### Zero-shot and prompting methods on UAV disaster VQA
- ZeShot-VQA (Ehsan Karimi, Maryam Rahnemoonfar; IGARSS 2025): VLM-based zero-shot VQA with answer mapping on FloodNet; motivated by the fact that classic VQA models pick from a fixed answer list and must be retrained for new answers. No numbers in the abstract. [verified, abstract only] — [arXiv 2506.00238](https://arxiv.org/abs/2506.00238)
- ThiFAN-VQA (Karimi, Le, Rahnemoonfar; arXiv Nov 2025): two-stage framework; stage 1 generates reasoning traces with chain-of-thought and in-context learning, stage 2 selects the most coherent answer, supported by a custom retrieval system; evaluated on FloodNet and RescueNet-VQA; motivated by generative models hallucinating or giving generic answers and by the cost of labelled data. No numbers in the abstract. [verified, abstract only] — [arXiv 2511.19557](https://arxiv.org/abs/2511.19557)
- Instruct-ICL (Zarbaft, Karimi, Le and others; 2026 arXiv listing): in-context learning inside a chain-of-thought framework on FloodNet; notes that zero-shot MLLMs often hallucinate, producing wrong answers despite seemingly valid reasoning. [verified via search snippet] — [arXiv 2605.11439](https://arxiv.org/pdf/2605.11439)
- ZFDDA (Sun, Wang, Peng; Dec 2023): zero-shot flood damage VQA without pre-training, using chain-of-thought prompting of an LLM; introduces FFD-IQA. [verified via search summary] — [arXiv 2312.01882](https://arxiv.org/abs/2312.01882)
- "Continual VQA for Disaster Response Systems" (2022). [found in search results only; contents not read] — [arXiv 2209.10320](https://arxiv.org/pdf/2209.10320)

#### Zero-shot evaluations of GPT-4o / Gemini / open VLMs on disaster imagery
- DisasterM3 (satellite, 2025): GPT-4o 32.1% and GPT-4.1 35.2% average on optical-SAR QA; GPT-4o disaster-type recognition 73.1%; building damage counting RMSE 127.51 for GPT-4o versus 69.66 for base Qwen2.5-VL-7B and 61.39 for fine-tuned Qwen2.5-VL-7B. [verified] — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- QCRI DisasterVQA (ground-level, 2026): GPT-4.1-mini binary 0.91, open-ended 0.83, MCQ F1 0.85; Mistral-Small-3.1-24B about 0.91 on binary; errors include missed partially visible objects, counting and quantity estimation, and over-interpreting benign scenes as disasters (fire dancing labelled "on fire"). [verified] — [arXiv 2601.13839](https://arxiv.org/html/2601.13839v1)
- GRDisaster (Wenping Yin, Naixia Mou, Fabian Deuser, Xiao Xiang Zhu, Ziqi Liu, Weijia Li, Pedram Ghamisi, Hao Li; arXiv Sep 2026): zero-shot damage severity (low / medium / high) from crowdsourced images. Overall severity agreement / weighted kappa: GPT-4o 0.739 / 0.688, Qwen3.6-27B 0.711 / 0.630, InternVL3-8B 0.338 / 0.226. InternVL3-8B overestimates severity in 62.0% of cases; GPT-4o over 10.6% and under 15.5%. Reference labels were mostly generated by Gemini-3.6-Flash with human verification of 20%, which the paper itself flags as a circularity risk. [verified] — [arXiv 2610.00302](https://arxiv.org/html/2610.00302v1)
- GEOBench-VLM (ICCV 2025): LLaVA-OneVision best at 41.7% MCQ; GPT-4o top on disaster classification but lowest on earthquake impact estimation (the latter from a search snippet). [verified / snippet] — [arXiv 2411.19325](https://arxiv.org/abs/2411.19325)
- Zhang and Wang (2024): GPT-4V "significantly underestimates the number of damaged buildings for every damage category" on xBD-style counting. [verified via search snippet] — [arXiv 2401.17600](https://arxiv.org/pdf/2401.17600)
- LADI v2 (2024): GPT-4o broadly outperforms LLaVA-NeXT zero-shot on low-altitude disaster multi-label classification. [verified via search snippet only] — [arXiv 2406.02780](https://arxiv.org/pdf/2406.02780)
- "Automated Wildfire Damage Assessment from Multi-view Ground-level Imagery" (2025): zero-shot GPT-4o pipeline classifying parcel-level damage as affected / no damage / destroyed. [verified via search snippet] — [arXiv 2509.01895](https://arxiv.org/pdf/2509.01895)

#### LLM / VLM systems for damage assessment at scale
- DamageScope (Ravi K. Rajendran, Biplob Debnath, Murugan Sankaradas, Srimat T. Chakradhar; NEC Laboratories America; arXiv Aug 2026): RAG pipeline over satellite imagery using GPT-4o on xBD (Joplin tornado subset). Clustering representatives so the VLM runs only on them cuts ingestion from 2,436.1 s to 172.9 s (14.08x) on one image; one GPT-4o inference takes about 8.4 s, about 23 hours sequentially for 10,000 buildings; QA latency 2.10 s to 0.69 s. The paper does not report the accuracy of the VLM's damage predictions. [verified] — [arXiv 2608.21529](https://arxiv.org/html/2608.21529v1)

#### On-board / edge VLMs for drones and search and rescue
- DisasterVL (in DisasterBench, June 2026): 2B-parameter model for on-edge UAV disaster reasoning, claimed GPT-4o-comparable accuracy. [verified, abstract only] — [arXiv 2606.06217](https://arxiv.org/abs/2606.06217)
- AVERY (Rajat Bhattacharjya, Sing-Yao Wu, Hyunwoo Oh, Mohsen Imani, Elaheh Bozorgzadeh, Nikil Dutt at UC Irvine; Chaewon Nam, Suyeon Koo at Kookmin University; arXiv Nov 2025, under review): adaptive split computing of LISA-7B between a Jetson AGX Xavier (32 GB, 30 W mode) and an RTX 6000 Ada server. Splitting after the first ViT block cuts per-frame backbone energy by 93.98% versus running the SAM backbone on the Jetson; 11.2% higher accuracy than raw image compression; average IoU 84.42% / 82.89% / 80.67% at three compression tiers; sustained about 0.74 packets per second under 8-20 Mbps simulated bandwidth. [verified] — [arXiv 2511.18151](https://arxiv.org/html/2511.18151v1)
- "Cloud, Edge, or Split? Profiling Onboard and Split Vision-Language Model Deployment for Drone AI" (Zoha Azimi, Reza Farahani, Schahram Dustdar, Christian Timmerer; iEdge 2026): profiles SmolVLM-256M across onboard, cloud and split deployment, measuring latency, resource use, communication overhead and energy under varying resolution and network conditions; conclusion: "no deployment strategy is universally optimal". [verified, abstract only] — [arXiv 2609.25415](https://arxiv.org/abs/2609.25415)
- TinyVQA (2024): compact multimodal network for VQA on resource-constrained devices, evaluated on FloodNet. [verified via search title and snippet; deployment details and accuracy not retrieved] — [arXiv 2404.03574](https://arxiv.org/pdf/2404.03574)
- MAVREN: multilayered adaptive framework for deploying VLMs (LLaVA 1.6, VILA 7B) on resource-constrained UAVs for autonomous search and rescue, using quantisation and CPU / GPU scheduling on Jetson-class hardware. [verified via search snippet only; one snippet says tests used a driving dataset, so the setup is UNCERTAIN] — [ResearchGate record](https://www.researchgate.net/publication/398170709_MAVREN_A_multilayered_adaptive_framework_for_deploying_vision-language_models_on_resource-constrained_unmanned_aerial_vehicles_for_autonomous_search_and_rescue)
- ESARBench (2026): benchmark for agentic UAV embodied search and rescue. [found in search only; not read] — [arXiv 2605.01371](https://arxiv.org/pdf/2605.01371)
- EmergencyNet (KIOS, JSTARS 2020) remains the non-VLM edge baseline on AIDER: a lightweight CNN designed for embedded drone platforms. [verified via search summary] — [GitHub ckyrkou/AIDER](https://github.com/ckyrkou/AIDER)

### Inferences
- Across four independent benchmarks (DisasterM3, QCRI DisasterVQA, Zhang and Wang, GEOBench-VLM) the same pattern holds: coarse recognition (incident type, binary presence) is easy for strong VLMs, while counting and graded severity are hard. The team's five questions mix both kinds; reporting accuracy per question, rather than one aggregate, will make the result comparable with this literature and will show where a 2B model actually breaks.
- GRDisaster's finding that a small open model (InternVL3-8B) systematically overestimates severity suggests the team should report a confusion matrix or over / under-estimation rate for the damage-level question, not only accuracy.
- GRDisaster and the team's dataset share the same weakness: labels produced by a frontier VLM and then used as ground truth. GRDisaster names this as a circularity risk; the team should name it too, and a model fine-tuned on GPT-4 answers is best described as distilling GPT-4, with the human-audited subset as the real test.
- The edge literature mostly offloads (AVERY, split computing) or uses very small models (SmolVLM-256M). A fully on-board 2B model with measured latency, memory and energy on a named device (Jetson Orin Nano class) at several quantisation levels would be a concrete contribution, since AVERY reports throughput for a 7B split model and the SmolVLM study covers a single 256M model.
- A lightweight CNN classifier (EmergencyNet-style) is the obvious baseline for the incident-type question on AIDER; the VLM's justification has to be the questions a classifier cannot answer (human presence, damage level, free-form).

### Gaps
- No accuracy numbers were obtained for ZeShot-VQA, ThiFAN-VQA, Instruct-ICL, ZFDDA, VQA-TSP ("Reducing Hallucinations: Enhancing VQA for Flood Disaster Damage Assessment with Visual Contexts", 2024, not located), TinyVQA or DisasterVL. These are the numbers the team most needs for a FloodNet-VQA comparison; they require opening the PDFs.
- I found no paper reporting Gemini zero-shot results on aerial disaster imagery other than TEOChat's comparison on temporal tasks (no figures retrieved) and GRDisaster's use of Gemini as annotator / judge.
- I found no paper measuring Moondream2, or any LoRA-tuned sub-3B VLM other than DisasterVL, on aerial disaster VQA, and no on-device latency numbers for such a model.
- Wildfire-specific VLM method papers and search-and-rescue person-finding with VLMs were only touched via benchmark titles (WildFireVQA, FlameVQA, ESARBench).

---

## Key Question 4: Which university groups lead this area?

### Takeaway
Six groups account for most of the load-bearing datasets: Rahnemoonfar's Bina Lab (FloodNet / RescueNet and their VQA lines), KIOS at the University of Cyprus (AIDER), Yokoya's group at the University of Tokyo / RIKEN AIP (DisasterM3, BRIGHT), QCRI's crisis computing team (CrisisMMD, DisasterVQA, DisasterVLG), MBZUAI (GeoChat, EarthDial, GeoPixel, GEOBench-VLM) and Stanford's Ermon group (TEOChat).

### Cited Findings
- **Bina Lab, Maryam Rahnemoonfar** (FloodNet authored while at University of Maryland, Baltimore County). People: Maryam Rahnemoonfar, Argho Sarkar, Tashnim Chowdhury, Robin Murphy (co-author, Texas A&M), more recently Ehsan Karimi and Nhut Le. Papers: FloodNet (IEEE Access 2021) — [arXiv 2012.02951](https://arxiv.org/abs/2012.02951); RescueNet — [arXiv 2202.12361](https://arxiv.org/abs/2202.12361); VQA-Aid / HurMic-VQA (2021) — [arXiv 2106.10548](https://arxiv.org/abs/2106.10548); ZeShot-VQA (IGARSS 2025) — [arXiv 2506.00238](https://arxiv.org/abs/2506.00238); ThiFAN-VQA (2025) — [arXiv 2511.19557](https://arxiv.org/abs/2511.19557). [authorship verified; the co-author list for FloodNet beyond Rahnemoonfar, and Murphy's Texas A&M affiliation, are recalled]
- **KIOS Research and Innovation Center of Excellence, University of Cyprus.** People: Christos Kyrkou, Theocharis Theocharides, Panayiotis Kolios, Demetris Shianios. Papers: AIDER (CVPRW 2019) — [arXiv 1906.08716](https://arxiv.org/abs/1906.08716); EmergencyNet (JSTARS 2020) and AIDER data — [GitHub ckyrkou/AIDER](https://github.com/ckyrkou/AIDER); AIDERv2 with Shianios, Kyrkou, Kolios (2023) benchmark and DiRecNetV2 (2024) — [Zenodo 10891054](https://zenodo.org/records/10891054). [verified via search]
- **University of Tokyo / RIKEN AIP, Naoto Yokoya's group.** People: Naoto Yokoya, Junjue Wang, Weihao Xuan, Hongruixuan Chen, Junshi Xia, Jian Song; collaborator Zhuo Zheng (also a TEOChat co-author). Papers: DisasterM3 (NeurIPS 2025) — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2); BRIGHT is one of DisasterM3's two source datasets — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2). [verified]
- **Qatar Computing Research Institute (HBKU), crisis computing.** People: Muhammad Imran, Ferda Ofli, Firoj Alam, Aisha Al-Mohannadi, Ali Diba. Papers: CrisisMMD (ICWSM 2018) — [CrisisNLP](https://crisisnlp.qcri.org/crisismmd); DisasterVQA (ICWSM 2026) — [arXiv 2601.13839](https://arxiv.org/html/2601.13839v1); DisasterVLG (2026) — [arXiv 2611.12144](https://arxiv.org/abs/2611.12144); resource hub — [CrisisNLP](https://crisisnlp.qcri.org/). [verified]
- **MBZUAI (Salman Khan, Fahad Shahbaz Khan and co-workers).** GEOBench-VLM (ICCV 2025) authors include Muhammad Sohail Danish, Muhammad Akhtar Munir, Kartik Kuckreja, Fahad Shahbaz Khan, Salman Khan, with Paolo Fraccaro and Alexandre Lacoste — [arXiv 2411.19325](https://arxiv.org/abs/2411.19325). GeoChat, EarthDial and GeoPixel are from the same group. [GEOBench-VLM authorship verified; MBZUAI attribution of the three models recalled] — [GeoChat arXiv 2311.15826](https://arxiv.org/abs/2311.15826)
- **Stanford (Stefano Ermon's group).** TEOChat (ICLR 2025): Jeremy Irvin, Samar Khanna, Zhuo Zheng, Stefano Ermon and others. [authorship verified; affiliation recalled] — [arXiv 2410.06234](https://arxiv.org/abs/2410.06234)
- **MIT (Sherrie Wang with Chenhui Zhang).** GPT-4V Earth observation benchmark (2024). [authorship verified; MIT affiliation inferred from the "MIT-EI" Hugging Face collection name, not stated on the page] — [arXiv 2401.17600](https://arxiv.org/abs/2401.17600)
- **TU Munich (Xiao Xiang Zhu) with NUS (Hao Li), Wuhan University, Tsinghua SIGS, HZDR (Pedram Ghamisi).** GRDisaster / "Decoding the Disaster" (2026). [verified] — [arXiv 2610.00302](https://arxiv.org/html/2610.00302v1)
- **Zhejiang Lab.** Falcon RS vision-language foundation model (2025). [verified via search] — [arXiv 2503.11070](https://arxiv.org/abs/2503.11070)
- **UC Irvine (Nikil Dutt, Mohsen Imani, Elaheh Bozorgzadeh) with Kookmin University.** AVERY, VLM split computing for disaster-response UAVs (2025). [verified] — [arXiv 2511.18151](https://arxiv.org/html/2511.18151v1)
- **NEC Laboratories America.** DamageScope (2026), industrial lab rather than a university. [verified] — [arXiv 2608.21529](https://arxiv.org/html/2608.21529v1)
- **Civil Air Patrol data, LADI v2 team** (Samuel Scheele, Katherine Picchione, Jeffrey Liu). [authorship verified; I recall MIT Lincoln Laboratory, not on the page] — [arXiv 2406.02780](https://arxiv.org/abs/2406.02780)

### Inferences
- The most relevant groups for a UAV-view, edge-oriented project are Bina Lab (real UAV VQA ground truth) and KIOS (AIDER and embedded-inference tradition). Positioning the work as "bringing a VLM to the KIOS edge-classification setting and testing it on Bina Lab's human-labelled UAV VQA" ties the project to both lineages.
- QCRI is building a vertically integrated stack (CrisisMMD to DisasterVQA to DisasterVLG) on ground-level imagery, and Tokyo / RIKEN the satellite equivalent; nobody listed owns the low-altitude UAV VLM space in the same way, apart from the DisasterBench preprint whose institution I could not determine.

### Gaps
- Rahnemoonfar's current affiliation: I recall the Bina Lab moved from UMBC to Lehigh University, but this was not verified this session.
- Wuhan University (beyond a co-author on GRDisaster), CMU, ETH Zurich and Texas A&M (beyond Murphy's FloodNet co-authorship): I found no 2023-2026 disaster VLM paper led by these institutions in this session. xBD's originating organisations (I recall CMU Software Engineering Institute and the Defense Innovation Unit) were not verified.
- Institutions behind DisasterBench, WildFireVQA, FlameVQA, the RS-MLLM diagnostic survey (2607.20284) and the "Cloud, Edge, or Split?" paper were not on the pages read.

---

## Key Question 5: What gaps do these papers themselves name as open problems?

### Takeaway
The recurring self-identified gaps are counting and quantitative estimation, fine-grained severity grading, domain / sensor shift, hallucination and over-interpretation, grounding, single-image limits (no temporal evidence), label circularity when LLMs generate ground truth, and the absence of real deployment evidence. Each maps onto something the team can measure.

### Cited Findings
- **Counting and quantitative reasoning.** DisasterM3 names "damage object counting insensitivity" as a core failure and reports that fine-tuned InternVL3-8B overfits on counting (worse RMSE, 108.88 versus 86.93 base). — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2). QCRI DisasterVQA: models "struggle with fine-grained quantitative reasoning, object counting, and context-sensitive interpretation". — [arXiv 2601.13839](https://arxiv.org/html/2601.13839v1). GPT-4V's poor spatial reasoning limits localisation and counting. — [arXiv 2401.17600](https://arxiv.org/abs/2401.17600). GEOBench-VLM lists large-scale object counting and tiny-object detection as open challenges. — [arXiv 2411.19325](https://arxiv.org/abs/2411.19325)
- **Fine-grained damage / severity grading.** InternVL3-8B overestimates severity in 62.0% of cases; models agree on dominant damage types but disagree on secondary effects such as road passability and infrastructure function. — [arXiv 2610.00302](https://arxiv.org/html/2610.00302v1). In DisasterM3 report generation, models do better on factual correctness than on damage-detail recall or action priority. — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- **Lack of disaster-specific corpus and cross-sensor gap.** Named by DisasterM3 as the reasons generic and RS VLMs fail; SAR performance drops sharply and stated limitations include a single 0.8 m resolution and single-polarisation SAR. — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- **Bi-temporal / temporal change.** GEOBench-VLM names temporal change detection as a key challenge. — [arXiv 2411.19325](https://arxiv.org/abs/2411.19325). GRDisaster notes single images cannot reveal hidden structural damage, infrastructure function or temporal progression, and calls for temporal data, auxiliary geospatial sources and calibrated confidence. — [arXiv 2610.00302](https://arxiv.org/html/2610.00302v1)
- **Grounding / localisation.** Zero-shot referring segmentation on disaster imagery is poor (best 27.5 mIoU) and needs task fine-tuning. — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2). DisasterVLG is motivated by evidence-grounded answers and says general-purpose models show limitations in crisis-specific reasoning. — [arXiv 2611.12144](https://arxiv.org/abs/2611.12144)
- **Hallucination and over-interpretation.** Zero-shot MLLMs produce wrong answers despite seemingly valid reasoning. — [arXiv 2605.11439](https://arxiv.org/pdf/2605.11439). Generative models hallucinate or give generic answers. — [arXiv 2511.19557](https://arxiv.org/abs/2511.19557). Benign scenes are over-read as disasters, motivating hard-negative images. — [arXiv 2601.13839](https://arxiv.org/html/2601.13839v1)
- **Closed answer sets and retraining cost.** Classic VQA models select from a predefined answer list and must be retrained for new answers. — [arXiv 2506.00238](https://arxiv.org/abs/2506.00238)
- **Prompt sensitivity of small models.** Smaller and open-source models vary more across prompt variants; fine-tuned models are more stable. — [arXiv 2505.21089](https://arxiv.org/html/2505.21089v2)
- **Label circularity and data bias.** GRDisaster: labels mostly from Gemini, scored against those labels, human verification on only 20%. — [arXiv 2610.00302](https://arxiv.org/html/2610.00302v1). QCRI DisasterVQA: geographic, demographic and platform bias in source imagery; performance varies by region; results "are not a measure of deployment readiness". — [arXiv 2601.13839](https://arxiv.org/html/2601.13839v1)
- **Multi-stage reasoning beyond perception.** DisasterBench argues existing benchmarks emphasise perception and cover few disaster types, offering little support for multi-stage emergency reasoning. — [arXiv 2606.06217](https://arxiv.org/abs/2606.06217)
- **RS VLM general limits.** Spatial and relational reasoning, fine-grained visual understanding, instruction diversity, generalisation across task formats; future directions include efficient deployment. — [arXiv 2607.20284](https://arxiv.org/abs/2607.20284)
- **Real-time / onboard inference.** API-based VLMs are too slow at scale (about 8.4 s per GPT-4o call, about 23 hours for 10,000 buildings). — [arXiv 2608.21529](https://arxiv.org/html/2608.21529v1). No deployment strategy is universally optimal for drone VLMs. — [arXiv 2609.25415](https://arxiv.org/abs/2609.25415). AVERY's limits: simulated network, tiny dataset, no end-to-end mission metrics, tied to one architecture. — [arXiv 2511.18151](https://arxiv.org/html/2511.18151v1)
- **Modality gaps.** Existing RS VQA is RGB-centric and lacks thermal and smoke-observability reasoning. — [arXiv 2604.20190](https://arxiv.org/pdf/2604.20190)
- **Reliance on closed models.** GPT-4o performs well on low-altitude disaster imagery but is hard to build on. — [arXiv 2406.02780](https://arxiv.org/pdf/2406.02780)

### Inferences
Improvement directions for the Moondream2 / AIDER project, each tied to a gap above (these are my suggestions, not claims from the papers):
- **Human-verified evaluation set.** Have the 257 validation images (or a subset) labelled by people and report agreement between GPT-4 labels and humans. This answers the circularity critique directly.
- **Cross-dataset generalisation.** Test the AIDER-trained adapter zero-shot on FloodNet-VQA and RescueNet-VQA questions that overlap (image condition, building condition, road condition) and on LADI v2. Cross-event generalisation is under-reported everywhere.
- **Hard negatives and hallucination rate.** Add benign look-alike images (bonfires, lakes, construction sites) and report false-alarm rate, following QCRI DisasterVQA's hard-negative set.
- **Per-question and severity analysis.** Report per-question accuracy plus over / under-estimation for damage level; expect human-presence and any counting to be the weak spots, as people are tiny in aerial frames.
- **Strong baselines.** Zero-shot Moondream2, zero-shot GPT-4o-class model, a larger open VLM (Qwen2.5-VL-7B or InternVL3-8B, the models DisasterM3 fine-tunes), and an EmergencyNet-style CNN for incident type.
- **Edge evidence.** Measured latency, memory and energy on a named device across quantisation levels, since the literature either offloads (AVERY) or profiles one tiny model (SmolVLM-256M), and DisasterVL's numbers are not yet visible.
- **Prompt robustness.** Evaluate with paraphrased questions, since the team trains on five fixed phrasings and DisasterM3 shows small models are prompt-sensitive.

### Gaps
- These open problems come largely from abstracts and the three papers read in full (DisasterM3, QCRI DisasterVQA, GRDisaster) plus AVERY and DamageScope; the limitation sections of DisasterBench, DisasterVLG, ThiFAN-VQA, ZeShot-VQA, TEOChat and GEOBench-VLM were not read.
- No source read here quantifies hallucination rates on aerial disaster imagery, nor cross-event generalisation for small VLMs, so the size of those gaps for a 2B model is unknown.
- No source was found on fine-tuning with LLM-generated labels specifically in the disaster domain and its measured effect on downstream accuracy versus human labels.
