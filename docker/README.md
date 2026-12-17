# Running the 16-bit vs 8-bit vs 4-bit experiment on a laptop GPU with Docker

Run every command in PowerShell from the project folder:

```powershell
cd C:\Projects\dl_project-main
```

## 1. Build the image (once, 10 to 20 minutes)

```powershell
docker build -t dlproject-gpu -f docker/Dockerfile docker
```

Ends with `naming to docker.io/library/dlproject-gpu`. If it fails with
`THESE PACKAGES DO NOT MATCH THE HASHES`, the download broke; run it again.

## 2. Check the GPU works inside the container

```powershell
docker run --rm --gpus all dlproject-gpu python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expect: `2.7.0+cu128 True NVIDIA RTX PRO 1000 Blackwell ...`

## 3. Smoke test, 20 images each

```powershell
docker run --rm --gpus all --shm-size 8g -v "${PWD}:/work" -v hf_cache:/hf_cache dlproject-gpu python quant/smoke_test.py --precision fp16
```

```powershell
docker run --rm --gpus all --shm-size 8g -v "${PWD}:/work" -v hf_cache:/hf_cache dlproject-gpu python quant/smoke_test.py --precision int8
```

The first run downloads the model (about 4 GB). Each should end with
`failures=0` and match counts such as `incident_class 19/20`. Note the
`s/image` figure: times 257 is roughly how long each full run takes.
If you see `MODEL LOADING FAILED`, stop and share the traceback.

## 4. The five full runs

```powershell
docker run --rm --gpus all --shm-size 8g -v "${PWD}:/work" -v hf_cache:/hf_cache dlproject-gpu python quant/predict.py --all
```

Prints progress every 10 images. Ends with
`All five runs finished. Next: python quant/evaluate_plus.py`.
If it stops, run the same command again; it continues where it left off.

## 5. Score

```powershell
docker run --rm -v "${PWD}:/work" dlproject-gpu python quant/evaluate_plus.py
```

Prints six tables and writes `results\summary.md` and `results\summary.json`.
The 16-bit fine-tuned row should read about 95.7 / 88.3 / 73.9.

## 6. Share

```powershell
Compress-Archive -Path results -DestinationPath quant_results.zip -Force
```

Do not include the `merged_fp16` folder.

## Difference from the Colab setup

torch 2.7.0 (CUDA 12.8) instead of 2.6.0, because 2.6.0 has no support for
Blackwell GPUs. All other library versions are the pinned ones. Timings are
from a laptop GPU, not an edge device.

## Extra runs: 4-bit NF4 and CPU-only timing

4-bit runs (about 20 to 30 minutes each), then rescore:

```powershell
docker run --rm --gpus all --shm-size 8g -v "${PWD}:/work" -v hf_cache:/hf_cache dlproject-gpu python quant/smoke_test.py --precision int4
docker run --rm --gpus all --shm-size 8g -v "${PWD}:/work" -v hf_cache:/hf_cache dlproject-gpu python quant/predict.py --precision int4 --adapter lora
docker run --rm --gpus all --shm-size 8g -v "${PWD}:/work" -v hf_cache:/hf_cache dlproject-gpu python quant/predict.py --precision int4 --adapter merged
docker run --rm -v "${PWD}:/work" dlproject-gpu python quant/evaluate_plus.py
```

CPU-only timing on 20 images, no GPU (needs the `merged_fp16` folder from the 8-bit merged run):

```powershell
docker run --rm -v "${PWD}:/work" -v hf_cache:/hf_cache dlproject-gpu python quant/cpu_timing.py --configs fp32
docker run --rm -v "${PWD}:/work" -v hf_cache:/hf_cache dlproject-gpu python quant/cpu_timing.py --configs dynint8
```

## Rebuild the results notebook

Re-executes `notebooks/quantization_results.ipynb` from the files in `results/` (no model runs) and exports HTML:

```powershell
docker run --rm -v "${PWD}:/work" -w /work/notebooks dlproject-gpu sh -c "jupyter nbconvert --to notebook --execute --inplace quantization_results.ipynb && jupyter nbconvert --to html quantization_results.ipynb"
```

## Run the live class demo

Starts JupyterLab for `notebooks/live_demo.ipynb`. `ipykernel<7` and `websocket_ping_interval=0` keep the browser
connected to the kernel, so output keeps appearing during long steps (without them the page can lose the
connection and show a grey `[*]` on every cell while the kernel keeps running):

```powershell
docker run --rm -it --gpus all --shm-size 8g -p 8888:8888 -v "${PWD}:/work" -v hf_cache:/hf_cache -w /work dlproject-gpu bash -c "pip install -q jupyterlab 'ipykernel<7' && jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.websocket_ping_interval=0"
```

Open the `http://127.0.0.1:8888/lab?token=...` link, open `notebooks/live_demo.ipynb` and choose Run All. If the page
ever loses the connection, press F5: it reconnects and new output appears again.
