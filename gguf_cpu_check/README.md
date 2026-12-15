# llama.cpp GGUF 4-bit CPU side check

A short side check, run on 14 Dec 2026 on the group laptop (Intel Core Ultra 7 255H, Docker on Windows),
to see whether a CPU-only device could run the fine-tuned model in a practical time. It is reported in
Section V-F of the final report. Model files are not included (about 1.7 GB of GGUF plus the 3.7 GB merged
model they are made from); the commands below rebuild them.

**Model:** the fine-tuned Moondream2 (revision 2024-04-02) with the LoRA adapter merged (`merged_fp16`).
The Phi-1.5 language model was converted to GGUF and quantized to **Q4_K_M** (876.9 MB). The SigLIP image
encoder and the projector were kept at **16 bit** (`mmproj`, 840.1 MB). FastVLM could not be tested this way,
because llama.cpp does not support its FastViTHD image encoder.

**Images:** the same 20 validation images as `quant/cpu_timing.py` (`results/image_keys.json`), resized to
378 x 378 like Moondream2's own preprocessing. Same five questions and prompt format as `quant/predict.py`,
greedy decoding.

## Result (20 images)

Agreement = number of the 20 images where the answer is the same (incident class / damage level / human presence).

| CPU run | s per image (median) | Peak RAM GB | vs GPT-5.1 labels | vs GPU 16 bit | vs GPU merge then 4 bit |
|---|---|---|---|---|---|
| llama.cpp GGUF Q4_K_M, 8 threads | 7.5 | 5.7 (2.7 for one image) | 20/19/9 | 20/20/18 | 20/20/16 |
| PyTorch 32 bit, 16 threads | 131.9 | 11.3 | 20/19/10 | 20/20/20 | 20/20/17 |
| PyTorch dynamic 8 bit, 16 threads | 120.5 | 15.0 | 20/17/12 | 20/18/13 | 20/18/16 |

Reproduce this table with `python gguf_cpu_check/compare.py` from the repo root.

Notes:
- The 5.7 GB peak over 20 images comes from llama-server's prompt cache; a single image peaks at 2.7 GB
  (`results/check_t8.json`).
- Threads matter: 16 threads took about 140 s per image (`results/check_2img.json`), 8 threads 7.2 s and
  4 threads 10.0 s on the same image (`results/check_t8.json`, `results/check_t4.json`). The PyTorch rows used
  16 threads and were not re-timed with fewer.
- 20 images is a small sample; this is a feasibility check, not a full evaluation.

## Files

| File | What it is |
|---|---|
| `prep.py` | Splits `merged_fp16/model.safetensors` into a Phi-1.5 folder for llama.cpp's converter and writes the SigLIP + projector `mmproj` GGUF (16 bit). Checks that no LoRA tensors are left. |
| `resize.py` | Resizes the 20 images to 378 x 378 PNG and writes their keys. |
| `run.py` | Starts `llama-server` on the CPU, asks the five questions per image, records time and peak RAM, writes a JSON with all answers. |
| `compare.py` | Scores the run with `quant/evaluate_plus.py` and builds the table above. |
| `results/result_q4km_t8.json` | The 20-image run: per-image seconds and tokens, all five answers per image. |
| `results/check_2img.json`, `check_t8.json`, `check_t4.json` | The thread-count checks (16, 8, 4 threads). |
| `results/server_q4km_t8.log` | llama-server log of the 20-image run (per-request token timings). |
| `results/text_config.json` | The Phi-1.5 config written by `prep.py` for the converter. |
| `results/image_keys.json` | The 20 image paths. |

## Commands (PowerShell, from an empty folder)

```powershell
docker pull ghcr.io/ggml-org/llama.cpp:full
# 1. split the merged model and build the 16-bit image encoder (mmproj)
docker run --rm -v "<repo>\merged_fp16:/merged:ro" -v hf_cache:/hf_cache:ro -v "${PWD}:/out" --entrypoint python3 ghcr.io/ggml-org/llama.cpp:full -I /out/prep.py /merged/model.safetensors /hf_cache /out
# 2. convert the language model and quantize it to Q4_K_M
docker run --rm -v "${PWD}:/out" ghcr.io/ggml-org/llama.cpp:full --convert /out/text --outtype f16 --outfile /out/text-f16.gguf
docker run --rm -v "${PWD}:/out" ghcr.io/ggml-org/llama.cpp:full --quantize /out/text-f16.gguf /out/moondream-ft-text-Q4_K_M.gguf Q4_K_M
# 3. the 20 images
docker run --rm -v "<repo>\Disaster_VQA:/data:ro" -v "${PWD}:/out" dlproject-gpu python /out/resize.py /data/Disaster_VQA_val /out/imgs
# 4. run (last two arguments: threads, number of images)
docker run --rm -v "${PWD}:/out" --entrypoint python3 ghcr.io/ggml-org/llama.cpp:full /out/run.py /out/moondream-ft-text-Q4_K_M.gguf /out/mmproj-moondream-ft-f16.gguf /out/imgs /out/result_q4km_t8.json 8 20
```

`merged_fp16` is the merged fine-tuned model built by the 8-bit merged run of `quant/predict.py` (not in the repo, 3.7 GB);
`hf_cache` is the Docker volume holding the Moondream2 tokenizer. llama.cpp image digest used:
`sha256:1fd3fe59a61e092bb18f50c2b12ad216b431a91f30271cb81075027aaa6a2efd`.
