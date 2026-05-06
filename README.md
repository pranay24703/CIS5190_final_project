# Penn Campus Time-of-Day Style Transfer

**CIS 4190/5190 Final Project — Track C**

Fine-tuning [InstructPix2Pix](https://github.com/timothybrooks/instruct-pix2pix) with LoRA adapters to transfer outdoor scenes between time-of-day conditions (morning, evening, night) on Penn campus imagery.

---

## Overview

Given a source image at one time of day, the model generates a plausible version of the same scene at a target time of day, preserving layout, structure, and scene content while changing lighting, sky color, and atmosphere.

| Source | Target | Method |
|--------|--------|--------|
| Morning | Night | Fine-tuned IP2P + LoRA |
| Morning | Evening | Fine-tuned IP2P + LoRA |
| Evening | Night | Fine-tuned IP2P + LoRA |

---

## Sample Results

**Morning → Evening** (Locust Walk)

![Morning to Evening](sample_morning_to_evening.png)

**Morning → Night** (Hill College House area)

![Morning to Night](sample_morning_to_night.png)

---

Full UNet fine-tuning on a small dataset causes **catastrophic forgetting**. This project uses **LoRA** (Low-Rank Adaptation) to train only ~800K parameters (~0.1% of the UNet) while keeping the base model's instruction-following capability intact.

---

## Repository Structure

```
.
├── finetune_model.py     # Training (LoRA) + single-image inference
├── eval_pairs.py         # Batch evaluation over validation pairs
├── Dataset/
│   ├── morning/          # 17 training images
│   ├── evening/          # 17 training images
│   └── night/            # 17 training images
├── Validation_Pairs/
│   ├── 1/                # morning.jpg + dawn.jpg
│   ├── ...
│   └── 21/               # morning.jpg + night.jpg
├── ip2p-lora/            # Saved LoRA adapter (generated after training)
└── eval_results/         # Generated images + metrics CSVs (generated after eval)
```

---

## Installation

```bash
pip install diffusers==0.27.2 transformers==4.40.0 accelerate peft \
            torch torchvision lpips scikit-image pillow tqdm matplotlib
```

> **Apple Silicon (MPS):** Fully supported. The scripts auto-detect CUDA / MPS / CPU.  
> **Mac SSL fix:** Already handled in `eval_pairs.py` — no extra steps needed.

---

## Dataset

Training images are organized by time-of-day condition. Images are **unpaired across conditions** — the model is trained on IP2P's instruction-following objective, not pixel-level reconstruction.

```
Dataset/
    morning/    00005381.jpg, 00023966.jpg, ...   (17 images)
    evening/    00005381.jpg, 00023966.jpg, ...   (17 images)
    night/      00005381.jpg, 00023966.jpg, ...   (17 images)
```

---

## Training

Fine-tunes the UNet of `timbrooks/instruct-pix2pix` using LoRA adapters applied to the attention projection layers (`to_q`, `to_v`).

```bash
python finetune_model.py train \
    --data_dir   ./Dataset \
    --output_dir ./ip2p-lora \
    --epochs     20 \
    --batch_size 1 \
    --lr         5e-5 \
    --lora_rank  4 \
    --image_size 256 \
    --num_workers 0
```

Checkpoints are saved every 5 epochs to `ip2p-lora/checkpoint-epochN/`. The final adapter is saved to `ip2p-lora/`.

### Training Hyperparameters

| Parameter | Value |
|-----------|-------|
| Base model | `timbrooks/instruct-pix2pix` |
| LoRA rank | 4 |
| LoRA alpha | 8 |
| LoRA dropout | 0.05 |
| Target modules | `to_q`, `to_v` |
| Trainable params | ~800K (~0.1%) |
| Training resolution | 256×256 |
| Batch size | 1 |
| Epochs | 20 |
| Learning rate | 5e-5 (AdamW, cosine decay) |
| Weight decay | 1e-2 |
| Grad clip norm | 1.0 |
| Conditioning dropout | 0.05 |

---

## Inference

Runs at 512×512 (InstructPix2Pix's native resolution) and upsamples back to the original image resolution using Lanczos resampling. Produces both the output image and a side-by-side comparison plot.

```bash
python finetune_model.py infer \
    --model_dir  ./ip2p-lora \
    --input      ./Dataset/morning/00005381.jpg \
    --source     morning \
    --target     night \
    --output     result.png \
    --steps      50 \
    --text_cfg   3.5 \
    --image_cfg  2.0 \
    --seed       42
```

`--source` and `--target` accept: `morning`, `evening`, `night`.

To run inference with the **unmodified base model** (no LoRA), pass `base` as `--model_dir`:

```bash
python finetune_model.py infer \
    --model_dir base \
    --input ./Dataset/morning/00005381.jpg \
    --source morning --target night \
    --output result_base.png
```

### Inference Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--steps` | 50 | Denoising steps (more = slower but sharper) |
| `--text_cfg` | 3.5 | Text guidance scale (lower = less hallucination) |
| `--image_cfg` | 2.0 | Image guidance scale (higher = preserves structure) |
| `--seed` | 42 | Random seed for reproducibility |

---

## Evaluation

Evaluates against all 21 validation pairs. Since the model only supports morning / evening / night, unsupported conditions are remapped:

| Pairs | Direction | Handling |
|-------|-----------|----------|
| 1–5 | morning → dawn | Remapped: generate morning, compare to dawn ref |
| 6–13 | noon → evening | Remapped: treat noon as morning, generate evening |
| 14–21 | morning → night | Fully supported, no remapping |

```bash
# Evaluate fine-tuned model
python eval_pairs.py \
    --val_dir    ./Validation_Pairs \
    --model_dir  ./ip2p-lora \
    --output_dir ./eval_results

# Evaluate base model (baseline comparison)
python eval_pairs.py \
    --val_dir    ./Validation_Pairs \
    --model_dir  base \
    --output_dir ./eval_results_base
```

Outputs saved to `--output_dir`:
- `metrics.csv` — per-pair LPIPS, SSIM, condition accuracy
- `summary.csv` — mean ± std per group and overall
- `pair{N}_{src}_to_{tgt}.png` — generated images for all 21 pairs

### Metrics

**LPIPS** (↓ lower is better) — Learned Perceptual Image Patch Similarity. Compares deep AlexNet features between the generated and reference image. Correlates with human perceptual judgment better than pixel-level metrics.

**Condition Accuracy** (↑ higher is better) — Zero-shot CLIP classifier (`openai/clip-vit-base-patch32`) checks whether the generated image matches the target time-of-day condition. Uses rich visual descriptions rather than bare condition labels.

**SSIM** (↑ higher is better) — Structural Similarity Index. Supplementary metric measuring luminance, contrast, and structural similarity to the reference image.

---

## Citation

```bibtex
@inproceedings{brooks2023instructpix2pix,
  title     = {InstructPix2Pix: Learning to Follow Image Editing Instructions},
  author    = {Brooks, Tim and Holynski, Aleksander and Efros, Alexei A.},
  booktitle = {CVPR},
  year      = {2023}
}

@inproceedings{hu2022lora,
  title     = {LoRA: Low-Rank Adaptation of Large Language Models},
  author    = {Hu, Edward J. and Shen, Yelong and Wallis, Phillip and
               Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and
               Wang, Lu and Chen, Weizhu},
  booktitle = {ICLR},
  year      = {2022}
}
```
