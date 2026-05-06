"""
evaluate_val_pairs.py

Evaluates all 21 validation pairs by remapping unsupported conditions:
    dawn  -> treated as morning  (dawn and morning are visually near-identical)
    noon  -> treated as morning  (noon is bright daylight, closest to morning)

This means all three pair types are now evaluated:
    Pairs  1-5  : morning -> dawn    (generate morning, compare to dawn ref)
    Pairs  6-13 : noon    -> evening (treat noon as morning, generate evening)
    Pairs 14-21 : morning -> night   (fully supported, no remapping)

Metrics computed:
    LPIPS          (lower  = better)  perceptual similarity vs reference image
    Condition Acc  (higher = better)  CLIP zero-shot check: does output match target?
    SSIM           (higher = better)  structural similarity vs reference image

Usage:
    python evaluate_val_pairs.py \
        --val_dir  ./Validation_Pairs \
        --model_dir ./ip2p-lora \
        --output_dir ./eval_results

    # Base model comparison (no LoRA)
    python evaluate_val_pairs.py \
        --val_dir  ./Validation_Pairs \
        --model_dir base \
        --output_dir ./eval_results_base
"""

import ssl
ssl._create_default_https_context = ssl._create_unverified_context   # Mac SSL fix

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from tqdm import tqdm

import lpips as lpips_lib
from skimage.metrics import structural_similarity as ssim_fn
from diffusers import (
    StableDiffusionInstructPix2PixPipeline,
    EulerAncestralDiscreteScheduler,
)
from transformers import CLIPModel, CLIPProcessor


# ─────────────────────────────────────────────
# 1.  Condition config
# ─────────────────────────────────────────────

BASE_MODEL     = "timbrooks/instruct-pix2pix"
ALL_CONDITIONS = ["dawn", "evening", "morning", "night", "noon"]

# Remap unsupported source/target conditions to nearest supported one
SOURCE_REMAP = {
    "noon": "morning",   # noon is bright daylight -> treat as morning input
    "dawn": "morning",   # dawn is close to morning
}
TARGET_REMAP = {
    "dawn": "morning",   # generate morning-style when target is dawn
}

# What CLIP should predict for a "correct" classification
ACCURACY_TARGET = {
    "dawn":    "morning",
    "evening": "evening",
    "morning": "morning",
    "night":   "night",
}

# ── CLIP prompts ──────────────────────────────────────────────────────────────
# Describe lighting, sky color, and shadow direction explicitly.
# Specific visual language works much better than bare condition labels.
CLIP_PROMPTS = {
    "morning": (
        "an outdoor urban scene in daytime with bright blue sky, "
        "soft directional natural sunlight casting long morning shadows, "
        "clear visibility with no artificial lights on"
    ),
    "evening": (
        "an outdoor urban scene during golden hour with warm orange and amber "
        "tones, glowing sunset sky on the horizon, long shadows stretching "
        "across the ground from the low setting sun"
    ),
    "night": (
        "an outdoor urban scene at nighttime with a dark sky, "
        "illuminated street lamps and artificial lighting on poles and buildings, "
        "glowing windows, deep shadows between pools of artificial light"
    ),
}

# Edit instructions for the model
def make_instruction(source: str, target: str) -> str:
    INSTRUCTIONS = {
        ("morning", "evening"): (
            "Convert this morning scene to golden hour evening. "
            "Add warm orange and amber tones to the sky, cast long soft shadows, "
            "give all surfaces a golden glow."
        ),
        ("morning", "night"): (
            "Transform this daytime scene into nighttime. "
            "Darken the sky to deep blue-black, turn on street lamps and building lights, "
            "add pools of artificial yellow light on the ground, remove all sunlight."
        ),
        ("evening", "morning"): (
            "Convert this evening scene to bright morning daylight. "
            "Replace the orange sky with clear blue sky, remove warm tones, "
            "add soft directional morning sunlight."
        ),
        ("evening", "night"): (
            "Transform this golden hour scene into nighttime. "
            "Darken the sky completely, activate street lamps and artificial lights, "
            "remove all natural sunlight and sunset colors."
        ),
        ("night", "morning"): (
            "Convert this nighttime scene to bright morning daylight. "
            "Replace the dark sky with blue sky, turn off all artificial lights, "
            "flood the scene with natural sunlight."
        ),
        ("night", "evening"): (
            "Transform this nighttime scene into golden hour evening. "
            "Lighten the sky to warm orange and purple tones, "
            "add golden sunlight while keeping some ambient artificial light."
        ),
    }
    # fallback for remapped pairs (e.g. morning->morning)
    key = (source, target)
    if key in INSTRUCTIONS:
        return INSTRUCTIONS[key]
    return f"Change the lighting to look like {target}. Keep all structures and layout identical."

# ─────────────────────────────────────────────
# 2.  Device
# ─────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():         return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"


# ─────────────────────────────────────────────
# 3.  Parse validation pairs
# ─────────────────────────────────────────────

# Maps (sorted_cond_a, sorted_cond_b) -> (actual_source, actual_target)
DIRECTION = {
    ("dawn",    "morning"): ("morning", "dawn"),
    ("evening", "noon"):    ("noon",    "evening"),
    ("morning", "night"):   ("morning", "night"),
}

def parse_pairs(val_dir: str):
    pairs = []
    val_dir = Path(val_dir)

    for pair_dir in sorted(val_dir.iterdir(),
                           key=lambda p: int(p.name) if p.name.isdigit() else 999):
        if not pair_dir.is_dir():
            continue

        imgs = {}
        for f in pair_dir.iterdir():
            if f.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            if f.name.startswith("."):
                continue
            stem = f.stem.lower()
            # Strip "imageN_" prefixes e.g. "image4_morning" -> "morning"
            for cond in ALL_CONDITIONS:
                if stem == cond or stem.endswith(f"_{cond}"):
                    stem = cond
                    break
            imgs[stem] = f

        if len(imgs) < 2:
            continue

        conds = tuple(sorted(imgs.keys()))
        if conds not in DIRECTION:
            print(f"  [pair {pair_dir.name}] Unknown direction {conds}, skipping")
            continue

        src_cond, tgt_cond = DIRECTION[conds]
        model_src  = SOURCE_REMAP.get(src_cond, src_cond)
        model_tgt  = TARGET_REMAP.get(tgt_cond, tgt_cond)
        clip_target = ACCURACY_TARGET[tgt_cond]

        pairs.append({
            "pair_id":     pair_dir.name,
            "src_cond":    src_cond,
            "tgt_cond":    tgt_cond,
            "model_src":   model_src,
            "model_tgt":   model_tgt,
            "clip_target": clip_target,
            "src_path":    imgs[src_cond],
            "ref_path":    imgs[tgt_cond],
            "remapped":    (src_cond != model_src or tgt_cond != model_tgt),
        })

    return pairs


# ─────────────────────────────────────────────
# 4.  Load models
# ─────────────────────────────────────────────

def load_ip2p(model_dir: str, device: str):
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[model] Loading base IP2P ...")
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        BASE_MODEL, torch_dtype=dtype,
        safety_checker=None, requires_safety_checker=False,
    ).to(device)

    if model_dir != "base":
        print(f"[model] Applying LoRA from {model_dir} ...")
        from peft import PeftModel
        pipe.unet = PeftModel.from_pretrained(pipe.unet, model_dir).to(device)

    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()
    return pipe


def load_clip(device: str):
    print("[model] Loading CLIP ...")
    model     = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    return model, processor


# ─────────────────────────────────────────────
# 5.  Inference
# ─────────────────────────────────────────────

def generate(pipe, src_img, model_src, model_tgt,
             device, steps=50, text_cfg=3.5, image_cfg=2.0, seed=42):
    original_size = src_img.size
    w, h = original_size
    s    = min(w, h)
    img_512 = src_img.crop(((w-s)//2, (h-s)//2, (w-s)//2+s, (h-s)//2+s))
    img_512 = img_512.resize((512, 512), Image.LANCZOS)

    instruction = make_instruction(model_src, model_tgt)
    gen_device  = "cpu" if device == "mps" else device
    generator   = torch.Generator(gen_device).manual_seed(seed)

    result = pipe(
        prompt=instruction,
        image=img_512,
        num_inference_steps=steps,
        guidance_scale=text_cfg,
        image_guidance_scale=image_cfg,
        height=512, width=512,
        generator=generator,
    ).images[0]

    return result.resize(original_size, Image.LANCZOS)


# ─────────────────────────────────────────────
# 6.  Metrics
# ─────────────────────────────────────────────

def compute_lpips(pred, ref, lpips_obj):
    def to_t(img):
        arr = np.array(img.convert("RGB").resize((256, 256))).astype("float32") / 127.5 - 1.
        return torch.tensor(arr).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        return float(lpips_obj(to_t(pred), to_t(ref)).item())


def compute_ssim(pred, ref):
    pred_arr = np.array(pred.convert("RGB").resize(ref.size))
    ref_arr  = np.array(ref.convert("RGB"))
    win = min(pred_arr.shape[0], pred_arr.shape[1], 7)
    win = win if win % 2 == 1 else win - 1
    win = max(3, win)
    return float(ssim_fn(ref_arr, pred_arr, channel_axis=2, data_range=255, win_size=win))


def classify_condition(image, clip_model, clip_proc, device):
    """Zero-shot CLIP classifier over {morning, evening, night}."""
    candidates = ["morning", "evening", "night"]
    texts  = [CLIP_PROMPTS[c] for c in candidates]
    inputs = clip_proc(
        text=texts, images=image.convert("RGB"),
        return_tensors="pt", padding=True,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out   = clip_model(**inputs)
        probs = out.logits_per_image.softmax(dim=1).squeeze()
    return candidates[probs.argmax().item()]


# ─────────────────────────────────────────────
# 7.  Evaluation loop
# ─────────────────────────────────────────────

def evaluate(args):
    device = get_device()
    print(f"[eval] device: {device}\n")
    os.makedirs(args.output_dir, exist_ok=True)

    pairs = parse_pairs(args.val_dir)
    print(f"Total pairs: {len(pairs)}")
    print(f"  Pairs  1-5  : morning -> dawn    "
          f"(remapped: generate morning, compare to dawn ref)")
    print(f"  Pairs  6-13 : noon    -> evening  "
          f"(remapped: treat noon as morning, generate evening)")
    print(f"  Pairs 14-21 : morning -> night    "
          f"(no remapping needed)\n")

    pipe            = load_ip2p(args.model_dir, device)
    clip_model, clip_proc = load_clip(device)
    lpips_obj       = lpips_lib.LPIPS(net="alex")

    results = []

    for p in tqdm(pairs, desc="Evaluating"):
        pid     = p["pair_id"]
        src_img = ImageOps.exif_transpose(Image.open(p["src_path"]).convert("RGB"))
        ref_img = ImageOps.exif_transpose(Image.open(p["ref_path"]).convert("RGB"))

        gen_img = generate(
            pipe, src_img,
            model_src=p["model_src"], model_tgt=p["model_tgt"],
            device=device,
            steps=args.steps, text_cfg=args.text_cfg,
            image_cfg=args.image_cfg, seed=args.seed,
        )

        gen_img.save(os.path.join(
            args.output_dir,
            f"pair{pid}_{p['src_cond']}_to_{p['tgt_cond']}.png"
        ))

        lp      = compute_lpips(gen_img, ref_img, lpips_obj)
        ss      = compute_ssim(gen_img, ref_img)
        pred    = classify_condition(gen_img, clip_model, clip_proc, device)
        correct = int(pred == p["clip_target"])

        remap = (f"  [remapped {p['src_cond']}->{p['model_src']} / "
                 f"{p['tgt_cond']}->{p['model_tgt']}]") if p["remapped"] else ""

        print(f"  Pair {pid:>3s} ({p['src_cond']:7s}->{p['tgt_cond']:7s})  "
              f"LPIPS={lp:.4f}  SSIM={ss:.4f}  "
              f"CLIP={pred:7s} ({'✓' if correct else '✗'}){remap}")

        results.append({
            "pair_id":        pid,
            "src_cond":       p["src_cond"],
            "tgt_cond":       p["tgt_cond"],
            "model_src":      p["model_src"],
            "model_tgt":      p["model_tgt"],
            "clip_target":    p["clip_target"],
            "clip_predicted": pred,
            "cond_correct":   correct,
            "lpips":          lp,
            "ssim":           ss,
        })

    # ── Summary ───────────────────────────────────────────────────────────
    def group_stats(subset):
        lp = [r["lpips"]        for r in subset]
        ss = [r["ssim"]         for r in subset]
        ca = [r["cond_correct"] for r in subset]
        return lp, ss, ca

    dawn_r    = [r for r in results if r["tgt_cond"] == "dawn"]
    evening_r = [r for r in results if r["tgt_cond"] == "evening"]
    night_r   = [r for r in results if r["tgt_cond"] == "night"]

    print("\n" + "="*65)
    print("  EVALUATION SUMMARY")
    print("="*65)
    for label, subset in [
        (f"morning->dawn    (pairs  1-5,  n={len(dawn_r)})",    dawn_r),
        (f"noon->evening    (pairs  6-13, n={len(evening_r)})", evening_r),
        (f"morning->night   (pairs 14-21, n={len(night_r)})",   night_r),
        (f"OVERALL          (all {len(results)} pairs)",         results),
    ]:
        if not subset: continue
        lp, ss, ca = group_stats(subset)
        print(f"  {label}")
        print(f"    LPIPS  (↓): {np.mean(lp):.4f}  std={np.std(lp):.4f}")
        print(f"    SSIM   (↑): {np.mean(ss):.4f}  std={np.std(ss):.4f}")
        print(f"    Cond.  (↑): {np.mean(ca):.4f}  "
              f"({sum(ca)}/{len(ca)} correct)")
        if label.startswith("OVERALL"):
            print("="*65)
        else:
            print()

    # ── CSVs ──────────────────────────────────────────────────────────────
    csv_path = os.path.join(args.output_dir, "metrics.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    summary_path = os.path.join(args.output_dir, "summary.csv")
    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "n", "lpips_mean", "lpips_std",
                         "ssim_mean", "ssim_std", "cond_acc"])
        for label, subset in [
            ("morning_to_dawn",    dawn_r),
            ("noon_to_evening",    evening_r),
            ("morning_to_night",   night_r),
            ("overall",            results),
        ]:
            lp, ss, ca = group_stats(subset)
            writer.writerow([label, len(subset),
                             f"{np.mean(lp):.4f}", f"{np.std(lp):.4f}",
                             f"{np.mean(ss):.4f}", f"{np.std(ss):.4f}",
                             f"{np.mean(ca):.4f}"])

    print(f"\n  Per-pair metrics -> {csv_path}")
    print(f"  Summary          -> {summary_path}")
    print(f"  Generated images -> {args.output_dir}/")


# ─────────────────────────────────────────────
# 8.  CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--val_dir",    required=True)
    ap.add_argument("--model_dir",  required=True,
                    help="Path to LoRA adapter dir, or 'base' for unmodified IP2P")
    ap.add_argument("--output_dir", default="./eval_results")
    ap.add_argument("--steps",      type=int,   default=50)
    ap.add_argument("--text_cfg",   type=float, default=3.5)
    ap.add_argument("--image_cfg",  type=float, default=2.0)
    ap.add_argument("--seed",       type=int,   default=42)
    args = ap.parse_args()
    evaluate(args)