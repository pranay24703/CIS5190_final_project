"""
CIS 4190/5190 Final Project - Track C: Fine-tuning InstructPix2Pix
Dataset layout:
    dataset/
        morning/   img001.jpg, img002.jpg, ...
        evening/   img001.jpg, img002.jpg, ...
        night/     img001.jpg, img002.jpg, ...

Changes from original:
  - Full UNet fine-tuning replaced with LoRA (prevents catastrophic forgetting
    on small datasets; only ~800K params trained instead of 860M)
  - Inference runs at 512x512 (IP2P's native resolution) then upsamples back
    to original image size
  - Guidance scales tuned: text_cfg 7.5->3.5, image_cfg 1.5->2.0
  - MPS (Apple Silicon) support: float32, cpu generator
  - AMP autocast guard for MPS (autocast only on CUDA)

Usage:
    # Train
    python finetune_ip2p.py train \
        --data_dir ./Dataset \
        --output_dir ./ip2p-lora \
        --epochs 20 --batch_size 1

    # Inference
    python finetune_ip2p.py infer \
        --model_dir ./ip2p-lora \
        --input ./Dataset/morning/00005381.jpg \
        --source morning --target night \
        --output result.png
"""

import argparse
import os
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageOps
from tqdm import tqdm

from diffusers import (
    StableDiffusionInstructPix2PixPipeline,
    DDPMScheduler,
    EulerAncestralDiscreteScheduler,
)
from peft import LoraConfig, get_peft_model


# ─────────────────────────────────────────────
# 1.  Condition config
# ─────────────────────────────────────────────

CONDITIONS = ["morning", "evening", "night"]

def make_instruction(source: str, target: str) -> str:
    DESCRIPTIONS = {
        "morning": "bright morning daylight with soft warm light",
        "evening": "warm golden-hour evening light with orange sky",
        "night":   "dark nighttime scene with street lamps and artificial lighting",
    }
    return (
        f"make it {DESCRIPTIONS[target]}, "
        "keep the buildings, walkways and layout exactly the same"
    )


# ─────────────────────────────────────────────
# 2.  Dataset
# ─────────────────────────────────────────────

class ConditionDataset(Dataset):
    """
    Loads images from condition subfolders.
    Because we have no pixel-level pairs, we train IP2P's instruction-following
    objective only: the model sees a source image + instruction and learns to
    denoise toward the target condition.
    Conditioning dropout (IP2P paper section 3) is applied at 5%.
    """

    def __init__(self, data_dir: str, image_size: int = 256,
                 conditioning_dropout_prob: float = 0.05):
        self.image_size = image_size
        self.dropout_prob = conditioning_dropout_prob

        self.samples = []
        data_dir = Path(data_dir)
        for cond in CONDITIONS:
            folder = data_dir / cond
            if not folder.exists():
                print(f"[warn] folder not found, skipping: {folder}")
                continue
            exts = {".jpg", ".jpeg", ".png", ".webp"}
            imgs = [p for p in folder.iterdir() if p.suffix.lower() in exts]
            for img_path in imgs:
                self.samples.append((img_path, cond))
        print(f"[dataset] {len(self.samples)} images across "
              f"{len(set(s[1] for s in self.samples))} conditions")

        self.transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(self.samples)

    def _load(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB")
        img = ImageOps.exif_transpose(img)
        return self.transform(img)

    def __getitem__(self, idx):
        src_path, src_cond = self.samples[idx]
        other_conds = [c for c in CONDITIONS if c != src_cond]
        tgt_cond    = random.choice(other_conds)
        instruction = make_instruction(src_cond, tgt_cond)
        src_tensor  = self._load(src_path)

        if random.random() < self.dropout_prob:
            instruction = ""
        if random.random() < self.dropout_prob:
            src_tensor = torch.zeros_like(src_tensor)

        return {
            "pixel_values": src_tensor,
            "instruction":  instruction,
            "target_cond":  tgt_cond,
        }


# ─────────────────────────────────────────────
# 3.  Training loop  (LoRA — not full UNet)
# ─────────────────────────────────────────────

def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(args):
    device = get_device()
    print(f"[train] device: {device}")

    model_id = "timbrooks/instruct-pix2pix"
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.float32,
        safety_checker=None,
        requires_safety_checker=False,
    )

    vae       = pipe.vae.to(device)
    unet      = pipe.unet.to(device)
    text_enc  = pipe.text_encoder.to(device)
    tokenizer = pipe.tokenizer
    noise_scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

    # ── Freeze everything; add LoRA adapters to UNet only ────────────────
    # This is the key fix: instead of training all 860M UNet parameters
    # (which causes catastrophic forgetting on 51 images), LoRA trains only
    # ~800K adapter parameters while the original weights stay frozen.
    vae.requires_grad_(False)
    text_enc.requires_grad_(False)
    unet.requires_grad_(False)

    lora_config = LoraConfig(
        r=4,                              # rank — higher = more capacity, more VRAM
        lora_alpha=8,                     # scaling factor (2x rank is a safe default)
        target_modules=["to_q", "to_v"], # attention projection layers
        lora_dropout=0.05,
        bias="none",
    )
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()    # should show ~0.1% of total params

    # ── Dataset & DataLoader ──────────────────────────────────────────────
    dataset = ConditionDataset(
        args.data_dir,
        image_size=args.image_size,
        conditioning_dropout_prob=args.dropout_prob,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
    )

    # ── Optimizer ─────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in unet.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-2,
    )
    total_steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=args.lr * 0.1
    )

    # AMP only on CUDA — MPS does not support autocast
    use_amp = (device == "cuda")
    scaler  = torch.cuda.amp.GradScaler() if use_amp else None

    # ── Training loop ─────────────────────────────────────────────────────
    unet.train()
    global_step = 0
    os.makedirs(args.output_dir, exist_ok=True)

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}")

        for batch in pbar:
            pixel_values = batch["pixel_values"].to(device)
            instructions = batch["instruction"]

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = latents * vae.config.scaling_factor

                tok = tokenizer(
                    instructions,
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                ).to(device)
                encoder_hidden_states = text_enc(tok.input_ids)[0]

                noise     = torch.randn_like(latents)
                bsz       = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (bsz,), device=device
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                image_latents = vae.encode(pixel_values).latent_dist.mode()
                image_latents = image_latents * vae.config.scaling_factor

                # IP2P: concat noisy target (4ch) + source image (4ch) = 8ch input
                unet_input = torch.cat([noisy_latents, image_latents], dim=1)

            # Forward — autocast only on CUDA
            with torch.cuda.amp.autocast(enabled=use_amp):
                noise_pred = unet(
                    unet_input,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                ).sample
                loss = F.mse_loss(noise_pred, noise, reduction="mean")

            optimizer.zero_grad()
            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
                optimizer.step()

            scheduler.step()
            epoch_loss += loss.item()
            global_step += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}",
                             lr=f"{scheduler.get_last_lr()[0]:.2e}")

        avg = epoch_loss / len(loader)
        print(f"[epoch {epoch+1}] avg loss: {avg:.4f}")

        if (epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs:
            ckpt_dir = os.path.join(args.output_dir, f"checkpoint-epoch{epoch+1}")
            _save(pipe, unet, ckpt_dir)
            print(f"[saved] {ckpt_dir}")

    _save(pipe, unet, args.output_dir)
    print(f"[done] Final model saved to {args.output_dir}")


def _save(pipe, unet, save_dir):
    """Save the LoRA adapter weights separately (small, ~5MB)."""
    os.makedirs(save_dir, exist_ok=True)
    unet.save_pretrained(save_dir)          # saves adapter_config.json + adapter weights
    # Also save tokenizer/scheduler/vae config so we can reconstruct the pipeline
    pipe.save_pretrained(os.path.join(save_dir, "_base_config"),
                         safe_serialization=False,
                         variant=None)


# ─────────────────────────────────────────────
# 4.  Inference
# ─────────────────────────────────────────────

def infer(args):
    device = get_device()
    print(f"[infer] device: {device}")

    # Always load base model, then apply saved LoRA adapter on top
    model_id = "timbrooks/instruct-pix2pix"
    dtype    = torch.float16 if device == "cuda" else torch.float32

    print(f"[infer] Loading base model ...")
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)

    print(f"[infer] Applying LoRA from {args.model_dir} ...")
    from peft import PeftModel
    pipe.unet = PeftModel.from_pretrained(pipe.unet, args.model_dir)
    pipe.unet = pipe.unet.to(device)

    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe.enable_attention_slicing()

    # ── Load image, save original size ────────────────────────────────────
    img = Image.open(args.input).convert("RGB")
    img = ImageOps.exif_transpose(img)
    original_size = img.size                        # (W, H)
    print(f"[infer] Original size: {original_size}")

    # Square-crop + resize to 512 (IP2P's native training resolution)
    w, h = img.size
    s    = min(w, h)
    img_512 = img.crop(((w - s) // 2, (h - s) // 2,
                         (w - s) // 2 + s, (h - s) // 2 + s))
    img_512 = img_512.resize((512, 512), Image.LANCZOS)

    instruction = make_instruction(args.source, args.target)
    print(f"[infer] Instruction: {instruction}")

    # MPS requires the generator to live on CPU
    gen_device = "cpu" if device == "mps" else device
    generator  = torch.Generator(gen_device).manual_seed(args.seed)

    result_512 = pipe(
        prompt=instruction,
        image=img_512,
        num_inference_steps=args.steps,
        guidance_scale=args.text_cfg,           # lowered default: 3.5
        image_guidance_scale=args.image_cfg,    # raised default:  2.0
        height=512,
        width=512,
        generator=generator,
    ).images[0]

    # Upsample back to original resolution
    result_full = result_512.resize(original_size, Image.LANCZOS)
    result_full.save(args.output)
    print(f"[infer] Saved -> {args.output}")

    # Side-by-side comparison plot
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        axes[0].imshow(img)
        axes[0].set_title(f"Input ({args.source})  —  {w}×{h}", fontsize=12)
        axes[0].axis("off")
        axes[1].imshow(result_full)
        axes[1].set_title(f"Output ({args.target})  —  upsampled to {w}×{h}", fontsize=12)
        axes[1].axis("off")
        plt.suptitle(f"InstructPix2Pix + LoRA  |  {args.source} → {args.target}",
                     fontsize=14, y=1.02)
        plt.tight_layout()
        plot_path = args.output.replace(".png", "_comparison.png")
        plt.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"[infer] Comparison saved -> {plot_path}")
    except ImportError:
        pass


# ─────────────────────────────────────────────
# 5.  CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    ap  = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode")

    # ── train ──
    tr = sub.add_parser("train")
    tr.add_argument("--data_dir",     required=True)
    tr.add_argument("--output_dir",   default="./ip2p-lora")
    tr.add_argument("--image_size",   type=int,   default=256)
    tr.add_argument("--batch_size",   type=int,   default=1)
    tr.add_argument("--epochs",       type=int,   default=20)
    tr.add_argument("--lr",           type=float, default=5e-5)
    tr.add_argument("--lora_rank",    type=int,   default=4)
    tr.add_argument("--dropout_prob", type=float, default=0.05)
    tr.add_argument("--save_every",   type=int,   default=5)
    tr.add_argument("--num_workers",  type=int,   default=0)  # 0 = safe default on Mac

    # ── infer ──
    inf = sub.add_parser("infer")
    inf.add_argument("--model_dir",  required=True)
    inf.add_argument("--input",      required=True)
    inf.add_argument("--source",     required=True, choices=CONDITIONS)
    inf.add_argument("--target",     required=True, choices=CONDITIONS)
    inf.add_argument("--output",     default="output.png")
    inf.add_argument("--steps",      type=int,   default=50)
    inf.add_argument("--text_cfg",   type=float, default=3.5)  # lowered from 7.5
    inf.add_argument("--image_cfg",  type=float, default=2.0)  # raised  from 1.5
    inf.add_argument("--seed",       type=int,   default=42)

    args = ap.parse_args()
    if args.mode == "train":
        train(args)
    elif args.mode == "infer":
        infer(args)
    else:
        ap.print_help()