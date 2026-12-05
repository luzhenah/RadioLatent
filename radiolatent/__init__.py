"""Latent-space watermark injection, extraction, and verification."""

from pathlib import Path

DEFAULT_WEIGHTS = Path(__file__).resolve().parents[1] / "pretrain_weights/radiolatent_coco.safetensors"
VAE_ID = "stabilityai/sd-vae-ft-mse"
