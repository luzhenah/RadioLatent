"""Jointly train the watermark components on original images with a frozen VAE."""

from itertools import chain
import math
import random

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader

from .images import ImageDirectory
from .jpeg import DifferentiableJPEG
from .model import (
    MESSAGE_BITS, WatermarkModel, cosine, decode, encode, load_vae,
    load_weights, save_weights,
)


def paired_eot(clean, watermarked, jpeg):
    if random.random() > 0.75:
        return clean, watermarked
    batch, channels, height, width = clean.shape
    pair = torch.cat((clean, watermarked), dim=0)
    ops = ["flip", "rotate", "crop", "blur", "noise", "color", "jpeg"]
    weights = [1, 3, 6, 1, 5, 1, 1]
    for _ in range(2):
        op = random.choices(ops, weights=weights)[0]
        weights.pop(ops.index(op))
        ops.remove(op)
        if op == "flip":
            flip = (torch.rand(batch, device=pair.device) < 0.5).repeat(2)
            pair = torch.where(flip[:, None, None, None], pair.flip(-1), pair)
        elif op == "rotate":
            angle = math.radians(random.choice((-10, 10)))
            c, s = math.cos(angle), math.sin(angle)
            theta = pair.new_tensor([[c, -s, 0], [s, c, 0]]).expand(2 * batch, -1, -1)
            grid = F.affine_grid(theta, pair.shape, align_corners=False)
            pair = F.grid_sample(pair, grid, padding_mode="reflection", align_corners=False)
        elif op == "crop":
            h, w = round(0.9 * height), round(0.9 * width)
            top, left = random.randint(0, height - h), random.randint(0, width - w)
            pair = F.interpolate(pair[..., top:top + h, left:left + w], (height, width),
                                 mode="bilinear", align_corners=False)
        elif op == "blur":
            sigma = random.uniform(0.3, 1.2)
            coords = torch.arange(-2, 3, device=pair.device, dtype=pair.dtype)
            g = (-coords.square() / (2 * sigma ** 2)).exp()
            kernel = (g[:, None] * g[None, :]) / g.sum().square()
            pair = F.conv2d(pair, kernel.expand(channels, 1, 5, 5), padding=2, groups=channels)
        elif op == "noise":
            std = random.uniform(0, 0.12)
            noise = torch.randn_like(pair[:batch]).repeat(2, 1, 1, 1) * std
            pair = (pair + noise).clamp(-1, 1)
        elif op == "color":
            brightness = random.uniform(-0.08, 0.08)
            contrast = random.uniform(0.85, 1.15)
            mean = pair.mean(dim=(2, 3), keepdim=True)
            pair = ((pair - mean) * contrast + mean + brightness).clamp(-1, 1)
        elif op == "jpeg":
            quality = random.uniform(50.0, 95.0)
            pair = torch.cat((jpeg(pair[:batch], quality), jpeg(pair[batch:], quality)), dim=0)
    return pair[:batch], pair[batch:]


def train(args, device):
    import lpips

    if args.output.suffix != ".safetensors":
        raise ValueError("Use a .safetensors output filename.")
    if args.output.exists():
        raise FileExistsError(args.output)
    dataset = ImageDirectory(args.input)
    if args.batch_size > len(dataset):
        raise ValueError("Set the batch size at or below the number of input images.")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if args.from_scratch:
        message = torch.randint(0, 2, (1, MESSAGE_BITS)).float().mul(2).sub(1)
        model = WatermarkModel(message).to(device)
    else:
        model = load_weights(args.weights, device)
    model.train()
    vae = load_vae(args.vae, device)
    jpeg = DifferentiableJPEG().to(device)
    lpips_model = lpips.LPIPS(net="alex").to(device).eval().requires_grad_(False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    optimizer = torch.optim.AdamW([
        {"params": model.fusing.parameters(), "lr": args.lr_unet},
        {"params": model.mapping.parameters(), "lr": args.lr_unet},
        {"params": model.signature_mlp.parameters(), "lr": args.lr_signature},
    ], weight_decay=0)
    scaling = vae.config.scaling_factor
    for epoch in range(1, args.epochs + 1):
        totals = torch.zeros(4, device=device)
        for pixels, _ in loader:
            clean = pixels.to(device)
            signature = model.signature(len(pixels))
            with torch.no_grad():
                latent = encode(vae, clean)
            injected = model.inject_latent(latent * scaling, signature)
            watermarked = checkpoint(lambda z: decode(vae, z), injected / scaling,
                                     use_reentrant=False)
            clean_eot, watermarked_eot = paired_eot(clean, watermarked, jpeg)
            with torch.no_grad():
                clean_latent = encode(vae, clean_eot)
                if random.random() < 0.25:
                    clean_latent = encode(vae, decode(vae, clean_latent))
            suspect_latent = checkpoint(lambda x: encode(vae, x), watermarked_eot,
                                           use_reentrant=False)
            quality = lpips_model(watermarked.clamp(-1, 1), clean).mean()
            positive = (1 - cosine(model.extract_latent(suspect_latent), signature)).mean()
            negative = cosine(model.extract_latent(clean_latent), signature).relu().max()
            loss = quality + positive + 2 * negative
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            unet_parameters = chain(model.fusing.parameters(), model.mapping.parameters())
            torch.nn.utils.clip_grad_norm_(unet_parameters, 1, error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(model.signature_mlp.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            totals += torch.stack((loss, quality, positive, negative)).detach()
        loss, quality, positive, negative = (totals / len(loader)).tolist()
        print(f"Epoch {epoch}/{args.epochs} loss={loss:.4f} LPIPS={quality:.4f} "
              f"positive={positive:.4f} negative={negative:.4f}", flush=True)
    save_weights(model, args.output)
