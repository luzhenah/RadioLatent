"""Paper preprocessing and directory-level embedding and scoring."""

import csv
from pathlib import Path
import shutil

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .model import IMAGE_SIZE, cosine, decode, encode

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
PREPROCESS = transforms.Compose([
    transforms.Resize(IMAGE_SIZE, interpolation=transforms.InterpolationMode.BICUBIC,
                      antialias=True),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5,) * 3, (0.5,) * 3),
])


class ImageDirectory(Dataset):
    def __init__(self, directory):
        self.paths = sorted(
            path for path in Path(directory).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not self.paths:
            raise ValueError(f"No supported images found in {directory}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as image:
            pixels = PREPROCESS(image.convert("RGB"))
        return pixels, str(path)


def to_pil(pixels):
    rgb = ((pixels.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
    return Image.fromarray(rgb.permute(1, 2, 0).numpy())


@torch.inference_mode()
def inject_directory(model, vae, input_dir, output_dir, batch_size, device):
    dataset = ImageDirectory(input_dir)
    names = [f"{path.stem}.png" for path in dataset.paths]
    if len(names) != len(set(names)):
        raise ValueError("Input images must have distinct stems for PNG output.")
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in dataset.paths:
        files = [output_dir / f"{path.stem}.png"]
        if path.with_suffix(".txt").is_file():
            files.append(output_dir / f"{path.stem}.txt")
        if any(file.exists() for file in files):
            raise FileExistsError(f"Output already exists for {path.name} in {output_dir}")
    scaling = vae.config.scaling_factor
    for pixels, paths in DataLoader(dataset, batch_size=batch_size):
        signature = model.signature(len(paths))
        latent = encode(vae, pixels.to(device)) * scaling
        watermarked = decode(vae, model.inject_latent(latent, signature) / scaling)
        for pixels, path in zip(watermarked, map(Path, paths)):
            to_pil(pixels).save(output_dir / f"{path.stem}.png")
            caption = path.with_suffix(".txt")
            if caption.is_file():
                shutil.copyfile(caption, output_dir / caption.name)
    return len(dataset)


@torch.inference_mode()
def score_directory(model, vae, input_dir, output_csv, batch_size, device):
    loader = DataLoader(ImageDirectory(input_dir), batch_size=batch_size)
    rows = []
    for pixels, paths in loader:
        response = model.extract_latent(encode(vae, pixels.to(device)))
        scores = cosine(response, model.signature(len(paths))).cpu().tolist()
        rows.extend((Path(path).name, score) for path, score in zip(paths, scores))
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image", "cosine"))
        writer.writerows(rows)
    return len(rows)
