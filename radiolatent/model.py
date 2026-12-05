"""RadioLatent components and the frozen surrogate VAE."""

from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from . import VAE_ID

IMAGE_SIZE = 512
LATENT_SIZE = 64
MESSAGE_BITS = 64
VAE_REVISION = "31f26fdeee1355a5c34592e401dd41e45d25a493"


def zero_conv(in_channels, out_channels):
    layer = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_layers = nn.Sequential(
            nn.GroupNorm(32, in_channels),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        )
        self.out_layers = nn.Sequential(
            nn.GroupNorm(32, out_channels),
            nn.SiLU(),
            nn.Identity(),
            zero_conv(out_channels, out_channels),
        )
        self.skip_connection = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, features):
        return self.skip_connection(features) + self.out_layers(self.in_layers(features))


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.op = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, features):
        return self.op(features)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, features):
        return self.conv(F.interpolate(features, scale_factor=2, mode="nearest"))


class LatentUNet(nn.Module):
    """Four-resolution U-Net used for channel-0 injection and extraction."""

    def __init__(self, in_channels):
        super().__init__()
        widths = (32, 64, 128, 128)
        channels = widths[0]
        self.input_blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(in_channels, channels, kernel_size=3, padding=1))
        ])
        skip_widths = [channels]
        for level, width in enumerate(widths):
            for _ in range(2):
                self.input_blocks.append(nn.Sequential(ResidualBlock(channels, width)))
                channels = width
                skip_widths.append(channels)
            if level < len(widths) - 1:
                self.input_blocks.append(nn.Sequential(Downsample(channels)))
                skip_widths.append(channels)
        self.middle_block = nn.Sequential(
            ResidualBlock(channels, channels), ResidualBlock(channels, channels)
        )
        self.output_blocks = nn.ModuleList()
        for level in reversed(range(len(widths))):
            for block in range(3):
                width = widths[level]
                layers = [ResidualBlock(channels + skip_widths.pop(), width)]
                channels = width
                if level > 0 and block == 2:
                    layers.append(Upsample(channels))
                self.output_blocks.append(nn.Sequential(*layers))
        self.out = nn.Sequential(
            nn.GroupNorm(32, channels), nn.SiLU(), zero_conv(channels, 1)
        )

    def forward(self, latent):
        skipped = []
        for block in self.input_blocks:
            latent = block(latent)
            skipped.append(latent)
        latent = self.middle_block(latent)
        for block in self.output_blocks:
            latent = block(torch.cat((latent, skipped.pop()), dim=1))
        return self.out(latent)


class WatermarkModel(nn.Module):
    def __init__(self, message):
        super().__init__()
        self.fusing = LatentUNet(in_channels=2)
        self.mapping = LatentUNet(in_channels=1)
        self.signature_mlp = nn.Sequential(
            nn.Linear(MESSAGE_BITS, 1024), nn.Tanh(),
            nn.Linear(1024, 1024), nn.Tanh(),
            nn.Linear(1024, 1024), nn.Tanh(),
            nn.Linear(1024, LATENT_SIZE ** 2),
        )
        self.register_buffer("message", message.reshape(1, MESSAGE_BITS))

    def signature(self, batch_size):
        signature = self.signature_mlp(self.message).reshape(1, 1, LATENT_SIZE, LATENT_SIZE)
        return signature.expand(batch_size, -1, -1, -1)

    def inject_latent(self, latent, signature):
        channel = self.fusing(torch.cat((signature, latent[:, :1]), dim=1))
        return torch.cat((channel, latent[:, 1:]), dim=1)

    def extract_latent(self, latent):
        return self.mapping(latent[:, [0]])


def load_weights(path, device):
    state = load_file(str(path))
    model = WatermarkModel(state["message"])
    model.load_state_dict(state, strict=True)
    return model.to(device)


def save_weights(model, path):
    temporary = path.with_suffix(".tmp")
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()},
              str(temporary), metadata={"format": "radiolatent-v1"})
    temporary.replace(path)


def load_vae(source, device):
    from diffusers import AutoencoderKL

    options = {"revision": VAE_REVISION} if source == VAE_ID else {}
    vae = AutoencoderKL.from_pretrained(source, use_safetensors=True, **options)
    return vae.to(device=device, dtype=torch.float32).eval().requires_grad_(False)


def encode(vae, images):
    return vae.encode(images).latent_dist.mean


def decode(vae, latent):
    return vae.decode(latent).sample


def cosine(response, signature):
    return F.cosine_similarity(response.flatten(1), signature.flatten(1), dim=1, eps=1e-8)
