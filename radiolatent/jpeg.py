"""Differentiable JPEG with the quantization used for RadioLatent pretraining.

Based on DiffJPEG by Michael R. Lomnitz, under the MIT license.

MIT License

Copyright (c) 2021 Michael R Lomnitz

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class DifferentiableJPEG(nn.Module):
    """Simulate JPEG on RGB tensors in [-1, 1] using soft quantization near zero."""

    def __init__(self):
        super().__init__()
        pixels, frequencies = np.arange(8)[:, None], np.arange(8)[None, :]
        basis = np.cos((2 * pixels + 1) * frequencies * np.pi / 16)
        dct = torch.from_numpy(
            (basis[:, None, :, None] * basis[None, :, None, :]).astype(np.float32)
        )
        alpha = np.ones(8)
        alpha[0] = 1.0 / np.sqrt(2)
        alpha_2d = np.outer(alpha, alpha)
        self.register_buffer("dct", dct)
        self.register_buffer("idct", dct.permute(2, 3, 0, 1).contiguous())
        self.register_buffer("alpha", torch.from_numpy(alpha_2d).float())
        self.register_buffer("scale", torch.from_numpy(alpha_2d * 0.25).float())
        self.register_buffer("to_ycbcr", torch.tensor([
            [0.299, 0.587, 0.114],
            [-0.168736, -0.331264, 0.5],
            [0.5, -0.418688, -0.081312],
        ], dtype=torch.float32).T)
        self.register_buffer("to_rgb", torch.tensor([
            [1.0, 0.0, 1.402],
            [1.0, -0.344136, -0.714136],
            [1.0, 1.772, 0.0],
        ], dtype=torch.float32).T)
        self.register_buffer("offset", torch.tensor([0.0, 128.0, 128.0]))
        self.register_buffer("luma_table", torch.tensor([
            [16, 11, 10, 16, 24, 40, 51, 61],
            [12, 12, 14, 19, 26, 58, 60, 55],
            [14, 13, 16, 24, 40, 57, 69, 56],
            [14, 17, 22, 29, 51, 87, 80, 62],
            [18, 22, 37, 56, 68, 109, 103, 77],
            [24, 35, 55, 64, 81, 104, 113, 92],
            [49, 64, 78, 87, 103, 121, 120, 101],
            [72, 92, 95, 98, 112, 100, 103, 99],
        ], dtype=torch.float32).T)
        chroma_table = torch.full((8, 8), 99.0)
        chroma_table[:4, :4] = torch.tensor([
            [17, 18, 24, 47],
            [18, 21, 26, 66],
            [24, 26, 56, 99],
            [47, 66, 99, 99],
        ]).T
        self.register_buffer("chroma_table", chroma_table)

    def _reconstruct_plane(self, plane, steps):
        batch, height, width = plane.shape
        blocks = plane.reshape(batch, height // 8, 8, width // 8, 8)
        blocks = blocks.transpose(2, 3).reshape(batch, -1, 8, 8)
        coefficients = self.scale * torch.tensordot(blocks - 128, self.dct, dims=2)
        normalized = coefficients.float() / steps
        rounded = torch.where(normalized.abs() < 0.5, normalized.pow(3), normalized)
        dequantized = rounded * steps
        blocks = 0.25 * torch.tensordot(dequantized * self.alpha, self.idct, dims=2) + 128
        return blocks.reshape(batch, height // 8, width // 8, 8, 8).transpose(2, 3).reshape(
            batch, height, width
        )

    def forward(self, images, quality):
        factor = (5000.0 / quality if quality < 50 else 200.0 - 2 * quality) / 100.0
        rgb = ((images + 1) * 0.5).clamp(0, 1) * 255
        ycbcr = torch.tensordot(rgb.permute(0, 2, 3, 1), self.to_ycbcr, dims=1) + self.offset
        y = self._reconstruct_plane(ycbcr[..., 0], self.luma_table * factor)
        chroma = ycbcr.permute(0, 3, 1, 2)
        reconstructed = [y]
        for channel in (1, 2):
            plane = F.avg_pool2d(chroma[:, channel:channel + 1], 2, count_include_pad=False)
            plane = self._reconstruct_plane(plane.squeeze(1), self.chroma_table * factor)
            reconstructed.append(plane.repeat_interleave(2, 1).repeat_interleave(2, 2))
        planes = torch.stack(reconstructed, dim=-1) - self.offset
        rgb = torch.tensordot(planes, self.to_rgb, dims=1).permute(0, 3, 1, 2)
        # Match the original saturation gradient at 0 and 255.
        rgb = torch.minimum(torch.full_like(rgb, 255), torch.maximum(torch.zeros_like(rgb), rgb))
        return ((rgb / 255).contiguous() * 2 - 1).clamp(-1, 1)
