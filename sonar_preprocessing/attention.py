import torch
import torch.nn as nn
import torch.nn.functional as F
from flowfish_assets import read_private_json


class FishDiffAttention(nn.Module):

    def __init__(self, c1=6, alpha=None, sharpness=None, eps=1e-6):
        super().__init__()

        assert c1 == 6, "FishDiffAttention 需要 6 通道输入: prev RGB + curr RGB"

        if alpha is None or sharpness is None:
            defaults = read_private_json("tracking.json")["filter"]
            alpha = defaults["alpha"] if alpha is None else alpha
            sharpness = defaults["sharpness"] if sharpness is None else sharpness
        self.alpha = alpha
        self.sharpness = sharpness
        self.eps = eps

        rgb_weight = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
        self.register_buffer("rgb_weight", rgb_weight)

        sobel_x = torch.tensor(
            [[-1, 0, 1],
             [-2, 0, 2],
             [-1, 0, 1]],
            dtype=torch.float32
        ).view(1, 1, 3, 3)

        sobel_y = torch.tensor(
            [[-1, -2, -1],
             [0, 0, 0],
             [1, 2, 1]],
            dtype=torch.float32
        ).view(1, 1, 3, 3)

        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_y)

        gaussian = torch.tensor(
            [[1, 4, 6, 4, 1],
             [4, 16, 24, 16, 4],
             [6, 24, 36, 24, 6],
             [4, 16, 24, 16, 4],
             [1, 4, 6, 4, 1]],
            dtype=torch.float32
        )

        gaussian = gaussian / gaussian.sum()
        gaussian = gaussian.view(1, 1, 5, 5)
        self.register_buffer("gaussian", gaussian)

    def rgb_to_gray(self, x):

        if x.ndim != 4:
            raise RuntimeError(
                f"rgb_to_gray expects [B, C, H, W], "
                f"but received {tuple(x.shape)}"
            )

        if x.shape[1] != 3:
            raise RuntimeError(
                f"rgb_to_gray requires exactly 3 channels, "
                f"but received {tuple(x.shape)}"
            )

        rgb_weight = self.rgb_weight.to(
            device=x.device,
            dtype=x.dtype,
        )

        return (
                x * rgb_weight
        ).sum(
            dim=1,
            keepdim=True,
        )

    def gradient_magnitude(self, gray):
        gray = F.conv2d(gray, self.gaussian, padding=2)

        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)

        grad = torch.sqrt(gx ** 2 + gy ** 2 + self.eps)

        return grad

    def normalize_per_image(self, x):
        b = x.shape[0]
        x_flat = x.view(b, -1)

        x_min = x_flat.min(dim=1)[0].view(b, 1, 1, 1)
        x_max = x_flat.max(dim=1)[0].view(b, 1, 1, 1)

        x = (x - x_min) / (x_max - x_min + self.eps)

        return x

    def forward(self, x):

        if x.ndim != 4:
            raise RuntimeError(
                f"FishDiffAttention expects [B, C, H, W], "
                f"but received {tuple(x.shape)}"
            )

        channels = x.shape[1]

        if channels == 3:
            return x

        if channels != 6:
            raise RuntimeError(
                f"FishDiffAttention only supports 3 or 6 channels, "
                f"but received {channels}, shape={tuple(x.shape)}"
            )

        prev = x[:, 0:3, :, :]
        curr = x[:, 3:6, :, :]

        prev_gray = self.rgb_to_gray(prev)
        curr_gray = self.rgb_to_gray(curr)

        prev_grad = self.gradient_magnitude(prev_gray)
        curr_grad = self.gradient_magnitude(curr_gray)

        diff = torch.abs(curr_grad - prev_grad)
        diff = self.normalize_per_image(diff)

        attn = torch.sigmoid(
            (diff - 0.5) * self.sharpness
        )

        enhanced = curr * (
                1.0 + self.alpha * attn
        )

        enhanced = torch.clamp(
            enhanced,
            0.0,
            1.0,
        )

        return enhanced
