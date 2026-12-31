"""Interactive preview rendering, on the GPU when one is available.

Editing sliders must feel instant, which rules out re-processing a 24-megapixel frame
on the CPU for every tick (measured at ~2.4s). Two things fix that:

  * render a **proxy** sized for the screen rather than the full image — the canvas
    can only show a couple of megapixels anyway;
  * keep that proxy **resident on the GPU**, so a slider tick is a handful of tensor
    ops on already-uploaded data rather than an upload plus a NumPy pass.

Measured on a 24MP frame (RTX 3090): 2380ms CPU full-res -> 3.8ms GPU proxy.

The current engine is `core.develop_engine`, the same code export runs. Lens correction
and the legacy tone engine are mirrored here from their reference implementations in
`core.lens_correction` and `core.tone_pipeline`, and covered by parity tests.
"""
from __future__ import annotations

import numpy as np

from core.lens_correction import (
    _MAX_CA_SHIFT_PX,
    _MAX_DISTORTION_K1,
    _MAX_VIGNETTE_STRENGTH,
    LensSettings,
    apply_lens_correction,
)
from core.look_settings import LookSettings
from core.tone_pipeline import (
    _DEHAZE_STRENGTH,
    HIGHLIGHT_SHADOW_STRENGTH,
    _POINT_RANGE,
    _WORKING_GAMMA,
    ENGINE_LEGACY,
    ToneSettings,
    apply_tone,
    clarity_blur_radius,
    white_balance_gains,
)

DEFAULT_MAX_DIMENSION = 2048  # the least a preview is rendered at; large windows ask for more


def _torch():
    """Imported lazily so this module stays importable without torch present."""
    import torch

    return torch


def gpu_available() -> bool:
    try:
        return _torch().cuda.is_available()
    except Exception:
        return False


class PreviewRenderer:
    """Renders the editing preview from a downscaled proxy of the current photo."""

    def __init__(self, max_dimension: int = DEFAULT_MAX_DIMENSION, use_gpu: bool | None = None) -> None:
        self.max_dimension = max_dimension
        self._use_gpu = gpu_available() if use_gpu is None else use_gpu
        self._proxy: np.ndarray | None = None  # CPU copy, always kept
        self._tensor = None  # GPU copy, when available
        self._full: np.ndarray | None = None  # the source itself, for zooming in
        self._full_tensor = None  # uploaded the first time it is needed
        self._pixel_scale = 1.0  # proxy size relative to the source
        self._base_curve = False
        self._wide = False  # linear ProPhoto for the current engine, not linear sRGB

    @property
    def is_gpu(self) -> bool:
        return self._use_gpu and self._tensor is not None

    @property
    def has_image(self) -> bool:
        return self._proxy is not None

    def set_image(self, rgb: np.ndarray, base_curve: bool = False, wide: bool = False) -> None:
        """Install a new source image, uploading its proxy to the GPU once."""
        self._base_curve = base_curve
        self._wide = wide
        self._full = rgb
        self._full_tensor = None
        self._build_proxy()

    def set_max_dimension(self, long_edge: int) -> bool:
        """Change how large previews are, rebuilding the current one if it was too small
        or is now wastefully large. Returns True if it was rebuilt."""
        self.max_dimension = max(DEFAULT_MAX_DIMENSION, int(long_edge))
        if self._full is None:
            return False
        if max(self._proxy.shape[:2]) == min(self.max_dimension, max(self._full.shape[:2])):
            return False
        self._build_proxy()
        return True

    def _build_proxy(self) -> None:
        self._proxy = _downscale(self._full, self.max_dimension)
        self._pixel_scale = max(self._proxy.shape[:2]) / max(self._full.shape[:2])
        self._tensor = None
        self._upload_proxy()

    def _upload_proxy(self) -> bool:
        """Make sure the proxy is on the GPU. False if it can't be right now."""
        if self._use_gpu and self._tensor is None:
            try:
                self._tensor = _torch().from_numpy(np.ascontiguousarray(self._proxy)).to("cuda")
            except Exception:
                _release_gpu_cache()  # out of VRAM, most likely; the next render tries again
        return self._tensor is not None

    def clear(self) -> None:
        self._proxy = None
        self._tensor = None
        self._full = None
        self._full_tensor = None

    def render_full(
        self, lens: LensSettings, tone: ToneSettings, look: LookSettings = LookSettings()
    ) -> np.ndarray | None:
        """Render every source pixel, or None if that can't be done on the GPU."""
        if self._full is None:
            raise ValueError("No preview image set")
        if not self._upload_proxy():
            return None
        try:
            if self._full_tensor is None:
                self._full_tensor = _torch().from_numpy(np.ascontiguousarray(self._full)).to("cuda")
            return self._render_gpu(self._full_tensor, lens, tone, 1.0, look)
        except Exception:
            # Most likely out of VRAM. The proxy is tiny by comparison and keeps working.
            self._full_tensor = None
            _release_gpu_cache()
            return None

    def render(self, lens: LensSettings, tone: ToneSettings, look: LookSettings = LookSettings()) -> np.ndarray:
        """Return the preview as an 8-bit sRGB array, ready for display."""
        if self._proxy is None:
            raise ValueError("No preview image set")
        if self._upload_proxy():
            try:
                return self._render_gpu(self._tensor, lens, tone, self._pixel_scale, look)
            except Exception:
                # Only this frame falls back: the CPU is about 100x slower, and the card
                # is usually short of memory because of something that will pass. Give up
                # the zoomed-in copy, which is by far the largest thing held here.
                self._full_tensor = None
                _release_gpu_cache()
        return self._render_cpu(lens, tone, look)

    # ---------- backends ----------

    def _render_cpu(self, lens: LensSettings, tone: ToneSettings, look: LookSettings) -> np.ndarray:
        from core.display import linear_to_srgb8

        corrected = apply_lens_correction(self._proxy, lens, self._pixel_scale)
        if self._wide:
            tensor = _torch().from_numpy(np.ascontiguousarray(corrected, dtype=np.float32))
            return self._develop(tensor, tone, look, self._pixel_scale)
        return linear_to_srgb8(apply_tone(corrected, tone, self._base_curve))

    def _render_gpu(
        self, image, lens: LensSettings, tone: ToneSettings, pixel_scale: float, look: LookSettings
    ) -> np.ndarray:
        torch = _torch()
        if _lens_is_active(lens):
            image = _gpu_lens_correction(torch, image, lens, pixel_scale)
        if self._wide:
            return self._develop(image, tone, look, pixel_scale)
        if tone.engine == ENGINE_LEGACY:
            image = _gpu_tone_legacy(torch, image, tone)
        else:
            from core.tone_engine import tone_tensor

            image = tone_tensor(image, tone, self._base_curve)
        srgb = torch.clamp(image, 0.0, 1.0).pow(_WORKING_GAMMA)
        return (srgb * 255.0 + 0.5).to(torch.uint8).cpu().numpy()

    def _develop(self, image, tone: ToneSettings, look: LookSettings, pixel_scale: float) -> np.ndarray:
        from core.develop_engine import develop
        from core.rendering import to_8bit

        return to_8bit(develop(image, tone, look, self._base_curve, pixel_scale)).cpu().numpy()


def _release_gpu_cache() -> None:
    try:
        _torch().cuda.empty_cache()
    except Exception:
        pass  # no working GPU to release anything on


def _downscale(rgb: np.ndarray, max_dimension: int) -> np.ndarray:
    import cv2

    height, width = rgb.shape[:2]
    scale = max_dimension / max(height, width)
    if scale >= 1.0:
        return np.ascontiguousarray(rgb)
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return np.ascontiguousarray(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA))


def _lens_is_active(lens: LensSettings) -> bool:
    return bool(lens.distortion or lens.vignetting or lens.remove_chromatic_aberration)


def _gpu_tone_legacy(torch, image, tone: ToneSettings):
    """Mirror of `core.tone_pipeline._apply_tone_legacy`."""
    img = image
    gains = white_balance_gains(tone.temperature, tone.tint)
    if gains != (1.0, 1.0, 1.0):
        img = img * torch.tensor(gains, device=img.device, dtype=img.dtype)

    img = img * (2.0**tone.exposure)
    img = torch.clamp(img, min=0.0).pow(_WORKING_GAMMA)

    if tone.dehaze:
        img = _gpu_dehaze(torch, img, tone.dehaze)

    black_point = (tone.blacks / 100.0) * _POINT_RANGE
    white_point = 1.0 + (tone.whites / 100.0) * _POINT_RANGE
    img = (img - black_point) / max(white_point - black_point, 1e-6)

    luminance = img.mean(dim=-1, keepdim=True)
    shadow_mask = torch.clamp(1.0 - 2.0 * luminance, 0.0, 1.0).pow(2)
    highlight_mask = torch.clamp(2.0 * luminance - 1.0, 0.0, 1.0).pow(2)
    img = img + (tone.shadows / 100.0) * HIGHLIGHT_SHADOW_STRENGTH * shadow_mask
    img = img + (tone.highlights / 100.0) * HIGHLIGHT_SHADOW_STRENGTH * highlight_mask

    img = 0.5 + (img - 0.5) * (1.0 + tone.contrast / 100.0)

    if tone.clarity:
        img = _gpu_clarity(torch, img, tone.clarity)
    if tone.vibrance:
        img = _gpu_vibrance(torch, img, tone.vibrance)
    if tone.saturation:
        img = _gpu_saturation(img, tone.saturation)

    img = torch.clamp(img, 0.0, 1.0)
    return img.pow(1.0 / _WORKING_GAMMA)


def _gpu_saturation(img, amount: float):
    """Mirror of `core.tone_pipeline._apply_saturation`."""
    grey = img.mean(dim=-1, keepdim=True)
    return grey + (img - grey) * (1.0 + amount / 100.0)


def _gpu_clarity(torch, img, amount: float):
    """Mirror of `core.tone_pipeline._apply_clarity`."""
    import torch.nn.functional as F

    height, width = int(img.shape[0]), int(img.shape[1])
    kernel_size = clarity_blur_radius(height, width)
    sigma = 0.3 * ((kernel_size - 1) * 0.5 - 1) + 0.8  # OpenCV's sigma-from-ksize rule

    coords = torch.arange(kernel_size, device=img.device, dtype=torch.float32) - (kernel_size - 1) / 2
    kernel_1d = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel_1d = kernel_1d / kernel_1d.sum()

    planes = img.permute(2, 0, 1).unsqueeze(0)
    pad = kernel_size // 2
    # Separable blur: two 1-D passes instead of one k x k pass.
    padded = F.pad(planes, (pad, pad, 0, 0), mode="reflect")
    blurred = F.conv2d(padded, kernel_1d.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
    padded = F.pad(blurred, (0, 0, pad, pad), mode="reflect")
    blurred = F.conv2d(padded, kernel_1d.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)
    blurred = blurred.squeeze(0).permute(1, 2, 0)

    luminance = img.mean(dim=-1, keepdim=True)
    midtone_weight = 1.0 - (2.0 * torch.clamp(luminance, 0.0, 1.0) - 1.0) ** 2
    return img + (amount / 100.0) * midtone_weight * (img - blurred)


def _gpu_vibrance(torch, img, amount: float):
    """Mirror of `core.tone_pipeline._apply_vibrance`."""
    grey = img.mean(dim=-1, keepdim=True)
    deviation = img - grey
    saturation = deviation.abs().max(dim=-1, keepdim=True).values
    weight = 1.0 - torch.clamp(saturation * 2.0, 0.0, 1.0)
    return grey + deviation * (1.0 + (amount / 100.0) * weight)


def _gpu_dehaze(torch, img, amount: float):
    """Mirror of `core.tone_pipeline._apply_dehaze`."""
    strength = (amount / 100.0) * _DEHAZE_STRENGTH
    dark_channel = img.min(dim=-1, keepdim=True).values
    veil = _percentile_90(dark_channel.flatten().float())
    if veil <= 1e-6:
        return img
    return (img - strength * veil) / max(1.0 - strength * veil, 1e-6)


def _percentile_90(values) -> float:
    """`torch.quantile(values, 0.9)`, without its 16-million-element limit."""
    position = 0.90 * (values.numel() - 1)
    below = int(position)
    low = values.kthvalue(below + 1).values.item()
    high = values.kthvalue(min(below + 2, values.numel())).values.item()
    return low + (high - low) * (position - below)


def _gpu_lens_correction(torch, image, lens: LensSettings, pixel_scale: float):
    """Mirror of `core.lens_correction.apply_lens_correction` using grid_sample."""
    import torch.nn.functional as F

    height, width = int(image.shape[0]), int(image.shape[1])
    device = image.device
    center_x, center_y = width / 2.0, height / 2.0
    scale = max(center_x, center_y)

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    nx = (xs - center_x) / scale
    ny = (ys - center_y) / scale

    planes = image.permute(2, 0, 1).unsqueeze(0)  # 1 x C x H x W
    geometry = (torch, F, center_x, center_y, scale, width, height)

    if lens.distortion:
        k1 = (lens.distortion / 100.0) * _MAX_DISTORTION_K1
        factor = 1.0 + k1 * (nx * nx + ny * ny)
        planes = _sample(planes, nx * factor, ny * factor, geometry)

    if lens.remove_chromatic_aberration:
        radius = torch.sqrt(nx * nx + ny * ny)
        shift = (_MAX_CA_SHIFT_PX * pixel_scale / scale) * radius
        red = _sample(planes[:, 0:1], nx * (1.0 - shift), ny * (1.0 - shift), geometry)
        blue = _sample(planes[:, 2:3], nx * (1.0 + shift), ny * (1.0 + shift), geometry)
        planes = torch.cat([red, planes[:, 1:2], blue], dim=1)

    result = planes.squeeze(0).permute(1, 2, 0)

    if lens.vignetting:
        strength = (lens.vignetting / 100.0) * _MAX_VIGNETTE_STRENGTH
        gain = torch.clamp(1.0 + strength * (nx * nx + ny * ny), min=0.0)
        result = result * gain.unsqueeze(-1)

    return result


def _sample(planes, nx, ny, geometry):
    """grid_sample using the same source coordinates cv2.remap would read from."""
    torch, F, center_x, center_y, scale, width, height = geometry
    src_x = center_x + nx * scale
    src_y = center_y + ny * scale
    # grid_sample wants normalised [-1, 1] coordinates over pixel centres.
    grid_x = (src_x / max(width - 1, 1)) * 2.0 - 1.0
    grid_y = (src_y / max(height - 1, 1)) * 2.0 - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)
    return F.grid_sample(planes, grid, mode="bilinear", padding_mode="reflection", align_corners=True)
