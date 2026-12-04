"""Shared helpers: image loading (pixels only), DINOv3 loading, view generation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

try:  # iPhone photos are often HEIC
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FEATURES = ROOT / "features"
OUTPUTS = ROOT / "outputs"

SPLITS = {"alex": 0, "kelly": 1, "holdout1": None, "holdout2": None}
CLASS_NAMES = {0: "Alex", 1: "Kelly"}  # probabilities everywhere are P(Kelly)
IMG_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff", ".bmp"}

MODELS = {
    "vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "vith16": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def list_images(split: str) -> list[Path]:
    d = DATA / split
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXT)


PALETTE_COLORS = 64  # below every image's own colour count (min 88), so every image gets exactly this many


def neutralize_palette(im: Image.Image, colors: int = PALETTE_COLORS) -> Image.Image:
    """Reduce every photo to a dithered 256-colour palette.

    The training files differ by author in format: all 78 palette (P-mode, <=256 colours,
    dithered) files are Alex's, and Kelly's are all full-colour RGB. Dithering is visible in
    the pixels, and the leakage audit (src/audit_leakage.py) showed the model learned
    "dithered -> Alex". Quantizing *every* image makes this file artifact identical for both
    authors, so it carries no information.

    The colour count is a file trace too: some of Alex's palette files were saved with
    as few as 88 colours. With a 256 cap they'd stay below 256 while every Kelly photo
    reaches 256. Quantizing to 64 (below every file's own count) gives every image
    exactly 64 colours.
    """
    return im.quantize(colors).convert("RGB")


def load_rgb(path: Path, palette_defense: bool = True) -> Image.Image:
    """Load pixels only: no EXIF, no orientation tag, no PNG chunks, no file mode.

    The file is decoded to plain RGB values and rebuilt as a fresh image, so nothing but
    pixel values goes on. (None of the provided PNGs carries EXIF; orientation is never read.)
    RGBA files are all fully opaque, so dropping alpha loses nothing.
    """
    with Image.open(path) as f:
        px = np.asarray(f.convert("RGB"))
    im = Image.fromarray(px)  # fresh image: no info dict, no format, no metadata
    return neutralize_palette(im) if palette_defense else im


BASE_RES = 160  # below the smallest short side in the data (169px)


def square_crops(im: Image.Image, n: int = 3, base: int = BASE_RES) -> list[Image.Image]:
    """Square crops along the long side, each resampled to base x base.

    Every crop is square, so the model never sees the aspect ratio (the spec forbids
    using it as a device proxy). Resampling to one common resolution stops the original
    size leaking through as blur: in this dataset 225px-wide crops are mostly Kelly and
    300px ones mostly Alex. With n=3 we take start/middle/end so edge content isn't lost.
    """
    w, h = im.size
    s = min(w, h)
    if n == 1 or w == h:
        offs = [((w - s) // 2, (h - s) // 2)]
    else:
        span = max(w, h) - s
        steps = np.linspace(0, span, n).round().astype(int)
        offs = [(int(o), 0) if w > h else (0, int(o)) for o in steps]
    return [im.crop((x, y, x + s, y + s)).resize((base, base), Image.LANCZOS) for x, y in offs]


def to_tensor(im: Image.Image, size: int) -> torch.Tensor:
    im = im.resize((size, size), Image.BICUBIC)
    x = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x).permute(2, 0, 1)


def make_views(im: Image.Image, size: int, n_crops: int, hflip: bool) -> torch.Tensor:
    views = []
    for c in square_crops(im, n_crops):
        views.append(to_tensor(c, size))
        if hflip:
            views.append(to_tensor(ImageOps.mirror(c), size))
    return torch.stack(views)


def load_dinov3(name: str, dev: torch.device):
    from transformers import AutoModel

    repo = MODELS.get(name, name)
    model = AutoModel.from_pretrained(repo).to(dev).eval()
    return model


@torch.no_grad()
def dinov3_tokens(model, x: torch.Tensor):
    """Return (cls [B,D], patch tokens [B,N,D], grid side)."""
    out = model(pixel_values=x)
    h = out.last_hidden_state
    n_reg = getattr(model.config, "num_register_tokens", 0)
    cls = h[:, 0]
    patches = h[:, 1 + n_reg :]
    side = int(round(patches.shape[1] ** 0.5))
    return cls, patches, side
