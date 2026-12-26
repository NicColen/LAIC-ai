"""The only network operation is the explicit fetch command."""
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import platform
import shutil
import tempfile
import urllib.request

MODEL = "imageomics/bioclip-2"
REVISION = "2957b322090f9cb17ae72c71981c7218a28d81e0"
SHA256 = "b7b2bf6fbc95799e42630e394cf95803892ab447c1a8ab629dbc82fbeaf7dfef"
SIZE = 1_710_517_724
URL = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/open_clip_model.safetensors"
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
DIM = 768


def verify(path):
    if path.suffix != ".safetensors" or not path.is_file() or path.stat().st_size != SIZE:
        raise ValueError("Expected the pinned BioCLIP 2 .safetensors file")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("BioCLIP 2 checkpoint digest mismatch")


def fetch(path):
    if path.exists():
        verify(path)
        return
    if path.suffix != ".safetensors":
        raise ValueError("Use a .safetensors destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / path.name
        with urllib.request.urlopen(URL, timeout=120) as response, pending.open("xb") as f:
            shutil.copyfileobj(response, f, length=1024 * 1024)
        verify(pending)
        # Publish a complete, checked file without replacing another download.
        os.link(pending, path)


def recipe(batch_size):
    packages = ("open-clip-torch", "torch", "torchvision", "pillow", "safetensors", "timm", "numpy")
    return {
        "model": MODEL, "revision": REVISION, "checkpointSha256": SHA256,
        "architecture": "ViT-L-14", "dimension": DIM, "precision": "fp32", "device": "cpu",
        "preprocessing": "exif-rgb-shortest-bicubic-224-center-crop-l2-v1",
        "mean": list(MEAN), "std": list(STD),
        "versions": {pkg: version(pkg) for pkg in packages},
        "system": [platform.system(), platform.machine()], "batchSize": batch_size,
        "implementation": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


class FrozenEncoder:
    def __init__(self, checkpoint):
        # The caller has already verified the exact local checkpoint.
        os.environ["HF_HUB_OFFLINE"] = "1"
        import open_clip

        model, _, self.transform = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained=str(checkpoint.absolute()), require_pretrained=True,
            pretrained_image=False, pretrained_text=False, precision="fp32", device="cpu",
            image_mean=MEAN, image_std=STD, image_interpolation="bicubic",
            image_resize_mode="shortest",
        )
        self.visual = model.visual.eval().requires_grad_(False)
        if self.visual.training or any(p.requires_grad for p in self.visual.parameters()):
            raise RuntimeError("Expected a frozen visual tower")

    def __call__(self, images):
        import torch

        with torch.inference_mode():
            batch = torch.stack([self.transform(image) for image in images])
            if tuple(batch.shape) != (len(images), 3, 224, 224):
                raise ValueError("Unexpected input batch shape")
            result = self.visual(batch)
            if result.dtype != torch.float32 or tuple(result.shape) != (len(images), DIM):
                raise ValueError("Unexpected BioCLIP 2 output dtype or shape")
            return torch.nn.functional.normalize(result, dim=1).tolist()
