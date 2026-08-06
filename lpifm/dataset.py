import json
import os
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset


@dataclass
class FusionSample:
    """Container for a single labeled sample.

    Paths are relative to the dataset root directory.
    """

    ir_path: str
    vi_path: str
    a_path: str
    b_path: str
    label: int  # 0: a better, 1: b better, 2: tie


def _ensure_three_channels(img: Image.Image) -> Image.Image:
    """Convert image to 3-channel RGB if not already."""

    if img.mode == "RGB":
        return img
    if img.mode in {"L", "I;16", "I"}:
        return Image.merge("RGB", (img.convert("L"), img.convert("L"), img.convert("L")))
    return img.convert("RGB")


class FusionPairDataset(Dataset):
    """Dataset that loads IR, VI, and two fusion results (a, b) with labels.

    Labels mapping (ternary preference JSON):
    - 0: a_path better
    - 1: b_path better
    - 2: tie
    """

    def __init__(
        self,
        dataset_root: str,
        labels_json_path: str,
        transform: Optional[Callable] = None,
        joint_transform: Optional[Callable] = None,
    ) -> None:
        self.dataset_root = dataset_root
        self.labels_json_path = labels_json_path
        self.transform = transform
        self.joint_transform = joint_transform

        with open(self.labels_json_path, "r", encoding="utf-8") as f:
            records: List[Dict[str, object]] = json.load(f)

        samples: List[FusionSample] = []
        for rec in records:
            a_rel = str(rec["a_path"])  # e.g., "U2Fusion/carLight.jpg"
            b_rel = str(rec["b_path"])  # e.g., "NSCT_SR/carLight.jpg"
            filename = os.path.basename(a_rel)
            # Construct IR/VI relative paths
            ir_rel = os.path.join("IR", filename)
            vi_rel = os.path.join("VI", filename)
            label = int(rec["label"])  # 0, 1, or 2

            samples.append(
                FusionSample(
                    ir_path=ir_rel,
                    vi_path=vi_rel,
                    a_path=a_rel,
                    b_path=b_rel,
                    label=label,
                )
            )

        self.samples: List[FusionSample] = samples

    def __len__(self) -> int:
        return len(self.samples)

    def _open_image(self, rel_path: str) -> Image.Image:
        abs_path = os.path.join(self.dataset_root, rel_path)
        img = Image.open(abs_path)
        img = _ensure_three_channels(img)
        return img

    def _load_tensors(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        ir_img = self._open_image(sample.ir_path)
        vi_img = self._open_image(sample.vi_path)
        a_img = self._open_image(sample.a_path)
        b_img = self._open_image(sample.b_path)

        if self.joint_transform is not None:
            ir_tensor, vi_tensor, a_tensor, b_tensor = self.joint_transform(ir_img, vi_img, a_img, b_img)
        elif self.transform is not None:
            ir_tensor = self.transform(ir_img)
            vi_tensor = self.transform(vi_img)
            a_tensor = self.transform(a_img)
            b_tensor = self.transform(b_img)
        else:
            # Default to ToTensor if no transform is provided
            import torchvision.transforms as T

            default_transform = T.Compose([T.ToTensor()])
            ir_tensor = default_transform(ir_img)
            vi_tensor = default_transform(vi_img)
            a_tensor = default_transform(a_img)
            b_tensor = default_transform(b_img)

        return ir_tensor, vi_tensor, a_tensor, b_tensor

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        ir_t, vi_t, a_t, b_t = self._load_tensors(index)

        label = self.samples[index].label
        return {
            "ir": ir_t,
            "vi": vi_t,
            "a": a_t,
            "b": b_t,
            "label": torch.tensor(label, dtype=torch.long),
        }


def build_default_transform(image_size: int = 224) -> Callable:
    """Return standard ImageNet normalization transform."""

    import torchvision.transforms as T

    return T.Compose(
        [
            T.Resize(int(image_size * 1.15)),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class JointTransform:
    """Top-level callable for joint augmentations; picklable for DataLoader workers."""

    def __init__(self, image_size: int = 224, aug_cfg: Optional[Dict[str, object]] = None) -> None:
        self.image_size = int(image_size)
        aug_cfg = aug_cfg or {}
        self.rrc_scale = tuple(aug_cfg.get("random_resized_crop", {}).get("scale", (0.7, 1.0)))
        self.rrc_ratio = tuple(aug_cfg.get("random_resized_crop", {}).get("ratio", (0.9, 1.1)))
        self.hflip_prob = float(aug_cfg.get("hflip_prob", 0.5))
        aff_cfg = aug_cfg.get("affine", {})
        self.aff_degrees = float(aff_cfg.get("degrees", 5.0))
        self.aff_translate_frac = float(aff_cfg.get("translate_frac", 0.02))
        self.aff_scale_min, self.aff_scale_max = tuple(aff_cfg.get("scale", (0.95, 1.05)))
        self.aff_shear = float(aff_cfg.get("shear", 3.0))
        blur_cfg = aug_cfg.get("blur", {})
        self.blur_prob = float(blur_cfg.get("prob", 0.2))
        self.blur_sigma_min, self.blur_sigma_max = tuple(blur_cfg.get("sigma", (0.1, 1.0)))
        bc_cfg = aug_cfg.get("brightness_contrast", {})
        self.bc_prob = float(bc_cfg.get("prob", 0.4))
        self.bc_brightness = float(bc_cfg.get("brightness", 0.08))
        self.bc_contrast = float(bc_cfg.get("contrast", 0.08))
        noise_cfg = aug_cfg.get("noise", {})
        self.noise_prob = float(noise_cfg.get("prob", 0.2))
        self.noise_std_min, self.noise_std_max = tuple(noise_cfg.get("std", (0.0, 0.01)))
        # Grayscale probability for candidates only
        self.gray_prob = float(aug_cfg.get("gray_prob", 0.05))

    def __call__(self, ir_img: Image.Image, vi_img: Image.Image, a_img: Image.Image, b_img: Image.Image):
        import random
        import torchvision.transforms.functional as F
        from torchvision.transforms import InterpolationMode, RandomResizedCrop

        # RandomResizedCrop params
        i, j, h, w = RandomResizedCrop.get_params(ir_img, scale=self.rrc_scale, ratio=self.rrc_ratio)

        def _rrc(x):
            return F.resized_crop(x, i, j, h, w, (self.image_size, self.image_size), InterpolationMode.BILINEAR)

        ir_img = _rrc(ir_img)
        vi_img = _rrc(vi_img)
        a_img = _rrc(a_img)
        b_img = _rrc(b_img)

        # Horizontal flip
        if random.random() < self.hflip_prob:
            ir_img = F.hflip(ir_img)
            vi_img = F.hflip(vi_img)
            a_img = F.hflip(a_img)
            b_img = F.hflip(b_img)

        # Small affine
        angle = random.uniform(-self.aff_degrees, self.aff_degrees)
        max_dx = int(self.image_size * self.aff_translate_frac)
        max_dy = int(self.image_size * self.aff_translate_frac)
        translations = (random.randint(-max_dx, max_dx), random.randint(-max_dy, max_dy))
        scale = random.uniform(self.aff_scale_min, self.aff_scale_max)
        shear = (random.uniform(-self.aff_shear, self.aff_shear), random.uniform(-self.aff_shear, self.aff_shear))

        def _aff(x):
            return F.affine(x, angle=angle, translate=translations, scale=scale, shear=shear, interpolation=InterpolationMode.BILINEAR, fill=(0, 0, 0))

        ir_img = _aff(ir_img)
        vi_img = _aff(vi_img)
        a_img = _aff(a_img)
        b_img = _aff(b_img)

        # Optional gaussian blur
        if random.random() < self.blur_prob:
            kernel_size = 3 if self.image_size < 256 else 5
            sigma = random.uniform(self.blur_sigma_min, self.blur_sigma_max)
            ir_img = F.gaussian_blur(ir_img, kernel_size=kernel_size, sigma=sigma)
            vi_img = F.gaussian_blur(vi_img, kernel_size=kernel_size, sigma=sigma)
            a_img = F.gaussian_blur(a_img, kernel_size=kernel_size, sigma=sigma)
            b_img = F.gaussian_blur(b_img, kernel_size=kernel_size, sigma=sigma)

        # To tensor and shared light color jitter after conversion for consistency
        ir_t = F.to_tensor(ir_img)
        vi_t = F.to_tensor(vi_img)
        a_t = F.to_tensor(a_img)
        b_t = F.to_tensor(b_img)

        # Optional shared brightness/contrast jitter
        if random.random() < self.bc_prob:
            brightness = 1.0 + random.uniform(-self.bc_brightness, self.bc_brightness)
            contrast = 1.0 + random.uniform(-self.bc_contrast, self.bc_contrast)
        else:
            brightness = 1.0
            contrast = 1.0

        def _bc(x):
            x = x * brightness
            x_mean = x.mean(dim=(1, 2), keepdim=True)
            x = (x - x_mean) * contrast + x_mean
            return x

        ir_t = _bc(ir_t)
        vi_t = _bc(vi_t)
        a_t = _bc(a_t)
        b_t = _bc(b_t)

        # Optional light grayscale on candidates only
        if random.random() < self.gray_prob:
            def _to_gray(x):
                g = 0.2989 * x[0:1] + 0.5870 * x[1:2] + 0.1140 * x[2:3]
                return torch.cat([g, g, g], dim=0)
            a_t = _to_gray(a_t)
            b_t = _to_gray(b_t)

        # Optional gaussian noise
        if random.random() < self.noise_prob:
            sigma = random.uniform(self.noise_std_min, self.noise_std_max)
            def _noise(x):
                return torch.clamp(x + torch.randn_like(x) * sigma, 0.0, 1.0)
            ir_t = _noise(ir_t)
            vi_t = _noise(vi_t)
            a_t = _noise(a_t)
            b_t = _noise(b_t)

        # Normalize
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
        ir_t = F.normalize(ir_t, mean, std)
        vi_t = F.normalize(vi_t, mean, std)
        a_t = F.normalize(a_t, mean, std)
        b_t = F.normalize(b_t, mean, std)

        return ir_t, vi_t, a_t, b_t


def build_joint_transform(image_size: int = 224, aug_cfg: Optional[Dict[str, object]] = None) -> Callable:
    """Return a picklable callable that applies joint augmentations to IR/VI/A/B."""
    return JointTransform(image_size=image_size, aug_cfg=aug_cfg)


