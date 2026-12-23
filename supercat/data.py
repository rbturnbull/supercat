from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from skimage.transform import rescale, resize
import hdf5storage
from PIL import Image


def read_image(path: str | Path, size: tuple[int, int, int] | None = None):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in [".png", ".jpg", ".jpeg"]:
        img = Image.open(path).convert("L")
        if size is not None:
            size = size[:2]
            img = img.resize(size[::-1], Image.BICUBIC)
    elif suffix in [".mat"]:
        img = read_mat(path)
        assert img.ndim == 3, f"Expected 3D array from {path}, got shape {img.shape}"
        if size is not None:
            img = resize(
                img,
                output_shape=size,
                order=3,  # cubic
                mode="reflect",
                anti_aliasing=False,  # no AA on upscaling
                preserve_range=True,
            )
    else:
        raise ValueError(f"Unsupported image format: {suffix}")

    array = np.array(img, dtype=np.float32)
    return np.expand_dims(array, axis=0)


def transform_scale(data):
    return 2.0 * data / 255.0 - 1


def read_image_as_tensor(path, **kwargs) -> torch.Tensor:
    image = read_image(path, **kwargs)
    image = transform_scale(image)

    image = torch.from_numpy(image.copy())  # ensure contiguous

    return image


TRANSFORMATIONS_3D = [
    lambda tensor: tensor,  # Identity
    lambda tensor: tensor.flip(-2).transpose(-1, -2),  # 90° rotation
    lambda tensor: tensor.flip(-2).flip(-1),  # 180° rotation
    lambda tensor: tensor.flip(-2)
    .transpose(-1, -2)
    .flip(-1),  # TR-BL diagonal reflection
    lambda tensor: tensor.flip(-1),  # Vertical reflection
    lambda tensor: tensor.flip(-2),  # Horizontal reflection
    lambda tensor: tensor.flip(-1).transpose(-1, -2),  # TL-BR diagonal reflection
    lambda tensor: tensor.flip(-1)
    .flip(-2)
    .transpose(-1, -2),  # TR-BL diagonal reflection with both flips
    lambda tensor: tensor.flip(-3),
    lambda tensor: tensor.flip(-1).flip(-3),
    lambda tensor: tensor.flip(-2).flip(-3),
    lambda tensor: tensor.flip(-1).flip(-2).flip(-3),
    lambda tensor: tensor.transpose(-1, -2).flip(-3),
    lambda tensor: tensor.transpose(-1, -2).flip(-1).flip(-3),
    lambda tensor: tensor.transpose(-1, -2).flip(-2).flip(-3),
    lambda tensor: tensor.transpose(-1, -2).flip(-1).flip(-2).flip(-3),
    lambda tensor: tensor.transpose(-1, -3),
    lambda tensor: tensor.transpose(-1, -3).flip(-1),
    lambda tensor: tensor.transpose(-1, -3).flip(-2),
    lambda tensor: tensor.transpose(-1, -3).flip(-3),
    lambda tensor: tensor.transpose(-1, -3).flip(-1).flip(-2),
    lambda tensor: tensor.transpose(-1, -3).flip(-1).flip(-3),
    lambda tensor: tensor.transpose(-1, -3).flip(-2).flip(-3),
    lambda tensor: tensor.transpose(-1, -3).flip(-1).flip(-2).flip(-3),
    lambda tensor: tensor.transpose(-2, -3),
    lambda tensor: tensor.transpose(-2, -3).flip(-1),
    lambda tensor: tensor.transpose(-2, -3).flip(-2),
    lambda tensor: tensor.transpose(-2, -3).flip(-3),
    lambda tensor: tensor.transpose(-2, -3).flip(-1).flip(-2),
    lambda tensor: tensor.transpose(-2, -3).flip(-1).flip(-3),
    lambda tensor: tensor.transpose(-2, -3).flip(-2).flip(-3),
    lambda tensor: tensor.transpose(-2, -3).flip(-1).flip(-2).flip(-3),
    lambda tensor: tensor.transpose(-2, -3).transpose(-1, -2),
    lambda tensor: tensor.transpose(-2, -3).transpose(-1, -2).flip(-1),
    lambda tensor: tensor.transpose(-2, -3).transpose(-1, -2).flip(-2),
    lambda tensor: tensor.transpose(-2, -3).transpose(-1, -2).flip(-3),
    lambda tensor: tensor.transpose(-2, -3).transpose(-1, -2).flip(-1).flip(-2),
    lambda tensor: tensor.transpose(-2, -3).transpose(-1, -2).flip(-1).flip(-3),
    lambda tensor: tensor.transpose(-2, -3).transpose(-1, -2).flip(-2).flip(-3),
    lambda tensor: tensor.transpose(-2, -3)
    .transpose(-1, -2)
    .flip(-1)
    .flip(-2)
    .flip(-3),
    lambda tensor: tensor.transpose(-1, -2).transpose(-2, -3),
    lambda tensor: tensor.transpose(-1, -2).transpose(-2, -3).flip(-1),
    lambda tensor: tensor.transpose(-1, -2).transpose(-2, -3).flip(-2),
    lambda tensor: tensor.transpose(-1, -2).transpose(-2, -3).flip(-3),
    lambda tensor: tensor.transpose(-1, -2).transpose(-2, -3).flip(-1).flip(-2),
    lambda tensor: tensor.transpose(-1, -2).transpose(-2, -3).flip(-1).flip(-3),
    lambda tensor: tensor.transpose(-1, -2).transpose(-2, -3).flip(-2).flip(-3),
    lambda tensor: tensor.transpose(-1, -2)
    .transpose(-2, -3)
    .flip(-1)
    .flip(-2)
    .flip(-3),
]
TRANSFORMATIONS_2D = TRANSFORMATIONS_3D[:8]

# def flip_and_rotate(
#     batch:tuple[torch.Tensor,torch.Tensor,torch.Tensor],
#     sym_id:int|None=None
# ) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
#     """
#     Applies a random or specified flip and/or rotation transformation to a batch of 2D or 3D tensors.
#     This function transforms the input, target, and residual tensors by flipping, rotating, and
#     transposing them in a consistent manner.

#     Args:
#         batch (tuple[torch.Tensor, torch.Tensor, torch.Tensor]): A tuple containing the input, target,
#             and residual tensors to be transformed.
#         sym_id (int or None, optional): The transformation identifier. If None, a random transformation
#             is chosen. For 2D tensors, sym_id ranges from 0 to 7; for 3D tensors, it ranges from 0 to 47.

#     Returns:
#         tuple[torch.Tensor, torch.Tensor, torch.Tensor]: A tuple containing the transformed input,
#             target, and residual tensors after applying the flip and/or rotation.

#     Raises:
#         AssertionError: If the sym_id is out of the valid range for the tensor dimensions.
#     """
#     input, target, residual = batch

#     # Determine if 2D (4D) or 3D (5D)
#     is_2d = (input.ndim == 4)
#     number_of_transforms = 8 if is_2d else len(TRANSFORMATIONS)

#     if sym_id is None:
#         # Randomly choose one of the transformations
#         sym_id = random.randint(0, number_of_transforms - 1)

#     # Shortcut for no transformation
#     if sym_id == 0:
#         return batch

#     assert 0 <= sym_id < number_of_transforms
#     transformation = TRANSFORMATIONS[sym_id]

#     input = transformation(input)
#     target = transformation(target)
#     residual = transformation(residual)

#     return input, target, residual


def downscale_tricubic_rescale(vol: np.ndarray, factor: int = 4) -> np.ndarray:
    """
    Downscale a 3D volume by `factor` using tricubic interpolation + anti-aliasing.
    """
    low = rescale(
        vol,
        scale=1.0 / factor,
        order=3,  # cubic
        mode="reflect",
        anti_aliasing=True,
        preserve_range=True,
        channel_axis=None,  # ensures (D,H,W) or (C,D,H,W) handled correctly if needed
    )
    return low.astype(vol.dtype, copy=False)


def upscale_tricubic_rescale(vol: np.ndarray, factor: int = 4) -> np.ndarray:
    """
    Upscale a 3D volume by `factor` using tricubic interpolation.
    """
    up = rescale(
        vol,
        scale=factor,
        order=3,  # cubic
        mode="reflect",
        anti_aliasing=False,  # no AA on upscaling
        preserve_range=True,
        channel_axis=None,
    )
    return up.astype(vol.dtype, copy=False)


def read_mat(path: Path):
    DEEPROCK_HDF5_KEY = "temp"
    try:
        data_dict = hdf5storage.loadmat(str(path))
    except Exception as err:
        raise IOError(f"Error reading 3D file '{path}':\n{err}")
    if DEEPROCK_HDF5_KEY not in data_dict:
        keys_found = ",".join(data_dict.keys())
        raise Exception(
            f"expected key {DEEPROCK_HDF5_KEY} not found in '{path}'.\nCheck the following keys: {keys_found}"
        )

    return data_dict[DEEPROCK_HDF5_KEY]


class Deeprock3D(Dataset):
    def __init__(
        self,
        deeprock: Path,
        scale: int = 4,
        channel_first: bool = True,
        partition: str = "train",
        augment: bool = False,
    ):
        self.deeprock = Path(deeprock)
        self.scale = int(scale)
        self.channel_first = channel_first
        categories = ["sandstone", "carbonate", "coal", "sand"]
        self.augment = augment

        hr_items: list[Path] = []
        for cat in categories:
            hr_dir = self.deeprock / f"{cat}3D" / f"{cat}3D_{partition}_HR"
            hr_items.extend(sorted(hr_dir.glob("*.mat")))
        self.hr_items = hr_items

        if len(self.hr_items) == 0:
            raise FileNotFoundError(
                f"No .mat files found under {self.deeprock}/*3D/*3D_{partition}_HR"
            )

    def _hr_to_lr_path(self, hr_path: Path) -> Path:
        """
        Map .../<cat>3D/<cat>3D_train_HR/<file>.mat  -->
            .../<cat>3D/<cat>3D_train_TRI_unknown_X{scale}/<file>.mat
        """
        rel = hr_path.relative_to(self.deeprock)
        parts = list(rel.parts)
        # parts[-2] expected: "<cat>3D_train_HR"
        parent_name = parts[-2]
        if not parent_name.endswith("_HR"):
            raise ValueError(f"Unexpected parent '{parent_name}' for {hr_path}")
        parts[-2] = parent_name.replace("_HR", f"_LR_default_X{self.scale}").replace(
            ".mat", f"x{self.scale}.mat"
        )
        parts[-1] = parts[-1].replace(".mat", f"x{self.scale}.mat")
        return self.deeprock.joinpath(*parts)

    def __len__(self) -> int:
        return len(self.hr_items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        hr_path = self.hr_items[idx]

        lr_path = self._hr_to_lr_path(hr_path)

        # if not lr_path.exists():
        #     raise FileNotFoundError(f"LR file missing for {hr_path.name}: {lr_path}")

        hr = transform_scale(read_mat(hr_path))
        lr_orig = transform_scale(read_mat(lr_path))
        # lr_orig = downscale_tricubic_rescale(lr_orig, factor=self.scale)
        lr = upscale_tricubic_rescale(lr_orig, factor=self.scale)

        # lr = transform_scale(read_mat(lr_path))

        # Optional: enforce channel-first tensors
        # If (D,H,W), add channel dim; if already (C,D,H,W), leave it.
        if hr.ndim == 3:
            hr = hr[None, ...]  # (1,D,H,W)
        if lr.ndim == 3:
            lr = lr[None, ...]
        if not self.channel_first and hr.ndim == 4:
            # Convert to (D,H,W,C)
            hr = np.moveaxis(hr, 0, -1)
            lr = np.moveaxis(lr, 0, -1)

        hr_t = torch.from_numpy(hr.copy())  # ensure contiguous
        lr_t = torch.from_numpy(lr.copy())

        if self.augment:
            transformation = TRANSFORMATIONS_3D[
                np.random.randint(0, len(TRANSFORMATIONS_3D))
            ]
            hr_t = transformation(hr_t)
            lr_t = transformation(lr_t)

        assert (
            lr_t.shape == hr_t.shape
        ), f"LR shape {lr_t.shape} != HR shape {hr_t.shape} for {hr_path.name} - {lr_path.name}, original LR shape {lr_orig.shape}. scale={self.scale}"
        assert (
            lr_t.max() < 1.01
        ), f"Low resolution {lr_path} gives range {lr_t.min()}-{lr_t.max()}"
        assert (
            lr_t.min() > -1.01
        ), f"Low resolution {lr_path} gives range {lr_t.min()}-{lr_t.max()}"
        assert (
            hr_t.max() < 1.01
        ), f"High resolution {hr_path} gives range {hr_t.min()}-{hr_t.max()}"
        assert (
            hr_t.min() > -1.01
        ), f"High resolution {hr_path} gives range {hr_t.min()}-{hr_t.max()}"

        return lr_t, hr_t


class Deeprock2D(Dataset):
    def __init__(
        self,
        deeprock: Path,
        scale: int = 4,
        channel_first: bool = True,
        partition: str = "train",
        augment: bool = False,
    ):
        self.deeprock = Path(deeprock)
        self.scale = int(scale)
        self.channel_first = channel_first
        categories = ["sandstone", "carbonate", "coal", "sand"]
        self.augment = augment

        hr_items: list[Path] = []
        for cat in categories:
            hr_dir = self.deeprock / f"{cat}2D" / f"{cat}2D_{partition}_HR"
            hr_items.extend(sorted(hr_dir.glob("*.png")))
        self.hr_items = hr_items

        if len(self.hr_items) == 0:
            raise FileNotFoundError(
                f"No .png files found under {self.deeprock}/*2D/*2D_{partition}_HR"
            )

    def _hr_to_lr_path(self, hr_path: Path) -> Path:
        """
        Map .../<cat>2D/<cat>2D_train_HR/<file>.png  -->
            .../<cat>2D/<cat>2D_train_BI_unknown_X{scale}/<file>.png
        """
        rel = hr_path.relative_to(self.deeprock)
        parts = list(rel.parts)
        # parts[-2] expected: "<cat>2D_train_HR"
        parent_name = parts[-2]
        if not parent_name.endswith("_HR"):
            raise ValueError(f"Unexpected parent '{parent_name}' for {hr_path}")
        parts[-2] = parent_name.replace("_HR", f"_BI_unknown_X{self.scale}")
        return self.deeprock.joinpath(*parts)

    def __len__(self) -> int:
        return len(self.hr_items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        hr_path = self.hr_items[idx]
        lr_path = self._hr_to_lr_path(hr_path)

        if not lr_path.exists():
            raise FileNotFoundError(f"LR file missing for {hr_path.name}: {lr_path}")

        hr_t = read_image_as_tensor(hr_path)
        lr_t = read_image_as_tensor(lr_path)

        assert hr_t.shape[0] == 1

        if self.augment:
            transformation = TRANSFORMATIONS_2D[
                np.random.randint(0, len(TRANSFORMATIONS_2D))
            ]
            hr_t = transformation(hr_t)
            lr_t = transformation(lr_t)

        return lr_t, hr_t


def build_datasets3D(deeprock: Path, scale: int = 4, train_augment: bool = True):
    training_dataset = Deeprock3D(
        deeprock=deeprock, scale=scale, partition="train", augment=train_augment
    )
    validation_dataset = Deeprock3D(
        deeprock=deeprock, scale=scale, partition="valid", augment=False
    )
    return training_dataset, validation_dataset


def build_datasets2D(deeprock: Path, scale: int = 4, train_augment: bool = True):
    training_dataset = Deeprock2D(
        deeprock=deeprock, scale=scale, partition="train", augment=train_augment
    )
    validation_dataset = Deeprock2D(
        deeprock=deeprock, scale=scale, partition="valid", augment=False
    )
    return training_dataset, validation_dataset



DEFAULT_CROP = {2: 480, 3: 96}


def read_pairs_csv(path: Path) -> list[dict]:
    """Rows of a CSV with columns ``input``, ``target`` and optionally ``partition``. Relative paths
    are taken relative to the CSV."""
    import csv

    path = Path(path)
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if not row.get("input") or not row.get("target"):
            raise ValueError(f"Every row of {path} needs an 'input' and a 'target'")
        for key in ("input", "target"):
            row[key] = path.parent / row[key]
        row["partition"] = (row.get("partition") or "train").strip()
    return rows


class PairedVolumeDataset(Dataset):
    """Random crops of paired input and target volumes held in ``.npy`` files.

    Each input must already be on the grid of its target (e.g. interpolated) and both scaled to
    [-1, 1]; values outside are clipped. 3D crops are cubes; 2D crops are squares from slices across
    the first axis. With ``fixed`` the crop of each index is the same every epoch, as for validation.
    """

    def __init__(
        self,
        pairs: list[tuple[Path, Path]],
        dim: int = 3,
        crop: int = 0,
        length: int = 1000,
        augment: bool = False,
        fixed: bool = False,
        seed: int = 0,
    ):
        if not pairs:
            raise ValueError("No volume pairs given")
        self.dim = int(dim)
        self.crop = int(crop) or DEFAULT_CROP[self.dim]
        self.length = int(length)
        self.augment = augment
        self.fixed = fixed
        self.seed = seed

        self.pairs = []
        extent = self.crop if self.dim == 3 else 1
        for input_path, target_path in pairs:
            x = np.load(input_path, mmap_mode="r")
            y = np.load(target_path, mmap_mode="r")
            if x.shape != y.shape or x.ndim != 3:
                raise ValueError(
                    f"{input_path} {x.shape} and {target_path} {y.shape} must be equal 3D shapes"
                )
            if x.shape[0] < extent or min(x.shape[1:]) < self.crop:
                raise ValueError(f"A crop of {self.crop} does not fit in {input_path} {x.shape}")
            self.pairs.append((x, y))

    def __len__(self) -> int:
        return self.length

    @staticmethod
    def _tensor(array: np.ndarray) -> torch.Tensor:
        clipped = np.clip(np.asarray(array, dtype=np.float32), -1.0, 1.0)
        return torch.from_numpy(clipped[None].copy())

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(self.seed + idx) if self.fixed else np.random.default_rng()
        x, y = self.pairs[rng.integers(len(self.pairs))]
        extent = self.crop if self.dim == 3 else 1
        i = rng.integers(0, x.shape[0] - extent + 1)
        j = rng.integers(0, x.shape[1] - self.crop + 1)
        k = rng.integers(0, x.shape[2] - self.crop + 1)
        first = slice(i, i + self.crop) if self.dim == 3 else i
        window = (first, slice(j, j + self.crop), slice(k, k + self.crop))
        x_t, y_t = self._tensor(x[window]), self._tensor(y[window])

        if self.augment:
            transforms = TRANSFORMATIONS_3D if self.dim == 3 else TRANSFORMATIONS_2D
            transformation = transforms[rng.integers(len(transforms))]
            x_t, y_t = transformation(x_t), transformation(y_t)

        return x_t, y_t


def build_datasets_pairs(
    pairs: Path,
    dim: int = 3,
    crop: int = 0,
    samples_per_epoch: int = 1000,
    validation_samples: int = 64,
    train_augment: bool = True,
):
    """Training and validation datasets from the ``train`` and ``valid`` rows of a pairs CSV."""
    rows = read_pairs_csv(pairs)
    by_partition = {
        name: [(row["input"], row["target"]) for row in rows if row["partition"] == name]
        for name in ("train", "valid")
    }
    training_dataset = PairedVolumeDataset(
        by_partition["train"], dim=dim, crop=crop, length=samples_per_epoch, augment=train_augment
    )
    validation_dataset = None
    if by_partition["valid"]:
        validation_dataset = PairedVolumeDataset(
            by_partition["valid"], dim=dim, crop=crop, length=validation_samples, fixed=True
        )
    return training_dataset, validation_dataset
