"""Check that Supercat's datasets yield batches WiDiTApp's trainer accepts."""

from unittest.mock import Mock

import pytest
import torch

from supercat.apps import Supercat
from supercat.pretrain import SupercatPretrainImage, SupercatPretrainMovie


# WiDiTApp's training loop accepts only these batch widths; see
# widitapp/training.py "Training dataloader must return (x, target) or
# (x, target, timestep)."
TRAINER_BATCH_ITEMS = {2, 3}


@pytest.mark.parametrize("dim", [2, 3])
def test_deeprock_datasets_match_the_trainer_batch_contract(tmp_path, dim):
    from PIL import Image
    import hdf5storage
    import numpy as np

    scale = 2
    for partition in ("train", "valid"):
        for kind in ("HR", f"BI_unknown_X{scale}" if dim == 2 else f"LR_default_X{scale}"):
            folder = tmp_path / f"sandstone{dim}D" / f"sandstone{dim}D_{partition}_{kind}"
            folder.mkdir(parents=True)
            if dim == 2:
                Image.fromarray(np.arange(64, dtype=np.uint8).reshape(8, 8)).save(
                    folder / "sample.png"
                )
            else:
                size = 4 if kind == "HR" else 4 // scale
                name = "sample.mat" if kind == "HR" else f"samplex{scale}.mat"
                hdf5storage.savemat(
                    str(folder / name),
                    {"temp": np.full((size,) * 3, 127.5, dtype=np.float32)},
                    format="7.3",
                )
    for dataset in Supercat().datasets(dim=dim, deeprock=tmp_path, scale=scale):
        assert len(dataset[0]) in TRAINER_BATCH_ITEMS


@pytest.mark.parametrize("app_class", [SupercatPretrainImage, SupercatPretrainMovie])
def test_pretrain_datasets_match_the_trainer_batch_contract(tmp_path, app_class, monkeypatch):
    from torch.utils.data import TensorDataset
    from supercat import pretrain

    sample = torch.zeros(1, 1, 4, 4)
    for name in ("PretrainImagesDataset", "PretrainMovieDataset"):
        monkeypatch.setattr(
            pretrain, name, Mock(return_value=TensorDataset(sample, sample))
        )
    for dataset in app_class().datasets(training=tmp_path, validation=tmp_path):
        assert len(dataset[0]) in TRAINER_BATCH_ITEMS
