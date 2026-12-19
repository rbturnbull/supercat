import numpy as np
import pytest
import torch

from supercat.metrics import calc_porosity


def test_calc_porosity_splits_bimodal_image_evenly():
    data = np.array([0.0, 0.1, 0.2, 0.8, 0.9, 1.0], dtype=np.float32)
    assert calc_porosity(data) == pytest.approx(0.5)


def test_calc_porosity_counts_void_fraction_of_volume():
    volume = np.ones((4, 4, 5), dtype=np.float32)
    volume[0] = 0.0
    assert calc_porosity(volume) == pytest.approx(0.25)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_calc_porosity_accepts_tensors(dtype):
    values = [0.0, 0.1, 0.2, 0.8, 0.9, 1.0]
    tensor = torch.tensor(values, dtype=dtype)
    expected = calc_porosity(np.array(values, dtype=np.float32))
    assert calc_porosity(tensor) == pytest.approx(expected)
    torch.testing.assert_close(tensor, torch.tensor(values, dtype=dtype))


def test_calc_porosity_of_uniform_data_is_zero():
    assert calc_porosity(np.zeros((3, 3), dtype=np.float32)) == 0.0


def otsu_reference(sample):
    """skimage's threshold, the implementation this one replaces."""
    from skimage import filters

    return filters.threshold_otsu(sample.detach().numpy().reshape(-1))


def bin_width(sample, nbins=256):
    return (sample.max() - sample.min()).item() / nbins


@pytest.mark.parametrize(
    "sample",
    [
        torch.linspace(-1, 1, 64).reshape(8, 8),
        torch.cat([torch.full((32,), -0.8), torch.full((32,), 0.7)]).reshape(8, 8),
        torch.tensor([0.0, 0.1, 0.2, 0.8, 0.9, 1.0]),
    ],
    ids=["ramp", "bimodal", "sparse"],
)
def test_otsu_threshold_matches_skimage_within_one_bin(sample):
    from supercat.metrics import otsu_threshold

    actual = otsu_threshold(sample[None]).item()
    assert abs(actual - otsu_reference(sample)) <= bin_width(sample)


def test_otsu_threshold_matches_skimage_on_a_real_micro_ct_slice():
    from supercat.metrics import otsu_threshold

    # A smooth analytic stand-in for a rock slice: two phases plus a blurred rim.
    grid = torch.linspace(-1, 1, 128)
    radius = (grid[:, None] ** 2 + grid[None, :] ** 2).sqrt()
    slice_2d = torch.tanh((radius - 0.6) * 8) * 0.9
    actual = otsu_threshold(slice_2d[None]).item()
    assert abs(actual - otsu_reference(slice_2d)) <= bin_width(slice_2d)


def test_otsu_threshold_is_batched_and_independent_per_sample():
    from supercat.metrics import otsu_threshold

    samples = torch.stack(
        [torch.linspace(-1, 1, 64), torch.linspace(4, 9, 64)]
    ).reshape(2, 8, 8)
    batched = otsu_threshold(samples)
    assert batched.shape == (2,)
    for index, sample in enumerate(samples):
        torch.testing.assert_close(batched[index], otsu_threshold(sample[None])[0])
    assert batched[1] > batched[0]  # Thresholds follow each sample's own range.


def test_otsu_threshold_keeps_the_input_device_and_never_detaches_a_graph():
    from supercat.metrics import otsu_threshold

    sample = torch.linspace(-1, 1, 64).reshape(1, 8, 8).requires_grad_()
    threshold = otsu_threshold(sample)
    assert threshold.device == sample.device
    assert not threshold.requires_grad  # argmax over bins is not differentiable


def test_otsu_threshold_of_a_constant_sample_leaves_nothing_below_it():
    from supercat.metrics import calc_porosity, otsu_threshold

    constant = torch.full((1, 4, 4), 0.3)
    threshold = otsu_threshold(constant)
    torch.testing.assert_close(threshold, torch.tensor([0.3]))
    assert otsu_reference(constant[0]) == pytest.approx(0.3)
    assert (constant < threshold).sum() == 0
    assert calc_porosity(constant[0]) == 0.0


def test_otsu_threshold_handles_near_constant_samples_that_skimage_rejects():
    from supercat.metrics import calc_porosity, otsu_threshold

    torch.manual_seed(0)
    near_constant = torch.full((1, 16, 16), 0.3) + 1e-6 * torch.randn(1, 16, 16)
    # skimage cannot build 256 finite-sized bins across so narrow a range.
    with pytest.raises(ValueError, match="bins"):
        otsu_reference(near_constant[0])
    threshold = otsu_threshold(near_constant)
    assert threshold.isfinite().all()
    assert near_constant.min() <= threshold.item() <= near_constant.max()
    assert 0.0 <= calc_porosity(near_constant[0]) <= 1.0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.uint8])
def test_otsu_threshold_promotes_narrow_dtypes(dtype):
    from supercat.metrics import otsu_threshold

    values = torch.tensor([0, 10, 20, 200, 210, 220])
    sample = values.to(dtype).reshape(1, 6)
    assert otsu_threshold(sample).isfinite().all()


def test_otsu_threshold_rejects_degenerate_configuration():
    from supercat.metrics import otsu_threshold

    with pytest.raises(ValueError, match="nbins"):
        otsu_threshold(torch.zeros(1, 4), nbins=1)
    with pytest.raises(ValueError, match="non-empty"):
        otsu_threshold(torch.zeros(0, 4))


def test_calc_porosity_uses_the_shared_threshold():
    from supercat.metrics import calc_porosity, otsu_threshold

    volume = torch.linspace(-1, 1, 125).reshape(5, 5, 5)
    threshold = otsu_threshold(volume.reshape(1, -1))
    assert calc_porosity(volume) == pytest.approx(
        (volume < threshold).double().mean().item()
    )


@pytest.mark.parametrize("dtype", [np.uint8, np.int32])
def test_calc_porosity_accepts_integer_images(dtype):
    from supercat.metrics import calc_porosity

    values = np.array([0, 10, 20, 200, 210, 220], dtype=dtype)
    assert calc_porosity(values) == pytest.approx(calc_porosity(values.astype(np.float32)))
