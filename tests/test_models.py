import inspect
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from supercat import models


@pytest.fixture
def diffusion_factory(monkeypatch):
    factory = Mock()
    monkeypatch.setattr(models, "create_diffusion", factory)
    return factory


@pytest.mark.parametrize("sampling_steps", [None, 10, 100])
def test_prediction_model_configures_sampling_steps(diffusion_factory, sampling_steps):
    model = nn.Identity()
    if sampling_steps is None:
        prediction = models.DiffusionPredictionModel(model)
        expected_steps = "250"
    else:
        prediction = models.DiffusionPredictionModel(model, sampling_steps)
        expected_steps = str(sampling_steps)

    diffusion_factory.assert_called_once_with(expected_steps)
    assert prediction.diffusion is diffusion_factory.return_value
    assert prediction.diffusion_model is model


@pytest.mark.parametrize("shape", [(2, 1, 8, 10), (2, 1, 4, 6, 8)])
def test_forward_passes_conditioning_and_returns_samples(diffusion_factory, shape):
    model = nn.Identity()
    prediction = models.DiffusionPredictionModel(model)
    inputs = torch.zeros(shape)
    original = inputs.clone()
    samples = torch.full(shape, 0.5)
    sampler = diffusion_factory.return_value.p_sample_loop
    sampler.return_value = samples

    result = prediction(inputs)

    assert result is samples
    sampler.assert_called_once()
    args, kwargs = sampler.call_args
    forward, noise_shape, noise = args
    assert forward == model.forward
    assert noise_shape == inputs.shape
    assert noise.shape == inputs.shape
    assert noise.device == inputs.device
    assert torch.isfinite(noise).all()
    assert noise.data_ptr() != inputs.data_ptr()
    assert kwargs["model_kwargs"]["conditioned"] is inputs
    assert kwargs["clip_denoised"] is True
    assert kwargs["progress"] is True
    assert kwargs["device"] == inputs.device
    torch.testing.assert_close(inputs, original)


def test_forward_noise_is_seeded_and_changes_between_calls(diffusion_factory):
    prediction = models.DiffusionPredictionModel(nn.Identity())
    inputs = torch.zeros(1, 1, 8, 8)
    sampler = diffusion_factory.return_value.p_sample_loop
    sampler.side_effect = lambda forward, shape, noise, **kwargs: noise

    # Keep this test's seed changes isolated from other tests.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        first = prediction(inputs)
        second = prediction(inputs)
        torch.manual_seed(42)
        repeated = prediction(inputs)

    torch.testing.assert_close(first, repeated, rtol=0, atol=0)
    assert not torch.equal(first, second)


def test_prediction_model_propagates_eval_and_dtype_to_wrapped_model(diffusion_factory):
    model = nn.Conv2d(1, 2, kernel_size=1)
    prediction = models.DiffusionPredictionModel(model)

    assert list(prediction.parameters()) == list(model.parameters())
    prediction.eval()
    assert not model.training
    prediction.train()
    assert model.training
    prediction.to(dtype=torch.float64)
    assert model.weight.dtype == torch.float64


def test_forward_reports_each_timestep_and_returns_the_last_sample(diffusion_factory):
    model = nn.Identity()
    prediction = models.DiffusionPredictionModel(model)
    inputs = torch.zeros(1, 1, 4, 4)
    steps = [torch.full(inputs.shape, value) for value in (0.25, 0.5, 0.75)]
    progressive = diffusion_factory.return_value.p_sample_loop_progressive
    progressive.return_value = iter([dict(sample=step) for step in steps])
    seen = []
    prediction.timestep_callback = lambda index, samples: seen.append((index, samples))

    result = prediction(inputs)

    assert result is steps[-1]
    assert [index for index, _ in seen] == [0, 1, 2]
    assert [samples for _, samples in seen] == steps
    diffusion_factory.return_value.p_sample_loop.assert_not_called()
    args, kwargs = progressive.call_args
    forward, noise_shape, noise = args
    assert forward == model.forward
    assert noise_shape == inputs.shape
    assert noise.shape == inputs.shape
    assert kwargs["model_kwargs"]["conditioned"] is inputs
    assert kwargs["clip_denoised"] is True
    assert kwargs["device"] == inputs.device


def test_forward_without_callback_keeps_the_single_shot_sampler(diffusion_factory):
    prediction = models.DiffusionPredictionModel(nn.Identity())
    assert prediction.timestep_callback is None
    prediction(torch.zeros(1, 1, 4, 4))
    diffusion_factory.return_value.p_sample_loop.assert_called_once()
    diffusion_factory.return_value.p_sample_loop_progressive.assert_not_called()


def test_forward_returns_the_noise_when_no_timesteps_are_produced(diffusion_factory):
    prediction = models.DiffusionPredictionModel(
        nn.Identity(), timestep_callback=Mock()
    )
    inputs = torch.zeros(1, 1, 4, 4)
    diffusion_factory.return_value.p_sample_loop_progressive.return_value = iter([])

    result = prediction(inputs)

    assert result.shape == inputs.shape
    prediction.timestep_callback.assert_not_called()


def test_forward_reports_each_estimate(diffusion_factory):
    prediction = models.DiffusionPredictionModel(nn.Identity())
    inputs = torch.zeros(1, 1, 4, 4)
    steps = [torch.full(inputs.shape, value) for value in (0.25, 0.5)]
    estimates = [torch.full(inputs.shape, value) for value in (0.9, 0.8)]
    progressive = diffusion_factory.return_value.p_sample_loop_progressive
    progressive.return_value = iter(
        [dict(sample=step, pred_xstart=estimate) for step, estimate in zip(steps, estimates)]
    )
    seen = []
    prediction.estimate_callback = lambda index, estimate: seen.append((index, estimate))

    result = prediction(inputs)

    assert result is steps[-1]
    assert seen == [(0, estimates[0]), (1, estimates[1])]
    diffusion_factory.return_value.p_sample_loop.assert_not_called()


def test_forward_reports_samples_and_estimates_together(diffusion_factory):
    sample_callback, estimate_callback = Mock(), Mock()
    prediction = models.DiffusionPredictionModel(
        nn.Identity(), timestep_callback=sample_callback, estimate_callback=estimate_callback
    )
    step, estimate = torch.zeros(1, 1, 2, 2), torch.ones(1, 1, 2, 2)
    diffusion_factory.return_value.p_sample_loop_progressive.return_value = iter(
        [dict(sample=step, pred_xstart=estimate)]
    )
    prediction(torch.zeros(1, 1, 2, 2))
    sample_callback.assert_called_once_with(0, step)
    estimate_callback.assert_called_once_with(0, estimate)


class _FlipModel(nn.Module):
    def forward(self, x, timestep=None, *, conditioned=None, flip_average=False, **kwargs):
        return x


def test_forward_omits_flip_average_by_default(diffusion_factory):
    prediction = models.DiffusionPredictionModel(_FlipModel())
    prediction(torch.zeros(1, 1, 4, 4))
    kwargs = diffusion_factory.return_value.p_sample_loop.call_args.kwargs
    assert "flip_average" not in kwargs["model_kwargs"]


@pytest.mark.parametrize("flip_average", ["all", "random", models.FlipAverage.ALL])
def test_forward_passes_flip_average_at_every_step(diffusion_factory, flip_average):
    prediction = models.DiffusionPredictionModel(_FlipModel(), flip_average=flip_average)
    prediction(torch.zeros(1, 1, 4, 4))
    kwargs = diffusion_factory.return_value.p_sample_loop.call_args.kwargs
    assert kwargs["model_kwargs"]["flip_average"] == models.FlipAverage(flip_average).value


def test_flip_average_rejects_unknown_values(diffusion_factory):
    with pytest.raises(ValueError, match="flip_average must be"):
        models.DiffusionPredictionModel(_FlipModel(), flip_average="sometimes")


def test_flip_average_rejects_models_without_it(diffusion_factory):
    with pytest.raises(ValueError, match="Identity does not"):
        models.DiffusionPredictionModel(nn.Identity(), flip_average="all")
    # The default works with any model.
    models.DiffusionPredictionModel(nn.Identity())


def test_supports_flip_average():
    from widit import Unet, WiDiT

    assert models.supports_flip_average(_FlipModel())
    assert not models.supports_flip_average(nn.Identity())
    assert "flip_average" in inspect.signature(WiDiT.forward).parameters
    assert not models.supports_flip_average(Unet(spatial_dim=2, in_channels=1, filters=4, kernel_size=3, layers=2))


@pytest.mark.parametrize("progressive", [False, True])
@pytest.mark.parametrize("eta", [0.0, 1.0])
def test_ddim_sampler_uses_ddim_loop_with_eta(diffusion_factory, progressive, eta):
    shape = (1, 1, 4, 4)
    samples = torch.full(shape, 0.25)
    diffusion = diffusion_factory.return_value
    if progressive:
        diffusion.ddim_sample_loop_progressive.return_value = iter([{"sample": samples, "pred_xstart": samples}])
    else:
        diffusion.ddim_sample_loop.return_value = samples
    callback = Mock() if progressive else None
    prediction = models.DiffusionPredictionModel(
        nn.Identity(), 10, sampler="ddim", ddim_eta=eta, timestep_callback=callback
    )

    result = prediction(torch.zeros(shape))

    loop = diffusion.ddim_sample_loop_progressive if progressive else diffusion.ddim_sample_loop
    loop.assert_called_once()
    assert loop.call_args.kwargs["eta"] == eta
    diffusion.p_sample_loop.assert_not_called()
    diffusion.p_sample_loop_progressive.assert_not_called()
    assert torch.equal(result, samples)


def test_ddpm_sampler_passes_no_eta(diffusion_factory):
    diffusion = diffusion_factory.return_value
    diffusion.p_sample_loop.return_value = torch.zeros(1, 1, 4, 4)
    models.DiffusionPredictionModel(nn.Identity(), ddim_eta=0.7)(torch.zeros(1, 1, 4, 4))
    assert "eta" not in diffusion.p_sample_loop.call_args.kwargs
    diffusion.ddim_sample_loop.assert_not_called()


@pytest.mark.parametrize("kwargs", [dict(sampler="euler"), dict(ddim_eta=-0.1), dict(ddim_eta=1.5)])
def test_invalid_sampler_options_raise(diffusion_factory, kwargs):
    with pytest.raises(ValueError):
        models.DiffusionPredictionModel(nn.Identity(), **kwargs)
