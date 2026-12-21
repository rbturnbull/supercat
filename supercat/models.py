import inspect
from enum import Enum
from typing import Callable

import torch
import torch.nn as nn

from widitapp.diffusion import create_diffusion


class FlipAverage(str, Enum):
    """WiDiT's ``flip_average`` at each sampling step, against the patch-grid checkerboard."""

    NONE = "none"  # one forward pass per step
    ALL = "all"  # average over every flip combination per step (4x in 2D, 8x in 3D), exact
    RANDOM = "random"  # one random flip combination per step, no extra cost


class Sampler(str, Enum):
    """The reverse process used to draw a sample."""

    DDPM = "ddpm"  # ancestral sampling with the model's learned variance
    DDIM = "ddim"  # DDIM: deterministic when ddim_eta is 0, ancestral-like as it approaches 1


def supports_flip_average(model: nn.Module) -> bool:
    """Whether the model's forward accepts ``flip_average`` (WiDiT does; U-Net does not)."""
    return "flip_average" in inspect.signature(model.forward).parameters


class DiffusionPredictionModel(nn.Module):
    def __init__(
        self,
        diffusion_model: nn.Module,
        num_sampling_steps: int = 250,
        timestep_callback: Callable[[int, torch.Tensor], None] | None = None,
        flip_average: FlipAverage | str = FlipAverage.NONE,
        estimate_callback: Callable[[int, torch.Tensor], None] | None = None,
        sampler: Sampler | str = Sampler.DDPM,
        ddim_eta: float = 0.0,
    ):
        """
        Args:
            diffusion_model: The conditioned diffusion model to sample from.
            num_sampling_steps: Number of steps in the reverse diffusion process.
            timestep_callback: Optional function called with the index and the sample
                of each timestep of the reverse diffusion process.
            flip_average: Flip averaging of the model's prediction at every sampling step
                (WiDiT models only). See ``FlipAverage``.
            estimate_callback: Optional function called with the index and the model's estimate
                of the final image (x0) at each timestep of the reverse diffusion process.
            sampler: Whether to sample with DDPM or DDIM. Both use ``num_sampling_steps``
                evenly respaced timesteps.
            ddim_eta: The DDIM noise level, from 0 (deterministic) to 1. Used only with DDIM.
        """
        super().__init__()
        self.diffusion_model = diffusion_model
        self.diffusion = create_diffusion(str(num_sampling_steps))
        self.timestep_callback = timestep_callback
        self.estimate_callback = estimate_callback
        try:
            self.flip_average = FlipAverage(flip_average)
        except ValueError as error:
            raise ValueError("flip_average must be 'none', 'all' or 'random'") from error
        try:
            self.sampler = Sampler(sampler)
        except ValueError as error:
            raise ValueError("sampler must be 'ddpm' or 'ddim'") from error
        if not 0.0 <= ddim_eta <= 1.0:
            raise ValueError("ddim_eta must be between 0 and 1")
        self.ddim_eta = ddim_eta
        if self.flip_average != FlipAverage.NONE and not supports_flip_average(diffusion_model):
            raise ValueError(
                f"flip_average={self.flip_average.value!r} needs a model whose forward accepts "
                f"flip_average, such as WiDiT; {type(diffusion_model).__name__} does not"
            )

    def forward(self, x):
        device = x.device
        z = torch.randn(x.shape, device=device)
        conditioned = x
        model_kwargs = dict(conditioned=conditioned)
        if self.flip_average != FlipAverage.NONE:
            # Passed to the model at every step of the reverse diffusion process.
            model_kwargs["flip_average"] = self.flip_average.value
        progressive = self.timestep_callback is not None or self.estimate_callback is not None
        sampler_kwargs = {}
        if self.sampler == Sampler.DDIM:
            sampler = (
                self.diffusion.ddim_sample_loop_progressive
                if progressive
                else self.diffusion.ddim_sample_loop
            )
            sampler_kwargs["eta"] = self.ddim_eta
        else:
            sampler = (
                self.diffusion.p_sample_loop_progressive
                if progressive
                else self.diffusion.p_sample_loop
            )
        samples = sampler(
            self.diffusion_model.forward,
            z.shape,
            z,
            clip_denoised=True,
            model_kwargs=model_kwargs,
            progress=True,
            device=device,
            **sampler_kwargs,
        )
        if not progressive:
            return samples

        # The progressive sampler yields each timestep of the reverse diffusion process,
        # with the sample and the model's estimate of the final image ("pred_xstart").
        timesteps = samples
        samples = z
        for index, output in enumerate(timesteps):
            samples = output["sample"]
            if self.timestep_callback is not None:
                self.timestep_callback(index, samples)
            if self.estimate_callback is not None:
                self.estimate_callback(index, output["pred_xstart"])
        return samples
