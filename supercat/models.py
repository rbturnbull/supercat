from typing import Callable

import torch
import torch.nn as nn

from widitapp.diffusion import create_diffusion


class DiffusionPredictionModel(nn.Module):
    def __init__(
        self,
        diffusion_model: nn.Module,
        num_sampling_steps: int = 250,
        timestep_callback: Callable[[int, torch.Tensor], None] | None = None,
    ):
        """
        Args:
            diffusion_model: The conditioned diffusion model to sample from.
            num_sampling_steps: Number of steps in the reverse diffusion process.
            timestep_callback: Optional function called with the index and the sample
                of each timestep of the reverse diffusion process.
        """
        super().__init__()
        self.diffusion_model = diffusion_model
        self.diffusion = create_diffusion(str(num_sampling_steps))
        self.timestep_callback = timestep_callback

    def forward(self, x):
        device = x.device
        z = torch.randn(x.shape, device=device)
        conditioned = x
        model_kwargs = dict(conditioned=conditioned)
        sampler = (
            self.diffusion.p_sample_loop
            if self.timestep_callback is None
            else self.diffusion.p_sample_loop_progressive
        )
        samples = sampler(
            self.diffusion_model.forward,
            z.shape,
            z,
            clip_denoised=True,
            model_kwargs=model_kwargs,
            progress=True,
            device=device,
        )
        if self.timestep_callback is None:
            return samples

        # The progressive sampler yields each timestep of the reverse diffusion process
        timesteps = samples
        samples = z
        for index, output in enumerate(timesteps):
            samples = output["sample"]
            self.timestep_callback(index, samples)
        return samples
