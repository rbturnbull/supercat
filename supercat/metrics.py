import numpy as np
import torch


def otsu_threshold(data: torch.Tensor, nbins: int = 256) -> torch.Tensor:
    """Batched Otsu threshold, one per sample, on the input's own device.

    ``data`` is (N, ...); the remaining dimensions are flattened per sample.
    Matches skimage.filters.threshold_otsu to within one histogram bin, but
    keeps the work on device, so training never synchronises to the CPU.

    The threshold comes from an argmax over histogram bins and is therefore not
    differentiable; the result is detached. Constant samples return their own
    value, leaving nothing below them, where skimage rejects the histogram.
    """
    if nbins < 2:
        raise ValueError("nbins must be at least 2")
    flat = data.detach().flatten(1)
    if flat.numel() == 0:
        raise ValueError("data must be non-empty")
    if not flat.is_floating_point():
        flat = flat.float()
    low = flat.min(1, keepdim=True).values
    width = flat.max(1, keepdim=True).values - low
    span = width.clamp_min(torch.finfo(flat.dtype).tiny)
    index = ((flat - low) / span * nbins).long().clamp_(0, nbins - 1)
    counts = torch.zeros(flat.shape[0], nbins, dtype=flat.dtype, device=flat.device)
    counts.scatter_add_(1, index, torch.ones_like(flat))
    edges = torch.arange(nbins + 1, dtype=flat.dtype, device=flat.device)
    centers = low + (edges[:-1] + edges[1:]) / 2 / nbins * span

    # Otsu maximises between-class variance across the split between bins.
    below = counts.cumsum(1)
    above = counts.flip(1).cumsum(1).flip(1)
    weighted = counts * centers
    mean_below = weighted.cumsum(1) / below.clamp_min(1)
    mean_above = weighted.flip(1).cumsum(1).flip(1) / above.clamp_min(1)
    variance = (
        below[:, :-1] * above[:, 1:] * (mean_below[:, :-1] - mean_above[:, 1:]) ** 2
    )
    threshold = centers.gather(1, variance.argmax(1, keepdim=True))
    # A constant sample has no split to find; its own value leaves nothing below it.
    return torch.where(width > 0, threshold, low).squeeze(1)


def calc_porosity(data: np.ndarray | torch.Tensor) -> float:
    """Void fraction of one image or volume, thresholded by its own Otsu value."""
    tensor = torch.as_tensor(data)
    if not tensor.is_floating_point():
        tensor = tensor.float()
    threshold = otsu_threshold(tensor.reshape(1, -1))
    return (tensor < threshold).to(torch.float64).mean().item()

