from .data import DataBundle, build_data, task_num_classes
from .diffusion import build_sampler
from .models import build_denoiser, build_phiseg, build_vqgan, unwrap_model, wrap_model
from .training import build_optimizer, build_scheduler


def build_trainer(*args, **kwargs):
    """Import trainer implementations lazily to keep factory imports acyclic."""
    from .trainers import build_trainer as _build_trainer

    return _build_trainer(*args, **kwargs)

__all__ = [
    "DataBundle",
    "build_data",
    "task_num_classes",
    "build_sampler",
    "build_denoiser",
    "build_phiseg",
    "build_vqgan",
    "unwrap_model",
    "wrap_model",
    "build_optimizer",
    "build_scheduler",
    "build_trainer",
]
