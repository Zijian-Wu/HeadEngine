from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PathConfig:
    data_dir: str = "data_pool"
    src_dir: Optional[str] = None
    fast_view_dir: Optional[str] = None
    export_dir: Optional[str] = None
    track_dir: Optional[str] = None
    mark_dir: Optional[str] = None


@dataclass
class WeightConfig:
    spherehead_pkl: str = "weight_zoo/spherehead/spherehead-ckpt-025000.pkl"
    vggt_dir: str = "weight_zoo/vggt"


@dataclass
class RuntimeConfig:
    gpu_per_node: int = 8
    id_per_gpu: int = 1
    matte_bs: int = 78


@dataclass
class SphereHeadConfig:
    angle1: float = 35.0
    angle2: float = 45.0
    pitch_offset: float = 0.0
    truncation_psi: float = 0.7
    truncation_cutoff: int = 14
    fov_deg: float = 18.837
    pose_cond: float = 90.0
    reload_modules: bool = True


@dataclass
class LivePortraitConfig:
    driving: Optional[str] = "assets/driving.mp4"
    """Path to a LivePortrait driving .pkl template or .mp4 video."""


@dataclass
class PipelineConfig:
    paths: PathConfig = field(default_factory=PathConfig)
    weights: WeightConfig = field(default_factory=WeightConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    spherehead: SphereHeadConfig = field(default_factory=SphereHeadConfig)
    liveportrait: LivePortraitConfig = field(default_factory=LivePortraitConfig)


def get_default_config() -> PipelineConfig:
    return PipelineConfig()


def validate_runtime_args(args, cfg: PipelineConfig):
    if args.local_rank >= cfg.runtime.gpu_per_node:
        raise ValueError(
            f"local_rank must be smaller than runtime.gpu_per_node "
            f"({cfg.runtime.gpu_per_node}), got {args.local_rank}"
        )
