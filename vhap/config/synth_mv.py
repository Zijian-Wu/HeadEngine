# 
# Toyota Motor Europe NV/SA and its affiliated companies retain all intellectual 
# property and proprietary rights in and to this software and related documentation. 
# Any commercial use, reproduction, disclosure or distribution of this software and 
# related documentation without an express license agreement from Toyota Motor Europe NV/SA 
# is strictly prohibited.
#


from typing import Optional, Literal
from dataclasses import dataclass
from pathlib import Path
import tyro

from vhap.config.base import (
    DataConfig, BaseTrackingConfig,
    ExperimentConfig, LogConfig, ModelConfig
)
from vhap.config.nersemble import NersembleLossWeightConfig, NersemblePipelineConfig
from vhap.util.log import get_logger
logger = get_logger(__name__)


@dataclass()
class SynthMVDataConfig(DataConfig):
    root_folder: Path = Path('data_pool/export')
    sequence: str = '000000'
    _target: str = "vhap.data.synth_mv_dataset.SynthMVDataset"
    calibrated: bool = True
    image_size_during_calibration: Optional[tuple[int, int]] = (512, 512)
    """(height, width). Will be use to convert principle points when the image size is not included in the camera parameters."""
    background_color: Optional[Literal['white', 'black']] = None
    landmark_source: Optional[Literal["face-alignment", 'star']] = "star"
    landmark_detector_njobs: int = 8
    """The number of jobs for landmark detection. Set to 1 to use the main process."""

@dataclass()
class SynthMVLossWeightConfig(NersembleLossWeightConfig):
    pass

@dataclass()
class SynthMVExperimentConfig(ExperimentConfig):
    reuse_landmarks: bool = False
    flame_init_at_origin: bool = False
    """initialize flame at origin, otherwise initialize flame at (0, 0, -1)"""

@dataclass()
class SynthMVLogConfig(LogConfig):
    max_num_views: int = 9
    """The maximum number of views for log"""

@dataclass()
class SynthMVModelConfig(ModelConfig):
    pass

@dataclass()
class SynthMVTrackingConfig(BaseTrackingConfig):
    data: SynthMVDataConfig
    w: SynthMVLossWeightConfig
    exp: SynthMVExperimentConfig
    log: SynthMVLogConfig
    model: SynthMVModelConfig
    pipeline: NersemblePipelineConfig


if __name__ == "__main__":
    config = tyro.cli(SynthMVTrackingConfig)
    print(tyro.to_yaml(config))
