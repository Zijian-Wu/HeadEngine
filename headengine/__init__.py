from pathlib import Path
import sys


_REPO_ROOT = Path(__file__).resolve().parent.parent
for _path in (
        _REPO_ROOT,
        _REPO_ROOT / "vggt",
        _REPO_ROOT / "vhap",
        _REPO_ROOT / "liveportrait",
        _REPO_ROOT / "spherehead",
):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.append(_path_str)


from .config import PipelineConfig, get_default_config


__all__ = [
    "PipelineConfig",
    "get_default_config",
]
