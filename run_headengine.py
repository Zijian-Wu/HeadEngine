from dataclasses import dataclass
from typing import Optional

import tyro

from headengine.config import get_default_config, validate_runtime_args
from headengine.stages import PipelineStage


tyro.extras.set_accent_color("bright_cyan")


@dataclass
class CLIArgs:
    """Arguments for the head generation pipeline."""
    node: int
    """Node index."""
    local_rank: int
    """Local GPU rank."""
    vis_mesh: bool = False
    """Render FLAME mesh overlays to the configured export directory."""
    force_stage: Optional[PipelineStage] = None
    """Force rerun from this stage onward."""
    force_all: bool = False
    """Force rerun every stage."""

    def __post_init__(self):
        if self.local_rank < 0:
            raise ValueError(f"local_rank must be non-negative, got {self.local_rank}")
        if self.force_stage == "vis_mesh" and not self.vis_mesh:
            raise ValueError("--force-stage vis_mesh requires --vis-mesh")


def main():
    args = tyro.cli(CLIArgs)
    cfg = get_default_config()
    validate_runtime_args(args, cfg)

    from headengine.engine import HeadEngine

    head_engine = HeadEngine(cfg)
    head_engine.execute_loop(
        node=args.node,
        local_rank=args.local_rank,
        vis_mesh=args.vis_mesh,
        force_stage=args.force_stage,
        force_all=args.force_all,
    )


if __name__ == "__main__":
    main()
