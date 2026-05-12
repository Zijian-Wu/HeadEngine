import os
import os.path as osp
from pathlib import Path
from typing import Callable, Optional

import torch

from .assets import PipelineAssets
from .config import PipelineConfig
from .runners import PipelineRunners
from .stages import PipelineStage, StageMarkManager


class HeadEngine(PipelineAssets, PipelineRunners):
    def __init__(self, cfg: PipelineConfig, device_id: int = 0):
        self.cfg = cfg
        self.device_id = device_id
        self.device: str = f'cuda:{device_id}'
        self.data_dir = cfg.paths.data_dir
        self.src_dir = cfg.paths.src_dir or osp.join(self.data_dir, "src_img")
        self.fast_view_dir = cfg.paths.fast_view_dir or osp.join(self.data_dir, "fast_view")
        self.export_dir = cfg.paths.export_dir or osp.join(self.data_dir, "export")
        self.track_dir = cfg.paths.track_dir or osp.join(self.data_dir, "vhap_track")
        self.mark_dir = cfg.paths.mark_dir or osp.join(self.data_dir, "done_marks")
        self.matte_bs: int = cfg.runtime.matte_bs
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

        self.matting_engine = None
        self.genhead_engine = None
        self.cam_estimator = None
        self.ani_engine = None
        self.ani_cfg = None
        self.stage_marks = StageMarkManager(self.mark_dir)
        os.makedirs(self.mark_dir, exist_ok=True)

    @staticmethod
    def _id_str(id: int) -> str:
        return f"{id:06d}"

    def _src_img_outputs(self, id: int) -> list[Path]:
        id_str = self._id_str(id)
        src_dir = Path(self.src_dir) / id_str
        return [src_dir / f"{id_str}_{view_idx:02d}.jpg" for view_idx in range(9)] + [
            Path(self.fast_view_dir) / f"{id_str}.jpg"
        ]

    def _check_gen_mv_head_img_outputs(self, id: int) -> bool:
        return all(path.exists() for path in self._src_img_outputs(id))

    def _vggt_cam_outputs(self, id: int) -> list[Path]:
        return [Path(self.export_dir) / self._id_str(id) / "vggt_cam.json"]

    def _check_vggt_cam_outputs(self, id: int) -> bool:
        return all(path.exists() for path in self._vggt_cam_outputs(id))

    def _animation_outputs(self, id: int) -> list[Path]:
        seq_dir = Path(self.export_dir) / self._id_str(id)
        return [seq_dir / "images", seq_dir / "fg_masks"]

    def _check_animation_outputs(self, id: int) -> bool:
        seq_dir = Path(self.export_dir) / self._id_str(id)
        image_dir = seq_dir / "images"
        mask_dir = seq_dir / "fg_masks"
        if not image_dir.is_dir() or not mask_dir.is_dir():
            return False
        expected_timesteps = None
        for view_idx in range(9):
            images = sorted(image_dir.glob(f"*_{view_idx:02d}.png"))
            masks = sorted(mask_dir.glob(f"*_{view_idx:02d}.png"))
            if len(images) == 0 or len(images) != len(masks):
                return False
            image_timesteps = {path.stem.split("_")[0] for path in images}
            mask_timesteps = {path.stem.split("_")[0] for path in masks}
            if image_timesteps != mask_timesteps:
                return False
            if expected_timesteps is None:
                expected_timesteps = image_timesteps
            elif image_timesteps != expected_timesteps:
                return False
        return True

    def _resolve_tracking_run_dir(self, id: int) -> Optional[Path]:
        track_root = Path(self.track_dir) / self._id_str(id)
        if (track_root / "config.yml").exists():
            return track_root
        if not track_root.exists():
            return None
        run_dirs = sorted(path for path in track_root.iterdir() if path.is_dir())
        return run_dirs[-1] if run_dirs else None

    @staticmethod
    def _tracked_epochs(run_dir: Path) -> list[int]:
        epochs = []
        for path in run_dir.glob("tracked_flame_params*.npz"):
            try:
                epochs.append(int(path.stem.split("_")[-1]))
            except ValueError:
                pass
        return sorted(epochs)

    def _tracking_outputs(self, id: int) -> list[Path]:
        run_dir = self._resolve_tracking_run_dir(id)
        if run_dir is None:
            return []
        epochs = self._tracked_epochs(run_dir)
        outputs = [run_dir / "config.yml"]
        if epochs:
            outputs.append(run_dir / f"tracked_flame_params_{epochs[-1]}.npz")
        return outputs

    def _check_tracking_outputs(self, id: int) -> bool:
        run_dir = self._resolve_tracking_run_dir(id)
        if run_dir is None or not (run_dir / "config.yml").exists():
            return False
        epochs = self._tracked_epochs(run_dir)
        return len(epochs) > 0 and max(epochs) > 0

    def _export_outputs(self, id: int) -> list[Path]:
        seq_dir = Path(self.export_dir) / self._id_str(id)
        return [
            seq_dir / "transforms.json",
            seq_dir / "transforms_train.json",
            seq_dir / "transforms_val.json",
            seq_dir / "flame_param",
            seq_dir / "flame_mesh",
        ]

    def _check_export_outputs(self, id: int) -> bool:
        seq_dir = Path(self.export_dir) / self._id_str(id)
        required = [
            seq_dir / "transforms.json",
            seq_dir / "transforms_train.json",
            seq_dir / "transforms_val.json",
        ]
        if not all(path.exists() for path in required):
            return False
        flame_param_ok = (seq_dir / "flame_param").is_dir() and any((seq_dir / "flame_param").glob("*.npz"))
        flame_mesh_ok = (seq_dir / "flame_mesh").is_dir() and any((seq_dir / "flame_mesh").glob("*.obj"))
        return flame_param_ok or flame_mesh_ok

    def _vis_mesh_outputs(self, id: int) -> list[Path]:
        return [Path(self.export_dir) / self._id_str(id) / "vis_mesh"]

    def _check_vis_mesh_outputs(self, id: int) -> bool:
        vis_dir = Path(self.export_dir) / self._id_str(id) / "vis_mesh"
        return vis_dir.is_dir() and any(vis_dir.glob("*.png"))

    def _stringify_existing_outputs(self, paths: list[Path]) -> list[str]:
        outputs = []
        for path in paths:
            if path.exists():
                outputs.append(str(path))
        return outputs

    def run_stage(
            self,
            id: int,
            stage: PipelineStage,
            fn: Callable[[], None],
            output_check: Callable[[], bool],
            output_paths: Callable[[], list[Path]],
            force: bool = False,
    ) -> bool:
        if not force and self.stage_marks.is_done(id, stage, output_check):
            print(f"ID: {id:06d} [{stage}] done, skip.")
            return False

        if force:
            print(f"ID: {id:06d} [{stage}] force rerun.")
        elif self.stage_marks.has_done(id, stage):
            print(f"ID: {id:06d} [{stage}] mark exists but outputs are incomplete, rerun.")
        else:
            print(f"ID: {id:06d} [{stage}] start.")

        self.stage_marks.mark_running(id, stage)
        try:
            fn()
            if not output_check():
                raise RuntimeError(f"Stage {stage} finished but expected outputs are missing or incomplete.")
            self.stage_marks.mark_done(id, stage, self._stringify_existing_outputs(output_paths()))
            print(f"ID: {id:06d} [{stage}] done.")
            return True
        except Exception as e:
            self.stage_marks.mark_failed(id, stage, e)
            raise

    def execute_pipeline(
            self,
            id: int,
            vis_mesh: bool = False,
            force_stage: Optional[PipelineStage] = None,
            force_all: bool = False,
    ):
        stages: list[tuple[PipelineStage, Callable[[], None], Callable[[], bool], Callable[[], list[Path]]]] = [
            (
                "gen_mv_head_img",
                lambda: self.gen_mv_head_img(id),
                lambda: self._check_gen_mv_head_img_outputs(id),
                lambda: self._src_img_outputs(id),
            ),
            (
                "estimate_cam_using_vggt",
                lambda: self.estimate_cam_using_vggt(id),
                lambda: self._check_vggt_cam_outputs(id),
                lambda: self._vggt_cam_outputs(id),
            ),
            (
                "animate_mv_img",
                lambda: self.animate_mv_img(id),
                lambda: self._check_animation_outputs(id),
                lambda: self._animation_outputs(id),
            ),
            (
                "track_mv_img",
                lambda: self.track_mv_img(id),
                lambda: self._check_tracking_outputs(id),
                lambda: self._tracking_outputs(id),
            ),
            (
                "export_nerf_dataset",
                lambda: self.export_nerf_dataset(id),
                lambda: self._check_export_outputs(id),
                lambda: self._export_outputs(id),
            ),
        ]

        if vis_mesh:
            stages.append((
                "vis_mesh",
                lambda: self.visualize_flame_mesh(id),
                lambda: self._check_vis_mesh_outputs(id),
                lambda: self._vis_mesh_outputs(id),
            ))

        force_from_index = None
        if force_stage is not None:
            active_stage_names = [stage[0] for stage in stages]
            if force_stage not in active_stage_names:
                raise ValueError(f"--force-stage {force_stage} is not active for this run.")
            force_from_index = active_stage_names.index(force_stage)

        force_rest = force_all
        main_stage_reran = False
        for stage_index, (stage, fn, output_check, output_paths) in enumerate(stages):
            force_current = force_rest or (
                force_from_index is not None and stage_index >= force_from_index
            )
            executed = self.run_stage(id, stage, fn, output_check, output_paths, force=force_current)
            if executed:
                force_rest = True
                if stage != "vis_mesh":
                    main_stage_reran = True

        if main_stage_reran and not vis_mesh:
            self.stage_marks.clear_status(id, "vis_mesh", statuses=("done", "running", "failed"))

    def execute_loop(
            self,
            node: int,
            local_rank: int,
            vis_mesh: bool = False,
            force_stage: Optional[PipelineStage] = None,
            force_all: bool = False,
    ):
        id_per_gpu = self.cfg.runtime.id_per_gpu
        start_idx = node * self.cfg.runtime.gpu_per_node * id_per_gpu + local_rank * id_per_gpu
        end_idx = start_idx + id_per_gpu
        for id in range(start_idx, end_idx):
            self.execute_pipeline(
                id,
                vis_mesh=vis_mesh,
                force_stage=force_stage,
                force_all=force_all,
            )
