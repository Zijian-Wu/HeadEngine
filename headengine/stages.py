import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal


PipelineStage = Literal[
    "gen_mv_head_img",
    "estimate_cam_using_vggt",
    "animate_mv_img",
    "track_mv_img",
    "export_nerf_dataset",
    "vis_mesh",
]

MAIN_STAGES: tuple[PipelineStage, ...] = (
    "gen_mv_head_img",
    "estimate_cam_using_vggt",
    "animate_mv_img",
    "track_mv_img",
    "export_nerf_dataset",
)
ALL_STAGES: tuple[PipelineStage, ...] = MAIN_STAGES + ("vis_mesh",)


class StageMarkManager:
    version = 1

    def __init__(self, mark_dir: str):
        self.mark_dir = Path(mark_dir)
        self.mark_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def id_str(id: int) -> str:
        return f"{id:06d}"

    def id_dir(self, id: int) -> Path:
        path = self.mark_dir / self.id_str(id)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def done_path(self, id: int, stage: PipelineStage) -> Path:
        return self.id_dir(id) / f"{stage}.done.json"

    def running_path(self, id: int, stage: PipelineStage) -> Path:
        return self.id_dir(id) / f"{stage}.running.json"

    def failed_path(self, id: int, stage: PipelineStage) -> Path:
        return self.id_dir(id) / f"{stage}.failed.json"

    def _write_json_atomic(self, path: Path, data: dict):
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(data, indent=2, sort_keys=True), "utf8")
        os.replace(tmp_path, path)

    def _payload(self, id: int, stage: PipelineStage, status: str, **extra) -> dict:
        return {
            "id": self.id_str(id),
            "stage": stage,
            "status": status,
            "version": self.version,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            **extra,
        }

    def is_done(self, id: int, stage: PipelineStage, output_check: Callable[[], bool]) -> bool:
        path = self.done_path(id, stage)
        if not path.exists():
            return False
        try:
            data = json.loads(path.read_text("utf8"))
        except json.JSONDecodeError:
            return False
        if data.get("status") != "done" or data.get("stage") != stage:
            return False
        return output_check()

    def has_done(self, id: int, stage: PipelineStage) -> bool:
        return self.done_path(id, stage).exists()

    def mark_running(self, id: int, stage: PipelineStage):
        self._write_json_atomic(
            self.running_path(id, stage),
            self._payload(id, stage, "running"),
        )

    def mark_done(self, id: int, stage: PipelineStage, outputs: list[str]):
        self._write_json_atomic(
            self.done_path(id, stage),
            self._payload(id, stage, "done", outputs=outputs),
        )
        self.clear_status(id, stage, statuses=("running", "failed"))

    def mark_failed(self, id: int, stage: PipelineStage, error: BaseException):
        self._write_json_atomic(
            self.failed_path(id, stage),
            self._payload(
                id,
                stage,
                "failed",
                error_type=type(error).__name__,
                error=str(error),
            ),
        )
        self.clear_status(id, stage, statuses=("running",))

    def clear_status(self, id: int, stage: PipelineStage, statuses: tuple[str, ...] = ("done", "running", "failed")):
        paths = {
            "done": self.done_path,
            "running": self.running_path,
            "failed": self.failed_path,
        }
        for status in statuses:
            path = paths[status](id, stage)
            if path.exists():
                path.unlink()
