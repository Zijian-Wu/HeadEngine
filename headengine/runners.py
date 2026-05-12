import os
import os.path as osp
import shutil
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import PIL.Image
import torch
import tyro

from spherehead.camera_utils import FOV_to_intrinsics, LookAtPoseSampler

from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.visual_util import save_cam_json

from vhap.config.synth_mv import SynthMVTrackingConfig
from vhap.export_as_nerf_dataset import (
    FLAMEMeshOverlayWriter,
    NeRFDatasetWriter,
    TrackedFLAMEDatasetWriter,
    check_epoch,
    load_config,
    split_json,
)
from vhap.model.tracker import GlobalTracker


class PipelineRunners:
    def _build_spherehead_conditioning(self, genhead_engine):
        cfg = self.cfg.spherehead
        pose_cond_rad = np.deg2rad(cfg.pose_cond)
        intrinsics = FOV_to_intrinsics(cfg.fov_deg, device=self.device)
        cam_pivot = torch.tensor([0, 0, 0], device=self.device)
        cam_radius = genhead_engine.rendering_kwargs.get('avg_camera_radius', 2.7)
        conditioning_cam2world_pose = LookAtPoseSampler.sample(pose_cond_rad, np.pi / 2, cam_pivot, radius=cam_radius, device=self.device)
        conditioning_params = torch.cat([conditioning_cam2world_pose.reshape(-1, 16), intrinsics.reshape(-1, 9)], 1)
        return intrinsics, cam_pivot, cam_radius, conditioning_params

    def _sample_spherehead_latent(self, id: int, z_dim: int):
        return torch.from_numpy(np.random.RandomState(id).randn(1, z_dim)).to(self.device)

    def _mv_head_view_specs(self) -> list[tuple[str, float, float]]:
        cfg = self.cfg.spherehead
        angle1_rad = np.deg2rad(cfg.angle1)
        angle2_rad = np.deg2rad(cfg.angle2)
        pitch_offset_rad = np.deg2rad(cfg.pitch_offset)
        view_names = ("02", "03", "04", "01", "00", "05", "08", "07", "06")
        view_angles = (
            (-angle1_rad, pitch_offset_rad - angle1_rad),
            (0, pitch_offset_rad - angle1_rad),
            (angle1_rad, pitch_offset_rad - angle1_rad),
            (-angle2_rad, pitch_offset_rad),
            (0, pitch_offset_rad),
            (angle2_rad, pitch_offset_rad),
            (-angle1_rad, pitch_offset_rad + angle1_rad),
            (0, pitch_offset_rad + angle1_rad),
            (angle1_rad, pitch_offset_rad + angle1_rad),
        )
        return [(name, yaw, pitch) for name, (yaw, pitch) in zip(view_names, view_angles)]

    def _render_matted_head_view(
            self,
            genhead_engine,
            matting_engine,
            z,
            conditioning_params,
            intrinsics,
            cam_pivot,
            cam_radius,
            yaw: float,
            pitch: float,
    ):
        cfg = self.cfg.spherehead
        cam2world_pose = LookAtPoseSampler.sample(np.pi / 2 + yaw, np.pi / 2 + pitch, cam_pivot, radius=cam_radius, device=self.device)
        camera_params = torch.cat([cam2world_pose.reshape(-1, 16), intrinsics.reshape(-1, 9)], 1)
        ws = genhead_engine.mapping(
            z,
            conditioning_params,
            truncation_psi=cfg.truncation_psi,
            truncation_cutoff=cfg.truncation_cutoff,
        )
        image = genhead_engine.synthesis(ws, camera_params)['image']
        image, _ = matting_engine(image[0], return_type='matting', background_rgb=1.0)
        return (image[None].permute(0, 2, 3, 1) * 127.5 + 128).clamp(0, 255).to(torch.uint8)

    @staticmethod
    def _make_fast_view_grid(images: list[torch.Tensor]):
        image_grid = torch.cat(images, dim=0)
        _, height, width, channels = image_grid.shape
        return image_grid.reshape(3, 3, height, width, channels).permute(0, 2, 1, 3, 4).reshape(3 * height, 3 * width, channels)

    @staticmethod
    def _save_rgb_image(image: torch.Tensor, path: Path):
        PIL.Image.fromarray(image.cpu().numpy(), 'RGB').save(path)

    def gen_mv_head_img(self, id: int):
        genhead_engine = self.get_genhead_engine()
        matting_engine = self.get_matting_engine()

        intrinsics, cam_pivot, cam_radius, conditioning_params = self._build_spherehead_conditioning(genhead_engine)
        z = self._sample_spherehead_latent(id, genhead_engine.z_dim)

        id_str = self._id_str(id)
        save_dir = Path(self.src_dir) / id_str
        save_dir.mkdir(parents=True, exist_ok=True)

        images = []
        # View names are a downstream contract for VGGT sorting and LivePortrait view IDs.
        for view_name, yaw, pitch in self._mv_head_view_specs():
            image = self._render_matted_head_view(
                genhead_engine,
                matting_engine,
                z,
                conditioning_params,
                intrinsics,
                cam_pivot,
                cam_radius,
                yaw,
                pitch,
            )
            images.append(image)
            self._save_rgb_image(image[0], save_dir / f"{id_str}_{view_name}.jpg")

        fast_view_path = Path(self.fast_view_dir) / f"{id_str}.jpg"
        fast_view_path.parent.mkdir(parents=True, exist_ok=True)
        self._save_rgb_image(self._make_fast_view_grid(images), fast_view_path)

    def estimate_cam_using_vggt(self, id: int):
        cam_estimator = self.get_cam_estimator()
        tgt_dir = osp.join(self.export_dir, f'{id:06d}')
        os.makedirs(tgt_dir, exist_ok=True)

        img_dir_path = osp.join(self.src_dir, f'{id:06d}')
        image_names_local = sorted(os.listdir(img_dir_path))
        image_names_abs = [osp.join(img_dir_path, x) for x in image_names_local]

        images = load_and_preprocess_images(image_names_abs, mode='pad')
        images = images.to(self.device)
        print(f"[VGGT] Preprocessed images shape: {images.shape}")

        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=self.dtype):
                # Predict attributes including cameras, depth maps, and point maps.
                cam_estimator.eval()
                predictions = cam_estimator(images)
                # Convert pose encoding to extrinsic and intrinsic matrices.
                print("Converting pose encoding to extrinsic and intrinsic matrices...")
                extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
                predictions["extrinsic"] = extrinsic
                predictions["intrinsic"] = intrinsic

                save_cam_json(extrinsic[0].detach().cpu(), intrinsic[0].detach().cpu(), osp.join(tgt_dir, 'vggt_cam.json'))

    def animate_mv_img(self, id: int):
        ani_engine, ani_cfg = self.get_liveportrait()
        matting_engine = self.get_matting_engine()

        res_dir = osp.join(self.export_dir, f'{id:06d}')
        o_img_dir = osp.join(res_dir, 'images')
        o_mask_dir = osp.join(res_dir, 'fg_masks')
        shutil.rmtree(o_img_dir, ignore_errors=True)
        shutil.rmtree(o_mask_dir, ignore_errors=True)
        os.makedirs(o_img_dir, exist_ok=True)
        os.makedirs(o_mask_dir, exist_ok=True)

        ani_cfg.output_dir = o_img_dir

        for view_idx in range(9):
            img_path = osp.join(self.src_dir, f'{id:06d}', f'{id:06d}_{view_idx:02d}.jpg')
            ani_cfg.source = img_path
            rgbs_np = ani_engine.infer(ani_cfg)  # [N, 512, 512, 3]
            matting_engine.batch_forward(rgbs_np, self.matte_bs, res_dir, view_idx)

    def export_nerf_dataset(
            self,
            id: int,
            epoch: int = -1,
            background_color: Optional[str] = 'white',
            subset: Optional[str] = None,
            scale_factor: Optional[float] = None,
            flame_mode: Literal['mesh', 'param'] = 'param',
            vis_mesh: bool = False,
    ):
        src_folder = Path(osp.join(self.track_dir, f'{id:06d}'))
        tgt_folder = Path(osp.join(self.export_dir, f'{id:06d}'))

        print(f"Begin exportation from {src_folder}")
        assert src_folder.exists(), f"Folder not found: {src_folder}"
        src_folder, cfg = load_config(src_folder)

        check_epoch(src_folder, epoch)

        if epoch != -1:
            tgt_folder = Path(str(tgt_folder) + f"_epoch{epoch}")

        nerf_dataset_writer = NeRFDatasetWriter(cfg.data, tgt_folder, subset, scale_factor, background_color)
        nerf_dataset_writer.write()

        flame_dataset_writer = TrackedFLAMEDatasetWriter(cfg.model, src_folder, tgt_folder, mode=flame_mode, epoch=epoch)
        flame_dataset_writer.write()

        if vis_mesh:
            flame_mesh_overlay_writer = FLAMEMeshOverlayWriter(cfg.model, tgt_folder)
            flame_mesh_overlay_writer.write()

        split_json(tgt_folder)
        print(f"ID: {id:06d} Exportation Finshed!")

    def visualize_flame_mesh(self, id: int):
        src_folder = Path(osp.join(self.track_dir, f'{id:06d}'))
        tgt_folder = Path(osp.join(self.export_dir, f'{id:06d}'))

        print(f"Begin FLAME mesh visualization for {tgt_folder}")
        assert src_folder.exists(), f"Folder not found: {src_folder}"
        assert (tgt_folder / "transforms.json").exists(), f"File not found: {tgt_folder / 'transforms.json'}"
        src_folder, cfg = load_config(src_folder)
        flame_mesh_overlay_writer = FLAMEMeshOverlayWriter(cfg.model, tgt_folder)
        flame_mesh_overlay_writer.write()
        print(f"ID: {id:06d} FLAME mesh visualization finished!")

    def track_mv_img(self, id: int):
        track_cfg = tyro.cli(SynthMVTrackingConfig, args=[])
        track_cfg.data.root_folder = Path(self.export_dir)
        track_cfg.data.sequence = f'{id:06d}'
        track_cfg.exp.output_folder = Path(osp.join(self.track_dir, f'{id:06d}'))

        print(track_cfg.data.root_folder)
        print(track_cfg.data.sequence)
        print(track_cfg.exp.output_folder)

        tracker = GlobalTracker(track_cfg)
        tracker.optimize()

        del tracker, track_cfg
        torch.cuda.empty_cache()
