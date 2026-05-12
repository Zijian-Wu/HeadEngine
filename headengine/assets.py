import os

from preprocess.human_matting import StyleMatteEngine

from spherehead.dnnlib import open_url
from spherehead.legacy import load_network_pkl
from spherehead.torch_utils.misc import copy_params_and_buffers
from spherehead.training.triplane import TriPlaneGenerator

from vggt.models.vggt import VGGT

from liveportrait.src.config.argument_config import ArgumentConfig
from liveportrait.src.config.crop_config import CropConfig
from liveportrait.src.config.inference_config import InferenceConfig
from liveportrait.src.live_portrait_pipeline import LivePortraitPipeline
from liveportrait.src.utils.helper import partial_fields


class PipelineAssets:
    def get_matting_engine(self):
        if self.matting_engine is None:
            self.matting_engine = StyleMatteEngine(self.device)
            print(f'[Device: {self.device_id}] Matting Engine [StyleMatte] Loaded Successfully!')
        return self.matting_engine

    def get_genhead_engine(self):
        if self.genhead_engine is None:
            self.genhead_engine = self._load_spherehead()
        return self.genhead_engine

    def get_cam_estimator(self):
        if self.cam_estimator is None:
            self.cam_estimator = VGGT.from_pretrained(self.cfg.weights.vggt_dir).to(self.device)
            print(f'[Device: {self.device_id}] Cam Estimator [VGGT] Loaded Successfully!')
        return self.cam_estimator

    def get_liveportrait(self):
        if self.ani_engine is None or self.ani_cfg is None:
            self.ani_engine, self.ani_cfg = self._load_liveportrait()
        return self.ani_engine, self.ani_cfg

    def _load_spherehead(self):
        reload_modules = self.cfg.spherehead.reload_modules
        network_pkl = self.cfg.weights.spherehead_pkl
        print('Loading SphereHead networks from "%s"...' % network_pkl)
        print(network_pkl, type(network_pkl))
        with open_url(network_pkl) as f:
            G = load_network_pkl(f)['G_ema'].to(self.device)  # type: ignore

        if reload_modules:
            print("Reloading SphereHead Modules!")
            G_new = TriPlaneGenerator(*G.init_args, **G.init_kwargs).eval().requires_grad_(False).to(self.device)
            copy_params_and_buffers(G, G_new, require_all=True)
            G_new.neural_rendering_resolution = G.neural_rendering_resolution
            G_new.rendering_kwargs = G.rendering_kwargs
            G = G_new

        os.makedirs(self.fast_view_dir, exist_ok=True)

        print(f'[Device: {self.device_id}] GenHead Engine [SphereHead] Loaded Successfully!')
        return G

    def _load_liveportrait(self):
        arg_cfg = ArgumentConfig()
        arg_cfg.device_id = self.device_id
        arg_cfg.output_dir = self.export_dir
        if self.cfg.liveportrait.driving is not None:
            arg_cfg.driving = self.cfg.liveportrait.driving

        inference_cfg = partial_fields(InferenceConfig, arg_cfg.__dict__)
        crop_cfg = partial_fields(CropConfig, arg_cfg.__dict__)

        live_portrait_pipeline = LivePortraitPipeline(
            inference_cfg=inference_cfg,
            crop_cfg=crop_cfg,
            driving=arg_cfg.driving,
        )
        arg_cfg.driving = live_portrait_pipeline.driving_template_path

        print(f'[Device: {self.device_id}] Animation Engine [LivePortrait] Loaded Successfully!')
        return live_portrait_pipeline, arg_cfg
