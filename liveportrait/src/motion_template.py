# coding: utf-8

"""
Utilities for creating LivePortrait driving motion templates.
"""

import os
import os.path as osp

import cv2; cv2.setNumThreads(0); cv2.ocl.setUseOpenCL(False)
import numpy as np
from rich.progress import track

from .utils.camera import get_rotation_matrix
from .utils.helper import is_square_video, is_template, is_video, remove_suffix
from .utils.io import dump, load_video
from .utils.video import get_fps
from .utils.rprint import rlog as log


def default_motion_template_path(driving_path: str) -> str:
    return remove_suffix(driving_path) + ".pkl"


def build_motion_template(live_portrait_wrapper, I_lst, c_eyes_lst, c_lip_lst, **kwargs):
    n_frames = I_lst.shape[0]
    template_dct = {
        "n_frames": n_frames,
        "output_fps": kwargs.get("output_fps", 25),
        "motion": [],
        "c_eyes_lst": [],
        "c_lip_lst": [],
    }

    for i in track(range(n_frames), description="Making motion templates...", total=n_frames):
        I_i = I_lst[i]
        x_i_info = live_portrait_wrapper.get_kp_info(I_i)
        x_s = live_portrait_wrapper.transform_keypoint(x_i_info)
        R_i = get_rotation_matrix(x_i_info["pitch"], x_i_info["yaw"], x_i_info["roll"])

        item_dct = {
            "scale": x_i_info["scale"].cpu().numpy().astype(np.float32),
            "R": R_i.cpu().numpy().astype(np.float32),
            "exp": x_i_info["exp"].cpu().numpy().astype(np.float32),
            "t": x_i_info["t"].cpu().numpy().astype(np.float32),
            "kp": x_i_info["kp"].cpu().numpy().astype(np.float32),
            "x_s": x_s.cpu().numpy().astype(np.float32),
        }
        template_dct["motion"].append(item_dct)

        template_dct["c_eyes_lst"].append(c_eyes_lst[i].astype(np.float32))
        template_dct["c_lip_lst"].append(c_lip_lst[i].astype(np.float32))

    return template_dct


def dump_motion_template(wfp_template: str, template_dct: dict):
    tmp_wfp = f"{wfp_template}.tmp.{os.getpid()}.pkl"
    dump(tmp_wfp, template_dct)
    os.replace(tmp_wfp, wfp_template)


def make_driving_motion_template(
    driving_video: str,
    live_portrait_wrapper,
    cropper,
    output_path: str | None = None,
) -> str:
    if not osp.exists(driving_video):
        raise FileNotFoundError(f"driving video not found: {driving_video}")
    if not is_video(driving_video) or is_template(driving_video):
        raise ValueError(f"driving input is not a supported video: {driving_video}")

    wfp_template = output_path or default_motion_template_path(driving_video)
    inf_cfg = live_portrait_wrapper.inference_cfg

    output_fps = int(get_fps(driving_video))
    log(f"Load driving video from: {driving_video}, FPS is {output_fps}")
    driving_rgb_lst = load_video(driving_video)
    if len(driving_rgb_lst) == 0:
        raise ValueError(f"driving video contains no readable frames: {driving_video}")

    log("Start making driving motion template...")
    if inf_cfg.flag_crop_driving_video or (not is_square_video(driving_video)):
        ret_d = cropper.crop_driving_video(driving_rgb_lst)
        log(f'Driving video is cropped, {len(ret_d["frame_crop_lst"])} frames are processed.')
        if len(ret_d["frame_crop_lst"]) == 0:
            raise ValueError(f"No face frames were cropped from driving video: {driving_video}")
        driving_rgb_crop_lst = ret_d["frame_crop_lst"]
        driving_lmk_crop_lst = ret_d["lmk_crop_lst"]
        driving_rgb_crop_256x256_lst = [cv2.resize(frame, (256, 256)) for frame in driving_rgb_crop_lst]
    else:
        driving_lmk_crop_lst = cropper.calc_lmks_from_cropped_video(driving_rgb_lst)
        driving_rgb_crop_256x256_lst = [cv2.resize(frame, (256, 256)) for frame in driving_rgb_lst]

    c_d_eyes_lst, c_d_lip_lst = live_portrait_wrapper.calc_ratio(driving_lmk_crop_lst)
    I_d_lst = live_portrait_wrapper.prepare_videos(driving_rgb_crop_256x256_lst)
    driving_template_dct = build_motion_template(
        live_portrait_wrapper,
        I_d_lst,
        c_d_eyes_lst,
        c_d_lip_lst,
        output_fps=output_fps,
    )

    dump_motion_template(wfp_template, driving_template_dct)
    log(f"Dump motion template to {wfp_template}")
    return wfp_template


def ensure_driving_motion_template(
    driving: str,
    live_portrait_wrapper,
    cropper,
    output_path: str | None = None,
    overwrite: bool = False,
) -> str:
    if is_template(driving):
        return driving
    if not is_video(driving):
        raise ValueError(f"driving input must be a .pkl template or video: {driving}")
    if not osp.exists(driving):
        raise FileNotFoundError(f"driving video not found: {driving}")

    wfp_template = output_path or default_motion_template_path(driving)
    if not overwrite and osp.exists(wfp_template):
        video_mtime = osp.getmtime(driving)
        template_mtime = osp.getmtime(wfp_template)
        if template_mtime >= video_mtime:
            log(f"Reuse existing motion template: {wfp_template}")
            return wfp_template

    return make_driving_motion_template(
        driving,
        live_portrait_wrapper,
        cropper,
        output_path=wfp_template,
    )
