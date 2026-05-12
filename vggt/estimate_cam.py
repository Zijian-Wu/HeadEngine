import os
import torch
import numpy as np
from visual_util import predictions_to_glb, save_cam_json
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import (
    load_and_preprocess_images_mask_replace_bg,
    load_and_preprocess_images
)
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map


device = "cuda:0" if torch.cuda.is_available() else "cpu"
# bfloat16 is supported on Ampere GPUs (Compute Capability 8.0+) 
dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

# Initialize the model and load the pretrained weights.
# This will automatically download the model weights the first time it's run, which may take a while.
model = VGGT.from_pretrained("./pretrained_model").to(device)

# Load and preprocess example images (replace with your own image paths)
id_name = 'seed1100'
conf_thres = 50.0

image_path = os.path.join('data_io', 'input', 'spherehead', id_name)
# mask_path = os.path.join('data_io', "input", "mask")
target_dir = os.path.join('data_io', 'output')

image_names = sorted(os.listdir(image_path))
image_names = [os.path.join(image_path, x) for x in image_names]

# mask_names = sorted(os.listdir(mask_path))
# mask_names = [os.path.join(mask_path, x) for x in mask_names]

# Trick for NerSemble Dataset: use the 9th image as the first image
# image_names[0], image_names[8] = image_names[8], image_names[0]
# mask_names[0], mask_names[8] = mask_names[8], mask_names[0]

# images, masks = load_and_preprocess_images_mask_replace_bg(image_names, mask_names, bg_color=1, mode='pad')
images = load_and_preprocess_images(image_names, mode='pad')
images = images.to(device)
# masks = masks.to(device)
print(f"Preprocessed images shape: {images.shape}")

with torch.no_grad():
    with torch.cuda.amp.autocast(dtype=dtype):
        # Predict attributes including cameras, depth maps, and point maps.
        model.eval()
        predictions = model(images)
        # Convert pose encoding to extrinsic and intrinsic matrices
        print("Converting pose encoding to extrinsic and intrinsic matrices...")
        extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
        predictions["extrinsic"] = extrinsic
        predictions["intrinsic"] = intrinsic

        save_cam_json(extrinsic[0].detach().cpu(), intrinsic[0].detach().cpu(), os.path.join(target_dir, f'{id_name}_cam.json'))

        # Apply mask to confidence
        # predictions["depth_conf"] = predictions["depth_conf"].masked_fill(masks.transpose(0, 1) == 0, 0)
        # predictions["world_points_conf"] = predictions["world_points_conf"].masked_fill(masks.transpose(0, 1) == 0, 0)

        # Convert tensors to numpy
        for key in predictions.keys():
            if isinstance(predictions[key], torch.Tensor):
                predictions[key] = predictions[key].cpu().numpy().squeeze(0)  # remove batch dimension

        # Generate world points from depth map
        print("Computing world points from depth map...")
        depth_map = predictions["depth"]  # (S, H, W, 1)
        world_points = unproject_depth_map_to_point_map(depth_map, predictions["extrinsic"], predictions["intrinsic"])
        predictions["world_points_from_depth"] = world_points

        # Save predictions
        prediction_save_path = os.path.join(target_dir, "predictions.npz")
        pose_enc_list = predictions['pose_enc_list']
        pose_enc_list = [x.cpu().numpy() for x in pose_enc_list]
        predictions['pose_enc_list'] = pose_enc_list
        np.savez(prediction_save_path, **predictions)

         # Handle None frame_filter
        frame_filter = "All"

        # Build a GLB file name
        glbfile = os.path.join(
            target_dir,
            f'{id_name}_conf_{conf_thres}.glb',
        )

        # Convert predictions to GLB
        glbscene = predictions_to_glb(
            predictions,
            conf_thres=conf_thres,
            filter_by_frames=frame_filter,
            mask_black_bg=False,
            mask_white_bg=True,
            show_cam=True,
            mask_sky=False,
            target_dir=target_dir,
            prediction_mode="Pointmap Regression",
        )
        glbscene.export(file_obj=glbfile)
