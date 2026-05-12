import torch
import numpy as np
import torch.nn.functional as F
import distinctipy
import matplotlib.pyplot as plt

from PIL import Image


colors = distinctipy.get_colors(22, rng=0)


def expand_bbox(bbox, scale=1.1):
    """Expands the bounding box by a given scale."""
    xmin, ymin, xmax, ymax = bbox.unbind(dim=-1)
    center_x, center_y = (xmin + xmax) / 2, (ymin + ymax) / 2
    extension_size = torch.sqrt((ymax - ymin) * (xmax - xmin)) * scale
    x_min_expanded = center_x - extension_size / 2
    x_max_expanded = center_x + extension_size / 2
    y_min_expanded = center_y - extension_size / 2
    y_max_expanded = center_y + extension_size / 2
    return torch.stack(
        [x_min_expanded, y_min_expanded, x_max_expanded, y_max_expanded],
        dim=-1)


def save_crop_mask(
        bbox: torch.Tensor,
        ori_img_shape: torch.Size,
        tgt_mask_size: int,
        output_path: str,
        bg_value: float = 0.,
    ):
    """save crop mask"""
    _, h, w = ori_img_shape
    xmin, ymin, xmax, ymax = bbox.unbind(dim=-1)
    x1, y1, x2, y2 = int(xmin), int(ymin), int(xmax), int(ymax)
    
    crop_w = x2 - x1
    crop_h = y2 - y1
    assert crop_w > 0 and crop_h > 0, "Invalid bounding box"
    # assert crop_w == crop_h, "Bounding box must be square"
    
    crop_mask = torch.full((crop_h, crop_w), bg_value, dtype=torch.float32)
    
    valid_x1 = max(0, x1)
    valid_y1 = max(0, y1)
    valid_x2 = min(w, x2)
    valid_y2 = min(h, y2)
    
    mask_x1 = valid_x1 - x1  # 在crop_mask中的起始x
    mask_y1 = valid_y1 - y1  # 在crop_mask中的起始y
    mask_x2 = mask_x1 + (valid_x2 - valid_x1)  # 在crop_mask中的结束x
    mask_y2 = mask_y1 + (valid_y2 - valid_y1)  # 在crop_mask中的结束y
    
    if valid_x2 > valid_x1 and valid_y2 > valid_y1:
        crop_mask[mask_y1:mask_y2, mask_x1:mask_x2] = 1.0
    
    mask_tensor = crop_mask.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    resized_mask = F.interpolate(
        mask_tensor, 
        size=(tgt_mask_size, tgt_mask_size), 
        mode='bilinear', 
        align_corners=False
    )
    resized_mask = resized_mask.squeeze(0).squeeze(0)  # (tgt_mask_size, tgt_mask_size)
    mask_np = resized_mask.detach().cpu().numpy()
    mask_np = np.clip(mask_np * 255, 0, 255).astype(np.uint8)
    mask_image = Image.fromarray(mask_np, mode='L')
    mask_image.save(output_path)
    print(f"Crop Mask saved to: {output_path}")


def viz_results(img, seq_classes, n_classes, suppress_plot = False):
    seg_img = np.zeros([img.shape[-2], img.shape[-1], 3])
    #distinctipy.color_swatch(colors)
    bad_indices = [
        0,  # background,
        1,  # neck
        # 2, skin
        3,  # cloth
        4,  # ear_r (images-space r)
        5,  # ear_l
        # 6 brow_r
        # 7 brow_l
        # 8,  # eye_r
        # 9,  # eye_l
        # 10 noise
        # 11 mouth
        # 12 lower_lip
        # 13 upper_lip
        14,  # hair,
        # 15, glasses
        16,  # ??
        17,  # earring_r
        18,  # ?
    ]
    bad_indices = []

    for i in range(n_classes):
        if i not in bad_indices:
            seg_img[seq_classes[0, :, :] == i] = np.array(colors[i])*255

    if not suppress_plot:
        plt.imshow(seg_img.astype(np.uint(8)))
        plt.show()
    return Image.fromarray(seg_img.astype(np.uint8))

def get_color_seg(img, seq_classes, n_classes):
    seg_img = np.zeros([img.shape[-2], img.shape[-1], 3])
    colors = distinctipy.get_colors(n_classes+1, rng=0)
    #distinctipy.color_swatch(colors)
    bad_indices = [
        0,  # background,
        1,  # neck
        # 2, skin
        3,  # cloth
        4,  # ear_r (images-space r)
        5,  # ear_l
        # 6 brow_r
        # 7 brow_l
        # 8,  # eye_r
        # 9,  # eye_l
        # 10 noise
        # 11 mouth
        # 12 lower_lip
        # 13 upper_lip
        14,  # hair,
        # 15, glasses
        16,  # ??
        17,  # earring_r
        18,  # ?
    ]

    for i in range(n_classes):
        if i not in bad_indices:
            seg_img[seq_classes[0, :, :] == i] = np.array(colors[i])*255

    return Image.fromarray(seg_img.astype(np.uint8))


def crop_gt_img(img, seq_classes, n_classes):
    seg_img = np.zeros([img.shape[-2], img.shape[-1], 3])
    colors = distinctipy.get_colors(n_classes+1, rng=0)
    #distinctipy.color_swatch(colors)
    bad_indices = [
        0,  # background,
        1,  # neck
        # 2, skin
        3,  # cloth
        4, #ear_r (images-space r)
        5, #ear_l
        # 6 brow_r
        # 7 brow_l
        #8,  # eye_r
        #9,  # eye_l
        # 10 noise
        # 11 mouth
        # 12 lower_lip
        # 13 upper_lip
        14,  # hair,
        # 15, glasses
        16,  # ??
        17,  # earring_r
        18,  # ?
    ]

    for i in range(n_classes):
        if i in bad_indices:
            img[seq_classes[0, :, :] == i] = 0

    #plt.imshow(img.astype(np.uint(8)))
    #plt.show()
    return img.astype(np.uint8)
