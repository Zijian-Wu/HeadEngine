# Installation

## Environment Preparation

### 1. Create Conda Environment

```bash
conda create -n uika python=3.10 -y
conda activate uika
conda install -c "nvidia/label/cuda-11.8.0" cuda=11.8.0 -y
```

### 2. Install PyTorch

```bash
pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu118
pip install -U xformers==0.0.26.post1 --index-url https://download.pytorch.org/whl/cu118
```

### 3. Install Dependencies

```bash
pip install -r install/requirements.txt --no-build-isolation
```

## Model Weights

Large model files are not tracked in git. Place all weights under
`weight_zoo/` in the repository root.

The weight preparation scripts use the Hugging Face CLI. Install it if it is not
already available:

```bash
pip install -U huggingface_hub
```

To prepare all automatically downloadable weights:

```bash
bash install/prepare_all_weights.sh
```

SphereHead is not included in the automatic script because its SharePoint link
requires browser access in some environments. Prepare it manually as described
below.

## SphereHead

Source:
[SharePoint checkpoint](https://cuhko365-my.sharepoint.com/:u:/g/personal/223010106_link_cuhk_edu_cn/EUU4STpe1p5HhLKIYgxuN6YBWNxVKac0WCXzoDLSJPn4RA?e=pOyGkK)

This file must be downloaded manually in a browser.

Command:

```bash
mkdir -p weight_zoo/spherehead
```

Output:

```text
weight_zoo/
└── spherehead/
    └── spherehead-ckpt-025000.pkl
```

## VGGT

Source:
[facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B)

Command:

```bash
bash install/prepare_vggt.sh
```

Output:

```text
weight_zoo/
└── vggt/
    ├── config.json
    └── model.safetensors
```

## LivePortrait

Source:
[KlingTeam/LivePortrait](https://huggingface.co/KlingTeam/LivePortrait)

Command:

```bash
bash install/prepare_liveportrait.sh
```

Output:

```text
weight_zoo/
└── liveportrait/
    ├── liveportrait/
    │   ├── base_models/
    │   │   ├── appearance_feature_extractor.pth
    │   │   ├── motion_extractor.pth
    │   │   ├── spade_generator.pth
    │   │   └── warping_module.pth
    │   ├── retargeting_models/
    │   │   └── stitching_retargeting_module.pth
    │   └── landmark.onnx
    └── insightface/
        └── models/
            └── buffalo_l/
                ├── det_10g.onnx
                └── 2d106det.onnx
```

## VHAP and FLAME Assets

Source:
[3DAIGC/LAM-assets](https://huggingface.co/3DAIGC/LAM-assets)

Command:

```bash
bash install/prepare_vhap_assets.sh
```

The script downloads `thirdparty_models.tar`, extracts it, copies the required
files into `weight_zoo/`, and removes the download workspace after a successful
run.

Input paths inside `thirdparty_models.tar`:

```text
model_zoo/
├── flame_tracking_models/
│   ├── 68_keypoints_model.pkl
│   ├── FaceBoxesV2.pth
│   ├── matting/
│   │   └── stylematte_synth.pt
│   └── vgghead/
│       ├── lmks_2d.pt
│       └── vgg_heads_l.trcd
└── human_parametric_models/
    └── flame_vhap/
        ├── flame2023.pkl
        ├── FLAME_masks.pkl
        ├── landmark_embedding_with_eyes.npy
        ├── tex_mean_painted.png
        ├── head_template_mesh.obj
        └── uv_masks.npz
```

Output:

```text
weight_zoo/
├── flame_tracking_models/
│   ├── 68_keypoints_model.pkl
│   ├── FaceBoxesV2.pth
│   ├── matting/
│   │   └── stylematte_synth.pt
│   └── vgghead/
│       ├── lmks_2d.pt
│       └── vgg_heads_l.trcd
└── human_parametric_models/
    ├── flame2023.pkl
    ├── FLAME_masks.pkl
    ├── landmark_embedding_with_eyes.npy
    ├── tex_mean_painted.png
    ├── head_template_mesh.obj
    └── uv_masks.npz
```

## Expected Layout

```text
weight_zoo/
├── spherehead/                              # Manual download
│   └── spherehead-ckpt-025000.pkl
│
├── vggt/                                    # install/prepare_vggt.sh
│   ├── config.json
│   └── model.safetensors
│
├── liveportrait/                            # install/prepare_liveportrait.sh
│   ├── liveportrait/
│   │   ├── base_models/
│   │   │   ├── appearance_feature_extractor.pth
│   │   │   ├── motion_extractor.pth
│   │   │   ├── spade_generator.pth
│   │   │   └── warping_module.pth
│   │   ├── retargeting_models/
│   │   │   └── stitching_retargeting_module.pth
│   │   └── landmark.onnx
│   └── insightface/
│       └── models/
│           └── buffalo_l/
│               ├── det_10g.onnx
│               └── 2d106det.onnx
│
├── flame_tracking_models/                   # install/prepare_vhap_assets.sh
│   ├── 68_keypoints_model.pkl
│   ├── FaceBoxesV2.pth
│   ├── matting/
│   │   └── stylematte_synth.pt
│   └── vgghead/
│       ├── lmks_2d.pt
│       └── vgg_heads_l.trcd
│
└── human_parametric_models/                 # install/prepare_vhap_assets.sh
    ├── flame2023.pkl
    ├── head_template_mesh.obj
    ├── FLAME_masks.pkl
    ├── landmark_embedding_with_eyes.npy
    ├── tex_mean_painted.png
    └── uv_masks.npz
```

**Download each model from its official source and follow the licenses and usage
terms of the original projects. FLAME assets require access from the official
[FLAME](https://flame.is.tue.mpg.de/) distribution.**
