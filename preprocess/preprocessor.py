import os
import time
import cv2
import json
import numpy as np
import torch
import torchvision
import facer
import argparse
import torch.nn.functional as F

from loguru import logger
from PIL import Image
from tqdm import tqdm

from preprocess.human_matting import StyleMatteEngine as HumanMattingEngine
from preprocess.landmark_detection.FaceBoxesV2.faceboxes_detector import FaceBoxesDetector
from preprocess.landmark_detection.infer_image import Alignment
from preprocess.vgghead_detector import VGGHeadDetector
from preprocess.proc_utils import expand_bbox, viz_results


# Define error codes for various processing failures.
ERROR_CODE = {'FailedToDetect': 1, 'FailedToOptimize': 2, 'FailedToExport': 3}
BBOX_SCALE = 1.2


class SingleImageProcessor():
    def __init__(
            self,
            output_dir: str,
            img_size: int = 512,
            viz_flame: bool = False,
            convert_to_cap4d: bool = False,
            alignment_model_path: str = 'weight_zoo/flame_tracking_models/68_keypoints_model.pkl',
            vgghead_model_path: str = 'weight_zoo/flame_tracking_models/vgghead/vgg_heads_l.trcd',
            human_matting_path: str = 'weight_zoo/flame_tracking_models/matting/stylematte_synth.pt',
            facebox_model_path: str = 'weight_zoo/flame_tracking_models/FaceBoxesV2.pth',
            detect_iris_landmarks: bool = True,
            apply_parsing_mask: bool = True,  # add neck and cloth to mask, keep head area only
            args=argparse.Namespace(),
        ):
        logger.info(f'Output Directory: {output_dir}')

        start_time = time.time()
        logger.info('Loading Pre-trained Models...')

        self.output_dir = output_dir
        self.output_preprocess = os.path.join(output_dir, 'preprocess')
        self.output_tracking_base = os.path.join(output_dir, 'tracking')
        self.output_export = os.path.join(output_dir, 'export')
        self.device = 'cuda:0'
        self.img_size = img_size
        self.id_name = None
        self.viz_flame = viz_flame
        self.convert_to_cap4d = convert_to_cap4d
        self.apply_parsing_mask = apply_parsing_mask

        # Load FLAME model for visualize fitting results
        if self.viz_flame or self.convert_to_cap4d:
            self.flame_model = FlameHead(shape_params=300, expr_params=100, include_mask=False).to(self.device)
        
        if self.convert_to_cap4d:
            from cap4d.flame.flame import CAP4DFlameSkinner
            self.cap4d_flame = CAP4DFlameSkinner(
                n_shape_params=300,
                n_expr_params=65,
            ).to(self.device)

            # Optimize Settings
            self.max_single_frame_iter: int = 1000
            self.loss_weight: float = 1e8
            self.lr: float = 0.1
            self.min_delta: float = 1e-4  # 最小改善阈值
            self.patience: int = 200  # 耐心次数
            self.warmup_steps: int = 200  # 预热步数，避免过早停止

        # Load alignment model
        assert os.path.exists(
            alignment_model_path), f'{alignment_model_path} does not exist!'
        if args is None:
            args = self._parse_args()
        args.config_name = "alignment"
        args.model_path = alignment_model_path
        self.alignment = Alignment(args,
                                   alignment_model_path,
                                   dl_framework='pytorch',
                                   device_ids=[0])

        # Load face parsing model
        self.face_detector = facer.face_detector('retinaface/mobilenet', device=self.device)
        self.face_parser = facer.face_parser('farl/celebm/448', device=self.device)  # optional "farl/lapa/448"

        # Load VGG head model
        assert os.path.exists(
            vgghead_model_path), f'{vgghead_model_path} does not exist!'
        self.vgghead_encoder = VGGHeadDetector(
            device=self.device, vggheadmodel_path=vgghead_model_path)

        # Load human matting model
        assert os.path.exists(
            human_matting_path), f'{human_matting_path} does not exist!'
        self.matting_engine = HumanMattingEngine(
            device=self.device, human_matting_path=human_matting_path)

        # Load face box detector model
        assert os.path.exists(
            facebox_model_path), f'{facebox_model_path} does not exist!'
        self.detector = FaceBoxesDetector('FaceBoxes', facebox_model_path,
                                          True, self.device)

        self.detect_iris_landmarks_flag = detect_iris_landmarks
        if self.detect_iris_landmarks_flag:
            from fdlite import FaceDetection, FaceLandmark, IrisLandmark
            self.iris_detect_faces = FaceDetection()
            self.iris_detect_face_landmarks = FaceLandmark()
            self.iris_detect_iris_landmarks = IrisLandmark()

        end_time = time.time()
        torch.cuda.empty_cache()
        logger.info(f'Finished Loading Pre-trained Models. Time: '
                    f'{end_time - start_time:.2f}s')

    def _detect_iris_landmarks(self, image_path):
        """Detect iris landmarks in the given image."""
        from fdlite import face_detection_to_roi, iris_roi_from_face_landmarks

        img = Image.open(image_path)
        img_size = (self.img_size, self.img_size)

        face_detections = self.iris_detect_faces(img)
        if len(face_detections) != 1:
            logger.warning('Empty iris landmarks')
        else:
            face_detection = face_detections[0]
            try:
                face_roi = face_detection_to_roi(face_detection, img_size)
            except ValueError:
                logger.warning('Empty iris landmarks')
                return

            face_landmarks = self.iris_detect_face_landmarks(img, face_roi)
            if len(face_landmarks) == 0:
                logger.warning('Empty iris landmarks')
                return

            iris_rois = iris_roi_from_face_landmarks(face_landmarks, img_size)

            if len(iris_rois) != 2:
                logger.warning('Empty iris landmarks')
                return

            landmarks = []
            for iris_roi in iris_rois[::-1]:
                try:
                    iris_landmarks = self.iris_detect_iris_landmarks(
                        img, iris_roi).iris[0:1]
                except np.linalg.LinAlgError:
                    logger.warning('Failed to get iris landmarks')
                    break

                # For each landmark, append x and y coordinates scaled to self.img_size.
                for landmark in iris_landmarks:
                    landmarks.append(landmark.x * self.img_size)
                    landmarks.append(landmark.y * self.img_size)

            landmark_data = {'00000.png': landmarks}
            json.dump(landmark_data, open(
                    os.path.join(self.sub_output_dir, 'landmark2d', 'iris.json'), 'w'))
    
    def preprocess(self, input_image_path):
        """Preprocess the input image for tracking."""
        if not os.path.exists(input_image_path):
            logger.warning(f'{input_image_path} does not exist!')
            return ERROR_CODE['FailedToDetect']

        start_time = time.time()
        logger.info('Starting Preprocessing...')
        name_list = []
        frame_index = 0

        # Bounding box detection
        frame = torchvision.io.read_image(input_image_path)[:3, ...]
        try:
            _, frame_bbox, _ = self.vgghead_encoder(frame, frame_index)
        except Exception:
            logger.error('Failed to detect face')
            return ERROR_CODE['FailedToDetect']

        if frame_bbox is None:
            logger.error('Failed to detect face')
            return ERROR_CODE['FailedToDetect']

        # Expand bounding box
        name_list.append('00000.png')
        frame_bbox = expand_bbox(frame_bbox, scale=BBOX_SCALE).long()  # 1.65

        # Create output directories if not exist
        self.id_name = os.path.splitext(os.path.basename(input_image_path))[0]
        self.sub_output_dir = os.path.join(self.output_preprocess, self.id_name)

        # # save crop mask
        # crop_mask_dir = os.path.join(self.sub_output_dir, 'crop_masks')
        # os.makedirs(crop_mask_dir, exist_ok=True)
        # save_crop_mask(
        #     bbox=frame_bbox,
        #     ori_img_shape=frame.shape,
        #     tgt_mask_size=self.img_size,
        #     output_path=os.path.join(crop_mask_dir, name_list[frame_index]),
        #     bg_value=0.0,
        # )

        # Crop and resize
        cropped_frame = torchvision.transforms.functional.crop(
            frame,
            top=frame_bbox[1],
            left=frame_bbox[0],
            height=frame_bbox[3] - frame_bbox[1],
            width=frame_bbox[2] - frame_bbox[0])
        cropped_frame = torchvision.transforms.functional.resize(
            cropped_frame, (self.img_size, self.img_size), antialias=True)

        # Apply matting
        cropped_frame, mask = self.matting_engine(cropped_frame / 255.0,
                                                  return_type='matting',
                                                  background_rgb=1.0)
        saved_image = np.round(cropped_frame.cpu().permute(
            1, 2, 0).numpy() * 255.0).astype(np.uint8)[:, :, (2, 1, 0)]
        saved_mask = np.array((mask.cpu() * 255.0)).astype(np.uint8)

        # Apply face parsing
        tobeparse_img = (cropped_frame[None] * 255.0).to(torch.uint8)
        with torch.inference_mode():
            faces = self.face_detector(tobeparse_img)
            faces = self.face_parser(tobeparse_img, faces)
        seg_logits = faces['seg']['logits']
        back_ground = torch.all(seg_logits == 0, dim=1, keepdim=True).detach().squeeze(1).cpu().numpy()
        seg_probs = seg_logits.softmax(dim=1)  # nfaces x nclasses x h x w
        seg_classes = seg_probs.argmax(dim=1).detach().cpu().numpy().astype(np.uint8)
        seg_classes[back_ground] = seg_probs.shape[1] + 1

        parsing_dir = os.path.join(self.sub_output_dir, 'parsing')
        os.makedirs(parsing_dir, exist_ok=True)
        I_color = viz_results(tobeparse_img, seq_classes=seg_classes, n_classes=seg_probs.shape[1] + 1, suppress_plot=True)
        I_color.save(os.path.join(parsing_dir, 'viz_' + name_list[frame_index]))
        I_seg = Image.fromarray(seg_classes[0])
        I_seg.save(os.path.join(parsing_dir, name_list[frame_index]))

        # Save processed image and alpha map
        if self.apply_parsing_mask:
            seg = seg_classes[0]
            # import ipdb; ipdb.set_trace()
            neck_cloth_mask = ((seg == 1) | (seg == 3) | (seg == 20) | (seg == 0)).astype(np.bool)
            fg_mask = (saved_mask / 255.0).astype(np.bool)
            bg_mask = ~fg_mask
            fg_mask = ~(bg_mask | neck_cloth_mask)
            saved_mask = (fg_mask.astype(np.float32) * 255.0).astype(np.uint8)
            saved_image = saved_image * (saved_mask[..., None] / 255.0) + (1 - saved_mask[..., None] / 255.0) * 255.0
            saved_image = saved_image.astype(np.uint8)

            # neck_cloth_mask = (((seg == 1) | (seg == 3)) * 255.0).astype(np.uint8)
            # saved_mask = (saved_mask - neck_cloth_mask).clip(0, 255)
            # saved_image = saved_image * (saved_mask[..., None] / 255.0) + (1 - saved_mask[..., None] / 255.0) * 255.0
            # saved_image = saved_image.astype(np.uint8)
        
        output_image_dir = os.path.join(self.sub_output_dir, 'images')
        output_alpha_map_dir = os.path.join(self.sub_output_dir, 'alpha_maps')
        os.makedirs(output_image_dir, exist_ok=True)
        os.makedirs(output_alpha_map_dir, exist_ok=True)
        cv2.imwrite(os.path.join(output_image_dir, name_list[frame_index]), saved_image)
        cv2.imwrite(os.path.join(output_alpha_map_dir, name_list[frame_index]), saved_mask)

        # Landmark detection
        detections, _ = self.detector.detect(saved_image, 0.8, 1)
        face_bbox_conf = [detection[1] for detection in detections]
        
        # find max confidence bbox
        max_conf_idx = np.argmax(face_bbox_conf)
        detection = detections[max_conf_idx]
        
        x1_ori, y1_ori = detection[2], detection[3]
        x2_ori, y2_ori = x1_ori + detection[4], y1_ori + detection[5]

        scale = max(x2_ori - x1_ori, y2_ori - y1_ori) / 180
        center_w, center_h = (x1_ori + x2_ori) / 2, (y1_ori + y2_ori) / 2
        scale, center_w, center_h = float(scale), float(center_w), float(
            center_h)

        face_landmarks = self.alignment.analyze(saved_image, scale,
                                                center_w, center_h)

        # Normalize and save landmarks
        normalized_landmarks = np.zeros((face_landmarks.shape[0], 3))
        normalized_landmarks[:, :2] = face_landmarks / self.img_size

        landmark_output_dir = os.path.join(self.sub_output_dir, 'landmark2d')
        os.makedirs(landmark_output_dir, exist_ok=True)

        landmark_data = {
            'bounding_box': [],
            'face_landmark_2d': normalized_landmarks[None, ...],
        }

        landmark_path = os.path.join(landmark_output_dir, 'landmarks.npz')
        np.savez(landmark_path, **landmark_data)

        if self.detect_iris_landmarks_flag:
            self._detect_iris_landmarks(
                os.path.join(output_image_dir, name_list[frame_index]))

        end_time = time.time()
        torch.cuda.empty_cache()
        logger.info(
            f'Finished Processing Image. Time: {end_time - start_time:.2f}s')

        return 0


if __name__ == '__main__':
    DATA_DIR = 'test_data'
    processor = SingleImageProcessor(output_dir=DATA_DIR)

    input_dir = os.path.join(DATA_DIR, 'input')
    image_names = sorted(os.listdir(input_dir))
    for filename in tqdm(image_names, desc='Processing', total=len(image_names)):
        if filename.endswith('.png') or filename.endswith('.jpg'):
            input_image_path = os.path.join(input_dir, filename)
            try:
                processor.preprocess(input_image_path)
            except Exception:
                logger.error('Failed to preprocess image: {}'.format(input_image_path))
