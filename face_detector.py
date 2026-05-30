import onnxruntime as ort
import os 
import cv2
import numpy as np
from objects.FaceObject import Face
import time
import logging

import config
from utils.image_utils import get_rotation
import json

logger = logging.getLogger(__name__)


class FaceDetector:
    def __init__(self,model_manager) -> None:
        model_path = config.FACE_DETECTOR_MODEL
        if not os.path.exists(model_path):
            print(f"The Face detection model path does not exists {model_path}")
        model_name = model_path.split("/")[-1].split(".")[0]
        print("Face detection model name",model_name)

        # Build structured provider list so CUDAExecutionProvider gets explicit
        # memory limits — prevents BFCArena OOM on GPUs with limited VRAM (e.g. 4 GB).
        raw_providers = config.DETECTOR_PROVIDERS
        self.providers = []
        for p in raw_providers:
            p = tuple(p) if isinstance(p, list) else p
            if p == "CUDAExecutionProvider" and config.DETECTOR_GPU_MEM_LIMIT > 0:
                self.providers.append((
                    "CUDAExecutionProvider",
                    {
                        "gpu_mem_limit": config.DETECTOR_GPU_MEM_LIMIT,
                        "arena_extend_strategy": config.CUDA_ARENA_STRATEGY,
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "do_copy_in_default_stream": True,
                    },
                ))
            else:
                self.providers.append(p)
        print("Providers for Face Detection Model:", [p[0] if isinstance(p, tuple) else p for p in self.providers])
        print("Loading the Face detection model")

        self.session = ort.InferenceSession(config.FACE_DETECTOR_MODEL, providers=self.providers)
        
        current_providers = self.session.get_providers()
        using_gpu = 'CUDAExecutionProvider' in current_providers
        if using_gpu:
            logger.info("Face Detector: running on GPU (CUDAExecutionProvider).")
        else:
            logger.warning("Face Detector: running on CPU only — GPU not available.")
        print("Face detector session running on:", current_providers)

        self.nms_thresh = config.NMS_THRESHOLD
        self.det_thresh = config.DETECTION_THRESHOLD
        self.max_detections = config.MAX_DETECTIONS
        self.center_cache = {}
       
        self.warmup_steps = config.DETECTOR_WARMUP_STEPS
        self._init_vars()
        self.warmup()
        
    def _init_vars(self):
        self.input_shape = self.session.get_inputs()[0].shape
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = tuple(self.input_shape[2:4][::-1])
        outputs = self.session.get_outputs()
        output_names = []
        for o in outputs:
            output_names.append(o.name)
        self.output_names = output_names
        self.input_mean = 127.5
        self.input_std = 128.0
        self.use_kps = False
        self._anchor_ratio = 1.0
        self._num_anchors = 1
        if len(outputs)==6:
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
        elif len(outputs)==9:
            self.fmc = 3
            self._feat_stride_fpn = [8, 16, 32]
            self._num_anchors = 2
            self.use_kps = True
        elif len(outputs)==10:
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
        elif len(outputs)==15:
            self.fmc = 5
            self._feat_stride_fpn = [8, 16, 32, 64, 128]
            self._num_anchors = 1
            self.use_kps = True

    def warmup(self):
        print("Warming up face detector...")
        dummy_input = np.random.rand(3,640,640).astype(np.float32)
        dummy_input = np.expand_dims(dummy_input, axis=0) 
        for i in range(self.warmup_steps):
            self.session.run(None,{self.input_name : dummy_input})
    
    def distance2bbox(self,points, distance, max_shape=None):
        """Decode distance prediction to bounding box.

        Args:
            points (Tensor): Shape (n, 2), [x, y].
            distance (Tensor): Distance from the given point to 4
                boundaries (left, top, right, bottom).
            max_shape (tuple): Shape of the image.

        Returns:
            Tensor: Decoded bboxes.
        """
        x1 = points[:, 0] - distance[:, 0]
        y1 = points[:, 1] - distance[:, 1]
        x2 = points[:, 0] + distance[:, 2]
        y2 = points[:, 1] + distance[:, 3]
        if max_shape is not None:
            x1 = x1.clamp(min=0, max=max_shape[1])
            y1 = y1.clamp(min=0, max=max_shape[0])
            x2 = x2.clamp(min=0, max=max_shape[1])
            y2 = y2.clamp(min=0, max=max_shape[0])
        return np.stack([x1, y1, x2, y2], axis=-1)

    def distance2kps(self,points, distance, max_shape=None):
        """Decode distance prediction to bounding box.

        Args:
            points (Tensor): Shape (n, 2), [x, y].
            distance (Tensor): Distance from the given point to 4
                boundaries (left, top, right, bottom).
            max_shape (tuple): Shape of the image.

        Returns:
            Tensor: Decoded bboxes.
        """
        preds = []
        for i in range(0, distance.shape[1], 2):
            px = points[:, i%2] + distance[:, i]
            py = points[:, i%2+1] + distance[:, i+1]
            if max_shape is not None:
                px = px.clamp(min=0, max=max_shape[1])
                py = py.clamp(min=0, max=max_shape[0])
            preds.append(px)
            preds.append(py)
        return np.stack(preds, axis=-1)

    def forward(self,img,threshold):
        scores_list = []
        bboxes_list = []
        kpss_list = []
        input_size = tuple(img.shape[0:2][::-1])
        blob = cv2.dnn.blobFromImage(img, 1.0/self.input_std, input_size, (self.input_mean, self.input_mean, self.input_mean), swapRB=True)
        # with config.GPU_INFERENCE_LOCK:
        net_outs = self.session.run(self.output_names, {self.input_name : blob})
        input_height = blob.shape[2]
        input_width = blob.shape[3]
        fmc = self.fmc
        for idx, stride in enumerate(self._feat_stride_fpn):
            scores = net_outs[idx]
            bbox_preds = net_outs[idx+fmc]
            bbox_preds = bbox_preds * stride
            if self.use_kps:
                kps_preds = net_outs[idx+fmc*2] * stride
            height = input_height // stride
            width = input_width // stride
            K = height * width
            key = (height, width, stride)
            if key in self.center_cache:
                anchor_centers = self.center_cache[key]
            else:
                anchor_centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape( (-1, 2) )
                if self._num_anchors>1:
                    anchor_centers = np.stack([anchor_centers]*self._num_anchors, axis=1).reshape( (-1,2) )
                if len(self.center_cache)<100:
                    self.center_cache[key] = anchor_centers
            pos_inds = np.where(scores>=threshold)[0]
            bboxes = self.distance2bbox(anchor_centers, bbox_preds)
            pos_scores = scores[pos_inds]
            pos_bboxes = bboxes[pos_inds]
            scores_list.append(pos_scores)
            bboxes_list.append(pos_bboxes)
            if self.use_kps:
                kpss = self.distance2kps(anchor_centers, kps_preds)
                
                kpss = kpss.reshape( (kpss.shape[0], -1, 2) )
                pos_kpss = kpss[pos_inds]
                kpss_list.append(pos_kpss)
        return scores_list, bboxes_list, kpss_list

    def detect(self, img,x_rotation,y_rotation, metric='default'):
        t0 = time.perf_counter()
        ret = []
        im_ratio = float(img.shape[0]) / img.shape[1]
        model_ratio = float(self.input_size[1]) / self.input_size[0]
        if im_ratio>model_ratio:
            new_height = self.input_size[1]
            new_width = int(new_height / im_ratio)
        else:
            new_width = self.input_size[0]
            new_height = int(new_width * im_ratio)
        det_scale = float(new_height) / img.shape[0]
        resized_img = cv2.resize(img, (new_width, new_height))
        det_img = np.zeros( (self.input_size[1], self.input_size[0], 3), dtype=np.uint8 )
        det_img[:new_height, :new_width, :] = resized_img

        scores_list, bboxes_list, kpss_list = self.forward(det_img, self.det_thresh)
        scores = np.vstack(scores_list)
        scores_ravel = scores.ravel()
        order = scores_ravel.argsort()[::-1]
        bboxes = np.vstack(bboxes_list) / det_scale
        if self.use_kps:
            kpss = np.vstack(kpss_list) / det_scale
        pre_det = np.hstack((bboxes, scores)).astype(np.float32, copy=False)
        pre_det = pre_det[order, :]
        keep = self.nms(pre_det)
        det = pre_det[keep, :]
        if self.use_kps:
            kpss = kpss[order,:,:]
            kpss = kpss[keep,:,:]
        else:
            kpss = None
        if self.max_detections > 0 and det.shape[0] > self.max_detections:
            area = (det[:, 2] - det[:, 0]) * (det[:, 3] -
                                                    det[:, 1])
            img_center = img.shape[0] // 2, img.shape[1] // 2
            offsets = np.vstack([
                (det[:, 0] + det[:, 2]) / 2 - img_center[1],
                (det[:, 1] + det[:, 3]) / 2 - img_center[0]
            ])
            offset_dist_squared = np.sum(np.power(offsets, 2.0), 0)
            if metric=='max':
                values = area
            else:
                values = area - offset_dist_squared * 2.0  
            bindex = np.argsort(
                values)[::-1] 
            bindex = bindex[0:self.max_detections]
            det = det[bindex, :]
            if kpss is not None:
                kpss = kpss[bindex, :]
        if det.shape[0]==0:
            pass
        else:
            for i in range(det.shape[0]):
                bbox = det[i,0:4]
                score = det[i,4]
                kps = None
                if kpss is not None:
                    kps = kpss[i]
                face = Face(bbox=bbox, kps=kps,det_score = score)
                face.rotation = get_rotation(face.kps,x_rotation,y_rotation)
                ret.append(face)             
        elapsed = time.perf_counter() - t0
        fps = 1.0 / elapsed if elapsed > 0 else 0.0
        logger.info(f"Face Detection: {len(ret)} face(s) detected in {elapsed*1000:.2f} ms ({fps:.2f} FPS)")
        return ret

    def nms(self,dets):
        thresh = self.nms_thresh
        x1 = dets[:, 0]
        y1 = dets[:, 1]
        x2 = dets[:, 2]
        y2 = dets[:, 3]
        scores = dets[:, 4]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)

            inds = np.where(ovr <= thresh)[0]
            order = order[inds + 1]

        return keep
    
    
