import time
import onnxruntime as ort
import os 
import cv2
import numpy as np
from skimage import transform as trans
from multiprocessing.pool import ThreadPool  # kept for CPU-only fallback reference
from face_detector import FaceDetector
import json
import logging

import config

logger = logging.getLogger(__name__)


class Recognizer:
    def __init__(self):
        
        self.model_path = config.FACE_RECOGNIZER_MODEL
        raw_providers = config.RECOGNIZER_PROVIDERS
        self.providers = []
        for p in raw_providers:
            p = tuple(p) if isinstance(p, list) else p
            if p == "CUDAExecutionProvider" and config.RECOGNIZER_GPU_MEM_LIMIT > 0:
                self.providers.append((
                    "CUDAExecutionProvider",
                    {
                        "gpu_mem_limit": config.RECOGNIZER_GPU_MEM_LIMIT,
                        "arena_extend_strategy": config.CUDA_ARENA_STRATEGY,
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "do_copy_in_default_stream": True,
                    },
                ))
            else:
                self.providers.append(p)

        print("Providers for Face Recognition Model:", [p[0] if isinstance(p, tuple) else p for p in self.providers])
        print("Loading the Face recognition model")

        self.session = ort.InferenceSession(self.model_path, providers=self.providers)
        current_providers = self.session.get_providers()

        # Determine if GPU is being used
        using_gpu = 'CUDAExecutionProvider' in current_providers
        if using_gpu:
            print("ONNX Runtime is using a GPU.")
        else:
            print("ONNX Runtime is not using a GPU.")
        print("Face Recognition Model is loaded successfully")
        find_sub = False
        find_mul = False
        
        if find_sub and find_mul:
            
            input_mean = 0.0
            input_std = 1.0
        else:
            input_mean = 127.5
            input_std = 127.5
        self.input_mean = input_mean
        self.input_std = input_std
        input_cfg = self.session.get_inputs()[0]
        self.arcface_dst = np.array(
        [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
        [41.5493, 92.3655], [70.7299, 92.2041]],
        dtype=np.float32)
        input_shape = input_cfg.shape
        input_name = input_cfg.name
        self.input_size = tuple(input_shape[2:4][::-1])
        self.input_shape = input_shape
        outputs = self.session.get_outputs()
        output_names = []
        for out in outputs:
            output_names.append(out.name)
        self.input_name = input_name
        self.output_names = output_names
        assert len(self.output_names)==1
        self.output_shape = outputs[0].shape
        self.warmup_steps = config.RECOGNIZER_WARMUP_STEPS
        self.warmup()
    
    def warmup(self):
        dummy_input = np.random.rand(3,112,112).astype(np.float32)
        dummy_input = np.expand_dims(dummy_input, axis=0) 
        for i in range(self.warmup_steps):
            self.session.run(None,{self.input_name : dummy_input})    

    

    def estimate_norm(self,lmk, image_size=112,mode='arcface'):
        assert lmk.shape == (5, 2)
        assert image_size%112==0 or image_size%128==0
        if image_size%112==0:
            ratio = float(image_size)/112.0
            diff_x = 0
        else:
            ratio = float(image_size)/128.0
            diff_x = 8.0*ratio
        dst = self.arcface_dst * ratio
        dst[:,0] += diff_x
        tform = trans.SimilarityTransform.from_estimate(lmk, dst)
        M = tform.params[0:2, :]
        return M

    def norm_crop(self,img, landmark, image_size=112, mode='arcface'):
        M = self.estimate_norm(landmark, image_size, mode)
        warped = cv2.warpAffine(img, M, (image_size, image_size), borderValue=0.0)
        return warped

    
    def get(self, data):
        img,face = data
        

        if face.rotation is None or not face.rotation[0]:
            print(f"face-Rotation : {face.rotation} and embedding is None")
            face.embedding = None
            return face
        aimg = self.norm_crop(img, landmark=face.kps, image_size=self.input_size[0])
        face.embedding = self.get_feat(aimg).flatten()
        return face
    
    def get_feat(self, imgs):
        if not isinstance(imgs, list):
            imgs = [imgs]
        input_size = self.input_size

        blob = np.stack(imgs)
        blob = blob[..., ::-1] 
        blob = blob.transpose(0, 3, 1, 2)
        blob = np.ascontiguousarray(blob, dtype=np.float32)
        blob = (blob - self.input_mean) * (1.0 / self.input_std)
        
        # blob = cv2.dnn.blobFromImages(imgs, 1.0 / self.input_std, input_size,
        #                               (self.input_mean, self.input_mean, self.input_mean), swapRB=True)
        # with config.GPU_INFERENCE_LOCK:
        net_out = self.session.run(self.output_names, {self.input_name: blob})[0]
        return net_out
    
    def predict(self, img, faces):

        t0 = time.perf_counter()
        if not faces:
            elapsed = time.perf_counter() - t0
            logger.info(f"Face Recognition: 0 face(s) recognized in {elapsed*1000:.2f} ms ({0:.2f} FPS)")
            return []

        for i, face in enumerate(faces):
            if face.rotation is None or not face.rotation[0]:
                print(f"face-Rotation : {face.rotation} and embedding is None")
                face.embedding = None
            else:
                # Process strictly sequentially (N=1) to prevent dynamic batch sizes
                # from forcing ONNX Runtime to allocate separate memory pools for N=1, N=2, N=3...
                # Since N=1 is constant, memory blocks are perfectly reused without leaking.
                aimg = self.norm_crop(img, landmark=face.kps, image_size=self.input_size[0])
                embedding = self.get_feat([aimg])   # shape: (1, 512)
                face.embedding = embedding[0].flatten()

        elapsed = time.perf_counter() - t0
        fps = 1.0 / elapsed if elapsed > 0 else 0.0
        logger.info(f"Face Recognition: {len(faces)} face(s) recognized in {elapsed*1000:.2f} ms ({fps:.2f} FPS)")
        return faces

            
        

if __name__ == '__main__':
    img = cv2.imread("test-images/dog.jpg")
    detector = FaceDetector(model_manager=None)
    faces = detector.detect(img, 30, 30)
    
    recognizer = Recognizer()
    faces = recognizer.predict(img,faces)
    for face in faces:
        for key, value in face.items():
            print(key, value)
    