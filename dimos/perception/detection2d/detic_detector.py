"""Detic-based object detector implementation.

This module provides an implementation of the ObjectDetectorInterface using
the Detic model for open-vocabulary object detection.
"""

import os
import sys
import cv2
import numpy as np
import torch
from typing import List, Optional, Dict, Any

from dimos.core.interfaces.perception import ObjectDetectorInterface, Detection2D
from dimos.perception.base import BaseObjectDetector

# Add Detic to Python path
detic_path = os.path.join(os.path.dirname(__file__), '..', '..', 'models', 'Detic')
if detic_path not in sys.path:
    sys.path.append(detic_path)
    sys.path.append(os.path.join(detic_path, 'third_party/CenterNet2'))

# Detectron2 imports
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog

class DeticDetector(BaseObjectDetector):
    """Object detector implementation using Detic model."""
    
    def __init__(self,
                 model_path: Optional[str] = None,
                 device: str = "cuda",
                 vocabulary: Optional[List[str]] = None,
                 confidence_threshold: float = 0.5,
                 class_filter: Optional[List[str]] = None):
        """Initialize Detic detector.
        
        Args:
            model_path: Path to custom model weights
            device: Device to run inference on ('cuda' or 'cpu')
            vocabulary: Custom vocabulary or dataset name ('lvis', 'objects365', etc.)
            confidence_threshold: Minimum detection confidence
            class_filter: Optional list of classes to detect
        """
        super().__init__(confidence_threshold, class_filter)
        
        # Import Detic modules
        from centernet.config import add_centernet_config
        from detic.config import add_detic_config
        from detic.modeling.utils import reset_cls_test
        from detic.modeling.text.text_encoder import build_text_encoder
        
        # Store functions for later use
        self._reset_cls_test = reset_cls_test
        self._build_text_encoder = build_text_encoder
        
        # Setup configuration
        self.cfg = get_cfg()
        add_centernet_config(self.cfg)
        add_detic_config(self.cfg)
        
        # Load default config
        self.cfg.merge_from_file(os.path.join(
            detic_path,
            "configs/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml"
        ))
        
        # Set model weights
        if model_path is None:
            self.cfg.MODEL.WEIGHTS = 'https://dl.fbaipublicfiles.com/detic/Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.pth'
        else:
            self.cfg.MODEL.WEIGHTS = model_path
            
        # Configure model
        self.cfg.MODEL.DEVICE = device
        self.cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = confidence_threshold
        self.cfg.MODEL.ROI_BOX_HEAD.ZEROSHOT_WEIGHT_PATH = 'rand'
        self.cfg.MODEL.ROI_HEADS.ONE_CLASS_PER_PROPOSAL = True
        
        # Initialize model
        self.predictor = None
        
        # Setup vocabulary
        self._setup_vocabulary(vocabulary or 'lvis')
        
    def _setup_vocabulary(self, vocabulary: str):
        """Setup model vocabulary.
        
        Args:
            vocabulary: Dataset name or list of class names
        """
        if self.predictor is None:
            from detectron2.engine import DefaultPredictor
            self.predictor = DefaultPredictor(self.cfg)
            
        # Handle built-in datasets
        builtin_datasets = {
            'lvis': {
                'metadata': 'lvis_v1_val',
                'classifier': os.path.join(detic_path, 'datasets/metadata/lvis_v1_clip_a+cname.npy')
            },
            'objects365': {
                'metadata': 'objects365_v2_val',
                'classifier': os.path.join(detic_path, 'datasets/metadata/o365_clip_a+cnamefix.npy')
            },
            'openimages': {
                'metadata': 'oid_val_expanded',
                'classifier': os.path.join(detic_path, 'datasets/metadata/oid_clip_a+cname.npy')
            },
            'coco': {
                'metadata': 'coco_2017_val',
                'classifier': os.path.join(detic_path, 'datasets/metadata/coco_clip_a+cname.npy')
            }
        }
        
        if isinstance(vocabulary, str) and vocabulary in builtin_datasets:
            dataset = vocabulary
            metadata = MetadataCatalog.get(builtin_datasets[dataset]['metadata'])
            classifier = builtin_datasets[dataset]['classifier']
            num_classes = len(metadata.thing_classes)
            self.class_names = metadata.thing_classes
        else:
            # Handle custom vocabulary
            if isinstance(vocabulary, str):
                try:
                    with open(vocabulary, 'r') as f:
                        class_names = [line.strip() for line in f if line.strip()]
                except:
                    print(f"Error loading vocabulary from {vocabulary}, using LVIS")
                    return self._setup_vocabulary('lvis')
            else:
                class_names = vocabulary
                
            metadata = MetadataCatalog.get("__unused")
            metadata.thing_classes = class_names
            self.class_names = class_names
            
            # Generate embeddings
            classifier = self._get_clip_embeddings(class_names)
            num_classes = len(class_names)
            
        # Reset model with new vocabulary
        self._reset_cls_test(self.predictor.model, classifier, num_classes)
        
    def _get_clip_embeddings(self, vocabulary: List[str], prompt: str = 'a ') -> np.ndarray:
        """Generate CLIP embeddings for vocabulary.
        
        Args:
            vocabulary: List of class names
            prompt: Prompt prefix for CLIP
            
        Returns:
            Numpy array of embeddings
        """
        text_encoder = self._build_text_encoder(pretrain=True)
        text_encoder.eval()
        texts = [prompt + x for x in vocabulary]
        emb = text_encoder(texts).detach().permute(1, 0).contiguous().cpu()
        return emb
        
    def detect(self, image: np.ndarray) -> List[Detection2D]:
        """Detect objects in an image.
        
        Args:
            image: Input image in BGR format
            
        Returns:
            List of Detection2D objects
        """
        # Run inference
        outputs = self.predictor(image)
        instances = outputs["instances"].to("cpu")
        
        if len(instances) == 0:
            return []
            
        # Extract detections
        boxes = instances.pred_boxes.tensor.numpy()
        class_ids = instances.pred_classes.numpy()
        scores = instances.scores.numpy()
        
        # Convert to Detection2D objects
        detections = []
        for i, box in enumerate(boxes):
            det = Detection2D(
                bbox=box.tolist(),
                class_id=int(class_ids[i]),
                confidence=float(scores[i]),
                class_name=self.class_names[class_ids[i]]
            )
            detections.append(det)
            
        # Apply filtering
        return self._filter_detections(detections)
        
    def get_supported_classes(self) -> List[str]:
        """Get list of supported object classes."""
        return self.class_names.copy()
        
    def cleanup(self):
        """Clean up resources."""
        # Nothing specific to clean up for Detic
        pass