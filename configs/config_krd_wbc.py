from torchvision import transforms
from utils import *
from datetime import datetime
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np

class setting_config:
    """Config cho KRD-WBC Dataset (Binary Segmentation - 2 classes)"""
    
    network = 'hmtunet'
    model_config = {
        'num_classes': 2,  # Binary: background (0) và cell (1)
        'input_channels': 3,
        'depths': [1, 3, 8, 4],
        'num_heads': [2, 4, 8, 16],
        'window_size': [8, 8, 14, 7],
        'dim': 80,
        'in_dim': 32,
        'mlp_ratio': 4,
        'resolution': 512,  # KRD-WBC có ảnh 512x512
        'drop_path_rate': 0.2,
        'load_ckpt_path': 'models/hmt_unet/mambavision_tiny_1k.pth.tar',
        'use_moe_encoder': True,
        'use_moe_decoder': True,
        'moe_experts': 4,
        'moe_topk': 2,
    }

    datasets = 'KRD-WBC'
    data_path = './datasets/KRD-WBCdataset'  # Đường dẫn đến thư mục đã split

    criterion = torch.nn.CrossEntropyLoss()

    pretrained_path = './pre_trained/'
    num_classes = 2  # Binary segmentation
    input_size_h = 512
    input_size_w = 512
    input_channels = 3
    distributed = False
    local_rank = -1
    num_workers = 8
    seed = 42
    world_size = None
    rank = None
    amp = False
    gpu_id = '0'
    batch_size = 8
    epochs = 100

    work_dir = 'results/' + network + '_' + datasets + '_' + datetime.now().strftime('%A_%d_%B_%Y_%Hh_%Mm_%Ss') + '/'

    print_interval = 20
    val_interval = 2
    save_interval = 10
    threshold = 0.5

    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    
    # Augmentation mạnh cho dataset nhỏ (600 ảnh)
    train_transformer = A.Compose([
        A.Resize(height=512, width=512),
        
        # ============ GEOMETRIC TRANSFORMS ============
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.3,
            rotate_limit=30,
            p=0.7,
            border_mode=cv2.BORDER_CONSTANT
        ),
        
        A.ElasticTransform(
            alpha=1,
            sigma=50,
            alpha_affine=50,
            p=0.3,
            border_mode=cv2.BORDER_CONSTANT
        ),
        
        A.GridDistortion(
            num_steps=5,
            distort_limit=0.3,
            p=0.3,
            border_mode=cv2.BORDER_CONSTANT
        ),
        
        A.OpticalDistortion(
            distort_limit=0.3,
            shift_limit=0.3,
            p=0.3,
            border_mode=cv2.BORDER_CONSTANT
        ),
        
        # ============ PIXEL-LEVEL TRANSFORMS ============
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            p=0.5
        ),
        
        A.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1,
            p=0.4
        ),
        
        A.CLAHE(
            clip_limit=4.0,
            tile_grid_size=(8, 8),
            p=0.3
        ),
        
        A.GaussNoise(
            var_limit=(10.0, 50.0),
            p=0.3
        ),
        
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
            A.GaussianBlur(blur_limit=5, p=1.0),
        ], p=0.3),
        
        A.Sharpen(
            alpha=(0.2, 0.5),
            lightness=(0.5, 1.0),
            p=0.3
        ),
        
        A.CoarseDropout(
            max_holes=8,
            max_height=32,
            max_width=32,
            min_holes=3,
            min_height=16,
            min_width=16,
            fill_value=0,
            p=0.3
        ),
        
        # ============ FINAL STEPS ============
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])

    test_transformer = A.Compose([
        A.Resize(height=512, width=512),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])

    opt = 'AdamW'
    if opt == 'AdamW':
        lr = 3e-4
        betas = (0.9, 0.999)
        eps = 1e-8
        weight_decay = 1e-2
        amsgrad = False

    sch = 'CosineAnnealingLR'
    if sch == 'CosineAnnealingLR':
        T_max = 50
        eta_min = 0.00001
        last_epoch = -1
