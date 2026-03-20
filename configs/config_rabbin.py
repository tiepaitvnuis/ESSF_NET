from torchvision import transforms
from utils import *
from datetime import datetime
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np

# ==========================================
# CẤU HÌNH DATASET - THAY ĐỔI Ở ĐÂY
# ==========================================
USE_OLD_DATASET = False  # True: dataset cũ, False: dataset mới

class setting_config:
    @staticmethod
    def mask_to_class(mask):
        """
        Chuyển mask RGB/grayscale sang nhãn class (0, 1, 2)
        Sử dụng khoảng giá trị để an toàn hơn với nhiễu ảnh.
        """
        # Đảm bảo mask là numpy array và bỏ chiều channel nếu có
        mask = np.array(mask)
        if mask.ndim == 3:
            mask = mask[:, :, 0] # Lấy 1 kênh nếu là ảnh RGB/3 kênh
        mask = mask.squeeze()
        
        # Tạo mask kết quả (mặc định là 0 - Nền)
        class_mask = np.zeros_like(mask, dtype=np.int64)
        
        # Sử dụng biến global USE_OLD_DATASET
        if not USE_OLD_DATASET:
            # __________________DATASET MỚI_____________________
            # Dataset mới: pixel values = [0, 100, 255]
            # Class 1: Màu xám (Nhân tế bào) - Giá trị ~100
            # Bắt khoảng từ 50 đến 200 để không bỏ sót pixel nào
            class_mask[(mask >= 50) & (mask <= 200)] = 1

            # Class 2: Màu trắng (Tế bào chất) - Giá trị ~255
            # Bắt các giá trị lớn hơn 200
            class_mask[mask > 200] = 2
        # _____________________________________________________
        else:
            # __________________DATASET CŨ_____________________
            # Dataset cũ: pixel values = [0, 128, 255]
            # Class 2: Màu xám (Tế bào chất) - Giá trị ~128
            class_mask[(mask >= 100) & (mask < 200)] = 2

            # Class 1: Màu trắng (Nhân tế bào) - Giá trị ~255
            class_mask[mask >= 200] = 1
        # _____________________________________________________

        return class_mask


    network = 'hmtunet'
    model_config = {
        'num_classes': 3,  # Số lớp cho segmentation
        'input_channels': 3,
        'depths': [1, 3, 8, 4],
        'num_heads': [2, 4, 8, 16],
        'window_size': [8, 8, 14, 7],
        'dim': 80,
        'in_dim': 32,
        'mlp_ratio': 4,
        'resolution': 224,
        'drop_path_rate': 0.2,
        'load_ckpt_path': 'models/hmt_unet/mambavision_tiny_1k.pth.tar',  # Đường dẫn pretrain nếu có
        # Các tham số mở rộng cho MoE nếu cần
        'use_moe_encoder': True,
        'use_moe_decoder': True,
        'moe_experts': 4,
        'moe_topk': 2,
    }

    datasets = 'BloodCellDataset'  
    if datasets == 'BloodCellDataset':
        data_path = './datasets/dataset'
    else:
        raise Exception('datasets is not right!')

    criterion = torch.nn.CrossEntropyLoss()

    pretrained_path = './pre_trained/'
    num_classes = 3
    input_size_h = 224
    input_size_w = 224
    input_channels = 3
    distributed = False
    local_rank = -1
    num_workers = 8
    seed = 42
    world_size = None
    rank = None
    amp = False
    gpu_id = '0'
    batch_size = 16
    epochs = 100

    work_dir = 'results/' + network + '_' + datasets + '_' + datetime.now().strftime('%A_%d_%B_%Y_%Hh_%Mm_%Ss') + '/'

    print_interval = 20
    val_interval = 2
    save_interval = 10
    threshold = 0.5

    # train_transformer = transforms.Compose([
    #     myNormalize(datasets, train=True),
    #     myToTensor(),
    #     myRandomHorizontalFlip(p=0.5),
    #     myRandomVerticalFlip(p=0.5),
    #     myRandomRotation(p=0.5, degree=[0, 360]),
    #     myResize(input_size_h, input_size_w)
    # ])
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    train_transformer = A.Compose([
        A.Resize(height=224, width=224),
        
        # ============ GEOMETRIC TRANSFORMS ============
        # 1. Random Flip và Rotate
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        
        # 2. ShiftScaleRotate: Tăng cường rotation và scaling
        A.ShiftScaleRotate(
            shift_limit=0.1,      # Thêm shift nhẹ ±10%
            scale_limit=0.3,      # Tăng scale range từ 0.7 đến 1.3
            rotate_limit=30,      # Tăng rotation ±30 độ
            p=0.7,                # Tăng probability
            border_mode=cv2.BORDER_CONSTANT
        ),
        
        # 3. Elastic Transform: Biến dạng đàn hồi (quan trọng cho medical images)
        A.ElasticTransform(
            alpha=1,              # Cường độ biến dạng
            sigma=50,             # Độ mượt của biến dạng
            alpha_affine=50,      # Biến dạng affine
            p=0.3,
            border_mode=cv2.BORDER_CONSTANT
        ),
        
        # 4. Grid Distortion: Biến dạng lưới
        A.GridDistortion(
            num_steps=5,          # Số bước lưới
            distort_limit=0.3,    # Giới hạn biến dạng
            p=0.3,
            border_mode=cv2.BORDER_CONSTANT
        ),
        
        # 5. Optical Distortion: Biến dạng quang học
        A.OpticalDistortion(
            distort_limit=0.3,
            shift_limit=0.3,
            p=0.3,
            border_mode=cv2.BORDER_CONSTANT
        ),
        
        # ============ PIXEL-LEVEL TRANSFORMS ============
        # 6. Brightness & Contrast
        A.RandomBrightnessContrast(
            brightness_limit=0.3,  # ±30% brightness
            contrast_limit=0.3,    # ±30% contrast
            p=0.5
        ),
        
        # 7. Color Jitter (RGB shift)
        A.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.1,
            p=0.4
        ),
        
        # 8. CLAHE: Cân bằng histogram thích ứng (tốt cho medical images)
        A.CLAHE(
            clip_limit=4.0,
            tile_grid_size=(8, 8),
            p=0.3
        ),
        
        # 9. Gaussian Noise
        A.GaussNoise(
            var_limit=(10.0, 50.0),
            p=0.3
        ),
        
        # 10. Blur variations
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
            A.GaussianBlur(blur_limit=5, p=1.0),
        ], p=0.3),
        
        # 11. Sharpen
        A.Sharpen(
            alpha=(0.2, 0.5),
            lightness=(0.5, 1.0),
            p=0.3
        ),
        
        # 12. CoarseDropout: Xóa ngẫu nhiên các vùng (giống Cutout)
        A.CoarseDropout(
            max_holes=8,
            max_height=16,
            max_width=16,
            min_holes=3,
            min_height=8,
            min_width=8,
            fill_value=0,
            p=0.3
        ),
        
        # ============ FINAL STEPS ============
        # Normalize và Convert to Tensor
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])

    test_transformer = A.Compose([
        A.Resize(height=224, width=224),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])

    opt = 'AdamW'
    assert opt in ['Adadelta', 'Adagrad', 'Adam', 'AdamW', 'Adamax', 'ASGD', 'RMSprop', 'Rprop', 'SGD'], 'Unsupported optimizer!'
    if opt == 'AdamW':
        lr = 3e-4
        betas = (0.9, 0.999)
        eps = 1e-8
        weight_decay = 1e-2
        amsgrad = False
    # Thêm các option optimizer khác nếu cần

    sch = 'CosineAnnealingLR'
    if sch == 'CosineAnnealingLR':
        T_max = 50
        eta_min = 0.00001
        last_epoch = -1
    # Thêm các option scheduler khác nếu cần
