"""
Dataset loader cho KRD-WBC Dataset (Binary Segmentation)
Cấu trúc sau khi split:
    datasets/KRD-WBCdataset/
        train/
            images/
            masks/
        val/
            images/
            masks/
"""

from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image
import torch

class KRDWBCDataset(Dataset):
    """
    Dataset cho KRD-WBC (White Blood Cell Segmentation)
    - 2 classes: background (0) và foreground/cell (1)
    - Mask là grayscale với anti-aliasing, cần threshold
    """
    
    def __init__(self, root_dir, config, train=True):
        """
        Args:
            root_dir: Path đến thư mục split_data (chứa train/ và val/)
            config: Config object chứa transformer
            train: True để load train set, False để load val set
        """
        super(KRDWBCDataset, self).__init__()
        self.config = config
        self.train = train
        
        # Đường dẫn đến ảnh và mask
        subset = 'train' if train else 'val'
        self.img_dir = os.path.join(root_dir, subset, 'images')
        self.mask_dir = os.path.join(root_dir, subset, 'masks')
        
        # Kiểm tra thư mục tồn tại
        if not os.path.exists(self.img_dir):
            raise ValueError(f"Image directory not found: {self.img_dir}")
        if not os.path.exists(self.mask_dir):
            raise ValueError(f"Mask directory not found: {self.mask_dir}")
        
        # Lấy danh sách file
        self.data = sorted([f for f in os.listdir(self.img_dir) if f.endswith(('.jpg', '.png'))])
        
        # Chọn transformer
        if train:
            self.transformer = config.train_transformer
        else:
            self.transformer = config.test_transformer
        
        self.has_masks = True  # Dataset này luôn có mask
        
        print(f"KRD-WBC Dataset loaded: {subset} = {len(self.data)} images")
    
    def mask_to_class(self, mask):
        """
        Convert grayscale mask to binary class labels
        Mask có anti-aliasing nên cần threshold
        
        Args:
            mask: numpy array [H, W] với giá trị 0-255
        
        Returns:
            class_mask: numpy array [H, W] với giá trị 0 hoặc 1
        """
        # Threshold tại 127 để tạo binary mask
        # Pixel > 127 -> class 1 (foreground/cell)
        # Pixel <= 127 -> class 0 (background)
        class_mask = (mask > 127).astype(np.int64)
        return class_mask
    
    def __getitem__(self, index):
        # Lấy tên file (image và mask có cùng tên)
        img_name = self.data[index]
        
        # Với dataset này, mask có tên khác: image1.jpg -> mask1.jpg
        mask_name = img_name.replace('image', 'mask')
        
        img_path = os.path.join(self.img_dir, img_name)
        mask_path = os.path.join(self.mask_dir, mask_name)
        
        # Load ảnh và mask
        img = np.array(Image.open(img_path).convert('RGB'))
        mask_raw = np.array(Image.open(mask_path).convert('L'))
        
        # Convert mask sang class labels (0, 1)
        mask = self.mask_to_class(mask_raw)
        
        # Apply augmentation
        augmented = self.transformer(image=img, mask=mask)
        
        img = augmented['image']
        mask = augmented['mask']
        
        # Ensure mask is LongTensor
        mask = mask.long()
        
        if mask.ndim == 3:
            mask = mask.squeeze()
        
        return img, mask
    
    def __len__(self):
        return len(self.data)


# Nếu muốn test dataset này riêng
if __name__ == '__main__':
    import sys
    sys.path.append('..')
    from configs.config_setting_hmtunet import setting_config
    
    # Test dataset
    dataset = KRDWBCDataset(
        root_dir='datasets/KRD-WBCdataset',
        config=setting_config,
        train=True
    )
    
    print(f"Total samples: {len(dataset)}")
    
    # Test load một sample
    img, mask = dataset[0]
    print(f"Image shape: {img.shape}")
    print(f"Mask shape: {mask.shape}")
    print(f"Mask unique values: {torch.unique(mask)}")
    print(f"Mask dtype: {mask.dtype}")
