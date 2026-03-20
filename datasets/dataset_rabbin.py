from torch.utils.data import Dataset
import numpy as np
import os
from PIL import Image

import random
import h5py
import torch
from scipy import ndimage
from scipy.ndimage.interpolation import zoom
from torch.utils.data import Dataset
from scipy import ndimage
from PIL import Image

from configs.config_setting import setting_config # debug use only

# Class cho dataset mới: datasets/dataset/{train,test}/{images,masks}
from configs.config_setting_hmtunet import setting_config

class NewFolderDataset(Dataset):
    def __init__(self, root_dir, config, train=True):
        super(NewFolderDataset, self).__init__()
        self.config = config
        if train:
            # Đường dẫn dataset train của bạn
            self.img_dir = os.path.join(root_dir, 'train/images')
            self.mask_dir = os.path.join(root_dir, 'train/masks')
            self.transformer = config.train_transformer
        else:
            # Đường dẫn dataset val/test của bạn
            self.img_dir = os.path.join(root_dir, 'test/images') # Hoặc 'test/images' tùy folder bạn đặt
            self.mask_dir = os.path.join(root_dir, 'test/masks')
            self.transformer = config.test_transformer

        # Kiểm tra xem có thư mục mask không
        self.has_masks = os.path.exists(self.mask_dir) and os.path.isdir(self.mask_dir)
        
        self.img_list = sorted(os.listdir(self.img_dir))
        if self.has_masks:
            self.mask_list = sorted(os.listdir(self.mask_dir))
        else:
            self.mask_list = []
            print(f"Warning: Mask directory not found: {self.mask_dir}")
            print(f"-> Will run inference only (no metrics)")
        
        # Lọc để đảm bảo chỉ lấy ảnh có mask tương ứng (hoặc tất cả ảnh nếu không có mask)
        self.data = []
        if self.has_masks:
            mask_set = set(self.mask_list)
            for img_name in self.img_list:
                if img_name in mask_set:
                    self.data.append(img_name)
                else:
                    print(f"Warning: Mask not found for image {img_name}")
        else:
            # Nếu không có mask, lấy tất cả ảnh
            self.data = self.img_list

    def __getitem__(self, index):
        img_name = self.data[index]
        img_path = os.path.join(self.img_dir, img_name)

        # Load ảnh
        img = np.array(Image.open(img_path).convert('RGB'))
        
        # Load mask nếu có
        if self.has_masks:
            msk_path = os.path.join(self.mask_dir, img_name)
            msk = np.array(Image.open(msk_path).convert('L'))
            # Map mask sang class 0, 1, 2
            msk = setting_config.mask_to_class(msk) 
        else:
            # Nếu không có mask, tạo mask dummy (toàn 0)
            msk = np.zeros((img.shape[0], img.shape[1]), dtype=np.int64)
        
        # Albumentations yêu cầu truyền keyword arguments
        augmented = self.transformer(image=img, mask=msk)
        
        img = augmented['image']
        msk = augmented['mask']
        
        # Albumentations trả về Mask dạng Tensor (H, W) hoặc (H, W, 1)
        # Cần chuyển về LongTensor (int64) cho CrossEntropyLoss
        msk = msk.long()
        
        if msk.ndim == 3:
            msk = msk.squeeze()
            
        return img, msk

    def __len__(self):
        return len(self.data)

# ['CVC-300', 'CVC-ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB']
class Polyp_datasets(Dataset):
    def __init__(self, path_Data, config, train=True, test_dataset = 'CVC-300'):
        super(Polyp_datasets, self)
        if train:
            images_list = sorted(os.listdir(path_Data+'TrainDataset/images/'))
            masks_list = sorted(os.listdir(path_Data+'TrainDataset/masks/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'TrainDataset/images/' + images_list[i]
                mask_path = path_Data+'TrainDataset/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.train_transformer
        else: # test 数据集需要 加 test 数据集的名称
            images_list = sorted(os.listdir(path_Data+'TestDataset/' + test_dataset + '/images/'))
            masks_list = sorted(os.listdir(path_Data+'TestDataset/' + test_dataset + '/masks/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'TestDataset/' + test_dataset + '/images/' + images_list[i]
                mask_path = path_Data+'TestDataset/' + test_dataset + '/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.test_transformer
        
    def __getitem__(self, index):
        img_path, msk_path = self.data[index]
        img = np.array(Image.open(img_path).convert('RGB'))
        # isic 数据集未做二值化处理
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        img, msk = self.transformer((img, msk))
        return img, msk

    def __len__(self):
        return len(self.data)

# ['isic17', 'isic18']
class Isic_datasets(Dataset):
    def __init__(self, path_Data, config, train=True, test_dataset = 'isic17'):
        super(Isic_datasets, self)
        if train:
            images_list = sorted(os.listdir(path_Data+'train/images/'))
            masks_list = sorted(os.listdir(path_Data+'train/masks/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'train/images/' + images_list[i]
                mask_path = path_Data+'train/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.train_transformer
        else: # test 数据集需要 加 test 数据集的名称
            images_list = sorted(os.listdir(path_Data+'val/' + test_dataset + '/images/'))
            masks_list = sorted(os.listdir(path_Data+'val/' + test_dataset + '/masks/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'val/' + test_dataset + '/images/' + images_list[i]
                mask_path = path_Data+'val/' + test_dataset + '/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.test_transformer
        
    def __getitem__(self, index):
        img_path, msk_path = self.data[index]
        img = np.array(Image.open(img_path).convert('RGB'))
        # isic 数据集未做二值化处理
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        img, msk = self.transformer((img, msk))
        return img, msk

    def __len__(self):
        return len(self.data)







class GIM_datasets(Dataset):
    def __init__(self, path_Data, config, train=True):
        super(GIM_datasets, self)
        if train:
            images_list = sorted(os.listdir(path_Data+'train/image/'))
            masks_list = sorted(os.listdir(path_Data+'train/mask/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'train/image/' + images_list[i]
                mask_path = path_Data+'train/mask/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.train_transformer
        else:
            images_list = sorted(os.listdir(path_Data+'val/image/'))
            masks_list = sorted(os.listdir(path_Data+'val/mask/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'val/image/' + images_list[i]
                mask_path = path_Data+'val/mask/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.test_transformer
        
    def __getitem__(self, index):
        img_path, msk_path = self.data[index]
        img = np.array(Image.open(img_path).convert('RGB'))
        # isic 数据集未做二值化处理
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        img, msk = self.transformer((img, msk))
        return img, msk

    def __len__(self):
        return len(self.data)




class NPY_datasets(Dataset):
    def __init__(self, path_Data, config, train=True):
        super(NPY_datasets, self)
        if train:
            images_list = sorted(os.listdir(path_Data+'train/images/'))
            masks_list = sorted(os.listdir(path_Data+'train/masks/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'train/images/' + images_list[i]
                mask_path = path_Data+'train/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.train_transformer
        else:
            images_list = sorted(os.listdir(path_Data+'val/images/'))
            masks_list = sorted(os.listdir(path_Data+'val/masks/'))
            self.data = []
            for i in range(len(images_list)):
                img_path = path_Data+'val/images/' + images_list[i]
                mask_path = path_Data+'val/masks/' + masks_list[i]
                self.data.append([img_path, mask_path])
            self.transformer = config.test_transformer
        
    def __getitem__(self, index):
        img_path, msk_path = self.data[index]
        img = np.array(Image.open(img_path).convert('RGB'))
        # isic 数据集未做二值化处理
        msk = np.expand_dims(np.array(Image.open(msk_path).convert('L')), axis=2) / 255
        img, msk = self.transformer((img, msk))
        return img, msk

    def __len__(self):
        return len(self.data)
    


def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label


def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = ndimage.rotate(image, angle, order=0, reshape=False)
    label = ndimage.rotate(label, angle, order=0, reshape=False)
    return image, label


class RandomGenerator(object):
    def __init__(self, output_size):
        self.output_size = output_size

    def __call__(self, sample):
        image, label = sample['image'], sample['label']

        if random.random() > 0.5:
            image, label = random_rot_flip(image, label)
        elif random.random() > 0.5:
            image, label = random_rotate(image, label)
        x, y = image.shape
        if x != self.output_size[0] or y != self.output_size[1]:
            image = zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=3)  # why not 3?
            label = zoom(label, (self.output_size[0] / x, self.output_size[1] / y), order=0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.float32))
        sample = {'image': image, 'label': label.long()}
        return sample


class Synapse_dataset(Dataset):
    def __init__(self, base_dir, list_dir, split, transform=None):
        self.transform = transform  # using transform in torch!
        self.split = split
        self.sample_list = open(os.path.join(list_dir, self.split+'.txt')).readlines()
        self.data_dir = base_dir

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        if self.split == "train":
            slice_name = self.sample_list[idx].strip('\n')
            data_path = os.path.join(self.data_dir, slice_name+'.npz')
            data = np.load(data_path)
            image, label = data['image'], data['label']
        else:
            vol_name = self.sample_list[idx].strip('\n')
            filepath = self.data_dir + "/{}.npy.h5".format(vol_name)
            data = h5py.File(filepath)
            image, label = data['image'][:], data['label'][:]

        sample = {'image': image, 'label': label}
        if self.transform:
            sample = self.transform(sample)
        sample['case_name'] = self.sample_list[idx].strip('\n')
        return sample
        
    