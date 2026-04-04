import os
import random
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode


class PascalVOC2012(Dataset):
    """
    Pascal VOC 2012 Dataset for Semantic Segmentation
    
    Args:
        root_dir (str): Path to VOCdevkit/VOC2012 directory
        image_set (str): 'train', 'val', or 'trainval'
        use_segmentation (bool): Whether to load segmentation masks
        image_size (tuple[int, int]): Output image/mask size as (H, W)
        target_type (str): 'one_hot' or 'index'
        ignore_index (int): Ignore label in VOC masks (usually 255)
    """
    
    # 20个类别名称
    CLASSES = [
        'background', 'aeroplane', 'bicycle', 'bird', 'boat',
        'bottle', 'bus', 'car', 'cat', 'chair',
        'cow', 'diningtable', 'dog', 'horse', 'motorbike',
        'person', 'pottedplant', 'sheep', 'sofa', 'train',
        'tvmonitor'
    ]
    
    # 颜色映射用于可视化分割结果
    PALETTE = [
        0, 0, 0,          # background
        128, 0, 0,        # aeroplane
        0, 128, 0,        # bicycle
        128, 128, 0,      # bird
        0, 0, 128,        # boat
        128, 0, 128,      # bottle
        0, 128, 128,      # bus
        128, 128, 128,    # car
        64, 0, 0,         # cat
        192, 0, 0,        # chair
        64, 128, 0,       # cow
        192, 128, 0,      # dining table
        64, 0, 128,       # dog
        192, 0, 128,      # horse
        64, 128, 128,     # motorbike
        192, 128, 128,    # person
        0, 64, 0,         # potted plant
        128, 64, 0,       # sheep
        0, 192, 0,        # sofa
        128, 192, 0,      # train
        0, 64, 128        # tv monitor
    ]
    
    def __init__(self, 
                 root_dir, 
                 image_set='train', 
                 use_segmentation=True,
                 image_size=(512, 512),
                 target_type='one_hot',
                 ignore_index=255):
        
        self.root_dir = root_dir
        self.image_set = image_set
        self.use_segmentation = use_segmentation
        self.image_size = image_size
        self.target_type = target_type
        self.ignore_index = ignore_index
        self.num_classes = len(self.CLASSES)
        self.is_train = image_set == 'train'

        if self.target_type not in {'one_hot', 'index'}:
            raise ValueError("target_type must be 'one_hot' or 'index'")

        self.color_jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        # For semantic segmentation, use official segmentation split.
        split_group = 'Segmentation' if self.use_segmentation else 'Main'
        self.split_file = os.path.join(
            self.root_dir, 'ImageSets', split_group, f'{self.image_set}.txt'
        )

        # 读取ImageSets下的列表文件
        self.image_ids = self._load_image_list()
        
        # 创建索引字典 {image_id: annotation_path}
        self.annotation_dict = {}
        
        if self.use_segmentation:
            self.segmentation_dir = os.path.join(root_dir, 'SegmentationClass')
            for img_id in self.image_ids:
                seg_file = os.path.join(
                    self.segmentation_dir, f'{img_id}.png'
                )
                if os.path.exists(seg_file):
                    self.annotation_dict[img_id] = seg_file

            # Ensure every sample has a valid segmentation mask, otherwise
            # default_collate will fail when a batch contains None targets.
            self.image_ids = [img_id for img_id in self.image_ids if img_id in self.annotation_dict]
        
        print(f"Loaded {len(self.image_ids)} images from {image_set} set")
    
    def _load_image_list(self):
        """从ImageSets/{Segmentation|Main}/{split}.txt中读取图片ID"""
        if not os.path.exists(self.split_file):
            raise FileNotFoundError(f'Split file not found: {self.split_file}')

        with open(self.split_file, 'r') as f:
            lines = f.readlines()

        # Main split lines may contain "imgid +1 -1", segmentation split is "imgid"
        image_ids = [line.split()[0].strip() for line in lines if line.strip()]
        return image_ids

    def __len__(self):
        return len(self.image_ids)

    def _to_one_hot(self, mask_tensor):
        """Convert class-index mask (H, W) to one-hot (C, H, W), handling ignore labels."""
        valid = (mask_tensor >= 0) & (mask_tensor < self.num_classes)
        if self.ignore_index is not None:
            valid = valid & (mask_tensor != self.ignore_index)

        safe_mask = mask_tensor.clone()
        safe_mask[~valid] = 0
        one_hot = torch.nn.functional.one_hot(safe_mask, num_classes=self.num_classes)
        one_hot[~valid] = 0
        return one_hot.permute(2, 0, 1).contiguous().to(torch.long)

    def _apply_joint_transforms(self, image, target=None):
        """Apply synchronized geometric transforms to image and target mask."""
        h, w = self.image_size

        if self.is_train:
            # Random multi-scale augmentation before fixed-size crop.
            # Keep scaled size close to crop size to avoid too many ignore-only padded pixels.
            orig_w, orig_h = image.size
            min_scale_h = h / max(orig_h, 1)
            min_scale_w = w / max(orig_w, 1)
            min_scale = max(min_scale_h, min_scale_w)
            low = max(0.8, min_scale)
            high = max(1.5, low)
            scale = random.uniform(low, high)
            scaled_h = max(h, int(orig_h * scale) + 1)
            scaled_w = max(w, int(orig_w * scale) + 1)
            image = TF.resize(image, [scaled_h, scaled_w], interpolation=InterpolationMode.BILINEAR)
            if target is not None:
                target = TF.resize(target, [scaled_h, scaled_w], interpolation=InterpolationMode.NEAREST)

            # 前景中心裁剪 (Foreground-centric crop)：50%的概率强制裁剪包含前景物体的区域
            crop_h, crop_w = h, w
            if target is not None and random.random() < 0.5:
                t_np = np.array(target)
                # 寻找是前景（非背景0，非忽略255）且在合法类别内像素
                valid_fg = (t_np > 0) & (t_np < self.num_classes) & (t_np != self.ignore_index)
                if valid_fg.any():
                    ys, xs = np.where(valid_fg)
                    idx = random.randint(0, len(ys) - 1)
                    cy, cx = ys[idx], xs[idx]
                    
                    # 计算安全的裁剪边界，确保 (cy, cx) 落入裁剪区域中
                    i_min = max(0, cy - crop_h + 1)
                    i_max = min(scaled_h - crop_h, cy)
                    j_min = max(0, cx - crop_w + 1)
                    j_max = min(scaled_w - crop_w, cx)
                    
                    i = random.randint(i_min, i_max) if i_max >= i_min else 0
                    j = random.randint(j_min, j_max) if j_max >= j_min else 0
                else:
                    i, j, _, _ = transforms.RandomCrop.get_params(image, output_size=(crop_h, crop_w))
            else:
                i, j, _, _ = transforms.RandomCrop.get_params(image, output_size=(crop_h, crop_w))

            image = TF.crop(image, i, j, crop_h, crop_w)
            if target is not None:
                target = TF.crop(target, i, j, crop_h, crop_w)

            if random.random() < 0.5:
                image = TF.hflip(image)
                if target is not None:
                    target = TF.hflip(target)
            image = self.color_jitter(image)
        else:
            image = TF.resize(image, [h, w], interpolation=InterpolationMode.BILINEAR)
            if target is not None:
                target = TF.resize(target, [h, w], interpolation=InterpolationMode.NEAREST)

        image = TF.to_tensor(image)
        image = self.normalize(image)
        return image, target
    
    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        
        # 加载图像
        img_path = os.path.join(
            self.root_dir, 'JPEGImages', f'{img_id}.jpg'
        )
        image = Image.open(img_path).convert('RGB')
        
        # 加载分割掩码
        target = None
        if self.use_segmentation and img_id in self.annotation_dict:
            target_path = self.annotation_dict[img_id]
            target = Image.open(target_path).convert('P')
        elif self.use_segmentation:
            raise RuntimeError(f'Missing segmentation mask for image_id={img_id}')
        
        # 应用内部变换（图像与掩码几何变换保持同步）
        image, target = self._apply_joint_transforms(image, target)
        
        if target is not None:
            target_np = np.array(target, dtype=np.uint8)
            target_tensor = torch.as_tensor(target_np, dtype=torch.long)
            if self.target_type == 'one_hot':
                target = self._to_one_hot(target_tensor)
            else:
                target = target_tensor
        
        return {
            'image': image,
            'target': target,
            'image_id': img_id
        }
    
    @staticmethod
    def get_class_colors():
        """返回类别颜色映射"""
        n_classes = len(PascalVOC2012.CLASSES)
        color_table = np.zeros((n_classes, 3), dtype=np.uint8)
        color_table[:] = np.asarray(PascalVOC2012.PALETTE).reshape(-1, 3)
        return color_table

# ==================== 使用示例 ====================

if __name__ == '__main__':

    # 初始化数据集
    dataset_train = PascalVOC2012(
        root_dir='your/path/to/VOCdevkit/VOC2012',
        image_set='train',
        use_segmentation=True,
        image_size=(512, 512),
        target_type='one_hot'
    )
    
    dataset_val = PascalVOC2012(
        root_dir='your/path/to/VOCdevkit/VOC2012',
        image_set='val',
        use_segmentation=True,
        image_size=(512, 512),
        target_type='one_hot'
    )
    
    # 创建DataLoader
    loader_train = DataLoader(dataset_train, batch_size=4, shuffle=True, num_workers=4)
    loader_val = DataLoader(dataset_val, batch_size=4, shuffle=False, num_workers=4)
    
    # 测试数据加载
    for batch in loader_train:
        imgs = batch['image']        # shape: (4, 3, H, W)
        targets = batch['target']    # shape: (4, 21, H, W)
        ids = batch['image_id']      # ['img1', 'img2', ...]
        break
    
    print("✓ Successfully loaded VOC 2012 dataset!")
    print(f"Training batch image shape: {imgs.shape}")
    print(f"Training batch target shape: {targets.shape}")
    print(f"Classes: {dataset_train.CLASSES}")