import os
import cv2
import numpy as np
import torch
from torch.utils.data.dataset import Dataset
from utils.utils import preprocess_input, cvtColor   # 你原项目里的工具

class HeatMapDataset(Dataset):
    def __init__(self, annotation_lines, dataset_path, random):
        """
        annotation_lines: 每行包含图像文件名（不带后缀）
        dataset_path: 数据集路径，里面有 images/ 和 heatmaps_npy/
        train: 是否训练模式（决定是否做数据增强）
        """
        super(HeatMapDataset, self).__init__()
        self.annotation_lines = annotation_lines
        self.length           = len(annotation_lines)
        self.dataset_path     = dataset_path
        self.random            = random

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        annotation_line = self.annotation_lines[index]
        name            = annotation_line.strip().split()[0]

        # -------------------------------
        #   读取图像 (RGB)
        # -------------------------------
        img_path = os.path.join(self.dataset_path, "jpg", name + ".jpg")
        image    = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"未找到图像: {img_path}")
        image    = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # -------------------------------
        #   读取 heatmap (npy) [2,H,W]
        # -------------------------------
        npy_path = os.path.join(self.dataset_path, "heatmaps_npy", name + ".npy")
        heatmap  = np.load(npy_path).astype(np.float16)  # [2,H,W]

        # -------------------------------
        #   数据增强：翻转
        # -------------------------------
        if self.random:
            if np.random.rand() < 0.5:  # 水平翻转
                image   = np.ascontiguousarray(np.fliplr(image))
                heatmap = np.ascontiguousarray(np.flip(heatmap, axis=2))  # W 方向

            if np.random.rand() < 0.5:  # 垂直翻转
                image   = np.ascontiguousarray(np.flipud(image))
                heatmap = np.ascontiguousarray(np.flip(heatmap, axis=1))  # H 方向

        # -------------------------------
        #   归一化 & 转换维度
        # -------------------------------
        image = preprocess_input(np.array(image, np.float16))
        image = np.transpose(image, (2,0,1))   # [3,H,W]

        return image, heatmap

def heatmap_dataset_collate(batch):
    images   = []
    heatmaps = []
    for img, hm in batch:
        images.append(img)
        heatmaps.append(hm)
    images   = torch.from_numpy(np.array(images)).float()   # [B,3,H,W]
    heatmaps = torch.from_numpy(np.array(heatmaps)).float() # [B,2,H,W]
    return images,heatmaps

