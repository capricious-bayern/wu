#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
流式视频训练脚本 - 不保存.pt文件的实时训练
直接从MP4视频文件中提取帧进行训练，无需预先保存图片
支持四阶段渐进式训练策略
"""

import os
import json
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import timm
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from datetime import datetime
import logging
from pathlib import Path
import cv2
import random
from collections import defaultdict
import glob
from sklearn.model_selection import train_test_split
from facenet_pytorch import MTCNN
from ultralytics import YOLO
from safetensors.torch import load_file
import torch.nn.functional as F
from contrastive_learning_module import ContrastiveLearningManager, create_contrastive_learning_manager
import torch.multiprocessing as mp
import hashlib
from ShapeRegularizerModule import ShapeRegularizerModule

# 设置环境变量
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

class BiasMonitor:
    """偏向监控和自动调整类"""
    def __init__(self, initial_pos_weight=1.0, adjustment_factor=1.2, patience=3, min_weight=0.1, max_weight=10.0):
        self.pos_weight = initial_pos_weight
        self.adjustment_factor = adjustment_factor
        self.patience = patience
        self.min_weight = min_weight
        self.max_weight = max_weight
        
        # 监控历史
        self.history = {
            'epochs': [],
            'fake_precision': [],
            'fake_recall': [],
            'real_precision': [],
            'real_recall': [],
            'pos_weights': [],
            'bias_types': []  # 添加偏向类型历史记录
        }
        
        # 偏向检测
        self.consecutive_bias_count = 0
        self.last_adjustment_epoch = 0
        
    def update_metrics(self, epoch, y_true, y_pred):
        """更新指标并检测偏向"""
        from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
        
        # 计算精确率和召回率
        precision, recall, _, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
        
        # 确保有两个类别的指标
        if len(precision) >= 2 and len(recall) >= 2:
            real_precision, fake_precision = precision[0], precision[1]
            real_recall, fake_recall = recall[0], recall[1]
        else:
            # 如果只有一个类别被预测，设置默认值
            if len(set(y_pred)) == 1:
                if y_pred[0] == 0:  # 全部预测为真实
                    real_precision, fake_precision = 1.0 if 0 in y_true else 0.0, 0.0
                    real_recall, fake_recall = sum(y_true == 0) / len(y_true), 0.0
                else:  # 全部预测为伪造
                    real_precision, fake_precision = 0.0, 1.0 if 1 in y_true else 0.0
                    real_recall, fake_recall = 0.0, sum(y_true == 1) / len(y_true)
            else:
                real_precision = fake_precision = real_recall = fake_recall = 0.0
        
        # 检测偏向
        bias_detected, bias_type = self._detect_bias(real_precision, real_recall, fake_precision, fake_recall)
        
        # 更新历史
        self.history['epochs'].append(epoch)
        self.history['fake_precision'].append(fake_precision)
        self.history['fake_recall'].append(fake_recall)
        self.history['real_precision'].append(real_precision)
        self.history['real_recall'].append(real_recall)
        self.history['pos_weights'].append(self.pos_weight)
        self.history['bias_types'].append(bias_type)  # 记录偏向类型
        
        return {
            'real_precision': real_precision,
            'real_recall': real_recall,
            'fake_precision': fake_precision,
            'fake_recall': fake_recall,
            'bias_detected': bias_detected,
            'bias_type': bias_type,
            'pos_weight': self.pos_weight
        }
    
    def _detect_bias(self, real_precision, real_recall, fake_precision, fake_recall):
        """检测模型偏向"""
        # 极端偏向检测：完全无法识别某一类
        if real_recall == 0.0 and fake_recall > 0.9:
            return True, "extreme_fake_bias"  # 极端假样本偏向
        elif fake_recall == 0.0 and real_recall > 0.9:
            return True, "extreme_real_bias"  # 极端真样本偏向
        
        # 偏向假样本：假样本召回率很高但精确率很低（大量误报）
        fake_bias_threshold = 0.8  # 假样本召回率阈值
        precision_threshold = 0.6  # 精确率阈值
        
        # 偏向真样本：真样本召回率很高但假样本召回率很低（更严格的检测）
        real_bias_threshold = 0.85  # 降低真样本召回率阈值，更早检测偏向
        fake_recall_threshold = 0.4   # 提高假样本召回率阈值，更严格要求
        
        # 额外检测：真样本精确率过高且假样本精确率过低
        real_precision_threshold = 0.9  # 真样本精确率阈值
        fake_precision_threshold = 0.3  # 假样本精确率阈值
        
        if fake_recall > fake_bias_threshold and fake_precision < precision_threshold:
            return True, "fake_bias"  # 偏向假样本
        elif (real_recall > real_bias_threshold and fake_recall < fake_recall_threshold) or \
             (real_precision > real_precision_threshold and fake_precision < fake_precision_threshold):
            return True, "real_bias"  # 偏向真样本
        else:
            return False, "balanced"
    
    def adjust_weight(self, epoch, bias_type):
        """根据偏向类型调整权重"""
        if epoch - self.last_adjustment_epoch < 2:  # 避免频繁调整
            return False, "调整间隔太短，跳过"
        
        old_weight = self.pos_weight
        
        # 检查是否需要激进调整（连续偏向同一类型）
        recent_bias_types = self.history['bias_types'][-5:]  # 获取最近5次的偏向类型
        recent_fake_bias = sum(1 for bias_type in recent_bias_types if bias_type == 'fake_bias')
        recent_real_bias = sum(1 for bias_type in recent_bias_types if bias_type == 'real_bias')
        
        fake_aggressive_mode = recent_fake_bias >= 3
        real_aggressive_mode = recent_real_bias >= 3
        
        if bias_type == "fake_bias":
            # 假样本偏向：模型倾向于预测为假，真样本召回率低。需要增加pos_weight来提高真样本的权重。
            if fake_aggressive_mode:
                # 激进调整：使用更大的调整因子
                adjustment_factor = self.adjustment_factor * 1.5
                action = "激进增加pos_weight以减少严重假样本偏向"
            else:
                adjustment_factor = self.adjustment_factor
                action = "增加pos_weight以减少假样本偏向"
            
            self.pos_weight = min(self.max_weight, self.pos_weight * adjustment_factor)
            
        elif bias_type == "real_bias":
            # 真样本偏向：模型倾向于预测为真，假样本召回率低。需要降低pos_weight来降低真样本的权重。
            if real_aggressive_mode:
                # 激进调整：使用更大的调整因子
                adjustment_factor = self.adjustment_factor * 1.5
                action = "激进降低pos_weight以减少严重真样本偏向"
            else:
                adjustment_factor = self.adjustment_factor
                action = "降低pos_weight以减少真样本偏向"
            
            self.pos_weight = max(self.min_weight, self.pos_weight / adjustment_factor)
        else:
            return False, "无需调整"
        
        self.last_adjustment_epoch = epoch
        status_msg = f"{action} ({old_weight:.3f} -> {self.pos_weight:.3f})"
        if (fake_aggressive_mode and bias_type == "fake_bias") or (real_aggressive_mode and bias_type == "real_bias"):
            status_msg += " [激进模式]"
        
        return True, status_msg
    
    def should_early_stop(self, patience_epochs=5):
        """检查是否应该早停"""
        if len(self.history['epochs']) < patience_epochs:
            return False
        
        # 检查最近几个epoch的假样本召回率是否持续很低
        recent_fake_recalls = self.history['fake_recall'][-patience_epochs:]
        if all(recall < 0.1 for recall in recent_fake_recalls):
            return True
        
        return False
    
    def get_current_weight_tensor(self, device):
        """获取当前权重的tensor"""
        return torch.tensor([self.pos_weight]).to(device)
    
    def print_status(self, epoch, metrics):
        """打印当前状态"""
        print(f"\n📊 第{epoch}轮偏向监控:")
        print(f"  真实样本 - 精确率: {metrics['real_precision']:.3f}, 召回率: {metrics['real_recall']:.3f}")
        print(f"  伪造样本 - 精确率: {metrics['fake_precision']:.3f}, 召回率: {metrics['fake_recall']:.3f}")
        print(f"  当前pos_weight: {metrics['pos_weight']:.3f}")
        
        if metrics['bias_detected']:
            bias_type = metrics['bias_type']
            if 'extreme' in bias_type:
                prefix = "极端"
                bias_type = bias_type.replace('extreme_', '')
            else:
                prefix = ""
            
            if bias_type == "fake_bias":
                bias_type_name = f"{prefix}偏向假样本"
            elif bias_type == "real_bias":
                bias_type_name = f"{prefix}偏向真样本"
            else:
                bias_type_name = "未知偏向"
                
            print(f"  ⚠️ 检测到{bias_type_name}！")
        else:
            print(f"  ✅ 模型预测相对平衡")
    
    def emergency_reset(self, epoch, reason="严重偏向检测", bias_type=None):
        """紧急重置权重到安全值"""
        old_weight = self.pos_weight
        
        # 修正逻辑：优先检查最严重的"极端偏向"
        if bias_type == "extreme_fake_bias" or "极端假样本偏向" in reason:
            # 极端假样本偏向：模型倾向于预测为假。需要降低pos_weight来减少对假样本的倾向。
            self.pos_weight = 0.1
            reset_type = "极端假样本偏向重置"
        elif bias_type == "extreme_real_bias" or "极端真样本偏向" in reason:
            # 极端真样本偏向：模型倾向于预测为真。需要增加pos_weight来加强对假样本的识别。
            self.pos_weight = 10.0
            reset_type = "极端真样本偏向重置"
        elif bias_type == "fake_bias" or "假样本" in reason:
            # 一般假样本偏向：适度降低pos_weight
            self.pos_weight = 0.5
            reset_type = "假样本偏向重置"
        elif bias_type == "real_bias" or "真样本" in reason:
            # 真样本偏向：适度提高pos_weight
            self.pos_weight = 3.0
            reset_type = "真样本偏向重置"
        else:
            # 未知或默认情况，恢复到初始值
            self.pos_weight = 1.0
            reset_type = "未知偏向重置"
        
        self.last_adjustment_epoch = epoch
        
        # 记录紧急重置
        reset_info = {
            'epoch': epoch,
            'reason': reason,
            'old_weight': old_weight,
            'new_weight': self.pos_weight,
            'action': 'emergency_reset',
            'reset_type': reset_type
        }
        
        if 'emergency_resets' not in self.history:
            self.history['emergency_resets'] = []
        self.history['emergency_resets'].append(reset_info)
        
        return f"🚨 紧急重置权重: {old_weight:.3f} -> {self.pos_weight:.3f} (原因: {reason})"

class SpatialAttention(nn.Module):
    """空间注意力机制模块"""
    def __init__(self, in_channels):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # 兼容2D输入：如果是(B, hidden_dim)，直接返回（或可扩展为通道注意力）
        if x.dim() == 2:
            return x
        
        # x shape: (batch_size, seq_len, hidden_dim)
        batch_size, seq_len, hidden_dim = x.shape
        
        # 重塑为空间维度进行注意力计算
        patch_tokens = x[:, 1:, :]  # 去除CLS
        n_patches = patch_tokens.size(1)
        patch_size = int(np.sqrt(n_patches))
        
        if patch_size * patch_size != n_patches:
            # 非完全平方：退化为对patch token的均值池化，再与CLS拼接或直接返回特征
            return torch.mean(patch_tokens, dim=1)
        
        cls_token = x[:, 0:1, :]  # CLS token
        patches = patch_tokens.view(batch_size, patch_size, patch_size, hidden_dim)
        patches = patches.permute(0, 3, 1, 2)  # (B, C, H, W)
        
        # 计算空间注意力
        attention = self.conv(patches)  # (B, 1, H, W)
        attention = self.sigmoid(attention)
        
        # 应用注意力
        attended_patches = patches * attention
        
        # 全局平均池化得到图像级特征
        output = torch.mean(attended_patches, dim=(2, 3))  # (B, hidden_dim)
        return output

# IdentityMemoryBank 已移动到 contrastive_learning_module.py

# ProjectionHead 已移动到 contrastive_learning_module.py

class BinaryClassificationHead(nn.Module):
    def __init__(self, in_dim=768):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        # 修复: 移除sigmoid，返回raw logits以匹配BCEWithLogitsLoss
        return x

class ViTEncoder(nn.Module):
    def __init__(self, model_name, pretrained=True, pretrained_path=None):
        super().__init__()
        if pretrained_path and os.path.exists(pretrained_path):
            print(f"🔄 Loading custom pretrained model from: {pretrained_path}")
            self.model = timm.create_model(model_name, pretrained=False, num_classes=0)
            try:
                state_dict = load_file(pretrained_path)
                missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
                print(f"✅ Custom pretrained model loaded successfully!")
                if missing_keys:
                    print(f"  - Missing keys: {len(missing_keys)}")
                if unexpected_keys:
                    print(f"  - Unexpected keys: {len(unexpected_keys)}")
            except Exception as e:
                print(f"❌ Failed to load custom pretrained model: {e}")
                print(f"🔄 Falling back to timm default pretrained weights.")
                self.model = timm.create_model(model_name, pretrained=True, num_classes=0)
        else:
            print(f"🔄 Loading model with timm default pretrained weights: {model_name}")
            self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
            print(f"✅ Timm model loaded successfully!")

    def forward(self, x):
        return self.model(x)

class StreamingViTClassifier(nn.Module):
    def __init__(self, model_name='vit_base_patch16_224.augreg2_in21k_ft_in1k', pretrained=True, pretrained_path=None, projection_dim=128):
        super().__init__()
        self.face_encoder = ViTEncoder(model_name, pretrained=pretrained, pretrained_path=pretrained_path)
        self.body_encoder = ViTEncoder(model_name, pretrained=pretrained, pretrained_path=pretrained_path)
        
        device = next(self.face_encoder.parameters()).device
        self.contrastive_manager = create_contrastive_learning_manager(
            feature_dim=768, 
            projection_dim=projection_dim,
            device=device
        )
        self.face_spatial_attention = SpatialAttention(768)
        self.body_spatial_attention = ShapeRegularizerModule(in_channels=768)
        self.classifier = BinaryClassificationHead()
        self.use_spatial_attn = False

    def forward(self, face_x, body_x, return_features=False):
        face_feat = self.face_encoder(face_x)
        body_feat = self.body_encoder(body_x)

        if self.use_spatial_attn:
            # Face branch uses original SpatialAttention
            face_feat = self.face_spatial_attention(face_feat)

            # Body branch uses ShapeRegularizerModule
            # 1. Reshape from (B, S, D) to (B, D, H, W)
            batch_size, seq_len, hidden_dim = body_feat.shape
            patch_tokens = body_feat[:, 1:, :]  # Exclude CLS token
            n_patches = patch_tokens.size(1)
            
            patch_size = int(np.sqrt(n_patches))
            if patch_size * patch_size != n_patches:
                body_feat = torch.mean(patch_tokens, dim=1)
            else:
                patches = patch_tokens.view(batch_size, patch_size, patch_size, hidden_dim)
                patches = patches.permute(0, 3, 1, 2)

                # 2. Apply ShapeRegularizerModule
                attended_patches, _ = self.body_spatial_attention(patches)

                # 3. Global average pooling to get (B, D) feature vector
                body_feat = torch.mean(attended_patches, dim=(2, 3))

        # After attention, face_feat and body_feat are both (B, D)
        face_proj = self.contrastive_manager.projection_head(face_feat)
        body_proj = self.contrastive_manager.projection_head(body_feat)
        
        logits = self.classifier(face_feat)
        
        if return_features:
            return logits, face_feat, body_feat, face_proj, body_proj
        return logits
    
    def reset_bn_stats(self):
        """重置批归一化层统计信息"""
        def reset_bn_stats(module):
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm)):
                if hasattr(module, 'running_mean') and module.running_mean is not None:
                    module.running_mean.zero_()
                if hasattr(module, 'running_var') and module.running_var is not None:
                    module.running_var.fill_(1)
                if hasattr(module, 'num_batches_tracked') and module.num_batches_tracked is not None:
                    module.num_batches_tracked.zero_()
        
        self.face_encoder.apply(reset_bn_stats)
        self.body_encoder.apply(reset_bn_stats)
        print("  🔄 已重置归一化层统计信息")
    
    def get_param_groups(self, head_lr, backbone_lr):
        """获取分层学习率的参数组"""
        head_params = []
        backbone_params = []
        
        # 分类头和投影头参数
        for module in [self.classifier, self.contrastive_manager.projection_head, self.face_spatial_attention, self.body_spatial_attention]:
            head_params.extend(list(module.parameters()))
        
        # 修复: 使用具体的encoder参数，而非未定义的backbone
        for encoder in [self.face_encoder, self.body_encoder]:
            for param in encoder.parameters():
                if param.requires_grad:
                    backbone_params.append(param)
        
        return [
            {'params': head_params, 'lr': head_lr},
            {'params': backbone_params, 'lr': backbone_lr}
        ]

class StreamingVideoDataset(Dataset):
    """流式视频数据集 - 直接从视频文件提取帧，支持身份ID提取，使用MTCNN和YOLO预处理"""
    
    def __init__(self, video_configs, transform=None, frames_per_video=1):
        """
        Args:
            video_configs: 视频配置列表，每个元素包含 {'video_path', 'label', 'frame_indices'}
            transform: 图像变换
            frames_per_video: 每个视频提取的帧数
        """
        self.video_configs = video_configs
        self.transform = transform
        self.frames_per_video = frames_per_video
        
        # 初始化设备
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"🖥️  数据预处理设备: {self.device}")
        
        # 初始化MTCNN (面部检测)
        print(f"🔄 初始化MTCNN面部检测器...")
        self.mtcnn = MTCNN(
            image_size=224, 
            margin=0, 
            min_face_size=20, 
            thresholds=[0.6, 0.7, 0.7], 
            factor=0.709, 
            post_process=True, 
            select_largest=True, 
            device=self.device
        )
        print(f"✅ MTCNN初始化完成 (设备: {self.device})")
        
        # 初始化YOLO (人体分割)
        print(f"🔄 初始化YOLO人体分割器...")
        self.yolo = YOLO('yolov8n-seg.pt', verbose=False)
        # 将YOLO模型移到GPU
        if self.device == 'cuda':
            self.yolo.to(self.device)
        print(f"✅ YOLO初始化完成 (设备: {self.device})")
        
        # 展开所有帧
        self.frame_samples = []
        for config in video_configs:
            video_path = config['video_path']
            label = config['label']
            frame_indices = config.get('frame_indices', list(range(frames_per_video)))
            
            # 从文件名提取身份ID
            identity_id = self._extract_identity_id(video_path)
            
            for frame_idx in frame_indices:
                self.frame_samples.append({
                    'video_path': video_path,
                    'frame_idx': frame_idx,
                    'label': label,
                    'identity_id': identity_id
                })
        
        print(f"流式数据集初始化完成: {len(self.frame_samples)} 个样本")
    
    def _extract_identity_id(self, video_path):
        """从视频路径提取身份ID"""
        try:
            filename = os.path.basename(video_path)
            if '_' in filename:
                identity_id = filename.split('_')[0]
            else:
                identity_id = os.path.splitext(filename)[0]
            return identity_id
        except:
            return None
        
    def __len__(self):
        return len(self.frame_samples)
        
    def __getitem__(self, idx):
        sample = self.frame_samples[idx]
        video_path = sample['video_path']
        frame_idx = sample['frame_idx']
        label = sample['label']
        identity_id = sample['identity_id']
        
        face_image, body_image = self._extract_frame(video_path, frame_idx)
        
        if self.transform:
            face_image = self.transform(face_image)
            body_image = self.transform(body_image)
        
        return face_image, body_image, torch.tensor(label), identity_id
    
    def _extract_frame(self, video_path, frame_idx):
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames == 0:
                raise ValueError(f"无法读取视频: {video_path}")
            actual_frame_idx = min(frame_idx, total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, actual_frame_idx)
            ret, frame = cap.read()
            cap.release()
            if not ret:
                raise ValueError(f"无法读取帧 {actual_frame_idx} from {video_path}")
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame)
            
            # 步骤1: YOLO检测人物区域
            person_region = None
            person_mask = None
            try:
                results = self.yolo(pil_frame, verbose=False)
                if results and len(results) > 0 and results[0].masks is not None:
                    mask = results[0].masks.data[0].cpu().numpy()
                    # 确保mask尺寸与frame匹配
                    if mask.shape != frame.shape[:2]:
                        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
                    # 获取人物边界框
                    y, x = np.where(mask > 0.5)
                    if len(y) > 0 and len(x) > 0:
                        min_y, max_y, min_x, max_x = y.min(), y.max(), x.min(), x.max()
                        person_region = frame[min_y:max_y, min_x:max_x]
                        person_mask = mask[min_y:max_y, min_x:max_x]
                        person_bbox = (min_x, min_y, max_x, max_y)
            except Exception as e:
                print(f"  ⚠️ YOLO人物检测失败: {e}")
            
            # 步骤2: 在人物区域内检测人脸
            face_image = Image.new('RGB', (224, 224), (0, 0, 0))
            face_bbox_in_person = None
            
            if person_region is not None:
                try:
                    person_pil = Image.fromarray(person_region)
                    faces, _ = self.mtcnn.detect(person_pil)
                    if faces is not None and len(faces) > 0:
                        # 获取最大的人脸
                        face_box = faces[0]  # [x1, y1, x2, y2]
                        x1, y1, x2, y2 = [int(coord) for coord in face_box]
                        # 确保坐标在人物区域内
                        x1 = max(0, min(x1, person_region.shape[1]))
                        y1 = max(0, min(y1, person_region.shape[0]))
                        x2 = max(0, min(x2, person_region.shape[1]))
                        y2 = max(0, min(y2, person_region.shape[0]))
                        
                        if x2 > x1 and y2 > y1:
                            face_crop = person_region[y1:y2, x1:x2]
                            if face_crop.size > 0:
                                face_bbox_in_person = (x1, y1, x2, y2)
                                # 保持比例缩放到224x224
                                face_image = self._resize_with_padding(face_crop, 224, 224)
                except Exception as e:
                    print(f"  ⚠️ MTCNN人脸检测失败: {e}")
            
            # 步骤3: 从人脸框最下边界以下裁剪身体（脖子以下）
            body_image = Image.new('RGB', (224, 224), (0, 0, 0))
            
            if person_region is not None and person_mask is not None:
                try:
                    # 创建身体mask（从人脸框下边界开始）
                    body_mask = person_mask.copy()
                    if face_bbox_in_person is not None:
                        x1, y1, x2, y2 = face_bbox_in_person
                        # 将人脸框最下边界以上的所有区域在身体mask中设为0
                        body_mask[:y2, :] = 0  # 保留y2以下的部分（脖子以下）
                    
                    # 应用身体mask到人物区域
                    body_region = person_region.copy()
                    for c in range(3):
                        body_region[:, :, c] = body_region[:, :, c] * body_mask
                    
                    # 获取身体的有效区域
                    y, x = np.where(body_mask > 0.5)
                    if len(y) > 0 and len(x) > 0:
                        min_y, max_y, min_x, max_x = y.min(), y.max(), x.min(), x.max()
                        body_crop = body_region[min_y:max_y, min_x:max_x]
                        if body_crop.size > 0:
                            # 保持比例缩放到224x224
                            body_image = self._resize_with_padding(body_crop, 224, 224)
                except Exception as e:
                    print(f"  ⚠️ 身体区域处理失败: {e}")
            
            return face_image, body_image
            
        except Exception as e:
            print(f"提取帧失败: {video_path}, frame {frame_idx}, error: {e}")
            return Image.new('RGB', (224, 224), (0, 0, 0)), Image.new('RGB', (224, 224), (0, 0, 0))
    
    def _resize_with_padding(self, image_array, target_w, target_h):
        """保持比例缩放图像并用黑色填充到目标尺寸"""
        h, w = image_array.shape[:2]
        if h == 0 or w == 0:
            return Image.new('RGB', (target_w, target_h), (0, 0, 0))
        
        # 计算缩放比例
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # 缩放图像
        if new_w > 0 and new_h > 0:
            resized = cv2.resize(image_array, (new_w, new_h))
            
            # 创建黑色背景
            padded = np.zeros((target_h, target_w, 3), dtype=np.uint8)
            
            # 计算居中位置
            pad_h = (target_h - new_h) // 2
            pad_w = (target_w - new_w) // 2
            
            # 将缩放后的图像放到中心
            padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized
            
            return Image.fromarray(padded)
        else:
            return Image.new('RGB', (target_w, target_h), (0, 0, 0))


class DetectionCache:
    """检测结果缓存管理器"""
    
    def __init__(self, cache_dir="./detection_cache", device='cuda'):
        """
        初始化检测缓存管理器
        
        Args:
            cache_dir: 缓存目录，保存检测框坐标文件
            device: 检测设备
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        
        # 静默初始化，不输出任何信息
        
        # 初始化检测模型
        self._init_detectors()
        
        # 缓存文件路径
        self.detection_cache_file = self.cache_dir / "detection_boxes.json"
        self.video_hash_file = self.cache_dir / "video_hashes.json"
        
        # 加载已有缓存
        self.detection_cache = self._load_cache()
        self.video_hashes = self._load_video_hashes()
        
    def _init_detectors(self):
        """初始化MTCNN和YOLO检测器"""
        # 静默初始化
        
        # 初始化MTCNN (面部检测)
        self.mtcnn = MTCNN(
            image_size=224, 
            margin=0, 
            min_face_size=20, 
            thresholds=[0.6, 0.7, 0.7], 
            factor=0.709, 
            post_process=True, 
            select_largest=True, 
            device=self.device
        )
        print("✅ MTCNN初始化完成")
        
        # 初始化YOLO (人体分割)
        self.yolo = YOLO('yolov8n-seg.pt', verbose=False)
        if self.device == 'cuda':
            self.yolo.to(self.device)
        print("✅ YOLO初始化完成")
        
    def _load_cache(self):
        """加载检测缓存"""
        if self.detection_cache_file.exists():
            try:
                with open(self.detection_cache_file, 'r', encoding='utf-8') as f:
                    cache = json.load(f)
                # 静默加载
                return cache
            except Exception as e:
                # 静默错误
                pass
        return {}
    
    def _load_video_hashes(self):
        """加载视频哈希值"""
        if self.video_hash_file.exists():
            try:
                with open(self.video_hash_file, 'r', encoding='utf-8') as f:
                    hashes = json.load(f)
                # 静默加载
                return hashes
            except Exception as e:
                # 静默错误
                pass
        return {}
    
    def _save_cache(self):
        """保存检测缓存到磁盘"""
        try:
            with open(self.detection_cache_file, 'w', encoding='utf-8') as f:
                json.dump(self.detection_cache, f, indent=2, ensure_ascii=False)
            with open(self.video_hash_file, 'w', encoding='utf-8') as f:
                json.dump(self.video_hashes, f, indent=2, ensure_ascii=False)
            # 静默保存
        except Exception as e:
            # 静默错误
            pass
    
    def _get_video_hash(self, video_path):
        """获取视频文件的哈希值（基于文件大小和修改时间）"""
        """获取视频文件的哈希值（基于文件大小和修改时间）"""
        try:
            stat = os.stat(video_path)
            # 使用文件大小和修改时间生成哈希
            hash_input = f"{stat.st_size}_{stat.st_mtime}_{video_path}"
            return hashlib.md5(hash_input.encode()).hexdigest()[:16]
        except Exception:
            return None
    
    def _video_needs_detection(self, video_path):
        """检查视频是否需要重新检测"""
        video_key = str(video_path)
        
        # 检查缓存是否存在
        if video_key not in self.detection_cache:
            return True
        
        # 检查视频文件是否发生变化
        current_hash = self._get_video_hash(video_path)
        if current_hash is None:
            return True
        
        cached_hash = self.video_hashes.get(video_key)
        if cached_hash != current_hash:
            print(f"🔄 视频文件已变化，需要重新检测: {video_path}")
            return True
        
        return False
    
    def _detect_single_frame(self, video_path, frame_idx):
        """检测单帧的人脸和身体框"""
        try:
            # 提取帧
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames == 0:
                cap.release()
                return None
            
            actual_frame_idx = min(frame_idx, total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, actual_frame_idx)
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                return None
            
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame)
            
            # YOLO检测人物区域
            person_bbox = None
            try:
                results = self.yolo(pil_frame, verbose=False)
                if results and len(results) > 0 and results[0].masks is not None:
                    mask = results[0].masks.data[0].cpu().numpy()
                    if mask.shape != frame.shape[:2]:
                        mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]))
                    
                    y, x = np.where(mask > 0.5)
                    if len(y) > 0 and len(x) > 0:
                        min_y, max_y, min_x, max_x = y.min(), y.max(), x.min(), x.max()
                        person_bbox = [int(min_x), int(min_y), int(max_x), int(max_y)]
            except Exception as e:
                print(f"  ⚠️ YOLO检测失败: {e}")
            
            # 在人物区域内检测人脸
            face_bbox = None
            if person_bbox is not None:
                try:
                    x1, y1, x2, y2 = person_bbox
                    person_region = frame[y1:y2, x1:x2]
                    person_pil = Image.fromarray(person_region)
                    faces, _ = self.mtcnn.detect(person_pil)
                    
                    if faces is not None and len(faces) > 0:
                        face_box = faces[0]  # [x1, y1, x2, y2]
                        fx1, fy1, fx2, fy2 = [int(coord) for coord in face_box]
                        # 转换为原图坐标
                        fx1 = max(0, min(x1 + fx1, frame.shape[1]))
                        fy1 = max(0, min(y1 + fy1, frame.shape[0]))
                        fx2 = max(0, min(x1 + fx2, frame.shape[1]))
                        fy2 = max(0, min(y1 + fy2, frame.shape[0]))
                        
                        if fx2 > fx1 and fy2 > fy1:
                            face_bbox = [fx1, fy1, fx2, fy2]
                except Exception as e:
                    print(f"  ⚠️ MTCNN检测失败: {e}")
            
            return {
                'person_bbox': person_bbox,
                'face_bbox': face_bbox,
                'frame_shape': frame.shape
            }
            
        except Exception as e:
            print(f"检测单帧失败: {video_path}, frame {frame_idx}, error: {e}")
            return None
    
    def cache_video_detections(self, video_path, frame_indices=None, max_frames=50):
        """缓存视频的检测结果（静默）"""
        video_path = str(video_path)
        
        # 检查是否需要重新检测
        if not self._video_needs_detection(video_path):
            return True
        
        try:
            # 获取视频信息
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            
            if total_frames == 0:
                return False
            
            # 确定要检测的帧
            if frame_indices is None:
                # 自动选择帧：均匀分布，最多max_frames帧
                step = max(1, total_frames // max_frames)
                frame_indices = list(range(0, total_frames, step))[:max_frames]
            
            # 检测每一帧（静默模式）
            detections = {}
            for frame_idx in frame_indices:
                detection = self._detect_single_frame(video_path, frame_idx)
                if detection is not None:
                    detections[frame_idx] = detection
            
            # 保存检测结果
            self.detection_cache[video_path] = detections
            self.video_hashes[video_path] = self._get_video_hash(video_path)
            
            return True
            
        except Exception:
            return False
    
    def get_cached_detection(self, video_path, frame_idx):
        """获取缓存的检测结果"""
        video_key = str(video_path)
        
        if video_key not in self.detection_cache:
            return None
        
        video_cache = self.detection_cache[video_key]
        
        # 精确匹配
        if frame_idx in video_cache:
            return video_cache[frame_idx]
        
        # 寻找最近的帧
        available_frames = list(video_cache.keys())
        if not available_frames:
            return None
        
        # 找到最接近的帧
        available_frames = [int(f) for f in available_frames]
        closest_frame = min(available_frames, key=lambda x: abs(x - frame_idx))
        
        return video_cache[str(closest_frame)]
    
    def crop_from_cache(self, video_path, frame_idx, target_size=(224, 224)):
        """从缓存的检测结果中裁剪人脸和身体"""
        # 获取缓存的检测结果
        detection = self.get_cached_detection(video_path, frame_idx)
        if detection is None:
            return None, None
        
        person_bbox = detection.get('person_bbox')
        face_bbox = detection.get('face_bbox')
        
        try:
            # 提取原始帧
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            actual_frame_idx = min(frame_idx, total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, actual_frame_idx)
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                return None, None
            
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # 裁剪人脸
            face_image = Image.new('RGB', target_size, (0, 0, 0))
            if face_bbox is not None:
                x1, y1, x2, y2 = face_bbox
                if x2 > x1 and y2 > y1:
                    face_crop = frame[y1:y2, x1:x2]
                    if face_crop.size > 0:
                        face_image = self._resize_with_padding(face_crop, target_size[0], target_size[1])
            
            # 裁剪身体（人物区域减去人脸部分）
            body_image = Image.new('RGB', target_size, (0, 0, 0))
            if person_bbox is not None:
                px1, py1, px2, py2 = person_bbox
                if px2 > px1 and py2 > py1:
                    # 身体区域从人脸下边界开始
                    if face_bbox is not None:
                        _, _, _, fy2 = face_bbox
                        body_y1 = max(py1, fy2)  # 从人脸下边界开始
                    else:
                        body_y1 = py1
                    
                    if py2 > body_y1:
                        body_crop = frame[body_y1:py2, px1:px2]
                        if body_crop.size > 0:
                            body_image = self._resize_with_padding(body_crop, target_size[0], target_size[1])
            
            return face_image, body_image
            
        except Exception as e:
            print(f"从缓存裁剪失败: {video_path}, frame {frame_idx}, error: {e}")
            return None, None
    
    def get_cache_stats(self):
        """获取缓存统计信息"""
        total_videos = len(self.detection_cache)
        total_frames = sum(len(frames) for frames in self.detection_cache.values())
        
        # 计算缓存文件大小
        cache_size = 0
        if self.detection_cache_file.exists():
            cache_size += self.detection_cache_file.stat().st_size
        if self.video_hash_file.exists():
            cache_size += self.video_hash_file.stat().st_size
        
        cache_size_mb = cache_size / (1024 * 1024)
        
        return {
            'total_videos': total_videos,
            'total_frames': total_frames,
            'cache_size_mb': cache_size_mb,
            'cache_dir': str(self.cache_dir)
        }
    
    def print_cache_stats(self):
        """打印缓存统计信息"""
        stats = self.get_cache_stats()
        print(f"\n📊 检测缓存统计:")
        print(f"   视频数量: {stats['total_videos']}")
        print(f"   缓存帧数: {stats['total_frames']}")
        print(f"   缓存大小: {stats['cache_size_mb']:.2f} MB")
        print(f"   缓存目录: {stats['cache_dir']}")


class CachedStreamingVideoDataset(Dataset):
    """支持检测缓存的流式视频数据集"""
    
    def __init__(self, video_configs, transform=None, frames_per_video=1, detection_cache=None):
        """
        Args:
            video_configs: 视频配置列表，每个元素包含 {'video_path', 'label', 'frame_indices'}
            transform: 图像变换
            frames_per_video: 每个视频提取的帧数
            detection_cache: 检测缓存管理器实例
        """
        self.video_configs = video_configs
        self.transform = transform
        self.frames_per_video = frames_per_video
        self.detection_cache = detection_cache
        
        # 展开所有帧
        self.frame_samples = []
        for config in video_configs:
            video_path = config['video_path']
            label = config['label']
            frame_indices = config.get('frame_indices', list(range(frames_per_video)))
            
            # 从文件名提取身份ID
            identity_id = self._extract_identity_id(video_path)
            
            for frame_idx in frame_indices:
                self.frame_samples.append({
                    'video_path': video_path,
                    'frame_idx': frame_idx,
                    'label': label,
                    'identity_id': identity_id
                })
        
        print(f"缓存数据集初始化完成: {len(self.frame_samples)} 个样本")
    
    def _extract_identity_id(self, video_path):
        """从视频路径提取身份ID"""
        try:
            filename = os.path.basename(video_path)
            if '_' in filename:
                identity_id = filename.split('_')[0]
            else:
                identity_id = os.path.splitext(filename)[0]
            return identity_id
        except:
            return None
        
    def __len__(self):
        return len(self.frame_samples)
        
    def __getitem__(self, idx):
        sample = self.frame_samples[idx]
        video_path = sample['video_path']
        frame_idx = sample['frame_idx']
        label = sample['label']
        identity_id = sample['identity_id']
        
        # 优先使用缓存
        if self.detection_cache is not None:
            face_image, body_image = self.detection_cache.crop_from_cache(video_path, frame_idx)
            
            # 如果缓存失败，回退到原始方法
            if face_image is None or body_image is None:
                face_image, body_image = self._extract_frame_fallback(video_path, frame_idx)
        else:
            # 没有缓存，使用原始方法
            face_image, body_image = self._extract_frame_fallback(video_path, frame_idx)
        
        if self.transform:
            face_image = self.transform(face_image)
            body_image = self.transform(body_image)
        
        return face_image, body_image, torch.tensor(label), identity_id
    
    def _extract_frame_fallback(self, video_path, frame_idx):
        """回退的帧提取方法（与原始StreamingVideoDataset相同）"""
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames == 0:
                cap.release()
                return Image.new('RGB', (224, 224), (0, 0, 0)), Image.new('RGB', (224, 224), (0, 0, 0))
            
            actual_frame_idx = min(frame_idx, total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, actual_frame_idx)
            ret, frame = cap.read()
            cap.release()
            
            if not ret:
                return Image.new('RGB', (224, 224), (0, 0, 0)), Image.new('RGB', (224, 224), (0, 0, 0))
            
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame)
            
            # 这里需要简化版本的检测逻辑，或者直接返回空图像
            return Image.new('RGB', (224, 224), (0, 0, 0)), Image.new('RGB', (224, 224), (0, 0, 0))
            
        except Exception as e:
            print(f"回退提取帧失败: {video_path}, frame {frame_idx}, error: {e}")
            return Image.new('RGB', (224, 224), (0, 0, 0)), Image.new('RGB', (224, 224), (0, 0, 0))


def create_detection_cache_from_configs(video_configs, cache_dir="./detection_cache", device='cuda'):
    """从视频配置创建检测缓存（使用全局帧级进度条）"""
    from detection_cache import create_detection_cache_from_configs as _create_dc
    return _create_dc(video_configs, cache_dir, device)


def create_streaming_dataset_from_json(train_json_path, val_json_path):
    """从JSON文件创建流式数据集配置"""
    print("🎯 从JSON文件创建流式数据集配置...")
    
    def load_json_config(json_path):
        """加载JSON配置文件"""
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        configs = []
        for item in data:
            video_path = item['video_path']
            label = item['label']
            frame_indices = item.get('frame_indices', [0])  # 默认使用第0帧
            identity_id = item.get('identity_id')  # 读取身份ID用于对比学习
            
            configs.append({
                'video_path': video_path,
                'label': label,
                'frame_indices': frame_indices,
                'identity_id': identity_id
            })
        
        return configs
    
    train_configs = load_json_config(train_json_path)
    val_configs = load_json_config(val_json_path)
    
    print(f"✅ 训练集配置: {len(train_configs)} 个视频")
    print(f"✅ 验证集配置: {len(val_configs)} 个视频")
    
    # 平衡验证集: 分离真实和伪造样本，通过下采样平衡数量
    val_real_configs = [config for config in val_configs if config['label'] == 0]
    val_fake_configs = [config for config in val_configs if config['label'] == 1]
    
    num_val_real_videos = len(val_real_configs)
    num_val_fake_videos = len(val_fake_configs)
    
    if num_val_real_videos > 0 and num_val_fake_videos > 0 and num_val_real_videos != num_val_fake_videos:
        print(f"\n📊 原始验证集样本分布: {num_val_real_videos} 真实, {num_val_fake_videos} 伪造")
        min_samples = min(num_val_real_videos, num_val_fake_videos)
        
        # 下采样
        if len(val_real_configs) > min_samples:
            val_real_configs = random.sample(val_real_configs, min_samples)
        if len(val_fake_configs) > min_samples:
            val_fake_configs = random.sample(val_fake_configs, min_samples)
        
        # 合并并重新赋值验证集配置
        val_configs = val_real_configs + val_fake_configs
        random.shuffle(val_configs)  # 打乱顺序
        
        print(f"⚖️  验证集已通过下采样平衡: {len(val_real_configs)} 真实, {len(val_fake_configs)} 伪造")
        print(f"⚖️  验证集最终: {len(val_configs)} 个视频\n")
    else:
        print(f"📊 验证集样本分布已平衡: {num_val_real_videos} 真实, {num_val_fake_videos} 伪造")
    
    return train_configs, val_configs

def create_streaming_dataset(real_video_dir, fake_video_dir, val_ratio=0.2, seed=42):
    """创建流式数据集配置 - 按身份ID分层划分"""
    print("🎯 创建流式数据集配置（按身份ID分层）...")
    
    # 收集视频文件
    real_videos = list(Path(real_video_dir).glob("*.mp4"))
    fake_videos = list(Path(fake_video_dir).glob("*.mp4"))
    
    print(f"找到 {len(real_videos)} 个真实视频")
    print(f"找到 {len(fake_videos)} 个伪造视频")
    
    # 按身份ID分组真实视频
    identity_groups = defaultdict(list)
    for video_path in real_videos:
        # 从文件名提取身份ID (例如: id0_0001.mp4 -> id0)
        filename = video_path.stem
        if '_' in filename:
            identity_id = filename.split('_')[0]
        else:
            identity_id = filename[:3] if filename.startswith('id') else 'unknown'
        identity_groups[identity_id].append(video_path)
    
    print(f"发现 {len(identity_groups)} 个不同身份")
    
    # 按身份分层划分真实视频
    train_real_configs = []
    val_real_configs = []
    
    random.seed(seed)
    for identity_id, videos in identity_groups.items():
        if len(videos) == 1:
            # 只有一个视频的身份，强制放入训练集
            video_path = videos[0]
            frame_indices = list(range(40)) if len(train_real_configs) < 200 else list(range(36))  # 翻倍：20->40, 18->36
            train_real_configs.append({
                'video_path': str(video_path),
                'label': 0,
                'frame_indices': frame_indices,
                'identity_id': identity_id
            })
        else:
            # 多个视频的身份，随机选一个放验证集，其余放训练集
            random.shuffle(videos)
            val_video = videos[0]
            train_videos = videos[1:]
            
            # 验证集视频 - 真实视频和伪造视频1:1比例
            val_real_configs.append({
                'video_path': str(val_video),
                'label': 0,
                'frame_indices': list(range(4)),  # 真实视频采4帧（翻倍：2->4）
                'identity_id': identity_id
            })
            
            # 训练集视频
            for video_path in train_videos:
                frame_indices = list(range(40)) if len(train_real_configs) < 200 else list(range(36))  # 翻倍：20->40, 18->36
                train_real_configs.append({
                    'video_path': str(video_path),
                    'label': 0,
                    'frame_indices': frame_indices,
                    'identity_id': identity_id
                })
    
    # 处理伪造视频（随机划分）
    fake_configs = []
    for video_path in fake_videos:
        fake_configs.append({
            'video_path': str(video_path),
            'label': 1,
            'frame_indices': [0, 1, 2, 3],  # 训练集伪造视频采4帧（翻倍）
            'identity_id': None  # 伪造视频没有可靠的身份ID
        })
    
    # 随机划分伪造视频
    train_fake_list, val_fake_list = train_test_split(
        fake_configs,
        test_size=val_ratio,
        random_state=seed
    )
    
    # 为训练集和验证集分别设置采帧策略
    train_fake_configs = train_fake_list  # 训练集伪造视频保持4帧（翻倍）

    # 平衡验证集: 通过下采样使得真实和伪造视频数量一致
    num_val_real_videos = len(val_real_configs)
    num_val_fake_videos = len(val_fake_list)

    if num_val_real_videos > 0 and num_val_fake_videos > 0 and num_val_real_videos != num_val_fake_videos:
        print(f"\n📊 原始验证集样本分布: {num_val_real_videos} 真实, {num_val_fake_videos} 伪造")
        min_samples = min(num_val_real_videos, num_val_fake_videos)
        
        # 下采样
        if len(val_real_configs) > min_samples:
            val_real_configs = random.sample(val_real_configs, min_samples)
        if len(val_fake_list) > min_samples:
            val_fake_list = random.sample(val_fake_list, min_samples)
        
        print(f"⚖️  验证集已通过下采样平衡: {len(val_real_configs)} 真实, {len(val_fake_list)} 伪造\n")

    # 为验证集的伪造视频配置采帧数
    val_fake_configs = []
    for config in val_fake_list:
        val_fake_configs.append({
            'video_path': config['video_path'],
            'label': 1,
            'frame_indices': [0, 1],  # 每个验证集伪造视频采2帧
            'identity_id': None
        })
    
    # 合并最终配置
    train_configs = train_real_configs + train_fake_configs
    val_configs = val_real_configs + val_fake_configs
    
    # 打乱顺序
    random.seed(seed)
    random.shuffle(train_configs)
    random.shuffle(val_configs)
    
    # 统计信息
    train_real_count = len(train_real_configs)
    train_fake_count = len(train_fake_configs)
    val_real_count = len(val_real_configs)
    val_fake_count = len(val_fake_configs)
    val_identities = len(set(config['identity_id'] for config in val_real_configs))
    
    # 重新计算验证集帧数统计（在调整后）
    val_real_frames = sum(len(config['frame_indices']) for config in val_real_configs)
    val_fake_frames = sum(len(config['frame_indices']) for config in val_fake_configs)
    frame_ratio = val_real_frames / val_fake_frames if val_fake_frames > 0 else 0
    
    print(f"训练集: {len(train_configs)} 个视频 (真实:{train_real_count}, 伪造:{train_fake_count})")
    print(f"验证集: {len(val_configs)} 个视频 (真实:{val_real_count}, 伪造:{val_fake_count})")
    print(f"验证集采帧策略: 真实视频{val_real_frames}帧, 伪造视频{val_fake_frames}帧 (比例 {frame_ratio:.1f}:1)")
    print(f"验证集包含 {val_identities} 个身份，可用于构建MemoryBank和对比学习验证")
    
    return train_configs, val_configs

def get_transforms(is_training=True):
    """获取数据变换"""
    if is_training:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def setup_logging(save_dir):
    """设置日志"""
    log_file = os.path.join(save_dir, f'streaming_training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

def get_training_stage(epoch):
    """获取当前训练阶段"""
    if epoch <= 10:
        return 1, "分类头训练"
    elif epoch <= 25:
        return 2, "解冻3块+分层学习率"
    elif epoch <= 50:
        return 3, "解冻6块+SRM+余弦退火"
    else:
        return 4, "对比学习联合训练"

def print_training_status(model, epoch, stage, logger):
    """显示当前训练状态"""
    # 统计face_encoder的可训练参数
    face_trainable = sum(p.numel() for p in model.face_encoder.parameters() if p.requires_grad)
    face_total = sum(p.numel() for p in model.face_encoder.parameters())
    
    # 统计body_encoder的可训练参数
    body_trainable = sum(p.numel() for p in model.body_encoder.parameters() if p.requires_grad)
    body_total = sum(p.numel() for p in model.body_encoder.parameters())
    
    # 统计其他组件的可训练参数
    classifier_trainable = sum(p.numel() for p in model.classifier.parameters() if p.requires_grad)
    projection_trainable = sum(p.numel() for p in model.contrastive_manager.projection_head.parameters() if p.requires_grad)
    srm_params = sum(p.numel() for p in model.body_spatial_attention.parameters() if p.requires_grad)
    
    face_ratio = (face_trainable / face_total * 100) if face_total > 0 else 0
    body_ratio = (body_trainable / body_total * 100) if body_total > 0 else 0
    
    logger.info(f"\n{'='*60}")
    logger.info(f"📊 Epoch {epoch} - Stage {stage} 训练状态")
    logger.info(f"{'='*60}")
    logger.info(f"🧠 Face ViT编码器: {'✅ 训练中' if face_trainable > 0 else '❄️  冻结'} ({face_trainable:,}/{face_total:,} 参数, {face_ratio:.1f}%)")
    logger.info(f"🧠 Body ViT编码器: {'✅ 训练中' if body_trainable > 0 else '❄️  冻结'} ({body_trainable:,}/{body_total:,} 参数, {body_ratio:.1f}%)")
    logger.info(f"🎯 分类头: {'✅ 训练中' if classifier_trainable > 0 else '❄️  冻结'} ({classifier_trainable:,} 参数)")
    logger.info(f"🔗 投影头: {'✅ 训练中' if projection_trainable > 0 else '❄️  冻结'} ({projection_trainable:,} 参数)")
    logger.info(f"👁️  SRM: {'✅ 训练中' if srm_params > 0 else '❄️  冻结'} ({srm_params:,} 参数)")
    logger.info(f"{'='*60}\n")

def train_epoch(model, dataloader, optimizer, criterion, device, epoch, logger, contrastive_manager, stage, use_memory_bank=True):
    """训练一个epoch - 支持四阶段逻辑和对比学习"""
    model.train()
    total_loss = 0
    total_cls_loss = 0
    total_con_loss = 0
    correct = 0
    total = 0
    
    use_contrastive = (stage == 4)
    
    # 计算总图片数量用于进度条显示
    total_images = len(dataloader.dataset)
    processed_images = 0
    
    pbar = tqdm(total=total_images, desc=f'Epoch {epoch} - Stage {stage}', leave=True)
    
    for batch_idx, (face_imgs, body_imgs, labels, identity_ids) in enumerate(dataloader):
        face_imgs = face_imgs.to(device)
        body_imgs = body_imgs.to(device)
        labels = labels.to(device).float().unsqueeze(1)
        
        optimizer.zero_grad()
        
        # 前向传播 - 流式处理，不保存中间图片
        face_feats = model.face_encoder(face_imgs)
        body_feats = model.body_encoder(body_imgs)
        if model.use_spatial_attn:
            face_feats = model.face_spatial_attention(face_feats)
            body_feats = model.body_spatial_attention(body_feats)
        logits = model.classifier(face_feats)
        
        # 分类损失
        cls_loss = criterion(logits, labels)
        loss = cls_loss
        total_cls_loss += cls_loss.item()
        
        # 对比学习损失（仅在第4阶段）
        contrastive_loss = 0
        if use_contrastive:
            # 注意：这里的 temperature=0.07 是在 ContrastiveLearningManager 内部设置的
            contrastive_loss = model.contrastive_manager.compute_contrastive_loss(
                face_feats, body_feats, identity_ids, labels
            )
            loss += 0.1 * contrastive_loss # 权重保持0.1
            total_con_loss += contrastive_loss.item()
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        predicted = (torch.sigmoid(logits) > 0.5).float()
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # 更新记忆银行（仅在对比学习阶段且使用记忆银行模式）
        if use_contrastive and use_memory_bank:
            model.contrastive_manager.update_memory_bank(
                face_feats, body_feats, identity_ids, labels
            )
        
        # 更新进度条 - 显示batch和图片数量
        batch_size = face_imgs.size(0)
        processed_images += batch_size
        pbar.update(batch_size)
        
        avg_loss = total_loss / (batch_idx + 1)
        avg_cls_loss = total_cls_loss / (batch_idx + 1)
        avg_con_loss = total_con_loss / (batch_idx + 1)
        acc = 100.0 * correct / max(1, total)
        
        # 使用postfix显示信息，避免频繁刷新
        if use_contrastive:
            memory_stats = model.contrastive_manager.memory_bank.get_stats()
            pbar.set_postfix({
                'Loss': f'{avg_loss:.4f}',
                'ClsLoss': f'{avg_cls_loss:.4f}',
                'Acc': f'{acc:.2f}%',
                'ConLoss': f'{avg_con_loss:.4f}',
                'MemIDs': f'{memory_stats["num_identities"]}'
            })
        else:
            pbar.set_postfix({
                'Loss': f'{avg_loss:.4f}',
                'ClsLoss': f'{avg_cls_loss:.4f}',
                'Acc': f'{acc:.2f}%'
            })
    
    pbar.close()
    
    return (total_loss / len(dataloader), 
            total_cls_loss / len(dataloader), 
            total_con_loss / len(dataloader), 
            100. * correct / total)

def validate(model, dataloader, criterion, device, epoch, logger, contrastive_manager=None, use_memory_bank=False, bias_monitor=None):
    """验证函数 - 流式处理，不保存中间图片"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    memory_bank_correct = 0
    all_predictions = []
    all_labels = []
    
    # 用于多权重分析的收集器
    all_cls_probs_collected = []
    all_consistency_scores_collected = []
    all_labels_collected = []

    total_val_batches = len(dataloader)
    total_val_images = len(dataloader.dataset)

    with torch.no_grad():
        pbar = tqdm(total=total_val_batches, desc=f'Epoch {epoch} - 验证', leave=True)
        
        for batch_idx, (face_imgs, body_imgs, labels, identity_ids) in enumerate(dataloader):
            face_imgs = face_imgs.to(device)
            body_imgs = body_imgs.to(device)
            labels = labels.to(device).float().unsqueeze(1)
            
            face_feats = model.face_encoder(face_imgs)
            body_feats = model.body_encoder(body_imgs)
            if model.use_spatial_attn:
                face_feats = model.face_spatial_attention(face_feats)
                body_feats = model.body_spatial_attention(body_feats)
            logits = model.classifier(face_feats)
            
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            cls_predicted = (torch.sigmoid(logits) > 0.5).float()
            
            if use_memory_bank and contrastive_manager is not None:
                cls_probs = torch.sigmoid(logits)
                memory_scores = contrastive_manager.get_consistency_scores(
                    face_feats, body_feats, identity_ids, threshold=0.8
                )
                memory_fake_probs = torch.tensor(memory_scores, device=device).unsqueeze(1)
                
                # 收集用于后续的多权重分析
                all_cls_probs_collected.extend(cls_probs.cpu().detach().numpy().flatten())
                all_consistency_scores_collected.extend(memory_fake_probs.cpu().detach().numpy().flatten())
                all_labels_collected.extend(labels.cpu().numpy().flatten())

                # 使用固定的20%权重计算进度条中的JointAcc
                final_probs = 0.8 * cls_probs + 0.2 * memory_fake_probs
                final_predicted = (final_probs > 0.5).float()
                memory_bank_correct += (final_predicted == labels).sum().item()
            else:
                final_predicted = cls_predicted
            
            total += labels.size(0)
            cls_correct = (cls_predicted == labels).sum().item()
            correct += cls_correct
            
            # 收集用于混淆矩阵的预测和标签
            all_predictions.extend(final_predicted.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())
            
            pbar.update(1)
            
            current_acc = 100. * correct / max(1, total)
            avg_loss = total_loss / (batch_idx + 1)
            
            if use_memory_bank and contrastive_manager is not None:
                memory_acc = 100. * memory_bank_correct / max(1, total)
                pbar.set_postfix({
                    'Loss': f'{avg_loss:.4f}',
                    'ClsAcc': f'{current_acc:.2f}%',
                    'JointAcc': f'{memory_acc:.2f}%',
                    'Samples': f'{total}/{total_val_images}'
                })
            else:
                pbar.set_postfix({
                    'Loss': f'{avg_loss:.4f}',
                    'Acc': f'{current_acc:.2f}%',
                    'Samples': f'{total}/{total_val_images}'
                })
        
        pbar.close()

    # 多权重联合判断准确率分析
    if use_memory_bank and contrastive_manager is not None and all_cls_probs_collected:
        logger.info("\n📊 联合判断准确率 (不同权重):")
        y_true = np.array(all_labels_collected)
        cls_probs_arr = np.array(all_cls_probs_collected)
        consistency_scores_arr = np.array(all_consistency_scores_collected)
        
        # 遍历不同的记忆银行权重 (0% to 90%)
        for memory_weight in np.arange(0.0, 1.0, 0.1):
            memory_weight = round(memory_weight, 1)
            cls_weight = 1.0 - memory_weight
            # 与streaming_video_trainer.py保持一致的计算方式
            final_probs = cls_weight * cls_probs_arr + memory_weight * consistency_scores_arr
            final_preds = (final_probs > 0.5).astype(int)
            joint_accuracy = np.mean(final_preds == y_true)
            
            if memory_weight == 0.0:
                logger.info(f"  JointAcc (0%) = {joint_accuracy:.4f} (纯分类器)")
            elif memory_weight == 0.2:
                logger.info(f"  JointAcc (20%) = {joint_accuracy:.4f} (训练默认)")
            else:
                logger.info(f"  JointAcc ({int(memory_weight*100)}%) = {joint_accuracy:.4f}")

    avg_loss = total_loss / len(dataloader)
    cls_accuracy = 100. * correct / total
    
    bias_metrics = None
    if bias_monitor is not None and len(all_predictions) > 0 and len(all_labels) > 0:
        bias_metrics = bias_monitor.update_metrics(epoch, np.array(all_labels), np.array(all_predictions))
        bias_monitor.print_status(epoch, bias_metrics)
    
    log_msg = f'Epoch {epoch} - 验证: Loss={avg_loss:.4f}, ClsAcc={cls_accuracy:.2f}%'
    if use_memory_bank and contrastive_manager is not None:
        memory_accuracy = 100. * memory_bank_correct / total
        log_msg += f', JointAcc={memory_accuracy:.2f}%'
        return_accuracy = memory_accuracy
    else:
        return_accuracy = cls_accuracy
    
    logger.info(log_msg)
    return avg_loss, return_accuracy, all_predictions, all_labels, bias_metrics

def save_confusion_matrix(y_true, y_pred, save_path, epoch):
    """保存混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Real', 'Fake'], 
                yticklabels=['Real', 'Fake'])
    plt.title(f'Confusion Matrix - Epoch {epoch}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def main():
    # 设置多进程启动方法为spawn以解决CUDA多进程问题
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # 如果已经设置过，忽略错误
    
    parser = argparse.ArgumentParser(description='流式视频深度伪造检测训练')
    
    # 数据参数 - 支持JSON格式和视频目录两种输入方式
    parser.add_argument('--train_json', type=str, help='训练数据JSON文件路径')
    parser.add_argument('--val_json', type=str, help='验证数据JSON文件路径')
    parser.add_argument('--real_video_dir', type=str, help='真实视频目录（当不使用JSON时）')
    parser.add_argument('--fake_video_dir', type=str, help='伪造视频目录（当不使用JSON时）')
    parser.add_argument('--save_dir', type=str, default='./outputs_streaming', help='保存目录')
    parser.add_argument('--val_ratio', type=float, default=0.2, help='验证集比例')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='权重衰减')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载器工作进程数')
    
    # 模型参数
    parser.add_argument('--model_name', type=str, default='vit_base_patch16_224.augreg2_in21k_ft_in1k', help='ViT模型名称')
    parser.add_argument('--pretrained', action='store_true', help='使用timm的默认预训练权重')
    parser.add_argument('--pretrained_path', type=str, default=None, help='本地预训练权重路径(.safetensors)')
    parser.add_argument('--projection_dim', type=int, default=128, help='对比学习投影头维度')
    
    # 设备参数
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'], help='训练设备')
    
    # 检测缓存参数
    parser.add_argument('--use_detection_cache', action='store_true', help='使用检测缓存（半离线化）')
    parser.add_argument('--build_detection_cache', action='store_true', help='构建检测缓存')
    parser.add_argument('--cache_dir', type=str, default='./detection_cache', help='检测缓存目录')
    parser.add_argument('--max_cache_frames', type=int, default=50, help='每个视频最大缓存帧数')
    
    # 恢复训练
    parser.add_argument('--resume', type=str, help='从检查点恢复训练')
    
    # 实验名称
    parser.add_argument('--exp_name', type=str, default='streaming_vit_experiment', help='实验名称')
    
    # 训练模式
    parser.add_argument('--mode', type=str, default='con_mem', choices=['con_mem', 'con_only'], 
                       help='训练模式: con_mem=使用记忆银行, con_only=仅对比学习不使用记忆银行')
    
    args = parser.parse_args()
    
    # 设备配置
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"使用设备: {device}")
    
    # 创建保存目录（包含实验名称）
    exp_save_dir = os.path.join(args.save_dir, args.exp_name)
    os.makedirs(exp_save_dir, exist_ok=True)
    
    # 设置日志
    logger = setup_logging(exp_save_dir)
    logger.info(f"开始流式视频深度伪造检测训练")
    logger.info(f"设备: {device}")
    logger.info(f"参数: {vars(args)}")
    
    # 数据集
    logger.info("创建数据集...")
    
    # 检查输入参数，决定使用JSON文件还是视频目录
    if args.train_json and args.val_json:
        # 使用JSON文件
        logger.info(f"使用JSON文件: 训练集={args.train_json}, 验证集={args.val_json}")
        train_configs, val_configs = create_streaming_dataset_from_json(args.train_json, args.val_json)
    elif args.real_video_dir and args.fake_video_dir:
        # 使用视频目录
        logger.info(f"使用视频目录: 真实={args.real_video_dir}, 伪造={args.fake_video_dir}")
        train_configs, val_configs = create_streaming_dataset(args.real_video_dir, args.fake_video_dir, args.val_ratio, args.seed)
    else:
        raise ValueError("请提供JSON文件路径（--train_json 和 --val_json）或视频目录路径（--real_video_dir 和 --fake_video_dir）")

    # 集成检测缓存：可选构建与使用
    detection_cache_manager = None
    if args.use_detection_cache or args.build_detection_cache:
        logger.info("启用检测缓存模式")
        if args.build_detection_cache:
            logger.info(f"开始构建检测缓存到 {args.cache_dir}，每个视频最多 {args.max_cache_frames} 帧")
            # 合并训练和验证配置，一次性构建缓存
            combined_configs = train_configs + val_configs
            detection_cache_manager = create_detection_cache_from_configs(
                combined_configs, cache_dir=args.cache_dir, device=device.type
            )
            # create_detection_cache_from_configs 内部已保存缓存至磁盘
        else:
            # 仅加载已有缓存
            detection_cache_manager = DetectionCache(cache_dir=args.cache_dir, device=device.type)
            logger.info(f"从 {args.cache_dir} 加载检测缓存")
        # 打印缓存统计（静默，不输出）
        if detection_cache_manager is not None:
            pass

    # 依据是否使用缓存，选择数据集实现
    if detection_cache_manager is not None:
        logger.info("使用 CachedStreamingVideoDataset（优先读取检测缓存，加速数据处理）")
        train_dataset = CachedStreamingVideoDataset(train_configs, transform=get_transforms(True), detection_cache=detection_cache_manager)
        val_dataset = CachedStreamingVideoDataset(val_configs, transform=get_transforms(False), detection_cache=detection_cache_manager)
    else:
        train_dataset = StreamingVideoDataset(train_configs, get_transforms(True))
        val_dataset = StreamingVideoDataset(val_configs, get_transforms(False))

    # CPU模式下自动调整参数以避免内存问题
    effective_num_workers = args.num_workers if device.type == 'cuda' else 0
    effective_batch_size = args.batch_size if device.type == 'cuda' else min(args.batch_size, 8)
    
    if device.type == 'cpu' and args.num_workers > 0:
        logger.info(f"⚠️  CPU模式下自动调整: num_workers {args.num_workers}->0, batch_size {args.batch_size}->{effective_batch_size}")
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=effective_batch_size, 
        shuffle=True, 
        num_workers=effective_num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    # 验证集使用较小的batch_size以确保正确显示样本数量
    val_batch_size = min(effective_batch_size, 8)  # 限制验证集batch_size
    val_loader = DataLoader(
        val_dataset, 
        batch_size=val_batch_size, 
        shuffle=False, 
        num_workers=effective_num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )

    logger.info(f"训练集: {len(train_dataset)} 样本")
    logger.info(f"验证集: {len(val_dataset)} 样本")
    print("数据处理完成，开始训练…")
    logger.info("数据处理完成，开始训练…")
    
    # 模型
    logger.info("初始化模型...")
    
    # 设置预训练模型路径
    if args.pretrained_path:
        pretrained_path = args.pretrained_path
        logger.info(f"使用指定的预训练模型路径: {pretrained_path}")
    else:
        # 使用默认预训练模型路径
        pretrained_path = '/root/autodl-tmp/models--timm--vit_base_patch16_224.augreg2_in21k_ft_in1k/snapshots/063c6c38a5d8510b2e57df480445e94b231dad2c/model.safetensors'
        logger.info(f"使用默认预训练模型路径: {pretrained_path}")
    
    model = StreamingViTClassifier(
        model_name=args.model_name,
        pretrained_path=pretrained_path,
        projection_dim=args.projection_dim
    ).to(device)
    
    # 对比学习管理器（包含记忆银行和对比损失）
    contrastive_manager = create_contrastive_learning_manager(
        feature_dim=768,
        projection_dim=args.projection_dim,
        memory_alpha=0.9,
        temperature=0.07,
        device=device
    )
    model.contrastive_manager = contrastive_manager
    memory_bank_path = os.path.join(exp_save_dir, 'memory_bank.pkl')
    
    # 偏向监控器
    bias_monitor = BiasMonitor(initial_pos_weight=1.0, adjustment_factor=1.2, patience=3)
    
    # 损失函数 - 使用动态权重
    def get_criterion():
        pos_weight = bias_monitor.get_current_weight_tensor(device)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    criterion = get_criterion()
    
    # 优化器和调度器
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10)
    
    # 训练历史
    history = {
        'train_loss': [], 'train_cls_loss': [], 'train_con_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }
    
    # 恢复训练
    start_epoch = 1
    best_val_acc = 0.0
    checkpoint = None
    
    if args.resume and os.path.exists(args.resume):
        logger.info(f"从检查点恢复训练: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_acc = checkpoint.get('best_val_acc', 0.0)
        history = checkpoint.get('history', history)
        
        if 'bias_monitor_state' in checkpoint:
            bias_monitor.__dict__.update(checkpoint['bias_monitor_state'])
        
        logger.info(f"恢复训练从第 {start_epoch} 轮开始，最佳验证准确率: {best_val_acc:.2f}%")
    
    # 训练循环
    logger.info("开始训练...")
    
    # 初始化epoch变量，防止训练循环不执行时出现UnboundLocalError
    epoch = start_epoch - 1
    
    for epoch in range(start_epoch, args.epochs + 1):
        # 四阶段训练策略
        if 1 <= epoch <= 10:
            stage = 1
            stage_num = 1
            # 冻结所有参数，只训练分类头
            for param in model.face_encoder.parameters():
                param.requires_grad = False
            for param in model.body_encoder.parameters():
                param.requires_grad = False
            for param in model.face_spatial_attention.parameters():
                param.requires_grad = False
            for param in model.body_spatial_attention.parameters():
                param.requires_grad = False
            for param in model.contrastive_manager.projection_head.parameters():
                param.requires_grad = True
            for param in model.classifier.parameters():
                param.requires_grad = True
            model.use_spatial_attn = False
            
        elif 11 <= epoch <= 25:
            stage = 2
            stage_num = 2
            # 解冻最后3层
            for i, (name, param) in enumerate(model.face_encoder.named_parameters()):
                if 'blocks.9' in name or 'blocks.10' in name or 'blocks.11' in name or 'norm' in name or 'head' in name:
                    param.requires_grad = True
            for i, (name, param) in enumerate(model.body_encoder.named_parameters()):
                if 'blocks.9' in name or 'blocks.10' in name or 'blocks.11' in name or 'norm' in name or 'head' in name:
                    param.requires_grad = True
            model.use_spatial_attn = False
            
        elif 26 <= epoch <= 50:
            stage = 3
            stage_num = 3
            # 解冻最后6层
            for i, (name, param) in enumerate(model.face_encoder.named_parameters()):
                if any(f'blocks.{j}' in name for j in range(6, 12)) or 'norm' in name or 'head' in name:
                    param.requires_grad = True
            for i, (name, param) in enumerate(model.body_encoder.named_parameters()):
                if any(f'blocks.{j}' in name for j in range(6, 12)) or 'norm' in name or 'head' in name:
                    param.requires_grad = True
            for param in model.face_spatial_attention.parameters():
                param.requires_grad = True
            for param in model.body_spatial_attention.parameters():
                param.requires_grad = True
            model.use_spatial_attn = True
             
        else:  # epoch > 50
            stage = 4
            stage_num = 4
            # 全解冻 + 对比学习
            for param in model.parameters():
                param.requires_grad = True
            model.use_spatial_attn = True
        
        # 显示当前训练状态
        print_training_status(model, epoch, stage, logger)
        
        # 显示记忆银行状态（如果已初始化）
        if hasattr(model, 'contrastive_manager') and model.contrastive_manager.memory_bank:
            memory_stats = model.contrastive_manager.memory_bank.get_stats()
            logger.info(f"🧠 记忆银行: 已存储 {memory_stats['num_identities']} 个身份特征")
        
        # 在每个epoch开始前，刷新损失函数以应用当前pos_weight
        criterion = get_criterion()
        
        # 训练一个epoch - 根据模式决定是否使用记忆银行
        use_memory_bank_train = (args.mode == 'con_mem')
        train_loss, train_cls_loss, train_con_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, device, epoch, logger, model.contrastive_manager, stage, use_memory_bank_train
        )
        
        # 验证 - 根据模式决定是否使用记忆银行
        use_memory_bank = (stage >= 4) and (args.mode == 'con_mem')
        val_loss, val_acc, val_predictions, val_labels, bias_metrics = validate(
            model, val_loader, criterion, device, epoch, logger, model.contrastive_manager, 
            use_memory_bank=use_memory_bank, bias_monitor=bias_monitor
        )
        
        # 偏向检测和权重调整
        if bias_metrics and bias_metrics['bias_detected']:
            # 极端偏向，进行紧急重置
            if bias_metrics['bias_type'] in ("extreme_fake_bias", "extreme_real_bias"):
                reset_msg = bias_monitor.emergency_reset(epoch, reason="极端偏向自动纠正", bias_type=bias_metrics['bias_type'])
                logger.info(reset_msg)
            
            adjusted, adjustment_msg = bias_monitor.adjust_weight(epoch, bias_metrics['bias_type'])
            if adjusted:
                logger.info(f"权重调整: {adjustment_msg}")
                # 调整后立即刷新损失函数
                criterion = get_criterion()
        
        # 更新学习率
        scheduler.step()
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_cls_loss'].append(train_cls_loss)
        history['train_con_loss'].append(train_con_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = os.path.join(exp_save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'history': history,
                'bias_monitor_state': bias_monitor.__dict__,
                'args': args
            }, best_model_path)
            logger.info(f"保存最佳模型: {best_model_path} (验证准确率: {best_val_acc:.2f}%)")
            
            # 保存最佳模型的混淆矩阵
            cm_save_path = os.path.join(exp_save_dir, 'confusion_matrix_best.png')
            save_confusion_matrix(val_labels, val_predictions, cm_save_path, epoch)
            logger.info(f"保存最佳模型混淆矩阵: {cm_save_path}")
            
            # 保存最佳模型对应的记忆银行pkl文件
            if stage >= 4:
                memory_bank_best_pkl_path = os.path.join(exp_save_dir, 'memory_bank_best.pkl')
                try:
                    import pickle
                    memory_bank_data = {
                        'face_centers': model.contrastive_manager.memory_bank.face_centers,
                        'body_centers': model.contrastive_manager.memory_bank.body_centers,
                        'feature_dim': model.contrastive_manager.memory_bank.feature_dim,
                        'alpha': model.contrastive_manager.memory_bank.alpha,
                        'device': str(model.contrastive_manager.memory_bank.device),
                        'identity_ids': list(model.contrastive_manager.memory_bank.face_centers.keys()),
                        'num_identities': len(model.contrastive_manager.memory_bank.face_centers),
                        'epoch': epoch,
                        'val_acc': val_acc
                    }
                    with open(memory_bank_best_pkl_path, 'wb') as f:
                        pickle.dump(memory_bank_data, f)
                    logger.info(f"最佳模型记忆银行pkl文件已保存: {memory_bank_best_pkl_path}")
                except Exception as e:
                    logger.error(f"保存最佳模型记忆银行pkl文件失败: {e}")
        
        # 保存检查点
        if epoch % 10 == 0:
            checkpoint_path = os.path.join(exp_save_dir, f'checkpoint_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_acc': best_val_acc,
                'history': history,
                'bias_monitor_state': bias_monitor.__dict__,
                'args': args
            }, checkpoint_path)
            logger.info(f"保存检查点: {checkpoint_path}")
            
            # 保存记忆银行和投影头
            if stage >= 4:
                contrastive_state_save_dir = os.path.join(exp_save_dir, f'contrastive_state_epoch_{epoch}')
                saved_paths = model.contrastive_manager.save_state(contrastive_state_save_dir)
                logger.info(f"Epoch {epoch}: Contrastive learning state saved to {saved_paths['memory_bank_path']} and {saved_paths['projection_head_path']}")
    
    # 训练结束
    logger.info(f"训练完成！最佳验证准确率: {best_val_acc:.2f}%")
    
    # 保存训练历史
    history_path = os.path.join(exp_save_dir, 'training_history.json')
    with open(history_path, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    
    # 训练结束保存最终模型（与最佳模型相同路径格式）
    final_model_path = os.path.join(exp_save_dir, 'final_model.pth')
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_val_acc': best_val_acc,
        'history': history,
        'bias_monitor_state': bias_monitor.__dict__,
        'args': args
    }, final_model_path)
    logger.info(f"训练完成！最终模型已保存: {final_model_path}")
    
    # 保存最终记忆银行和投影头（与最佳模型相同路径格式）
    final_contrastive_state_dir = os.path.join(exp_save_dir, 'final_contrastive_state')
    saved_paths = model.contrastive_manager.save_state(final_contrastive_state_dir)
    logger.info(f"Training finished. Final contrastive state saved to {saved_paths['memory_bank_path']} and {saved_paths['projection_head_path']}")
    
    # 保存最终记忆银行pkl文件（与最佳模型相同路径格式）
    final_memory_bank_pkl_path = os.path.join(exp_save_dir, 'memory_bank_final.pkl')
    try:
        import pickle
        memory_bank_data = {
            'face_centers': model.contrastive_manager.memory_bank.face_centers,
            'body_centers': model.contrastive_manager.memory_bank.body_centers,
            'feature_dim': model.contrastive_manager.memory_bank.feature_dim,
            'alpha': model.contrastive_manager.memory_bank.alpha,
            'device': str(model.contrastive_manager.memory_bank.device),
            'identity_ids': list(model.contrastive_manager.memory_bank.face_centers.keys()),
            'num_identities': len(model.contrastive_manager.memory_bank.face_centers),
            'epoch': epoch,
            'val_acc': history['val_acc'][-1] if history['val_acc'] else 0.0
        }
        with open(final_memory_bank_pkl_path, 'wb') as f:
            pickle.dump(memory_bank_data, f)
        logger.info(f"最终记忆银行pkl文件已保存: {final_memory_bank_pkl_path}")
    except Exception as e:
        logger.error(f"保存最终记忆银行pkl文件失败: {e}")
    
    # 推理示例
    logger.info("推理示例...")
    inference_example(model, model.contrastive_manager, device, exp_save_dir)


def inference_example(model, contrastive_manager, device, save_dir):
    """推理示例函数"""
    model.eval()
    
    # 这里可以添加具体的推理逻辑
    # 例如：加载测试视频，进行预测等
    print("推理功能已准备就绪")
    print(f"模型保存在: {save_dir}")
    print(f"记忆银行特征数量: {len(contrastive_manager.memory_bank.face_features) if hasattr(contrastive_manager.memory_bank, 'face_features') else 0}")


if __name__ == '__main__':
    main()