#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多模态DeepFake检测系统 - 模型定义
包含双分支ViT架构：人脸分支 + 身体分支
支持分类器分支和对比学习分支的联合训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
from collections import defaultdict
import os
import json
from typing import Dict, Tuple, Optional, List

class ViTEncoder(nn.Module):
    """ViT特征编码器"""
    
    def __init__(self, model_name='vit_base_patch16_224.augreg2_in21k_ft_in1k', 
                 pretrained=True, freeze_layers=9):
        """
        Args:
            model_name: ViT模型名称
            pretrained: 是否使用预训练权重
            freeze_layers: 冻结前N层，微调后面的层
        """
        super(ViTEncoder, self).__init__()
        
        # 加载ViT模型
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,  # 使用传入的pretrained参数
            num_classes=0  # 移除分类头
        )
        
        # 获取特征维度
        self.feature_dim = self.backbone.num_features
        self.freeze_layers = freeze_layers
        
        # 冻结前N层
        self._freeze_layers()
        
    def _freeze_layers(self):
        """冻结前N层，微调后面的层"""
        if hasattr(self.backbone, 'blocks'):
            total_blocks = len(self.backbone.blocks)
            
            # 冻结前freeze_layers层
            for i in range(min(self.freeze_layers, total_blocks)):
                for param in self.backbone.blocks[i].parameters():
                    param.requires_grad = False
                    
            # 微调后面的层
            for i in range(self.freeze_layers, total_blocks):
                for param in self.backbone.blocks[i].parameters():
                    param.requires_grad = True
                    
        # 确保norm层和其他组件可训练
        if hasattr(self.backbone, 'norm'):
            for param in self.backbone.norm.parameters():
                param.requires_grad = True
                
    def forward(self, x):
        """
        Args:
            x: 输入图像 [B, 3, H, W]
        Returns:
            features: 特征向量 [B, feature_dim]
        """
        # 提取特征
        if hasattr(self.backbone, 'forward_features'):
            features = self.backbone.forward_features(x)
        else:
            features = self.backbone(x)
            
        # 处理不同的特征格式
        if len(features.shape) == 3:  # [B, seq_len, dim]
            features = features[:, 0]  # 取CLS token
        elif len(features.shape) == 4:  # [B, dim, H, W]
            features = F.adaptive_avg_pool2d(features, (1, 1)).flatten(1)
            
        return features

class ClassifierHead(nn.Module):
    """分类器头部 - 判断人脸是否伪造"""
    
    def __init__(self, input_dim=768, hidden_dims=[512, 256], num_classes=1, dropout=0.2):
        """
        Args:
            input_dim: 输入特征维度
            hidden_dims: 隐藏层维度列表
            num_classes: 分类数量（2：真实/伪造）
            dropout: dropout概率
        """
        super(ClassifierHead, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Dropout(dropout),
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(inplace=True)
            ])
            prev_dim = hidden_dim
            
        # 最后的分类层
        layers.extend([
            nn.Dropout(dropout * 0.5),  # 最后一层使用较小的dropout
            nn.Linear(prev_dim, num_classes)
        ])
        
        self.classifier = nn.Sequential(*layers)
        
    def forward(self, x):
        """
        Args:
            x: 人脸特征 [B, input_dim]
        Returns:
            logits: 分类logits [B, num_classes]
        """
        return self.classifier(x)

class ProjectionHead(nn.Module):
    """投影头 - 用于对比学习
    结构：Linear → ReLU → Linear → Normalize
    确保SupConLoss能够正确聚集相似度
    """
    
    def __init__(self, input_dim=768, hidden_dim=256, output_dim=128):
        """
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            output_dim: 输出投影维度
        """
        super(ProjectionHead, self).__init__()
        
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x):
        """
        Args:
            x: 输入特征 [B, input_dim]
        Returns:
            proj_features: L2归一化的投影特征 [B, output_dim]
        """
        features = self.projection(x)
        # L2归一化，确保特征在单位球面上
        return F.normalize(features, p=2, dim=1)

class MemoryBank(nn.Module):
    """记忆银行 - 存储每个身份的特征中心"""
    
    def __init__(self, feature_dim=768, max_identities=10000):
        """
        Args:
            feature_dim: 特征维度
            max_identities: 最大身份数量
        """
        super(MemoryBank, self).__init__()
        
        self.feature_dim = feature_dim
        self.max_identities = max_identities
        
        # 存储每个身份的特征中心
        self.face_centers = {}  # {identity_id: face_feature_center}
        self.body_centers = {}  # {identity_id: body_feature_center}
        
        # 存储每个身份的样本计数（用于增量更新）
        self.face_counts = defaultdict(int)
        self.body_counts = defaultdict(int)
        
        # 负样本缓存（用于hard negative mining）
        self.negative_cache = {
            'face_real_body_random': [],
            'face_real_body_other_id': [],
            'face_real_body_mismatched': []
        }
        
    def update_centers(self, face_features, body_features, identity_ids, labels):
        """
        更新特征中心（仅使用真实样本）
        
        Args:
            face_features: 人脸特征 [B, feature_dim]
            body_features: 身体特征 [B, feature_dim]
            identity_ids: 身份ID列表 [B]
            labels: 标签列表 [B] (0: 真实, 1: 伪造)
        """
        face_features = face_features.detach().cpu()
        body_features = body_features.detach().cpu()
        
        for i, (face_feat, body_feat, identity_id, label) in enumerate(
            zip(face_features, body_features, identity_ids, labels)):
            
            # 仅使用真实样本更新中心
            if label == 0:  # 真实样本
                identity_id = int(identity_id)
                
                # 更新人脸中心
                if identity_id in self.face_centers:
                    # 增量更新
                    count = self.face_counts[identity_id]
                    self.face_centers[identity_id] = (
                        self.face_centers[identity_id] * count + face_feat
                    ) / (count + 1)
                    self.face_counts[identity_id] += 1
                else:
                    # 初始化
                    self.face_centers[identity_id] = face_feat.clone()
                    self.face_counts[identity_id] = 1
                    
                # 更新身体中心
                if identity_id in self.body_centers:
                    # 增量更新
                    count = self.body_counts[identity_id]
                    self.body_centers[identity_id] = (
                        self.body_centers[identity_id] * count + body_feat
                    ) / (count + 1)
                    self.body_counts[identity_id] += 1
                else:
                    # 初始化
                    self.body_centers[identity_id] = body_feat.clone()
                    self.body_counts[identity_id] = 1
                    
    def get_face_center(self, identity_id):
        """
        获取指定身份的人脸特征中心
        
        Args:
            identity_id: 身份ID
        Returns:
            face_center: 人脸特征中心 [feature_dim] 或 None
        """
        identity_id = int(identity_id)
        return self.face_centers.get(identity_id, None)
        
    def get_body_center(self, identity_id):
        """
        获取指定身份的身体特征中心
        
        Args:
            identity_id: 身份ID
        Returns:
            body_center: 身体特征中心 [feature_dim] 或 None
        """
        identity_id = int(identity_id)
        return self.body_centers.get(identity_id, None)
        
    def compute_similarity(self, face_features, body_features, identity_ids):
        """
        计算人脸-身体特征的结构一致性分数
        
        Args:
            face_features: 人脸特征 [B, feature_dim]
            body_features: 身体特征 [B, feature_dim]
            identity_ids: 身份ID列表 [B]
        Returns:
            similarities: 一致性分数 [B]
        """
        batch_size = face_features.shape[0]
        similarities = torch.zeros(batch_size)
        
        for i, identity_id in enumerate(identity_ids):
            identity_id = int(identity_id)
            
            # 获取该身份的特征中心
            face_center = self.get_face_center(identity_id)
            body_center = self.get_body_center(identity_id)
            
            if face_center is not None and body_center is not None:
                face_center = face_center.to(face_features.device)
                body_center = body_center.to(body_features.device)
                
                # 计算双向相似度
                sim_f2b = F.cosine_similarity(
                    face_features[i:i+1], body_center.unsqueeze(0), dim=1
                )
                sim_b2f = F.cosine_similarity(
                    body_features[i:i+1], face_center.unsqueeze(0), dim=1
                )
                
                # 平均相似度作为结构一致性分数
                similarities[i] = (sim_f2b + sim_b2f) / 2
            else:
                # 如果没有该身份的中心，返回较低的相似度
                similarities[i] = 0.5
                
        return similarities
        
    def generate_negative_samples(self, face_features, body_features, identity_ids, labels):
        """
        生成负样本组合用于训练
        
        Args:
            face_features: 人脸特征 [B, feature_dim]
            body_features: 身体特征 [B, feature_dim]
            identity_ids: 身份ID列表 [B]
            labels: 标签列表 [B]
        Returns:
            negative_pairs: 负样本对列表
        """
        negative_pairs = []
        real_indices = [i for i, label in enumerate(labels) if label == 0]
        
        if len(real_indices) < 2:
            return negative_pairs
            
        # 类型1: face_real + body_random
        for i in real_indices:
            # 随机选择不同身份的身体特征
            other_indices = [j for j in real_indices if identity_ids[j] != identity_ids[i]]
            if other_indices:
                j = np.random.choice(other_indices)
                negative_pairs.append({
                    'type': 'face_real_body_random',
                    'face_feat': face_features[i],
                    'body_feat': body_features[j],
                    'identity_id': identity_ids[i]
                })
                
        # 类型2: face_real + body_other_id
        # 与类型1类似，但更系统地选择其他身份
        identity_groups = defaultdict(list)
        for i in real_indices:
            identity_groups[identity_ids[i]].append(i)
            
        for identity_id, indices in identity_groups.items():
            if len(indices) > 0:
                other_identities = [k for k in identity_groups.keys() if k != identity_id]
                if other_identities:
                    other_id = np.random.choice(other_identities)
                    other_indices = identity_groups[other_id]
                    
                    i = np.random.choice(indices)
                    j = np.random.choice(other_indices)
                    
                    negative_pairs.append({
                        'type': 'face_real_body_other_id',
                        'face_feat': face_features[i],
                        'body_feat': body_features[j],
                        'identity_id': identity_ids[i]
                    })
                    
        return negative_pairs
        
    def save(self, filepath):
        """
        保存MemoryBank到文件
        
        Args:
            filepath: 保存路径
        """
        save_dict = {
            'face_centers': {k: v.cpu() for k, v in self.face_centers.items()},
            'body_centers': {k: v.cpu() for k, v in self.body_centers.items()},
            'face_counts': dict(self.face_counts),
            'body_counts': dict(self.body_counts),
            'feature_dim': self.feature_dim,
            'max_identities': self.max_identities
        }
        torch.save(save_dict, filepath)
        
    def load(self, filepath):
        """
        从文件加载MemoryBank
        
        Args:
            filepath: 文件路径
        """
        if os.path.exists(filepath):
            save_dict = torch.load(filepath, map_location='cpu')
            self.face_centers = save_dict['face_centers']
            self.body_centers = save_dict['body_centers']
            self.face_counts = defaultdict(int, save_dict['face_counts'])
            self.body_counts = defaultdict(int, save_dict['body_counts'])
            self.feature_dim = save_dict.get('feature_dim', self.feature_dim)
            self.max_identities = save_dict.get('max_identities', self.max_identities)
            print(f"MemoryBank loaded from {filepath}")
            print(f"Loaded {len(self.face_centers)} face centers, {len(self.body_centers)} body centers")
        else:
            print(f"MemoryBank file {filepath} not found, starting fresh")
            
    def get_stats(self):
        """
        获取MemoryBank统计信息
        
        Returns:
            stats: 统计信息字典
        """
        return {
            'num_face_centers': len(self.face_centers),
            'num_body_centers': len(self.body_centers),
            'total_face_samples': sum(self.face_counts.values()),
            'total_body_samples': sum(self.body_counts.values()),
            'avg_face_samples_per_id': np.mean(list(self.face_counts.values())) if self.face_counts else 0,
            'avg_body_samples_per_id': np.mean(list(self.body_counts.values())) if self.body_counts else 0
        }

class MultiModalDeepFakeDetector(nn.Module):
    """多模态DeepFake检测器主模型"""
    
    def __init__(self, 
                 face_model_name='vit_base_patch16_224.augreg2_in21k_ft_in1k',
                 body_model_name='vit_base_patch16_224.augreg2_in21k_ft_in1k',
                 pretrained=True,  # 添加pretrained参数
                 freeze_layers=9,
                 projection_dim=128,
                 classifier_hidden_dims=[512, 256],
                 memory_bank_size=10000):
        """
        Args:
            face_model_name: 人脸ViT模型名称
            body_model_name: 身体ViT模型名称
            pretrained: 是否使用预训练权重
            freeze_layers: 冻结前N层
            projection_dim: 对比学习投影维度
            classifier_hidden_dims: 分类器隐藏层维度
            memory_bank_size: MemoryBank最大容量
        """
        super(MultiModalDeepFakeDetector, self).__init__()
        
        # 双分支特征编码器
        self.face_encoder = ViTEncoder(face_model_name, pretrained=pretrained, freeze_layers=freeze_layers)
        self.body_encoder = ViTEncoder(body_model_name, pretrained=pretrained, freeze_layers=freeze_layers)
        
        # 获取特征维度
        self.feature_dim = self.face_encoder.feature_dim
        
        # 分类器分支（仅使用人脸特征）
        self.classifier = ClassifierHead(
            input_dim=self.feature_dim,
            hidden_dims=classifier_hidden_dims,
            num_classes=1
        )
        
        # 对比学习投影头（共享）
        self.projection_head = ProjectionHead(
            input_dim=self.feature_dim,
            output_dim=projection_dim
        )
        
        # MemoryBank
        self.memory_bank = MemoryBank(
            feature_dim=self.feature_dim,
            max_identities=memory_bank_size
        )
        
    def forward(self, face_imgs, body_imgs, identity_ids=None, return_features=False):
        """
        前向传播
        
        Args:
            face_imgs: 人脸图像 [B, 3, 224, 224]
            body_imgs: 身体图像 [B, 3, 192, 256]
            identity_ids: 身份ID [B] (可选)
            return_features: 是否返回特征
        Returns:
            outputs: 输出字典
        """
        # 特征提取
        face_features = self.face_encoder(face_imgs)  # [B, feature_dim]
        body_features = self.body_encoder(body_imgs)  # [B, feature_dim]
        
        # 分类器分支（仅使用人脸特征）
        fake_logits = self.classifier(face_features).squeeze(1)  # [B]
        fake_probs = torch.sigmoid(fake_logits)  # [B]
        
        outputs = {
            'fake_logits': fake_logits,
            'fake_probs': fake_probs
        }
        
        # 对比学习分支
        if return_features:
            face_proj = self.projection_head(face_features)  # [B, projection_dim]
            body_proj = self.projection_head(body_features)  # [B, projection_dim]
            
            outputs.update({
                'face_features': face_features,
                'body_features': body_features,
                'face_proj': face_proj,
                'body_proj': body_proj
            })
            
        # 结构一致性分数（如果提供identity_ids）
        if identity_ids is not None:
            sim_scores = self.memory_bank.compute_similarity(
                face_features, body_features, identity_ids
            )
            outputs['similarity_scores'] = sim_scores
            
        return outputs
        
    def update_memory_bank(self, face_features, body_features, identity_ids, labels):
        """
        更新MemoryBank
        
        Args:
            face_features: 人脸特征
            body_features: 身体特征
            identity_ids: 身份ID
            labels: 标签
        """
        self.memory_bank.update_centers(face_features, body_features, identity_ids, labels)
        
    def predict(self, face_imgs, body_imgs, identity_ids, 
                fake_threshold=0.6, sim_threshold=0.75):
        """
        推理预测
        
        Args:
            face_imgs: 人脸图像
            body_imgs: 身体图像
            identity_ids: 身份ID
            fake_threshold: 伪造概率阈值
            sim_threshold: 相似度阈值
        Returns:
            predictions: 预测结果字典
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(face_imgs, body_imgs, identity_ids)
            
            fake_probs = outputs['fake_probs']
            sim_scores = outputs['similarity_scores']
            
            # 联合判断
            fake_mask = fake_probs > fake_threshold
            sim_mask = sim_scores < sim_threshold
            
            # 最终预测：任一条件满足即判定为伪造
            final_preds = (fake_mask | sim_mask).long()
            
            return {
                'predictions': final_preds,  # 0: REAL, 1: FAKE
                'fake_probs': fake_probs,
                'similarity_scores': sim_scores,
                'fake_decisions': fake_mask,
                'sim_decisions': sim_mask
            }

def create_four_stage_model(num_classes=1, pretrained=True, use_srm=True, use_contrastive=True):
    """创建四阶段训练模型
    
    Args:
        num_classes: 分类类别数
        pretrained: 是否使用预训练权重
        use_srm: 是否使用形状正则化模块
        use_contrastive: 是否使用对比学习
    
    Returns:
        model: 四阶段训练模型
    """
    # 创建基础模型
    model = MultiModalDeepFakeDetector(
        face_model_name='vit_base_patch16_224.augreg2_in21k_ft_in1k',
        body_model_name='vit_base_patch16_224.augreg2_in21k_ft_in1k',
        pretrained=pretrained,
        freeze_layers=9,
        projection_dim=128,
        classifier_hidden_dims=[512, 256],
        memory_bank_size=10000
    )
    
    # 添加对比学习管理器（如果需要）
    if use_contrastive:
        from contrastive_learning_module import ContrastiveLearningManager
        model.contrastive_manager = ContrastiveLearningManager(
            feature_dim=model.feature_dim,
            projection_dim=128,
            temperature=0.1,
            memory_alpha=0.9  # 修正参数名
        )
    
    return model