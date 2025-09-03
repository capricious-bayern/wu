#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对比学习模块 - 包含记忆银行、对比损失和相关组件
专门用于身份一致性学习和特征对比
修复关键问题：身份标签映射、类型判断、数值稳定性、设备一致性等
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import defaultdict
import os

class IdentityMemoryBank:
    """身份记忆银行 - 存储每个身份的人脸和身体特征中心"""
    
    def __init__(self, feature_dim=768, alpha=0.9, device=None):
        self.feature_dim = feature_dim
        self.alpha = alpha  # 动量更新系数
        self.device = device if device is not None else torch.device('cpu')
        self.face_centers = {}  # 存储人脸特征中心
        self.body_centers = {}  # 存储身体特征中心
    
    def update_batch(self, ids, face_feats, body_feats, labels):
        """批量更新记忆银行 - 修复类型判断问题"""
        # 确保 labels 的类型安全处理
        if torch.is_tensor(labels):
            labels_np = labels.cpu().numpy()
        else:
            labels_np = np.array(labels)
        
        for i, identity_id in enumerate(ids):
            # 修复布尔判断问题：明确检查标签值和身份ID有效性
            label_i = int(labels_np[i])
            if label_i == 0 and identity_id is not None and identity_id != '':
                self.update(identity_id, face_feats[i], body_feats[i])
    
    def update(self, identity_id, face_feat, body_feat):
        """更新单个身份的特征中心 - 统一设备策略"""
        # 统一设备策略：根据初始化时的 device 决定存储位置
        face_feat = face_feat.detach().to(self.device)
        body_feat = body_feat.detach().to(self.device)
        
        if identity_id in self.face_centers:
            # 动量更新
            self.face_centers[identity_id] = self.alpha * self.face_centers[identity_id] + (1 - self.alpha) * face_feat
            self.body_centers[identity_id] = self.alpha * self.body_centers[identity_id] + (1 - self.alpha) * body_feat
        else:
            # 初始化
            self.face_centers[identity_id] = face_feat
            self.body_centers[identity_id] = body_feat
    
    def get_face_center(self, identity_id):
        return self.face_centers.get(identity_id, None)
    
    def get_body_center(self, identity_id):
        return self.body_centers.get(identity_id, None)
    
    def save(self, path):
        """保存记忆银行 - 增加 metadata 记录"""
        save_data = {
            'face_centers': self.face_centers,
            'body_centers': self.body_centers,
            'feature_dim': self.feature_dim,
            'alpha': self.alpha,
            'device': str(self.device),
            'identity_ids': list(self.face_centers.keys()),
            'num_identities': len(self.face_centers)
        }
        torch.save(save_data, path)
    
    def load(self, path):
        """加载记忆银行 - 恢复设备状态"""
        if os.path.exists(path):
            data = torch.load(path, map_location='cpu')
            self.face_centers = data['face_centers']
            self.body_centers = data['body_centers']
            self.feature_dim = data.get('feature_dim', 768)
            self.alpha = data.get('alpha', 0.9)
            
            # 恢复到正确设备
            self.to_device(self.device)
            return True
        return False
    
    def to_device(self, device):
        """将记忆银行移动到指定设备 - 检查空值"""
        self.device = device
        for key in list(self.face_centers.keys()):
            if self.face_centers[key] is not None:
                self.face_centers[key] = self.face_centers[key].to(device)
            if self.body_centers[key] is not None:
                self.body_centers[key] = self.body_centers[key].to(device)
    
    def check_consistency(self, face_feature, body_feature, threshold=0.85):
        """
        核心查表功能：检查人脸-身体特征的结构一致性
        
        Args:
            face_feature: 输入的人脸特征向量 (torch.Tensor or numpy array)
            body_feature: 输入的身体特征向量 (torch.Tensor or numpy array)
            threshold: 一致性判断阈值，默认0.85
        
        Returns:
            bool: True表示结构一致（真实），False表示结构不一致（伪造）
        """
        if len(self.face_centers) == 0:
            # MemoryBank为空，无法进行一致性检查
            return False
        
        # 确保输入是torch tensor并移到正确设备
        if isinstance(face_feature, np.ndarray):
            face_feature = torch.from_numpy(face_feature).float().to(self.device)
        else:
            face_feature = face_feature.to(self.device)
        
        if isinstance(body_feature, np.ndarray):
            body_feature = torch.from_numpy(body_feature).float().to(self.device)
        else:
            body_feature = body_feature.to(self.device)
        
        # 确保特征是1D
        if len(face_feature.shape) > 1:
            face_feature = face_feature.flatten()
        if len(body_feature.shape) > 1:
            body_feature = body_feature.flatten()
        
        # 归一化输入特征
        face_feature = F.normalize(face_feature.unsqueeze(0), dim=1).squeeze(0)
        body_feature = F.normalize(body_feature.unsqueeze(0), dim=1).squeeze(0)
        
        # 1. 人脸 → 身份：找到最相似的身份
        best_match_id = None
        best_face_similarity = -1.0
        
        for identity_id, face_center in self.face_centers.items():
            # 计算余弦相似度
            face_center_norm = F.normalize(face_center.unsqueeze(0), dim=1).squeeze(0)
            similarity = torch.cosine_similarity(face_feature, face_center_norm, dim=0).item()
            
            if similarity > best_face_similarity:
                best_face_similarity = similarity
                best_match_id = identity_id
        
        # 如果最高人脸相似度都很低，认为是未知身份
        if best_face_similarity < 0.7:
            return False
        
        # 2. 身份 → 身体：检查身体特征一致性
        if best_match_id not in self.body_centers:
            return False
        
        body_center = self.body_centers[best_match_id]
        body_center_norm = F.normalize(body_center.unsqueeze(0), dim=1).squeeze(0)
        body_similarity = torch.cosine_similarity(body_feature, body_center_norm, dim=0).item()
        
        # 3. 一致性判断
        is_consistent = body_similarity > threshold
        
        return is_consistent
    
    def get_consistency_scores(self, face_features, body_features, identity_ids, threshold=0.8):
        """
        批量计算一致性分数，返回一个代表“伪造”概率的列表。
        分数越高，越不一致，越可能是伪造。
        """
        scores = []
        for i in range(len(face_features)):
            face_feat = face_features[i]
            body_feat = body_features[i]
            identity_id = identity_ids[i]

            # 默认不一致（伪造概率为1）
            score = 1.0

            if identity_id is not None and identity_id in self.face_centers and identity_id in self.body_centers:
                # 确保输入是torch tensor并移到正确设备
                if isinstance(face_feat, np.ndarray):
                    face_feat = torch.from_numpy(face_feat).float().to(self.device)
                else:
                    face_feat = face_feat.to(self.device)
                
                if isinstance(body_feat, np.ndarray):
                    body_feat = torch.from_numpy(body_feat).float().to(self.device)
                else:
                    body_feat = body_feat.to(self.device)

                # 归一化
                face_feat_norm = F.normalize(face_feat.unsqueeze(0), dim=1).squeeze(0)
                body_feat_norm = F.normalize(body_feat.unsqueeze(0), dim=1).squeeze(0)
                
                face_center_norm = F.normalize(self.face_centers[identity_id].unsqueeze(0), dim=1).squeeze(0)
                body_center_norm = F.normalize(self.body_centers[identity_id].unsqueeze(0), dim=1).squeeze(0)

                # 计算与指定ID中心的相似度
                face_sim = torch.cosine_similarity(face_feat_norm, face_center_norm, dim=0).item()
                body_sim = torch.cosine_similarity(body_feat_norm, body_center_norm, dim=0).item()

                # 一致性分数：如果人脸和身体都相似，则分数低（真实）
                # 否则分数高（伪造）
                # 这里我们用 1 - body_sim 作为不一致的分数
                if face_sim > 0.7: # 人脸匹配
                    score = 1.0 - body_sim
            
            scores.append(score)
        return scores
    
    def get_stats(self):
        """获取记忆银行统计信息"""
        return {
            'num_identities': len(self.face_centers),
            'feature_dim': self.feature_dim,
            'alpha': self.alpha,
            'device': str(self.device)
        }

class SupConLoss(nn.Module):
    """监督对比损失 - 修复数值稳定性问题"""
    
    def __init__(self, temperature=0.07, eps=1e-8):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.eps = eps  # 数值稳定性保护
    
    def forward(self, features, labels):
        """
        Args:
            features: [batch_size, n_views, feature_dim] 或 [batch_size, feature_dim]
            labels: [batch_size] 标签
        """
        device = features.device
        
        if len(features.shape) < 3:
            features = features.unsqueeze(1)
        
        batch_size = features.shape[0]
        if labels is not None and labels.shape[0] != batch_size:
            raise ValueError(f'标签数量({labels.shape[0]})与批次大小({batch_size})不匹配')
        
        # 归一化特征
        features = F.normalize(features, dim=2)
        
        # 计算相似度矩阵
        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        
        anchor_feature = contrast_feature
        anchor_count = contrast_count
        
        # 计算logits
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature
        )
        
        # 数值稳定性
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()
        
        # 创建mask
        mask = torch.eye(batch_size * anchor_count, dtype=torch.float32).to(device)
        
        # 标签mask - 修复维度和类型检查
        if labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError(f'标签维度错误: 期望{batch_size}, 实际{labels.shape[0]}')
            # 确保标签类型正确
            labels = labels.long() if labels.dtype != torch.long else labels
            labels = torch.cat([labels for _ in range(anchor_count)], dim=0)
            mask_label = torch.eq(labels, labels.T).float().to(device)
        else:
            mask_label = mask
        
        # 移除自身对比
        mask_label = mask_label * (1 - mask)
        
        # 计算log_prob
        exp_logits = torch.exp(logits) * (1 - mask)
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + self.eps)
        
        # 修复除零问题：计算平均log-likelihood
        pos_per_anchor = mask_label.sum(1)  # 每个anchor的正样本数
        
        # 避免除零并处理无正样本的情况
        mean_log_prob_pos = (mask_label * log_prob).sum(1) / (pos_per_anchor + self.eps)
        
        # 只对有正样本的anchor计算损失
        valid_mask = (pos_per_anchor > 0).float()
        loss = -(mean_log_prob_pos * valid_mask).sum() / (valid_mask.sum() + self.eps)
        
        return loss

class ProjectionHead(nn.Module):
    """投影头 - 将特征投影到对比学习空间"""
    
    def __init__(self, in_dim=768, out_dim=128):
        super(ProjectionHead, self).__init__()
        self.in_dim = in_dim
        self.projection = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2),
            nn.ReLU(),
            nn.Linear(in_dim // 2, out_dim)
        )
    
    def forward(self, x):
        """投影并L2归一化 - 确保输入维度为[B, D]"""
        if len(x.shape) != 2:
            raise ValueError(f'期望输入维度为[batch_size, feature_dim], 实际为{x.shape}')
        if x.shape[1] != self.in_dim:
            raise ValueError(f'输入特征维度不匹配: 期望 {self.in_dim}, 实际 {x.shape[1]}')
        return F.normalize(self.projection(x), dim=1)

class ContrastiveLearningManager:
    """对比学习管理器 - 统一管理对比学习相关组件"""
    
    def __init__(self, feature_dim=768, projection_dim=128, temperature=0.07, memory_alpha=0.9, device=None):
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.memory_bank = IdentityMemoryBank(feature_dim, memory_alpha, self.device)
        self.contrastive_loss = SupConLoss(temperature)
        self.projection_head = ProjectionHead(feature_dim, projection_dim)
        self.feature_dim = feature_dim
        self.projection_dim = projection_dim
    
    def compute_contrastive_loss(self, face_feats, body_feats, identity_ids, labels):
        """计算对比损失 - 修复设备不一致问题"""
        # 只对真实样本计算对比损失
        real_mask = (labels.view(-1) == 0)
        if real_mask.sum().item() == 0:
            return torch.tensor(0.0, device=face_feats.device)
        
        idx = real_mask.nonzero(as_tuple=True)[0]
        real_face_feats = face_feats.index_select(0, idx)
        real_body_feats = body_feats.index_select(0, idx)
        indices = idx.tolist()
        real_ids = [identity_ids[j] for j in indices]
        
        if len(real_ids) == 0:
            return torch.tensor(0.0, device=face_feats.device)
        
        # 确保projection_head在当前设备上
        current_device = face_feats.device
        self.projection_head = self.projection_head.to(current_device)
        
        # 投影特征
        face_proj = self.projection_head(real_face_feats)
        body_proj = self.projection_head(real_body_feats)
        
        # 组合人脸和身体特征
        combined_features = torch.cat([
            face_proj.unsqueeze(1), 
            body_proj.unsqueeze(1)
        ], dim=1)
        
        # 修复关键问题：正确的身份标签映射
        unique_ids = list(dict.fromkeys(real_ids))
        id2idx = {id_: idx for idx, id_ in enumerate(unique_ids)}
        identity_labels = torch.tensor(
            [id2idx[id_] for id_ in real_ids], 
            device=current_device, 
            dtype=torch.long
        )
        
        return self.contrastive_loss(combined_features, identity_labels)
    
    def get_consistency_scores(self, face_feats, body_feats, identity_ids, threshold=0.8):
        """调用 memory bank 的批量一致性检查"""
        if self.memory_bank is None:
            return [0.5] * len(face_feats) # 如果没有memory bank，返回中性分数
        
        return self.memory_bank.get_consistency_scores(
            face_feats, body_feats, identity_ids, threshold=threshold
        )
    
    def update_memory_bank(self, face_feats, body_feats, identity_ids, labels):
        """更新记忆银行 - 使用修复后的批量更新方法"""
        with torch.no_grad():
            self.memory_bank.update_batch(identity_ids, face_feats, body_feats, labels)
    
    def save_state(self, save_dir):
        """保存对比学习状态"""
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存记忆银行
        memory_path = os.path.join(save_dir, 'memory_bank.pth')
        self.memory_bank.save(memory_path)
        
        # 保存投影头
        projection_path = os.path.join(save_dir, 'projection_head.pth')
        torch.save(self.projection_head.state_dict(), projection_path)
        
        return {
            'memory_bank_path': memory_path,
            'projection_head_path': projection_path
        }
    
    def load_state(self, save_dir):
        """加载对比学习状态"""
        # 加载记忆银行
        memory_path = os.path.join(save_dir, 'memory_bank.pth')
        memory_loaded = self.memory_bank.load(memory_path)
        
        # 加载投影头
        projection_path = os.path.join(save_dir, 'projection_head.pth')
        projection_loaded = False
        if os.path.exists(projection_path):
            self.projection_head.load_state_dict(torch.load(projection_path, map_location='cpu'))
            projection_loaded = True
        
        # 确保设备一致性
        self.to_device(self.device)
        
        return {
            'memory_bank_loaded': memory_loaded,
            'projection_head_loaded': projection_loaded
        }
    
    def to_device(self, device):
        """移动到指定设备 - 统一设备管理"""
        self.device = device
        self.projection_head = self.projection_head.to(device)
        if hasattr(self.memory_bank, 'to_device'):
            self.memory_bank.to_device(device)
        self.contrastive_loss = self.contrastive_loss.to(device)
    
    def get_stats(self):
        """获取统计信息"""
        return {
            'memory_bank_stats': self.memory_bank.get_stats(),
            'feature_dim': self.feature_dim,
            'projection_dim': self.projection_dim,
            'device': str(self.device)
        }

def create_contrastive_learning_manager(feature_dim=768, projection_dim=128, temperature=0.07, memory_alpha=0.9, device=None):
    """创建对比学习管理器的工厂函数 - 支持设备参数"""
    return ContrastiveLearningManager(
        feature_dim=feature_dim,
        projection_dim=projection_dim,
        temperature=temperature,
        memory_alpha=memory_alpha,
        device=device
    )