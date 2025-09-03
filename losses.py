#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多模态DeepFake检测系统 - 损失函数定义
包含监督对比学习损失和分类损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SupConLoss(nn.Module):
    """监督对比学习损失函数
    
    支持batch内基于identity的对比学习
    仅使用真实样本进行对比学习
    """
    
    def __init__(self, temperature=0.07, base_temperature=0.07):
        """
        Args:
            temperature: 温度参数，控制相似度的锐度
            base_temperature: 基础温度参数
        """
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        
    def forward(self, face_proj, body_proj, identity_ids, labels=None):
        """
        计算监督对比学习损失
        
        Args:
            face_proj: 人脸投影特征 [B, projection_dim]
            body_proj: 身体投影特征 [B, projection_dim]
            identity_ids: 身份ID [B]
            labels: 标签 [B] (0: 真实, 1: 伪造)
        Returns:
            loss: 对比学习损失
        """
        device = face_proj.device
        batch_size = face_proj.shape[0]
        
        # 如果提供了labels，只使用真实样本
        if labels is not None:
            # 确保labels是tensor类型
            if not isinstance(labels, torch.Tensor):
                labels = torch.tensor(labels, device=device)
            # 确保labels是1维的
            if labels.dim() == 0:
                labels = labels.unsqueeze(0)
            real_mask = (labels == 0)
            if real_mask.sum() == 0:
                return torch.tensor(0.0, device=device, requires_grad=True)
                
            face_proj = face_proj[real_mask]
            body_proj = body_proj[real_mask]
            identity_ids = identity_ids[real_mask]
            batch_size = face_proj.shape[0]
            
        if batch_size < 2:
            return torch.tensor(0.0, device=device, requires_grad=True)
            
        # 归一化特征
        face_proj = F.normalize(face_proj, dim=1)
        body_proj = F.normalize(body_proj, dim=1)
        
        # 构建特征矩阵：[face_features; body_features]
        features = torch.cat([face_proj, body_proj], dim=0)  # [2B, projection_dim]
        
        # 构建标签：[identity_ids; identity_ids]
        labels_extended = torch.cat([identity_ids, identity_ids], dim=0)  # [2B]
        
        # 计算相似度矩阵
        similarity_matrix = torch.matmul(features, features.T) / self.temperature  # [2B, 2B]
        
        # 创建标签掩码（相同identity为正样本）
        labels_extended = labels_extended.view(-1, 1)
        mask = torch.eq(labels_extended, labels_extended.T).float().to(device)  # [2B, 2B]
        
        # 移除对角线（自己与自己的相似度）
        logits_mask = torch.ones_like(mask) - torch.eye(2 * batch_size).to(device)
        mask = mask * logits_mask
        
        # 检查是否有正样本对
        if mask.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        # 计算对比损失 - 添加数值稳定性
        # 减去最大值以防止exp溢出
        similarity_matrix_stable = similarity_matrix - similarity_matrix.max(dim=1, keepdim=True)[0].detach()
        exp_logits = torch.exp(similarity_matrix_stable) * logits_mask
        
        # 添加epsilon防止log(0)
        eps = 1e-8
        log_prob = similarity_matrix_stable - torch.log(exp_logits.sum(1, keepdim=True) + eps)
        
        # 计算每个样本的正样本平均对数概率
        mask_sum = mask.sum(1)
        mean_log_prob_pos = (mask * log_prob).sum(1) / (mask_sum + eps)
        
        # 过滤掉没有正样本的情况
        valid_mask = mask_sum > 0
        if valid_mask.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
            
        mean_log_prob_pos = mean_log_prob_pos[valid_mask]
        
        # 计算最终损失
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos.mean()
        
        # 检查是否为NaN或无穷大
        if torch.isnan(loss) or torch.isinf(loss):
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        return loss

class FocalLoss(nn.Module):
    """Focal Loss - 处理类别不平衡问题"""
    
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: 类别权重
            gamma: 聚焦参数
            reduction: 损失聚合方式
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        """
        Args:
            inputs: 预测logits [B, num_classes]
            targets: 真实标签 [B]
        Returns:
            loss: focal loss
        """
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class WeightedBCELoss(nn.Module):
    """加权二元交叉熵损失"""
    
    def __init__(self, pos_weight=3.0):
        """
        Args:
            pos_weight: 正样本权重（用于处理数据不平衡）
        """
        super(WeightedBCELoss, self).__init__()
        self.pos_weight = pos_weight
        
    def forward(self, inputs, targets):
        """
        Args:
            inputs: 预测logits [B, 2] 或 [B]
            targets: 真实标签 [B] (0 或 1)
        Returns:
            loss: 加权BCE损失
        """
        if inputs.dim() == 2:  # [B, 2] -> [B]
            inputs = inputs.squeeze(1)  # 兼容早期二维单通道输出
            
        targets = targets.float()
        if targets.dim() == 2:  # [B, 1] -> [B]
            targets = targets.squeeze(1)
        
        # 计算BCE损失
        bce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, 
            pos_weight=torch.tensor(self.pos_weight).to(inputs.device),
            reduction='mean'
        )
        
        return bce_loss

class CombinedLoss(nn.Module):
    """组合损失函数 - 分类损失 + 对比学习损失 + MemoryBank损失"""
    
    def __init__(self, 
                 classification_weight=1.0,
                 contrastive_weight=0.2,
                 memory_bank_weight=0.1,
                 pos_weight=3.0,
                 temperature=0.07,
                 use_focal=False,
                 focal_alpha=1.0,
                 focal_gamma=2.0,
                 memory_margin=0.3):
        """
        Args:
            classification_weight: 分类损失权重
            contrastive_weight: 对比学习损失权重
            memory_bank_weight: MemoryBank损失权重
            pos_weight: BCE正样本权重
            temperature: 对比学习温度参数
            use_focal: 是否使用Focal Loss
            focal_alpha: Focal Loss alpha参数
            focal_gamma: Focal Loss gamma参数
            memory_margin: MemoryBank损失的margin参数
        """
        super(CombinedLoss, self).__init__()
        
        self.classification_weight = classification_weight
        self.contrastive_weight = contrastive_weight
        self.memory_bank_weight = memory_bank_weight
        
        # 分类损失
        if use_focal:
            self.classification_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        else:
            self.classification_loss = WeightedBCELoss(pos_weight=pos_weight)
            
        # 对比学习损失
        self.contrastive_loss = SupConLoss(temperature=temperature)
        
        # MemoryBank损失
        self.memory_bank_loss = MemoryBankLoss(margin=memory_margin, temperature=temperature)
        
    def forward(self, outputs, targets, identity_ids, labels, use_contrastive=True, memory_bank=None):
        """
        计算组合损失
        
        Args:
            outputs: 模型输出字典
            targets: 分类目标 [B]
            identity_ids: 身份ID [B]
            labels: 真假标签 [B]
            use_contrastive: 是否使用对比学习损失
            memory_bank: EnhancedMemoryBank实例（可选）
        Returns:
            loss_dict: 损失字典
        """
        # 分类损失
        fake_logits = outputs['fake_logits']
        cls_loss = self.classification_loss(fake_logits, targets)
        
        total_loss = self.classification_weight * cls_loss
        
        loss_dict = {
            'total_loss': total_loss,
            'classification_loss': cls_loss,
            'contrastive_loss': torch.tensor(0.0, device=cls_loss.device),
            'memory_bank_loss': torch.tensor(0.0, device=cls_loss.device)
        }
        
        # 对比学习损失（仅在真实样本上计算）
        if use_contrastive and 'face_proj' in outputs and 'body_proj' in outputs:
            face_proj = outputs['face_proj']
            body_proj = outputs['body_proj']
            
            con_loss = self.contrastive_loss(face_proj, body_proj, identity_ids, labels)
            
            total_loss = total_loss + self.contrastive_weight * con_loss
            
            loss_dict.update({
                'total_loss': total_loss,
                'contrastive_loss': con_loss
            })
        
        # MemoryBank损失（仅在真实样本上计算）
        if memory_bank is not None and 'face_features' in outputs and 'body_features' in outputs:
            face_features = outputs['face_features']
            body_features = outputs['body_features']
            
            mb_loss = self.memory_bank_loss(face_features, body_features, identity_ids, labels, memory_bank)
            
            total_loss = total_loss + self.memory_bank_weight * mb_loss
            
            loss_dict.update({
                'total_loss': total_loss,
                'memory_bank_loss': mb_loss
            })
            
        return loss_dict

class TripletLoss(nn.Module):
    """三元组损失 - 可选的对比学习方法"""
    
    def __init__(self, margin=0.3):
        """
        Args:
            margin: 边界参数
        """
        super(TripletLoss, self).__init__()
        self.margin = margin
        
    def forward(self, anchor, positive, negative):
        """
        Args:
            anchor: 锚点特征 [B, dim]
            positive: 正样本特征 [B, dim]
            negative: 负样本特征 [B, dim]
        Returns:
            loss: 三元组损失
        """
        # 计算距离
        pos_dist = F.pairwise_distance(anchor, positive, p=2)
        neg_dist = F.pairwise_distance(anchor, negative, p=2)
        
        # 三元组损失
        loss = F.relu(pos_dist - neg_dist + self.margin)
        
        return loss.mean()

class ConsistencyLoss(nn.Module):
    """一致性损失 - 基于MemoryBank的结构一致性"""
    
    def __init__(self, margin=0.1):
        """
        Args:
            margin: 一致性边界
        """
        super(ConsistencyLoss, self).__init__()
        self.margin = margin
        
    def forward(self, similarity_scores, labels):
        """
        Args:
            similarity_scores: 结构一致性分数 [B]
            labels: 真假标签 [B] (0: 真实, 1: 伪造)
        Returns:
            loss: 一致性损失
        """
        # 真实样本应该有高一致性，伪造样本应该有低一致性
        target_scores = 1.0 - labels.float()  # 真实样本目标为1，伪造样本目标为0
        
        # 使用MSE损失
        consistency_loss = F.mse_loss(similarity_scores, target_scores)
        
        return consistency_loss

class MemoryBankLoss(nn.Module):
    """MemoryBank参与训练的损失函数"""
    
    def __init__(self, margin=0.3, temperature=0.07):
        """
        Args:
            margin: 三元组损失的边界
            temperature: InfoNCE损失的温度参数
        """
        super(MemoryBankLoss, self).__init__()
        self.margin = margin
        self.temperature = temperature
        
    def forward(self, face_features, body_features, identity_ids, labels, memory_bank):
        """
        计算MemoryBank参与的损失
        
        Args:
            face_features: 人脸特征 [B, dim]
            body_features: 身体特征 [B, dim]
            identity_ids: 身份ID [B]
            labels: 真假标签 [B] (0: 真实, 1: 伪造)
            memory_bank: EnhancedMemoryBank实例
        Returns:
            loss: MemoryBank损失
        """
        device = face_features.device
        batch_size = face_features.shape[0]
        
        # 只对真实样本计算损失
        real_mask = (labels == 0)
        if real_mask.sum() == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        real_face_features = face_features[real_mask]
        real_body_features = body_features[real_mask]
        real_identity_ids = identity_ids[real_mask]
        
        total_loss = torch.tensor(0.0, device=device, requires_grad=True)
        valid_samples = 0
        
        for i, identity_id in enumerate(real_identity_ids):
            identity_id = str(identity_id.item())
            
            # 检查该身份是否在MemoryBank中
            if identity_id not in memory_bank.f_face_center or identity_id not in memory_bank.f_body_center:
                continue
                
            # 获取当前样本特征
            curr_face = real_face_features[i:i+1]  # [1, dim]
            curr_body = real_body_features[i:i+1]  # [1, dim]
            
            # 获取MemoryBank中的中心特征
            face_center = torch.from_numpy(memory_bank.f_face_center[identity_id]).float().to(device)
            body_center = torch.from_numpy(memory_bank.f_body_center[identity_id]).float().to(device)
            
            if face_center.ndim == 1:
                face_center = face_center.unsqueeze(0)
            if body_center.ndim == 1:
                body_center = body_center.unsqueeze(0)
            
            # 归一化特征
            curr_face = F.normalize(curr_face, p=2, dim=-1)
            curr_body = F.normalize(curr_body, p=2, dim=-1)
            face_center = F.normalize(face_center, p=2, dim=-1)
            body_center = F.normalize(body_center, p=2, dim=-1)
            
            # 计算正样本相似度损失（拉近当前特征与记忆中心）
            face_pos_loss = 1.0 - F.cosine_similarity(curr_face, face_center, dim=-1)
            body_pos_loss = 1.0 - F.cosine_similarity(curr_body, body_center, dim=-1)
            
            # 获取负样本（其他身份的中心特征）
            neg_loss = torch.tensor(0.0, device=device)
            neg_count = 0
            
            for other_id in memory_bank.f_face_center.keys():
                if other_id != identity_id:
                    other_face_center = torch.from_numpy(memory_bank.f_face_center[other_id]).float().to(device)
                    other_body_center = torch.from_numpy(memory_bank.f_body_center[other_id]).float().to(device)
                    
                    if other_face_center.ndim == 1:
                        other_face_center = other_face_center.unsqueeze(0)
                    if other_body_center.ndim == 1:
                        other_body_center = other_body_center.unsqueeze(0)
                    
                    other_face_center = F.normalize(other_face_center, p=2, dim=-1)
                    other_body_center = F.normalize(other_body_center, p=2, dim=-1)
                    
                    # 计算与负样本的相似度，希望降低
                    face_neg_sim = F.cosine_similarity(curr_face, other_face_center, dim=-1)
                    body_neg_sim = F.cosine_similarity(curr_body, other_body_center, dim=-1)
                    
                    # 使用ReLU确保只有相似度高于margin的负样本才产生损失
                    neg_loss += F.relu(face_neg_sim - self.margin) + F.relu(body_neg_sim - self.margin)
                    neg_count += 1
            
            if neg_count > 0:
                neg_loss = neg_loss / neg_count
            
            # 组合损失
            sample_loss = face_pos_loss.mean() + body_pos_loss.mean() + neg_loss
            total_loss = total_loss + sample_loss
            valid_samples += 1
        
        if valid_samples > 0:
            total_loss = total_loss / valid_samples
        
        return total_loss

def get_loss_function(loss_config):
    """根据配置获取损失函数
    
    Args:
        loss_config: 损失函数配置字典
    Returns:
        loss_fn: 损失函数实例
    """
    loss_type = loss_config.get('type', 'combined')
    
    if loss_type == 'combined':
        return CombinedLoss(
            classification_weight=loss_config.get('classification_weight', 1.0),
            contrastive_weight=loss_config.get('contrastive_weight', 0.2),
            memory_bank_weight=loss_config.get('memory_bank_weight', 0.1),
            pos_weight=loss_config.get('pos_weight', 3.0),
            temperature=loss_config.get('temperature', 0.07),
            use_focal=loss_config.get('use_focal', False),
            focal_alpha=loss_config.get('focal_alpha', 1.0),
            focal_gamma=loss_config.get('focal_gamma', 2.0),
            memory_margin=loss_config.get('memory_margin', 0.3)
        )
    elif loss_type == 'bce':
        return WeightedBCELoss(pos_weight=loss_config.get('pos_weight', 3.0))
    elif loss_type == 'focal':
        return FocalLoss(
            alpha=loss_config.get('focal_alpha', 1.0),
            gamma=loss_config.get('focal_gamma', 2.0)
        )
    elif loss_type == 'supcon':
        return SupConLoss(temperature=loss_config.get('temperature', 0.07))
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

# 损失函数配置示例
DEFAULT_LOSS_CONFIG = {
    'type': 'combined',
    'classification_weight': 1.0,
    'contrastive_weight': 0.2,
    'memory_bank_weight': 0.1,
    'pos_weight': 3.0,
    'temperature': 0.07,
    'use_focal': False,
    'focal_alpha': 1.0,
    'focal_gamma': 2.0,
    'memory_margin': 0.3
}

WARMUP_LOSS_CONFIG = {
    'type': 'bce',
    'pos_weight': 3.0
}

CONTRASTIVE_LOSS_CONFIG = {
    'type': 'combined',
    'classification_weight': 1.0,
    'contrastive_weight': 0.2,
    'memory_bank_weight': 0.1,
    'pos_weight': 3.0,
    'temperature': 0.07,
    'memory_margin': 0.3
}