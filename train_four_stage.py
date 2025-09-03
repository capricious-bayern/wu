#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
四阶段多模态DeepFake检测训练系统
阶段1 (1-3轮): 仅训练分类头，学习率1e-3
阶段2 (4-10轮): 解冻3块，分层学习率：头部1e-3，解冻层5e-5
阶段3 (11-20轮): 解冻6块，添加空间注意力机制，使用余弦退火调度
阶段4 (21-50轮): 添加对比学习模块
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# 导入自定义模块
from models import MultiModalDeepFakeDetector, MemoryBank
from losses import WARMUP_LOSS_CONFIG, CONTRASTIVE_LOSS_CONFIG
from multimodal_dataloader import create_multimodal_dataloaders

class SpatialAttention(nn.Module):
    """空间注意力机制"""
    def __init__(self, in_channels=768):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels // 8, 1)
        self.conv2 = nn.Conv2d(in_channels // 8, 1, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # x: [B, 768, H, W]
        attention = self.conv1(x)
        attention = torch.relu(attention)
        attention = self.conv2(attention)
        attention = self.sigmoid(attention)
        return x * attention

class EnhancedMultiModalDetector(nn.Module):
    """增强的多模态检测器，支持空间注意力"""
    def __init__(self, face_model_name, body_model_name, projection_dim=128, 
                 freeze_layers=9, use_spatial_attention=False):
        super().__init__()
        
        # 基础模型
        self.base_model = MultiModalDeepFakeDetector(
            face_model_name, body_model_name, projection_dim, freeze_layers
        )
        
        # SRM
        self.use_srm = use_srm
        if use_srm:
            self.face_srm = ShapeRegularizerModule(768)
            self.body_srm = ShapeRegularizerModule(768)
            
    def forward(self, face_img, body_img, return_features=False):
        # 获取特征图
        face_features = self.base_model.face_encoder.forward_features(face_img)
        body_features = self.base_model.body_encoder.forward_features(body_img)
        
        # 应用SRM
        if self.use_srm:
            # 重塑为空间维度
            B = face_features.shape[0]
            face_spatial = face_features[:, 1:].transpose(1, 2).view(B, 768, 14, 14)
            body_spatial = body_features[:, 1:].transpose(1, 2).view(B, 768, 12, 16)
            
            # 应用SRM
            face_spatial, face_weights = self.face_srm(face_spatial)
            body_spatial, body_weights = self.body_srm(body_spatial)
            
            # 重塑回序列
            face_features = torch.cat([
                face_features[:, :1],  # CLS token
                face_spatial.view(B, 768, -1).transpose(1, 2)
            ], dim=1)
            body_features = torch.cat([
                body_features[:, :1],  # CLS token
                body_spatial.view(B, 768, -1).transpose(1, 2)
            ], dim=1)
        
        # 获取全局特征
        face_feat = self.base_model.face_encoder.forward_head(face_features)
        body_feat = self.base_model.body_encoder.forward_head(body_features)
        
        # 分类预测 - 现在分类器输出单维度，直接使用
        fake_logits = self.base_model.classifier(face_feat).squeeze()  # [B]
        
        if return_features:
            # 投影特征（用于对比学习）
            face_proj = self.base_model.projection_head(face_feat)
            body_proj = self.base_model.projection_head(body_feat)
            return fake_logits, face_feat, body_feat, face_proj, body_proj
        
        return fake_logits

class FourStageTrainer:
    """四阶段训练器"""
    
    def __init__(self, config):
        self.config = config
        self.device = torch.device(config['device'])
        
        # 创建模型
        self.model = EnhancedMultiModalDetector(
            face_model_name=config['face_model'],
            body_model_name=config['body_model'],
            projection_dim=config['projection_dim'],
            freeze_layers=config['freeze_layers'],
            use_spatial_attention=False  # 初始不使用
        ).to(self.device)
        
        # MemoryBank - 设置保存路径
        self.memory_bank_save_path = '/autodl-tmp/outputs_streaming'
        os.makedirs(self.memory_bank_save_path, exist_ok=True)
        
        self.memory_bank = MemoryBank(
            feature_dim=768,
            max_identities=config['memory_bank_size']
        )
        
        # 损失函数 - 解决严重偏向预测为假的问题
        # 数据比例：真实11020，假的11278，比例接近1:1
        # 修复：将pos_weight从2.5降低到1.5，阈值从0.5调整到0.4
        self.classification_loss = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor([1.5]).to(self.device)  # 降低权重，避免过度偏向真实
        )
        
        # 修复阈值：降低分类阈值使模型更敏感于伪造样本
        self.fake_threshold = 0.4  # 从0.5降低到0.4
        
        # 训练状态
        self.current_epoch = 0
        self.current_stage = 1
        self.best_acc = 0.0
        self.best_auc = 0.0
        
        # 日志
        self.train_losses = []
        self.val_accs = []
        self.val_aucs = []
        
        # 创建保存目录
        self.save_dir = Path(config['save_dir'])
        self.model_dir = self.save_dir / 'models'
        self.log_dir = self.save_dir / 'logs'
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化优化器和调度器
        self.optimizer = None
        self.scheduler = None
        self.setup_stage(1)  # 初始化为阶段1
        
    def get_current_stage(self, epoch):
        """根据epoch确定当前训练阶段
        修正的训练策略：
        - 阶段1 (1-10轮): 仅训练分类头
        - 阶段2 (11-30轮): 解冻3层
        - 阶段3 (31-50轮): 解冻6层+空间注意力
        - 阶段4 (51-80轮): 加入对比学习+记忆银行
        """
        if epoch <= 10:
            return 1  # 阶段1: 仅训练分类头
        elif epoch <= 30:
            return 2  # 阶段2: 解冻3层
        elif epoch <= 50:
            return 3  # 阶段3: 解冻6层+空间注意力
        else:
            return 4  # 阶段4: 对比学习+记忆银行(从51轮开始)
    
    def setup_stage(self, stage):
        """设置训练阶段"""
        print(f"\n=== 进入阶段 {stage} ===")
        
        if stage == 1:
            # 阶段1: 仅训练分类头
            print("阶段1: 仅训练分类头，学习率1e-3")
            for param in self.model.parameters():
                param.requires_grad = False
            for param in self.model.base_model.classifier.parameters():
                param.requires_grad = True
                
            self.optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=1e-3, weight_decay=self.config['weight_decay']
            )
            self.scheduler = None
            
        elif stage == 2:
            # 阶段2: 解冻3块，分层学习率
            print("阶段2: 解冻3块，分层学习率：头部1e-3，解冻层5e-5")
            
            # 解冻后3层
            for i in range(9, 12):  # 解冻第9,10,11层
                if hasattr(self.model.base_model.face_encoder, 'blocks'):
                    for param in self.model.base_model.face_encoder.blocks[i].parameters():
                        param.requires_grad = True
                if hasattr(self.model.base_model.body_encoder, 'blocks'):
                    for param in self.model.base_model.body_encoder.blocks[i].parameters():
                        param.requires_grad = True
            
            # 分层学习率
            param_groups = [
                {'params': self.model.base_model.classifier.parameters(), 'lr': 1e-3},
                {'params': [], 'lr': 5e-5}  # 解冻层
            ]
            
            for i in range(9, 12):
                if hasattr(self.model.base_model.face_encoder, 'blocks'):
                    param_groups[1]['params'].extend(
                        self.model.base_model.face_encoder.blocks[i].parameters()
                    )
                if hasattr(self.model.base_model.body_encoder, 'blocks'):
                    param_groups[1]['params'].extend(
                        self.model.base_model.body_encoder.blocks[i].parameters()
                    )
            
            self.optimizer = optim.Adam(param_groups, weight_decay=self.config['weight_decay'])
            self.scheduler = None
            
        elif stage == 3:
            # 阶段3: 解冻6块，添加空间注意力，余弦退火
            print("阶段3: 解冻6块，添加空间注意力机制，使用余弦退火调度")
            
            # 启用空间注意力
            self.model.use_spatial_attention = True
            
            # 解冻更多层 (6-11层)
            for i in range(6, 12):
                if hasattr(self.model.base_model.face_encoder, 'blocks'):
                    for param in self.model.base_model.face_encoder.blocks[i].parameters():
                        param.requires_grad = True
                if hasattr(self.model.base_model.body_encoder, 'blocks'):
                    for param in self.model.base_model.body_encoder.blocks[i].parameters():
                        param.requires_grad = True
            
            # 注意力层参数
            for param in self.model.face_attention.parameters():
                param.requires_grad = True
            for param in self.model.body_attention.parameters():
                param.requires_grad = True
            
            self.optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=1e-4, weight_decay=self.config['weight_decay']
            )
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=10, eta_min=1e-6)
            
        elif stage == 4:
            # 阶段4: 添加对比学习
            print("阶段4: 添加对比学习模块，使用保守学习率策略")
            
            # 启用投影头
            for param in self.model.base_model.projection_head.parameters():
                param.requires_grad = True
            
            # 使用更保守的学习率，防止训练不稳定
            self.optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, self.model.parameters()),
                lr=2e-5, weight_decay=self.config['weight_decay']  # 降低学习率从5e-5到2e-5
            )
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=50, eta_min=5e-7)
            
            # 初始化对比损失，使用更高的温度参数增加稳定性
            from losses import SupConLoss
            self.contrastive_loss = SupConLoss(temperature=0.1)  # 从0.07增加到0.1
    
    def train_epoch(self, train_loader, epoch):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_cls_loss = 0.0
        total_con_loss = 0.0
        
        stage = self.get_current_stage(epoch)
        if stage != self.current_stage:
            self.current_stage = stage
            self.setup_stage(stage)
        
        # 检查模型参数是否有异常值
        for name, param in self.model.named_parameters():
            if param.requires_grad and (torch.isnan(param).any() or torch.isinf(param).any()):
                print(f"警告: 参数 {name} 包含NaN或Inf值，重新初始化")
                param.data.normal_(0, 0.02)
        
        # 计算总图片数量用于进度条显示
        total_images = len(train_loader.dataset)
        processed_images = 0
        
        pbar = tqdm(total=total_images, desc=f'Epoch {epoch} Stage {stage}')
        
        for batch_idx, batch in enumerate(train_loader):
            face_imgs = batch['face'].to(self.device)
            body_imgs = batch['body'].to(self.device)
            labels = batch['label'].to(self.device)
            identity_ids = batch['identity_id']
            
            self.optimizer.zero_grad()
            
            # 前向传播
            if stage >= 4:  # 对比学习阶段
                fake_logits, face_feat, body_feat, face_proj, body_proj = self.model(
                    face_imgs, body_imgs, return_features=True
                )
            else:
                fake_logits = self.model(face_imgs, body_imgs)
            
            # 分类损失
            cls_loss = self.classification_loss(fake_logits.squeeze(), labels.float())
            
            # 检查分类损失是否为NaN
            if torch.isnan(cls_loss):
                print(f"检测到NaN分类损失，跳过此batch")
                continue
                
            total_loss = cls_loss
            total_cls_loss += cls_loss.item()
            
            # 对比损失（仅阶段4）
            con_loss = 0.0
            if stage >= 4:
                # 仅对真实样本计算对比损失
                real_mask = (labels == 0)
                if real_mask.sum() > 1:  # 至少需要2个真实样本
                    real_face_proj = face_proj[real_mask]
                    real_body_proj = body_proj[real_mask]
                    real_ids = [identity_ids[i] for i in range(len(identity_ids)) if real_mask[i]]
                    real_ids_tensor = torch.tensor(real_ids).to(self.device)
                    real_labels = labels[real_mask]  # 真实样本的标签（都是0）
                    
                    # 特征归一化，确保数值稳定性
                    real_face_proj = F.normalize(real_face_proj, p=2, dim=1)
                    real_body_proj = F.normalize(real_body_proj, p=2, dim=1)
                    
                    # 使用losses.py中的SupConLoss
                    con_loss = self.contrastive_loss(
                        real_face_proj, real_body_proj, real_ids_tensor, real_labels
                    )
                    
                    # 检查对比损失是否为NaN或无穷大
                    if torch.isnan(con_loss) or torch.isinf(con_loss):
                        print(f"检测到NaN/Inf对比损失，跳过此batch")
                        continue
                        
                    # 渐进式增加对比学习权重，防止训练初期不稳定
                    stage_progress = (epoch - 30) / 50  # 阶段4的进度 (0到1)
                    contrastive_weight = 0.02 + 0.08 * min(stage_progress, 1.0)  # 从2%渐增到10%
                    total_loss += contrastive_weight * con_loss
                    total_con_loss += con_loss.item()
                    
                    # 检查总损失是否为NaN或无穷大
                    if torch.isnan(total_loss) or torch.isinf(total_loss):
                        print(f"检测到NaN/Inf总损失，跳过此batch")
                        continue
            
            # 反向传播
            total_loss.backward()
            
            # 梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # 修复记忆银行更新逻辑，使用batch内真实样本批量更新
            if stage >= 4:
                real_mask = (labels == 0)
                if real_mask.any():
                    self.memory_bank.update_centers(
                        face_feat[real_mask].detach().cpu(),
                        body_feat[real_mask].detach().cpu(),
                        [identity_ids[i] for i in range(len(identity_ids)) if real_mask[i].item()],
                        labels[real_mask].detach().cpu().tolist()
                    )
            
            # 更新进度条 - 显示batch和图片数量
            batch_size = face_imgs.size(0)
            processed_images += batch_size
            pbar.update(batch_size)
            
            if stage >= 4 and con_loss > 0:
                pbar.set_postfix({
                    'batch': f'{batch_idx+1}/{len(train_loader)}',
                    'images': f'{processed_images}/{total_images}',
                    'cls_loss': f'{cls_loss.item():.4f}',
                    'con_loss': f'{con_loss:.4f}',
                    'total': f'{total_loss.item():.4f}'
                })
            else:
                pbar.set_postfix({
                    'batch': f'{batch_idx+1}/{len(train_loader)}',
                    'images': f'{processed_images}/{total_images}',
                    'loss': f'{cls_loss.item():.4f}'
                })
        
        pbar.close()
        
        # 更新学习率
        if self.scheduler:
            self.scheduler.step()
        
        avg_loss = total_cls_loss / len(train_loader)
        avg_con_loss = total_con_loss / len(train_loader) if stage >= 4 else 0
        
        return avg_loss, avg_con_loss
    
    def validate(self, val_loader, epoch):
        """验证 - 阶段4时使用MemoryBank联合判断"""
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        total_loss = 0.0
        
        stage = self.get_current_stage(epoch)
        
        # 计算验证集总图片数量
        total_val_images = len(val_loader.dataset)
        processed_val_images = 0
        
        pbar_val = tqdm(total=total_val_images, desc='Validation')
        
        with torch.no_grad():
            for batch in val_loader:
                face_imgs = batch['face'].to(self.device)
                body_imgs = batch['body'].to(self.device)
                labels = batch['label'].to(self.device)
                identity_ids = batch['identity_id']
                
                if stage >= 4:  # 阶段4使用MemoryBank联合判断
                    fake_logits, face_feat, body_feat, _, _ = self.model(
                        face_imgs, body_imgs, return_features=True
                    )
                    
                    # 分类器概率
                    cls_probs = torch.sigmoid(fake_logits.squeeze())
                    
                    # 确保验证也使用记忆银行进行推理
                    sim_scores = []
                    for i, identity_id in enumerate(identity_ids):
                        if identity_id in self.memory_bank.face_centers and identity_id in self.memory_bank.body_centers:
                            stored_face = self.memory_bank.face_centers[identity_id].to(self.device)
                            stored_body = self.memory_bank.body_centers[identity_id].to(self.device)
                            face_sim = F.cosine_similarity(face_feat[i].unsqueeze(0), stored_face.unsqueeze(0)).item()
                            body_sim = F.cosine_similarity(body_feat[i].unsqueeze(0), stored_body.unsqueeze(0)).item()
                            avg_sim = (face_sim + body_sim) / 2
                            sim_scores.append(max(0.0, min(1.0, 1 - avg_sim)))
                        else:
                            sim_scores.append(cls_probs[i].item())
                    sim_scores = torch.tensor(sim_scores).to(self.device)
                    
                    # 联合判断：分类器80% + 记忆银行20%（稍微增加记忆银行权重）
                    probs = 0.8 * cls_probs + 0.2 * sim_scores
                else:
                    # 阶段1-3仅使用分类器
                    fake_logits = self.model(face_imgs, body_imgs)
                    probs = torch.sigmoid(fake_logits.squeeze())
                
                # 统一根据最终概率计算损失，确保与准确率指标一致
                # 为避免数值不稳定，先将概率值限制在(0, 1)的小区间内
                clamped_probs = torch.clamp(probs, 1e-7, 1 - 1e-7)
                # 通过逆sigmoid函数，从概率计算出对应的logits
                final_logits = torch.log(clamped_probs / (1 - clamped_probs))
                loss = self.classification_loss(final_logits.squeeze(), labels.float())
                total_loss += loss.item()
                
                # 使用可配置的阈值（默认0.4，可在config中覆盖）
                threshold = getattr(self, 'fake_threshold', 0.4)
                preds = (probs > threshold).long()
                
                # 记录预测和标签
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                
                # 更新验证进度条
                batch_size = face_imgs.size(0)
                processed_val_images += batch_size
                pbar_val.update(batch_size)
                pbar_val.set_postfix({
                     'batch': f'{batch_idx+1}/{len(val_loader)}',
                     'images': f'{processed_val_images}/{total_val_images}'
                 })
        
        pbar_val.close()
        
        # 计算指标
        avg_val_loss = total_loss / len(val_loader)
        acc = accuracy_score(all_labels, all_preds)
        auc = roc_auc_score(all_labels, all_probs)
        
        # 计算混淆矩阵以分析预测偏向
        cm = confusion_matrix(all_labels, all_preds)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
        false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        print(f"\n验证结果 - Epoch {epoch}:")
        print(f"验证损失: {avg_val_loss:.4f}")
        print(f"准确率: {acc:.4f}")
        print(f"AUC: {auc:.4f}")
        print(f"假阳性率: {false_positive_rate:.4f} (预测假但实际真)")
        print(f"假阴性率: {false_negative_rate:.4f} (预测真但实际假)")
        print(f"混淆矩阵: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
        
        if stage >= 4:
            print(f'验证方式: 联合判断 (分类器80% + MemoryBank 20%)')
        else:
            print(f'验证方式: 仅分类器')
        
        # 保存最佳模型
        if acc > self.best_acc:
            self.best_acc = acc
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'epoch': epoch,
                'val_acc': acc,
                'val_auc': auc,
                'val_loss': avg_val_loss
            }, f'{self.save_dir}/best_model.pth')
            print(f"保存最佳模型，验证准确率: {acc:.4f}")
            
            # 阶段4时保存记忆银行
            if stage >= 4:
                memory_bank_path = os.path.join(self.memory_bank_save_path, 'memory_bank.pkl')
                self.memory_bank.save(memory_bank_path)
                print(f"保存记忆银行到: {memory_bank_path}")
        
        return acc, auc
    
    def save_model(self, filename, epoch, acc, auc):
        """保存模型"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_acc': self.best_acc,
            'best_auc': self.best_auc,
            'config': self.config,
            'current_stage': self.current_stage,
            'memory_bank_stats': self.memory_bank.get_stats()
        }
        
        torch.save(checkpoint, self.model_dir / filename)
        print(f'模型已保存: {filename} (Acc: {acc:.4f}, AUC: {auc:.4f})')
    
    def train(self, train_loader, val_loader):
        """完整训练流程"""
        print("开始四阶段训练...")
        
        # 尝试加载已保存的记忆银行
        memory_bank_path = os.path.join(self.memory_bank_save_path, 'memory_bank.pkl')
        if os.path.exists(memory_bank_path):
            try:
                self.memory_bank.load(memory_bank_path)
                print(f"成功加载记忆银行: {memory_bank_path}")
            except Exception as e:
                print(f"加载记忆银行失败: {e}，将使用新的记忆银行")
        
        num_epochs = self.config['epochs']
        for epoch in range(1, num_epochs + 1):
            print(f"\n=== Epoch {epoch}/{num_epochs} ===")
            
            # 训练
            train_loss, con_loss = self.train_epoch(train_loader, epoch)
            
            # 验证
            val_acc, val_auc = self.validate(val_loader, epoch)
            
            # 记录
            self.train_losses.append(train_loss)
            self.val_accs.append(val_acc)
            self.val_aucs.append(val_auc)
            
            # 保存检查点
            if epoch % 10 == 0:
                self.save_model(f'checkpoint_epoch_{epoch}.pt', epoch, val_acc, val_auc)
            
            # 保存MemoryBank
            if epoch % self.config['memory_bank_save_freq'] == 0:
                memory_path = self.model_dir / f'memory_bank_epoch_{epoch}.pt'
                self.memory_bank.save(memory_path)
        
        # 保存最终模型
        self.save_model('final_model.pt', self.config['epochs'], self.val_accs[-1], self.val_aucs[-1])
        
        # 保存训练曲线
        self.plot_training_curves()
        
        print(f"\n训练完成！")
        print(f"最佳准确率: {self.best_acc:.4f}")
        print(f"最佳AUC: {self.best_auc:.4f}")
    
    def plot_training_curves(self):
        """绘制训练曲线"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # 损失曲线
        ax1.plot(self.train_losses, label='Training Loss')
        ax1.set_title('Training Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # 验证指标
        ax2.plot(self.val_accs, label='Validation Accuracy')
        ax2.plot(self.val_aucs, label='Validation AUC')
        ax2.set_title('Validation Metrics')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Score')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.log_dir / 'training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()

def main():
    parser = argparse.ArgumentParser(description='四阶段多模态DeepFake检测训练')
    
    # 数据参数
    parser.add_argument('--train_data', type=str, required=True, help='训练数据路径')
    parser.add_argument('--val_data', type=str, required=True, help='验证数据路径')
    
    # 模型参数
    parser.add_argument('--face_model', type=str, 
                       default='vit_base_patch16_224.augreg2_in21k_ft_in1k', 
                       help='人脸模型名称')
    parser.add_argument('--body_model', type=str, 
                       default='vit_base_patch16_224.augreg2_in21k_ft_in1k', 
                       help='身体模型名称')
    parser.add_argument('--projection_dim', type=int, default=128, help='投影维度')
    parser.add_argument('--freeze_layers', type=int, default=9, help='冻结层数')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='权重衰减')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数')
    
    # MemoryBank参数
    parser.add_argument('--memory_bank_size', type=int, default=1024, help='MemoryBank大小')
    parser.add_argument('--memory_bank_save_freq', type=int, default=10, help='MemoryBank保存频率')
    
    # 其他参数
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'], help='训练设备')
    parser.add_argument('--save_dir', type=str, default='outputs_four_stage', help='保存目录')
    parser.add_argument('--resume', type=str, help='恢复训练的检查点路径')
    
    args = parser.parse_args()
    
    # 设备选择
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"使用设备: {device}")
    
    # 配置
    config = {
        'face_model': args.face_model,
        'body_model': args.body_model,
        'projection_dim': args.projection_dim,
        'freeze_layers': args.freeze_layers,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'weight_decay': args.weight_decay,
        'num_workers': args.num_workers,
        'memory_bank_size': args.memory_bank_size,
        'memory_bank_save_freq': args.memory_bank_save_freq,
        'device': device,
        'save_dir': args.save_dir,
        'pretrained': True  # 确保使用预训练模型
    }
    
    # 创建数据加载器
    print("创建数据加载器...")
    train_loader, val_loader, identity_mapping = create_multimodal_dataloaders(
        train_data_file=args.train_data,
        val_data_file=args.val_data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_balanced_sampling=True
    )
    
    print(f"训练样本数: {len(train_loader.dataset)}")
    print(f"验证样本数: {len(val_loader.dataset)}")
    print(f"身份数量: {len(identity_mapping)}")
    
    # 创建训练器
    print("\n正在初始化模型和加载预训练权重...")
    trainer = FourStageTrainer(config)
    print("✓ 预训练模型加载完成")
    
    print("\n=== 四阶段训练配置 ===")
    print(f"模型: {config['face_model']} (预训练: {config['pretrained']})")
    print(f"投影维度: {config['projection_dim']}")
    print(f"冻结层数: {config['freeze_layers']}")
    print(f"训练轮数: {config['epochs']}")
    print(f"批次大小: {config['batch_size']}")
    print(f"保存目录: {config['save_dir']}")
    print(f"MemoryBank大小: {config['memory_bank_size']}")
    print(f"设备: {config['device']}")
    print("\n=== 四阶段策略 ===")
    print("阶段1 (1-3轮): 仅训练分类头，学习率1e-3")
    print("阶段2 (4-10轮): 解冻3块，分层学习率：头部1e-3，解冻层5e-5")
    print("阶段3 (11-20轮): 解冻6块，添加空间注意力机制，使用余弦退火调度")
    print("阶段4 (21-50轮): 添加对比学习模块，记忆银行权重10%")
    print("="*50)
    
    # 恢复训练
    if args.resume:
        print(f"从检查点恢复训练: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if checkpoint['scheduler_state_dict'] and trainer.scheduler:
            trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        trainer.best_acc = checkpoint['best_acc']
        trainer.best_auc = checkpoint['best_auc']
        trainer.current_stage = checkpoint['current_stage']
        # 注意：checkpoint中保存的是 memory_bank_stats 而非 memory_bank
        if 'memory_bank' in checkpoint:
            # 兼容旧版本
            trainer.memory_bank.load_state_dict(checkpoint['memory_bank'])
        elif 'memory_bank_stats' in checkpoint:
            print("检查点仅包含MemoryBank统计信息，MemoryBank将重新构建")
        print(f"恢复训练成功，当前阶段: {trainer.current_stage}")
    
    # 开始训练
    trainer.train(train_loader, val_loader)

if __name__ == '__main__':
    main()