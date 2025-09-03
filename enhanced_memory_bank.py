#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版MemoryBank - 双向比对机制
支持正负样本存储和推理时的双向相似度判断
"""

import numpy as np
import torch
import torch.nn.functional as F
import pickle
from collections import defaultdict
import os
from sklearn.metrics.pairwise import cosine_similarity

class EnhancedMemoryBank:
    """
    增强版记忆库：双向比对机制 - 完全符合用户核心要求
    
    🧠 1. MemoryBank 的核心作用：
       - 存储每个身份 identity_id 对应的真实匹配人脸中心特征（f_face_center）与真实匹配身体中心特征（f_body_center）
       - 存储该身份下构造的三个负样本对（伪组合），用于监督对比学习：
         ① 真人脸 + 假身体
         ② 真人脸 + 随机其他人的身体  
         ③ 真人脸 + 随机不同风格（衣服）身体
       - 在推理阶段，计算双向相似度 sim_struct（结构一致性），辅助判断伪造
    
    📂 2. 存储内容结构（真实 + 负样本）：
       每个 identity_id 记录以下四个样本：
       ✅ 正样本：同一身份的人脸和身体 (f_face_center, f_body_center)
       ❌ 负样本①：真实人脸 + 假身体（不同身份）
       ❌ 负样本②：真实人脸 + 随机其他身份身体
       ❌ 负样本③：真实人脸 + 同身份不同风格衣服的身体
    
    🔧 3. 训练阶段行为：
       - 对每个 batch 中的真实样本（label == 0）：
         * 更新该 identity_id 对应的正样本 f_face_center 和 f_body_center（使用滑动平均）
         * 随机从其他身份中采样三个负样本组合，构造伪匹配对，作为负例存入 MemoryBank
       - 对伪造样本（label == 1），不更新 MemoryBank，以防污染记忆
    
    🔍 4. 推理阶段行为：
       - 输入：face_img, body_img, identity_id
       - 从模型提取特征：f_face, f_body
       - 从 MemoryBank 查找该身份的 f_face_center 和 f_body_center
       - 计算结构一致性分数：
         sim_f2b = cosine_similarity(f_face, f_body_center)
         sim_b2f = cosine_similarity(f_body, f_face_center)
         sim_struct = (sim_f2b + sim_b2f) / 2
       - 联合判断伪造逻辑：
         if p_fake > τ1 or sim_struct < τ2:
             return "FAKE"
         else:
             return "REAL"
    
    🎯 最终目标：
       - 利用 MemoryBank 完成 identity-aware 的多模态伪造检测
       - 提升在真实身份结构不一致下的判别能力
       - 记忆库只学习"一个身份的正常结构组合"与"伪结构组合"的边界
    """
    
    def __init__(self, feature_dim=768, ema_decay=0.9, max_size=1000):
        """
        初始化增强版记忆库
        
        Args:
            feature_dim: 特征维度
            ema_decay: EMA衰减系数
            max_size: 最大容量
        """
        self.feature_dim = feature_dim
        self.ema_decay = ema_decay
        self.max_size = max_size
        
        # 正样本中心（每个ID一个）
        self.f_face_center = {}  # 人脸特征中心
        self.f_body_center = {}  # 身体特征中心
        
        # 负样本存储（每个ID三种类型）
        self.negative_samples = {}  # {id: {'type1': [], 'type2': [], 'type3': []}}
        
        # 辅助存储
        self.all_face_features = {}  # 所有人脸特征（用于负样本生成）
        self.all_body_features = {}  # 所有身体特征（用于负样本生成）
        
        # 统计信息
        self.update_counts = defaultdict(int)  # 更新次数
        self.access_times = {}  # LRU访问时间
        
        print(f"🧠 增强版MemoryBank初始化完成")
        print(f"   特征维度: {feature_dim}")
        print(f"   EMA衰减: {ema_decay}")
        print(f"   最大容量: {max_size}")
    
    def _normalize_feature(self, feature):
        """
        统一特征归一化：L2归一化
        
        Args:
            feature: 输入特征 (numpy array 或 torch tensor)
        Returns:
            normalized_feature: L2归一化后的特征
        """
        if torch.is_tensor(feature):
            # 如果是tensor，使用torch的归一化
            if feature.ndim == 1:
                feature = feature.unsqueeze(0)
            normalized = F.normalize(feature, p=2, dim=-1)
            return normalized.squeeze(0) if normalized.shape[0] == 1 else normalized
        else:
            # 如果是numpy array，转换为tensor后归一化再转回numpy
            feature_tensor = torch.from_numpy(feature).float()
            if feature_tensor.ndim == 1:
                feature_tensor = feature_tensor.unsqueeze(0)
            normalized = F.normalize(feature_tensor, p=2, dim=-1)
            normalized = normalized.squeeze(0) if normalized.shape[0] == 1 else normalized
            return normalized.numpy()
    
    def update_positive_sample(self, identity_id, face_feature, body_feature):
        """
        更新正样本的特征中心（使用EMA平滑更新）
        
        Args:
            identity_id: 身份ID
            face_feature: 人脸特征
            body_feature: 身体特征
        """
        identity_id = str(identity_id)
        
        # 转换为numpy数组并确保是1D（存储时保持1D，使用时转为2D）
        if torch.is_tensor(face_feature):
            face_feature = face_feature.detach().cpu().numpy()
        if torch.is_tensor(body_feature):
            body_feature = body_feature.detach().cpu().numpy()
        
        # 确保特征是1D数组（存储格式）
        if face_feature.ndim > 1:
            face_feature = face_feature.flatten()
        if body_feature.ndim > 1:
            body_feature = body_feature.flatten()
        
        # 特征归一化
        face_feature = self._normalize_feature(face_feature)
        body_feature = self._normalize_feature(body_feature)
        
        # 更新人脸特征中心（正样本使用EMA平滑更新）
        if identity_id not in self.f_face_center:
            self.f_face_center[identity_id] = face_feature.copy()
        else:
            self.f_face_center[identity_id] = (
                self.ema_decay * self.f_face_center[identity_id] + 
                (1 - self.ema_decay) * face_feature
            )
            # 重新归一化更新后的特征中心
            self.f_face_center[identity_id] = self._normalize_feature(self.f_face_center[identity_id])
        
        # 更新身体特征中心（正样本使用EMA平滑更新）
        if identity_id not in self.f_body_center:
            self.f_body_center[identity_id] = body_feature.copy()
        else:
            self.f_body_center[identity_id] = (
                self.ema_decay * self.f_body_center[identity_id] + 
                (1 - self.ema_decay) * body_feature
            )
            # 重新归一化更新后的特征中心
            self.f_body_center[identity_id] = self._normalize_feature(self.f_body_center[identity_id])
        
        # 存储原始特征（用于负样本生成）
        self.all_face_features[identity_id] = face_feature.copy()
        self.all_body_features[identity_id] = body_feature.copy()
        
        # 更新统计信息
        self.update_counts[identity_id] += 1
        self.access_times[identity_id] = len(self.access_times)
        
        # 检查容量限制
        self._check_capacity()
        
        # print(f"✅ 更新正样本: ID={identity_id}, 总数={len(self.f_face_center)}")  # 简化日志输出
    
    def update_positive_samples(self, identity_id, face_feature, body_feature):
        """向后兼容的别名方法"""
        return self.update_positive_sample(identity_id, face_feature, body_feature)
    
    def _find_hard_negatives(self, identity_id, face_feature, top_k=3):
        """
        寻找 hard negative 样本：选择与正样本相似但不同身份的样本
        
        Args:
            identity_id: 当前身份ID
            face_feature: 人脸特征
            top_k: 返回前k个最相似的不同身份
        Returns:
            hard_negative_ids: hard negative 身份ID列表
        """
        if len(self.f_face_center) <= 1:
            return []
        
        # 归一化查询特征
        face_feature = self._normalize_feature(face_feature)
        if face_feature.ndim == 1:
            face_feature = face_feature.reshape(1, -1)
        
        similarities = []
        other_ids = [id_ for id_ in self.f_face_center.keys() if id_ != str(identity_id)]
        
        for other_id in other_ids:
            other_face = self.f_face_center[other_id]
            if other_face.ndim == 1:
                other_face = other_face.reshape(1, -1)
            
            # 计算余弦相似度
            sim = cosine_similarity(face_feature, other_face)[0][0]
            similarities.append((other_id, sim))
        
        # 按相似度降序排序，选择最相似的作为 hard negatives
        similarities.sort(key=lambda x: x[1], reverse=True)
        hard_negative_ids = [id_ for id_, _ in similarities[:top_k]]
        
        return hard_negative_ids
    
    def generate_negative_samples(self, identity_id, face_feature, body_feature=None):
        """
        生成负样本（改进版：包含 hard negative 采样）
        
        Args:
            identity_id: 身份ID
            face_feature: 人脸特征
            body_feature: 身体特征（可选，用于类型1）
        """
        identity_id = str(identity_id)
        
        # 转换为numpy数组并确保是1D
        if torch.is_tensor(face_feature):
            face_feature = face_feature.detach().cpu().numpy()
        if body_feature is not None and torch.is_tensor(body_feature):
            body_feature = body_feature.detach().cpu().numpy()
        
        # 确保特征是1D数组
        if face_feature.ndim > 1:
            face_feature = face_feature.flatten()
        if body_feature is not None and body_feature.ndim > 1:
            body_feature = body_feature.flatten()
        
        # 特征归一化
        face_feature = self._normalize_feature(face_feature)
        if body_feature is not None:
            body_feature = self._normalize_feature(body_feature)
        
        # 获取真实人脸特征
        if identity_id in self.f_face_center:
            real_face = self.f_face_center[identity_id]
        else:
            real_face = face_feature
        
        negative_samples = {'type1': [], 'type2': [], 'type3': []}
        
        # 类型1: face_real + body_fake_random
        if body_feature is not None:
            # 使用提供的假身体特征
            neg_sample_1 = np.concatenate([real_face, body_feature])
            negative_samples['type1'].append(neg_sample_1)
        
        # 类型2: face_real + body_from_hard_negative (改进：使用 hard negative)
        hard_negative_ids = self._find_hard_negatives(identity_id, face_feature, top_k=2)
        if hard_negative_ids:
            # 优先选择 hard negative 的身体特征
            for hard_id in hard_negative_ids:
                if hard_id in self.all_body_features:
                    other_body = self.all_body_features[hard_id]
                    neg_sample_2 = np.concatenate([real_face, other_body])
                    negative_samples['type2'].append(neg_sample_2)
                    break
        else:
            # 如果没有 hard negative，回退到随机选择
            other_ids = [id_ for id_ in self.all_body_features.keys() if id_ != identity_id]
            if other_ids:
                other_id = np.random.choice(other_ids)
                other_body = self.all_body_features[other_id]
                neg_sample_2 = np.concatenate([real_face, other_body])
                negative_samples['type2'].append(neg_sample_2)
        
        # 类型3: face_real + mismatched_style_body
        if identity_id in self.all_body_features:
            # 对身体特征添加噪声模拟风格不匹配
            original_body = self.all_body_features[identity_id]
            noise = np.random.normal(0, 0.1, original_body.shape)
            mismatched_body = original_body + noise
            neg_sample_3 = np.concatenate([real_face, mismatched_body])
            negative_samples['type3'].append(neg_sample_3)
        
        # 更新负样本存储（负样本直接替换，不做平滑更新）
        if identity_id not in self.negative_samples:
            self.negative_samples[identity_id] = negative_samples
        else:
            # 负样本直接替换策略：避免负样本被平均稀释
            for sample_type in ['type1', 'type2', 'type3']:
                if negative_samples[sample_type]:
                    # 直接替换，不使用EMA
                    self.negative_samples[identity_id][sample_type] = negative_samples[sample_type]
        
        # print(f"✅ 生成负样本: ID={identity_id}, 类型数={len([t for t in negative_samples.values() if t])}")  # 简化日志输出
    
    def compute_similarity_scores(self, identity_id, face_feature, body_feature):
        """
        计算双向相似度分数
        
        Args:
            identity_id: 身份ID
            face_feature: 查询人脸特征
            body_feature: 查询身体特征
            
        Returns:
            dict: 相似度分数字典
        """
        identity_id = str(identity_id)
        
        # 转换为numpy数组并确保是2D
        if torch.is_tensor(face_feature):
            face_feature = face_feature.detach().cpu().numpy()
        if torch.is_tensor(body_feature):
            body_feature = body_feature.detach().cpu().numpy()
        
        # 特征归一化
        face_feature = self._normalize_feature(face_feature)
        body_feature = self._normalize_feature(body_feature)
        
        # 确保特征是2D数组
        if face_feature.ndim == 1:
            face_feature = face_feature.reshape(1, -1)
        if body_feature.ndim == 1:
            body_feature = body_feature.reshape(1, -1)
        
        scores = {
            'sim_face_to_body': 0.0,  # sim_f2b: f_face vs f_body_center
            'sim_body_to_face': 0.0,  # sim_b2f: f_body vs f_face_center
            'sim_struct': 0.0,        # (sim_f2b + sim_b2f) / 2
            'sim_to_positive': 0.0,
            'max_sim_to_negative': 0.0,
            'is_known_identity': False
        }
        
        # 检查身份是否已知
        if identity_id in self.f_face_center and identity_id in self.f_body_center:
            scores['is_known_identity'] = True
            
            # 双向相似度计算 - 确保所有数组都是2D
            face_center = self.f_face_center[identity_id]
            body_center = self.f_body_center[identity_id]
            
            # 确保中心特征也是2D数组
            if face_center.ndim == 1:
                face_center = face_center.reshape(1, -1)
            if body_center.ndim == 1:
                body_center = body_center.reshape(1, -1)
            
            # sim_f2b: 查询人脸 vs 记忆身体中心
            scores['sim_face_to_body'] = cosine_similarity(face_feature, body_center)[0][0]
            
            # sim_b2f: 查询身体 vs 记忆人脸中心
            scores['sim_body_to_face'] = cosine_similarity(body_feature, face_center)[0][0]
            
            # sim_struct: 双向结构一致性分数
            scores['sim_struct'] = (scores['sim_face_to_body'] + scores['sim_body_to_face']) / 2.0
            
            # 正样本相似度：组合特征 vs 记忆中心组合
            query_combined = np.concatenate([face_feature.flatten(), body_feature.flatten()]).reshape(1, -1)
            memory_combined = np.concatenate([face_center.flatten(), body_center.flatten()]).reshape(1, -1)
            scores['sim_to_positive'] = cosine_similarity(query_combined, memory_combined)[0][0]
            
            # 负样本相似度：与所有负样本的最大相似度
            if identity_id in self.negative_samples:
                max_neg_sim = 0.0
                for sample_type in ['type1', 'type2', 'type3']:
                    if sample_type in self.negative_samples[identity_id]:
                        for neg_sample in self.negative_samples[identity_id][sample_type]:
                            neg_sample = neg_sample.reshape(1, -1)
                            neg_sim = cosine_similarity(query_combined, neg_sample)[0][0]
                            max_neg_sim = max(max_neg_sim, neg_sim)
                scores['max_sim_to_negative'] = max_neg_sim
        
        return scores
    
    def predict_authenticity(self, identity_id, face_feature, body_feature, 
                           classifier_pred, tau1=0.5, tau2=0.7, tau3=0.7):
        """
        预测真实性（双向比对 + 分类器）
        
        Args:
            identity_id: 身份ID
            face_feature: 人脸特征
            body_feature: 身体特征
            classifier_pred: 分类器预测概率
            tau1: 分类器阈值
            tau2: 人脸-身体相似度阈值
            tau3: 身体-人脸相似度阈值
            
        Returns:
            dict: 预测结果
        """
        # 计算相似度分数
        scores = self.compute_similarity_scores(identity_id, face_feature, body_feature)
        
        # 联合判断逻辑: if p_fake > τ1 or sim_struct < τ2: return "FAKE"
        is_fake = False
        reasons = []
        
        # 条件1: 分类器预测为假 (p_fake > τ1)
        if classifier_pred > tau1:
            is_fake = True
            reasons.append(f"分类器预测假 ({classifier_pred:.3f} > {tau1})")
        
        # 条件2: 结构一致性不足 (sim_struct < τ2)
        if scores['is_known_identity'] and scores['sim_struct'] < tau2:
            is_fake = True
            reasons.append(f"结构一致性不足 (sim_struct={scores['sim_struct']:.3f} < {tau2})")
        
        # 条件3: 与负样本相似度过高
        if scores['max_sim_to_negative'] > 0.8:
            is_fake = True
            reasons.append(f"与负样本相似 ({scores['max_sim_to_negative']:.3f} > 0.8)")
        
        # 条件4: 未知身份且分类器不确定
        if not scores['is_known_identity'] and classifier_pred > 0.3:
            is_fake = True
            reasons.append(f"未知身份且可疑 ({classifier_pred:.3f} > 0.3)")
        
        result = {
            'is_fake': is_fake,
            'confidence': max(classifier_pred, 1 - scores['sim_struct']) if scores['is_known_identity'] else classifier_pred,
            'reasons': reasons,
            'scores': scores,
            'classifier_pred': classifier_pred
        }
        
        return result
    
    def check_consistency(self, face_feature, body_feature, threshold=0.85):
        """
        核心查表功能：检查人脸-身体特征的结构一致性
        
        Args:
            face_feature: 输入的人脸特征向量 (numpy array)
            body_feature: 输入的身体特征向量 (numpy array)
            threshold: 一致性判断阈值，默认0.85
        
        Returns:
            bool: True表示结构一致（真实），False表示结构不一致（伪造）
        
        工作流程：
        1. 人脸 → 身份：计算face_feature与所有face_center的余弦相似度
        2. 找到最佳匹配：选择相似度最高的身份ID
        3. 身份 → 身体：取出该身份对应的body_center
        4. 一致性判断：计算body_feature与body_center的相似度
        5. 返回结果：相似度 > threshold 则一致，否则不一致
        """
        if len(self.f_face_center) == 0:
            # MemoryBank为空，无法进行一致性检查
            return False
        
        # 确保输入是numpy数组
        if isinstance(face_feature, torch.Tensor):
            face_feature = face_feature.cpu().numpy()
        if isinstance(body_feature, torch.Tensor):
            body_feature = body_feature.cpu().numpy()
        
        # 1. 人脸 → 身份：找到最相似的身份
        best_match_id = None
        best_face_similarity = -1.0
        
        for identity_id, face_center in self.f_face_center.items():
            # 计算余弦相似度
            similarity = cosine_similarity(
                face_feature.reshape(1, -1), 
                face_center.reshape(1, -1)
            )[0, 0]
            
            if similarity > best_face_similarity:
                best_face_similarity = similarity
                best_match_id = identity_id
        
        # 如果最高人脸相似度都很低，认为是未知身份
        if best_face_similarity < 0.7:
            return False
        
        # 2. 身份 → 身体：检查身体特征一致性
        if best_match_id not in self.f_body_center:
            return False
        
        body_center = self.f_body_center[best_match_id]
        body_similarity = cosine_similarity(
            body_feature.reshape(1, -1),
            body_center.reshape(1, -1)
        )[0, 0]
        
        # 3. 一致性判断
        is_consistent = body_similarity > threshold
        
        return is_consistent
    
    def _check_capacity(self):
        """检查容量限制并执行LRU淘汰"""
        if len(self.f_face_center) > self.max_size:
            # 找到最少使用的身份
            oldest_id = min(self.update_counts.keys(), key=lambda x: self.update_counts[x])
            
            # 删除相关数据
            del self.f_face_center[oldest_id]
            del self.f_body_center[oldest_id]
            del self.update_counts[oldest_id]
            
            if oldest_id in self.negative_samples:
                del self.negative_samples[oldest_id]
            if oldest_id in self.all_face_features:
                del self.all_face_features[oldest_id]
            if oldest_id in self.all_body_features:
                del self.all_body_features[oldest_id]
            if oldest_id in self.access_times:
                del self.access_times[oldest_id]
            
            print(f"🗑️ LRU淘汰身份: {oldest_id}")
    
    def get_statistics(self):
        """获取统计信息"""
        stats = {
            'total_identities': len(self.f_face_center),
            'positive_samples': len(self.f_face_center),
            'negative_samples': sum(len(samples.get('type1', [])) + len(samples.get('type2', [])) + len(samples.get('type3', [])) 
                                  for samples in self.negative_samples.values()),
            'memory_usage_mb': self._estimate_memory_usage(),
            'capacity_usage': f"{len(self.f_face_center)}/{self.max_size} ({len(self.f_face_center)/self.max_size*100:.1f}%)"
        }
        return stats
    
    def _estimate_memory_usage(self):
        """估算内存使用量（MB）"""
        # 每个特征向量约 768 * 4 bytes = 3KB
        # 每个身份：2个中心 + 3个负样本 ≈ 15KB
        estimated_mb = len(self.f_face_center) * 15 / 1024
        return round(estimated_mb, 2)
    
    def save(self, filepath):
        """保存记忆库"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            data = {
                'f_face_center': self.f_face_center,
                'f_body_center': self.f_body_center,
                'negative_samples': self.negative_samples,
                'all_face_features': self.all_face_features,
                'all_body_features': self.all_body_features,
                'update_counts': dict(self.update_counts),
                'access_times': self.access_times,
                'feature_dim': self.feature_dim,
                'ema_decay': self.ema_decay,
                'max_size': self.max_size
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)
            
            print(f"💾 增强版MemoryBank已保存: {filepath}")
            
        except Exception as e:
            print(f"❌ 保存失败: {e}")
    
    def load(self, filepath):
        """加载记忆库"""
        try:
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            
            self.f_face_center = data['f_face_center']
            self.f_body_center = data['f_body_center']
            self.negative_samples = data['negative_samples']
            self.all_face_features = data['all_face_features']
            self.all_body_features = data['all_body_features']
            self.update_counts = defaultdict(int, data['update_counts'])
            self.access_times = data['access_times']
            self.feature_dim = data['feature_dim']
            self.ema_decay = data['ema_decay']
            self.max_size = data['max_size']
            
            print(f"📂 增强版MemoryBank已加载: {filepath}")
            print(f"   身份数量: {len(self.f_face_center)}")
            
        except Exception as e:
            print(f"❌ 加载失败: {e}")
    
    def print_status(self):
        """打印状态信息"""
        stats = self.get_statistics()
        print(f"\n📊 增强版MemoryBank状态:")
        print(f"   总身份数: {stats['total_identities']}")
        print(f"   正样本数: {stats['positive_samples']}")
        print(f"   负样本数: {stats['negative_samples']}")
        print(f"   内存使用: {stats['memory_usage_mb']} MB")
        print(f"   容量使用: {stats['capacity_usage']}")


if __name__ == "__main__":
    # 测试代码
    print("🧪 测试增强版MemoryBank")
    
    # 创建记忆库
    memory_bank = EnhancedMemoryBank(feature_dim=768, max_size=10)
    
    # 模拟特征
    face_feat = np.random.randn(768)
    body_feat = np.random.randn(768)
    
    # 更新正样本
    memory_bank.update_positive_sample("person_001", face_feat, body_feat)
    
    # 生成负样本
    fake_body = np.random.randn(768)
    memory_bank.generate_negative_samples("person_001", face_feat, fake_body)
    
    # 计算相似度
    scores = memory_bank.compute_similarity_scores("person_001", face_feat, body_feat)
    print(f"\n相似度分数: {scores}")
    
    # 预测真实性
    result = memory_bank.predict_authenticity("person_001", face_feat, body_feat, 0.3)
    print(f"\n预测结果: {result}")
    
    # 打印状态
    memory_bank.print_status()
    
    print("\n✅ 测试完成")