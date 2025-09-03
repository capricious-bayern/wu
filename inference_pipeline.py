#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
推理管道 - 完整的视频伪造检测推理系统
整合数据预处理、特征提取、ID判别、联合一致性检测和MemoryBank更新
支持已知ID的双向一致性检测和未知ID的单模态检测
"""

import os
import cv2
import json
import numpy as np
from pathlib import Path
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from ultralytics import YOLO
from facenet_pytorch import MTCNN
import pickle
import warnings
from typing import Dict, List, Tuple, Optional, Union
from collections import defaultdict
from tqdm import tqdm

# 导入统一检测器
from unified_complete_system import UnifiedDetector

warnings.filterwarnings('ignore')

class MemoryBank:
    """记忆银行 - 存储已知身份的face和body特征中心"""
    
    def __init__(self, memory_path: str = None):
        self.memory_path = memory_path
        self.face_centers = {}  # {id: face_embedding_center}
        self.body_centers = {}  # {id: body_embedding_center}
        self.id_list = []       # 身份ID列表
        
        if memory_path and os.path.exists(memory_path):
            self.load_memory()
        else:
            print("📝 初始化空的MemoryBank")
    
    def load_memory(self):
        """从文件加载记忆银行"""
        try:
            with open(self.memory_path, 'rb') as f:
                data = pickle.load(f)
            
            self.face_centers = data.get('face_centers', {})
            self.body_centers = data.get('body_centers', {})
            self.id_list = list(self.face_centers.keys())
            
            print(f"✅ 成功加载MemoryBank: {len(self.id_list)} 个已知身份")
            
        except Exception as e:
            print(f"❌ 加载MemoryBank失败: {e}")
            self.face_centers = {}
            self.body_centers = {}
            self.id_list = []
    
    def save_memory(self):
        """保存记忆银行到文件"""
        if not self.memory_path:
            return
            
        try:
            os.makedirs(os.path.dirname(self.memory_path), exist_ok=True)
            
            data = {
                'face_centers': self.face_centers,
                'body_centers': self.body_centers
            }
            
            with open(self.memory_path, 'wb') as f:
                pickle.dump(data, f)
            
            print(f"💾 MemoryBank已保存到: {self.memory_path}")
            
        except Exception as e:
            print(f"❌ 保存MemoryBank失败: {e}")
    
    def add_identity(self, identity_id: str, face_embeddings: List[np.ndarray], 
                    body_embeddings: List[np.ndarray]):
        """添加新身份到记忆银行"""
        if len(face_embeddings) == 0 or len(body_embeddings) == 0:
            print(f"❌ 身份 {identity_id} 的embedding为空，跳过添加")
            return False
        
        # 计算特征中心
        face_center = np.mean(face_embeddings, axis=0)
        body_center = np.mean(body_embeddings, axis=0)
        
        # L2归一化
        face_center = face_center / (np.linalg.norm(face_center) + 1e-8)
        body_center = body_center / (np.linalg.norm(body_center) + 1e-8)
        
        self.face_centers[identity_id] = face_center
        self.body_centers[identity_id] = body_center
        
        if identity_id not in self.id_list:
            self.id_list.append(identity_id)
        
        print(f"✅ 成功添加身份 {identity_id} 到MemoryBank")
        return True
    
    def find_closest_identity(self, face_embedding: np.ndarray, threshold: float = 0.7) -> Tuple[str, float]:
        """查找最相似的身份ID"""
        if len(self.face_centers) == 0:
            return "unknown", 0.0
        
        # L2归一化
        face_embedding = face_embedding / (np.linalg.norm(face_embedding) + 1e-8)
        
        max_similarity = -1.0
        best_id = "unknown"
        
        for identity_id, face_center in self.face_centers.items():
            # 计算余弦相似度
            similarity = np.dot(face_embedding, face_center)
            
            if similarity > max_similarity:
                max_similarity = similarity
                best_id = identity_id
        
        # 判断是否超过阈值
        if max_similarity >= threshold:
            return best_id, max_similarity
        else:
            return "unknown", max_similarity
    
    def get_centers(self, identity_id: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """获取指定身份的特征中心"""
        face_center = self.face_centers.get(identity_id)
        body_center = self.body_centers.get(identity_id)
        return face_center, body_center

class InferencePipeline:
    """推理管道 - 完整的视频伪造检测系统"""
    
    def __init__(self, 
                 model_path: str,
                 memory_bank_path: str = None,
                 device: str = 'cuda',
                 face_threshold: float = 0.7,
                 consistency_weight: float = 0.5,
                 cls_fusion_weight: float = 0.5):
        """
        初始化推理管道
        
        Args:
            model_path: 训练好的模型路径
            memory_bank_path: MemoryBank文件路径
            device: 计算设备
            face_threshold: 人脸相似度阈值
            consistency_weight: 一致性权重
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.face_threshold = face_threshold
        self.consistency_weight = consistency_weight
        self.cls_fusion_weight = cls_fusion_weight
        
        print(f"🚀 初始化推理管道，使用设备: {self.device}")
        
        # 初始化检测器
        self.detector = UnifiedDetector(device=device)
        
        # 初始化MemoryBank
        self.memory_bank = MemoryBank(memory_bank_path)
        
        # 加载模型
        self.model = self._load_model(model_path)
        
        # 数据预处理
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print("✅ 推理管道初始化完成")
    
    def _load_model(self, model_path: str):
        """加载训练好的模型"""
        try:
            # 这里需要根据实际的模型结构来加载
            # 假设模型有face_encoder, body_encoder, cls_head等组件
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # 根据实际情况调整模型加载逻辑
            from streaming_video_trainer import StreamingViTClassifier
            model = StreamingViTClassifier(
                model_name='vit_base_patch16_224.augreg2_in21k_ft_in1k',
                pretrained=False,  # 加载checkpoint时不需要预训练权重
                projection_dim=128
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            model.eval()
            
            print(f"✅ 成功加载模型: {model_path}")
            return model
            
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            raise
    
    def _preprocess_video(self, video_path: str, max_frames: int = 16) -> List[Dict]:
        """预处理视频，提取关键帧并检测人脸/身体区域"""
        print(f"📹 处理视频: {video_path}")
        
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise IOError(f"无法打开视频: {video_path}")
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # 生成均匀采样的帧索引
            if total_frames <= max_frames:
                frame_indices = list(range(total_frames))
            else:
                step = total_frames / max_frames
                frame_indices = [int(i * step) for i in range(max_frames)]
            
            processed_frames = []
            
            for frame_idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                
                if not ret:
                    continue
                
                # 使用统一检测器处理帧
                detection_result = self.detector.process_single_frame(frame, frame_idx)
                
                if detection_result and detection_result.get('face_detected', False):
                    # 裁剪人脸和身体区域
                    face_crop = self._crop_region(frame, detection_result['face_box'])
                    body_crop = self._crop_region(frame, detection_result['body_box'])
                    
                    if face_crop is not None and body_crop is not None:
                        processed_frames.append({
                            'frame_idx': frame_idx,
                            'face_image': face_crop,
                            'body_image': body_crop,
                            'detection_result': detection_result
                        })
            
            cap.release()
            print(f"✅ 成功处理 {len(processed_frames)} 帧")
            return processed_frames
            
        except Exception as e:
            print(f"❌ 视频预处理失败: {e}")
            return []
    
    def _preprocess_image(self, image_path: str) -> Optional[Dict]:
        """预处理单张图像"""
        try:
            frame = cv2.imread(image_path)
            if frame is None:
                raise IOError(f"无法读取图像: {image_path}")
            
            # 使用统一检测器处理图像
            detection_result = self.detector.process_single_frame(frame, 0)
            
            if detection_result and detection_result.get('face_detected', False):
                # 裁剪人脸和身体区域
                face_crop = self._crop_region(frame, detection_result['face_box'])
                body_crop = self._crop_region(frame, detection_result['body_box'])
                
                if face_crop is not None and body_crop is not None:
                    return {
                        'frame_idx': 0,
                        'face_image': face_crop,
                        'body_image': body_crop,
                        'detection_result': detection_result
                    }
            
            return None
            
        except Exception as e:
            print(f"❌ 图像预处理失败: {e}")
            return None
    
    def _crop_region(self, frame: np.ndarray, box: List[int]) -> Optional[np.ndarray]:
        """裁剪指定区域并调整尺寸"""
        try:
            x1, y1, x2, y2 = map(int, box)
            h, w = frame.shape[:2]
            
            # 边界检查
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                return None
            
            crop = frame[y1:y2, x1:x2]
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            crop_pil = Image.fromarray(crop_rgb)
            
            # 调整尺寸并保持纵横比
            crop_resized = self._resize_and_pad(crop_pil, (224, 224))
            
            return np.array(crop_resized)
            
        except Exception as e:
            print(f"❌ 区域裁剪失败: {e}")
            return None
    
    def _resize_and_pad(self, image: Image.Image, target_size: Tuple[int, int]) -> Image.Image:
        """调整图像尺寸并填充"""
        try:
            original_size = image.size
            if original_size[0] == 0 or original_size[1] == 0:
                return Image.new("RGB", target_size, (0, 0, 0))

            ratio = min(target_size[0] / original_size[0], target_size[1] / original_size[1])
            new_size = (int(original_size[0] * ratio), int(original_size[1] * ratio))
            
            image = image.resize(new_size, Image.Resampling.LANCZOS)
            
            new_image = Image.new("RGB", target_size, (0, 0, 0))
            paste_position = ((target_size[0] - new_size[0]) // 2, (target_size[1] - new_size[1]) // 2)
            new_image.paste(image, paste_position)
            
            return new_image
        except Exception as e:
            print(f"❌ 图像缩放填充失败: {e}")
            return Image.new("RGB", target_size, (0, 0, 0))
    
    def _extract_features(self, face_images: List[np.ndarray], 
                         body_images: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """提取人脸和身体特征"""
        face_embeddings = []
        body_embeddings = []
        
        with torch.no_grad():
            for face_img, body_img in zip(face_images, body_images):
                # 转换为tensor
                face_tensor = self.transform(Image.fromarray(face_img)).unsqueeze(0).to(self.device)
                body_tensor = self.transform(Image.fromarray(body_img)).unsqueeze(0).to(self.device)
                
                # 提取特征
                face_feat = self.model.face_encoder(face_tensor)
                body_feat = self.model.body_encoder(body_tensor)
                
                # 全局平均池化
                if len(face_feat.shape) == 4:  # (B, C, H, W)
                    face_feat = F.adaptive_avg_pool2d(face_feat, 1).squeeze()
                if len(body_feat.shape) == 4:  # (B, C, H, W)
                    body_feat = F.adaptive_avg_pool2d(body_feat, 1).squeeze()
                
                face_embeddings.append(face_feat.cpu().numpy())
                body_embeddings.append(body_feat.cpu().numpy())
        
        return np.array(face_embeddings), np.array(body_embeddings)
    
    def _compute_consistency_score(self, face_embedding: np.ndarray, 
                                 body_embedding: np.ndarray,
                                 identity_id: str) -> float:
        """计算双向一致性分数"""
        face_center, body_center = self.memory_bank.get_centers(identity_id)
        
        if face_center is None or body_center is None:
            return 0.0
        
        # 归一化
        face_embedding = face_embedding / (np.linalg.norm(face_embedding) + 1e-8)
        body_embedding = body_embedding / (np.linalg.norm(body_embedding) + 1e-8)
        
        # 双向一致性计算
        face_to_body = np.dot(face_embedding, body_center)
        body_to_face = np.dot(body_embedding, face_center)
        
        # 平均一致性分数
        consistency_score = (face_to_body + body_to_face) / 2.0
        
        return consistency_score
    
    def _classify_with_model(self, face_embeddings: np.ndarray, 
                           body_embeddings: np.ndarray) -> Tuple[float, float]:
        """使用模型进行分类 - 分头分类+融合"""
        with torch.no_grad():
            # 平均池化多帧特征
            face_feat = torch.from_numpy(np.mean(face_embeddings, axis=0)).unsqueeze(0).to(self.device)
            body_feat = torch.from_numpy(np.mean(body_embeddings, axis=0)).unsqueeze(0).to(self.device)
            
            # 优先路径：分别使用face和body分类头
            if hasattr(self.model, 'face_cls_head') and hasattr(self.model, 'body_cls_head'):
                face_logits = self.model.face_cls_head(face_feat)
                body_logits = self.model.body_cls_head(body_feat)
                
                face_probs = F.softmax(face_logits, dim=1)
                body_probs = F.softmax(body_logits, dim=1)
                
                # 加权融合
                real_prob = (1 - self.cls_fusion_weight) * face_probs[0, 0].cpu().item() + \
                           self.cls_fusion_weight * body_probs[0, 0].cpu().item()
                fake_prob = 1 - real_prob
                
            # 备选路径A：只有face头
            elif hasattr(self.model, 'face_cls_head'):
                face_logits = self.model.face_cls_head(face_feat)
                face_probs = F.softmax(face_logits, dim=1)
                real_prob = face_probs[0, 0].cpu().item()
                fake_prob = 1 - real_prob
                
            # 备选路径B：只有body头
            elif hasattr(self.model, 'body_cls_head'):
                body_logits = self.model.body_cls_head(body_feat)
                body_probs = F.softmax(body_logits, dim=1)
                real_prob = body_probs[0, 0].cpu().item()
                fake_prob = 1 - real_prob
                
            # 兜底路径：双输入的cls_head
            elif hasattr(self.model, 'cls_head'):
                try:
                    # 尝试双输入调用
                    cls_logits = self.model.cls_head(face_feat, body_feat)
                    cls_probs = F.softmax(cls_logits, dim=1)
                    real_prob = cls_probs[0, 0].cpu().item()
                    fake_prob = cls_probs[0, 1].cpu().item()
                except TypeError:
                    # 如果双输入失败，抛出错误
                    raise ValueError("模型缺少face_cls_head和body_cls_head，且cls_head不支持双输入")
            else:
                raise ValueError("模型缺少必要的分类头")
            
            return real_prob, fake_prob
    
    def predict_single(self, input_path: str) -> Dict:
        """对单个视频或图像进行预测"""
        print(f"🔍 开始预测: {input_path}")
        
        # 判断输入类型
        if input_path.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
            processed_frames = self._preprocess_video(input_path)
        else:
            frame_data = self._preprocess_image(input_path)
            processed_frames = [frame_data] if frame_data else []
        
        if not processed_frames:
            return {
                'identity': 'unknown',
                'cls_score': 0.5,
                'joint_score': None,
                'final_prediction': 'unknown',
                'confidence': 0.0,
                'error': '无法检测到有效的人脸/身体区域'
            }
        
        # 提取特征
        face_images = [frame['face_image'] for frame in processed_frames]
        body_images = [frame['body_image'] for frame in processed_frames]
        
        face_embeddings, body_embeddings = self._extract_features(face_images, body_images)
        
        # 人脸ID识别
        avg_face_embedding = np.mean(face_embeddings, axis=0)
        identity_id, face_similarity = self.memory_bank.find_closest_identity(
            avg_face_embedding, self.face_threshold
        )
        
        # 分类预测
        real_prob, fake_prob = self._classify_with_model(face_embeddings, body_embeddings)
        cls_score = real_prob
        
        result = {
            'identity': identity_id,
            'face_similarity': face_similarity,
            'cls_score': cls_score,
            'joint_score': None,
            'final_prediction': 'real' if cls_score > 0.5 else 'fake',
            'confidence': max(cls_score, 1 - cls_score),
            'num_frames': len(processed_frames)
        }
        
        # 如果是已知ID，计算联合一致性
        if identity_id != 'unknown':
            avg_body_embedding = np.mean(body_embeddings, axis=0)
            consistency_score = self._compute_consistency_score(
                avg_face_embedding, avg_body_embedding, identity_id
            )
            
            # 联合决策
            joint_score = (1 - self.consistency_weight) * cls_score + \
                         self.consistency_weight * consistency_score
            
            result['joint_score'] = joint_score
            result['consistency_score'] = consistency_score
            result['final_prediction'] = 'real' if joint_score > 0.5 else 'fake'
            result['confidence'] = max(joint_score, 1 - joint_score)
            
            print(f"✅ 已知ID预测完成: {identity_id}, 联合分数: {joint_score:.3f}")
        else:
            print(f"⚠️ 未知ID，使用单模态检测: 分类分数: {cls_score:.3f}")
        
        return result
    
    def register_new_identity(self, identity_id: str, sample_paths: List[str]) -> bool:
        """注册新身份到MemoryBank"""
        print(f"📝 注册新身份: {identity_id}")
        
        all_face_embeddings = []
        all_body_embeddings = []
        
        for sample_path in sample_paths:
            # 预处理样本
            if sample_path.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                processed_frames = self._preprocess_video(sample_path, max_frames=8)
            else:
                frame_data = self._preprocess_image(sample_path)
                processed_frames = [frame_data] if frame_data else []
            
            if not processed_frames:
                continue
            
            # 提取特征
            face_images = [frame['face_image'] for frame in processed_frames]
            body_images = [frame['body_image'] for frame in processed_frames]
            
            face_embeddings, body_embeddings = self._extract_features(face_images, body_images)
            
            all_face_embeddings.extend(face_embeddings)
            all_body_embeddings.extend(body_embeddings)
        
        if len(all_face_embeddings) == 0:
            print(f"❌ 身份 {identity_id} 没有有效的特征，注册失败")
            return False
        
        # 添加到MemoryBank
        success = self.memory_bank.add_identity(
            identity_id, all_face_embeddings, all_body_embeddings
        )
        
        if success:
            self.memory_bank.save_memory()
            print(f"✅ 身份 {identity_id} 注册成功，使用 {len(all_face_embeddings)} 个样本")
        
        return success
    
    def batch_predict(self, input_dir: str, output_path: str = None) -> List[Dict]:
        """批量预测"""
        input_dir = Path(input_dir)
        results = []
        
        # 支持的文件格式
        video_exts = ['.mp4', '.avi', '.mov', '.mkv']
        image_exts = ['.jpg', '.jpeg', '.png', '.bmp']
        
        # 收集所有文件
        all_files = []
        for ext in video_exts + image_exts:
            all_files.extend(input_dir.glob(f'*{ext}'))
            all_files.extend(input_dir.glob(f'*{ext.upper()}'))
        
        print(f"📂 找到 {len(all_files)} 个文件进行批量预测")
        
        for file_path in tqdm(all_files, desc="批量预测"):
            try:
                result = self.predict_single(str(file_path))
                result['file_path'] = str(file_path)
                result['file_name'] = file_path.name
                results.append(result)
                
            except Exception as e:
                print(f"❌ 处理文件失败 {file_path}: {e}")
                results.append({
                    'file_path': str(file_path),
                    'file_name': file_path.name,
                    'identity': 'unknown',
                    'cls_score': 0.5,
                    'joint_score': None,
                    'final_prediction': 'unknown',
                    'confidence': 0.0,
                    'error': str(e)
                })
        
        # 保存结果
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"💾 批量预测结果已保存到: {output_path}")
        
        return results

def main():
    """主函数 - 示例用法"""
    # 配置参数
    config = {
        'model_path': 'path/to/your/trained_model.pth',
        'memory_bank_path': 'path/to/memory_bank.pkl',
        'device': 'cuda',
        'face_threshold': 0.7,
        'consistency_weight': 0.5
    }
    
    # 初始化推理管道
    pipeline = InferencePipeline(**config)
    
    # 示例1: 单个视频预测
    video_path = 'path/to/test_video.mp4'
    result = pipeline.predict_single(video_path)
    print(f"预测结果: {result}")
    
    # 示例2: 注册新身份
    new_identity = 'person_001'
    sample_paths = [
        'path/to/person_001_sample1.mp4',
        'path/to/person_001_sample2.jpg'
    ]
    pipeline.register_new_identity(new_identity, sample_paths)
    
    # 示例3: 批量预测
    input_directory = 'path/to/test_videos/'
    output_file = 'batch_results.json'
    batch_results = pipeline.batch_predict(input_directory, output_file)
    
    print(f"批量预测完成，共处理 {len(batch_results)} 个文件")

if __name__ == '__main__':
    main()