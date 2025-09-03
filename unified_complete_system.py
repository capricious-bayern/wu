#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一完整系统 - 检测器+数据加载器合并版
整合final_merged_detector.py和multimodal_dataloader.py的功能
提供一站式解决方案：从视频检测到数据加载的完整流程
"""

import os
import cv2
import json
import random
import numpy as np
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from ultralytics import YOLO
from facenet_pytorch import MTCNN
from concurrent.futures import ThreadPoolExecutor
import threading
from collections import defaultdict
import hashlib
import warnings
from tqdm import tqdm
warnings.filterwarnings('ignore')

# =============================================================================
# 检测器部分（来自final_merged_detector.py）
# =============================================================================

class UnifiedDetector:
    """统一检测器 - 两步法检测 + 精确裁剪"""
    
    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        # 初始化模型
        self._init_models()
        
    def _init_models(self):
        """初始化检测模型"""
        print("🤖 初始化YOLOv8人体检测器...")
        self.yolo = YOLO('yolov8n.pt')
        
        print("👤 初始化MTCNN人脸检测器...")
        self.mtcnn = MTCNN(
            image_size=224,
            margin=20,
            min_face_size=40,
            thresholds=[0.6, 0.7, 0.7],
            factor=0.709,
            post_process=False,
            device=self.device
        )
        print("✅ 模型初始化完成")
    
    def _detect_person_full_body(self, frame):
        """YOLO检测人物全身区域"""
        try:
            results = self.yolo(frame, verbose=False, classes=[0])
            
            best_box = None
            best_conf = 0.0
            
            for result in results:
                if result.boxes is not None:
                    for box in result.boxes:
                        conf = float(box.conf)
                        if int(box.cls) == 0 and conf > best_conf:
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            best_box = [x1, y1, x2, y2]
                            best_conf = conf
            
            return best_box, best_conf
            
        except Exception as e:
            print(f"YOLO检测失败: {e}")
            return None, 0.0
    
    def _detect_face_in_person_region(self, frame, person_box):
        """在人物区域内检测人脸"""
        if person_box is None:
            return None, 0.0
            
        try:
            x1, y1, x2, y2 = map(int, person_box)
            person_region = frame[y1:y2, x1:x2]
            
            if person_region.size == 0:
                return None, 0.0
            
            person_pil = Image.fromarray(cv2.cvtColor(person_region, cv2.COLOR_BGR2RGB))
            boxes, probs = self.mtcnn.detect(person_pil)
            
            if boxes is not None and len(boxes) > 0:
                best_idx = np.argmax(probs)
                face_box = boxes[best_idx]
                conf = probs[best_idx]
                
                # 转换回原图坐标
                fx1 = x1 + face_box[0]
                fy1 = y1 + face_box[1]
                fx2 = x1 + face_box[2]
                fy2 = y1 + face_box[3]
                
                return [fx1, fy1, fx2, fy2], conf
            
            return None, 0.0
            
        except Exception as e:
            print(f"MTCNN检测失败: {e}")
            return None, 0.0
    
    def _crop_face_region(self, frame, face_box):
        """裁剪人脸区域"""
        if face_box is None:
            return None
            
        try:
            x1, y1, x2, y2 = map(int, face_box)
            h, w = frame.shape[:2]
            
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                return None
            
            face_crop = frame[y1:y2, x1:x2]
            return cv2.resize(face_crop, (224, 224))
            
        except Exception as e:
            print(f"人脸裁剪失败: {e}")
            return None
    
    def _crop_body_region(self, frame, face_box):
        """裁剪身体区域（颈部到骨盆）"""
        if face_box is None:
            return None
            
        try:
            fx1, fy1, fx2, fy2 = map(int, face_box)
            face_height = fy2 - fy1
            
            # 计算身体区域
            neck_y = fy2 + int(face_height * 0.1)
            pelvis_y = neck_y + int(face_height * 3.0)
            
            face_center_x = (fx1 + fx2) // 2
            face_width = fx2 - fx1
            
            body_x1 = max(0, face_center_x - face_width // 2)
            body_x2 = min(frame.shape[1], face_center_x + face_width // 2)
            body_y1 = max(0, neck_y)
            body_y2 = min(frame.shape[0], pelvis_y)
            
            if body_y2 <= body_y1 or body_x2 <= body_x1:
                return None
            
            body_crop = frame[body_y1:body_y2, body_x1:body_x2]
            
            # 计算缩放比例
            original_h, original_w = body_crop.shape[:2]
            target_w, target_h = 192, 256
            
            scale = min(target_w / original_w, target_h / original_h)
            new_w = int(original_w * scale)
            new_h = int(original_h * scale)
            
            body_scaled = cv2.resize(body_crop, (new_w, new_h))
            
            # 创建黑色背景并居中填充
            body_padded = np.zeros((256, 192, 3), dtype=np.uint8)
            y_offset = (256 - new_h) // 2
            x_offset = (192 - new_w) // 2
            
            body_padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = body_scaled
            
            return cv2.resize(body_padded, (224, 224))
            
        except Exception as e:
            print(f"身体裁剪失败: {e}")
            return None
    
    def process_single_frame(self, frame, frame_idx):
        """处理单帧图像"""
        try:
            # 第一步：检测人物
            person_box, person_conf = self._detect_person_full_body(frame)
            
            if person_box is None:
                return {
                    'frame_id': frame_idx,
                    'face_box': [0, 0, 224, 224],
                    'body_box': [0, 0, 224, 224],
                    'person_detected': False,
                    'face_detected': False,
                    'detection_status': 'person_not_found'
                }
            
            # 第二步：检测人脸
            face_box, face_conf = self._detect_face_in_person_region(frame, person_box)
            
            if face_box is None:
                return {
                    'frame_id': frame_idx,
                    'face_box': [0, 0, 224, 224],
                    'body_box': [0, 0, 224, 224],
                    'person_detected': True,
                    'face_detected': False,
                    'detection_status': 'face_not_found'
                }
            
            # 计算身体框
            fx1, fy1, fx2, fy2 = map(int, face_box)
            face_height = fy2 - fy1
            
            neck_y = fy2 + int(face_height * 0.1)
            pelvis_y = neck_y + int(face_height * 3.0)
            
            face_center_x = (fx1 + fx2) // 2
            face_width = fx2 - fx1
            
            body_x1 = max(0, face_center_x - face_width // 2)
            body_x2 = min(frame.shape[1], face_center_x + face_width // 2)
            body_y1 = max(0, neck_y)
            body_y2 = min(frame.shape[0], pelvis_y)
            
            return {
                'frame_id': frame_idx,
                'face_box': [int(x) for x in face_box],
                'body_box': [body_x1, body_y1, body_x2, body_y2],
                'person_detected': True,
                'face_detected': True,
                'detection_status': 'success',
                'person_confidence': float(person_conf),
                'face_confidence': float(face_conf)
            }
            
        except Exception as e:
            print(f"帧处理失败: {e}")
            return {
                'frame_id': frame_idx,
                'face_box': [0, 0, 224, 224],
                'body_box': [0, 0, 224, 224],
                'detection_status': 'error'
            }

# =============================================================================
# 数据加载器部分（来自multimodal_dataloader.py）
# =============================================================================

def _resize_and_pad(image, target_size):
    """调整图像尺寸，保持纵横比，并用黑色填充"""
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
        print(f"图像缩放填充时出错: {e}, 返回黑色图像。")
        return Image.new("RGB", target_size, (0, 0, 0))

class UnifiedDataset(Dataset):
    """统一数据集类 - 从JSON文件加载数据"""
    
    def __init__(self, json_path, transform=None, target_size=(224, 224)):
        self.json_path = json_path
        self.transform = transform
        self.target_size = target_size
        
        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        # 过滤无效数据
        self.data = [item for item in self.data if item.get('frames')]
        self.labels = [item['label'] for item in self.data]
        
        # 创建身份ID映射
        self._create_id_mapping()
        
        print(f"加载数据集: {len(self.data)} 个有效视频样本 from {json_path}")

    def __len__(self):
        return len(self.data)
        
    def _create_id_mapping(self):
        """创建身份ID映射"""
        unique_ids = set()
        for item in self.data:
            video_id = Path(item['video_path']).stem.split('_')[0]
            unique_ids.add(video_id)
        
        self.id_to_idx = {id_val: idx for idx, id_val in enumerate(sorted(list(unique_ids)))}
        self.idx_to_id = {idx: id_val for id_val, idx in self.id_to_idx.items()}
        self.num_identities = len(unique_ids)
        
        print(f"身份ID映射创建完成: {self.num_identities} 个身份")

    def __getitem__(self, idx):
        item = self.data[idx]
        video_path = item['video_path']
        label = item['label']
        video_id_str = Path(video_path).stem.split('_')[0]
        identity_id = self.id_to_idx.get(video_id_str, -1)
        
        # 随机选择一帧
        frame_info = random.choice(item['frames'])
        frame_id = frame_info['frame_id']
        face_box = frame_info['face_box']
        body_box = frame_info['body_box']

        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                 raise IOError(f"无法打开视频 {video_path}")
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
            ret, frame = cap.read()
            cap.release()

            if not ret:
                raise IOError(f"无法从 {video_path} 读取帧 {frame_id}")

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_frame = Image.fromarray(frame_rgb)

            # 裁剪人脸和身体
            face_crop = pil_frame.crop(face_box)
            body_crop = pil_frame.crop(body_box)

            # 缩放和填充
            face_processed = _resize_and_pad(face_crop, self.target_size)
            body_processed = _resize_and_pad(body_crop, self.target_size)

            if self.transform:
                face_tensor = self.transform(face_processed)
                body_tensor = self.transform(body_processed)
            else:
                face_tensor = transforms.ToTensor()(face_processed)
                body_tensor = transforms.ToTensor()(body_processed)

            return {
                'face': face_tensor,
                'body': body_tensor,
                'label': torch.tensor(label, dtype=torch.long),
                'identity_id': torch.tensor(identity_id, dtype=torch.long)
            }

        except Exception as e:
            return {
                'face': torch.zeros(3, *self.target_size),
                'body': torch.zeros(3, *self.target_size),
                'label': torch.tensor(random.randint(0, 1), dtype=torch.long),
                'identity_id': torch.tensor(-1, dtype=torch.long)
            }
            
    def get_num_identities(self):
        return self.num_identities

    def get_label_distribution(self):
        real_count = sum(1 for label in self.labels if label == 0)
        fake_count = sum(1 for label in self.labels if label == 1)
        return {'real': real_count, 'fake': fake_count}

class BalancedBatchSampler:
    """平衡批次采样器"""
    
    def __init__(self, dataset, batch_size, drop_last=True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last
        
        self.real_indices = [i for i, label in enumerate(dataset.labels) if label == 0]
        self.fake_indices = [i for i, label in enumerate(dataset.labels) if label == 1]
                
        print(f"平衡采样器: Real={len(self.real_indices)}, Fake={len(self.fake_indices)}")
        
    def __iter__(self):
        real_copy = self.real_indices.copy()
        fake_copy = self.fake_indices.copy()
        random.shuffle(real_copy)
        random.shuffle(fake_copy)
        
        real_ptr = fake_ptr = 0
        total_samples = len(self.dataset)
        
        while True:
            batch = []
            
            # 每批次平衡采样
            samples_per_class = self.batch_size // 2
            
            # 添加真实样本
            for _ in range(samples_per_class):
                if real_ptr < len(real_copy):
                    batch.append(real_copy[real_ptr])
                    real_ptr += 1
                elif len(real_copy) > 0:
                    batch.append(random.choice(real_copy))
            
            # 添加伪造样本
            for _ in range(samples_per_class):
                if fake_ptr < len(fake_copy):
                    batch.append(fake_copy[fake_ptr])
                    fake_ptr += 1
                elif len(fake_copy) > 0:
                    batch.append(random.choice(fake_copy))
            
            if len(batch) == 0:
                break
                
            if len(batch) < self.batch_size and self.drop_last:
                break
                
            yield batch
            
            # 重置指针（如果需要）
            if real_ptr >= len(real_copy):
                real_ptr = 0
                random.shuffle(real_copy)
            if fake_ptr >= len(fake_copy):
                fake_ptr = 0
                random.shuffle(fake_copy)
    
    def __len__(self):
        real_batches = len(self.real_indices) / (self.batch_size // 2)
        fake_batches = len(self.fake_indices) / (self.batch_size // 2)
        return int(min(real_batches, fake_batches))

# =============================================================================
# 统一处理器类
# =============================================================================

class UnifiedProcessor:
    """统一处理器 - 整合检测和数据处理"""
    
    def __init__(self, real_video_dir, fake_video_dir, output_dir, val_ratio=0.2, seed=42):
        self.real_folder = Path(real_video_dir)
        self.fake_folder = Path(fake_video_dir)
        self.output_dir = Path(output_dir)
        self.val_ratio = val_ratio
        self.seed = seed
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化检测器
        self.detector = UnifiedDetector()
        
        # 统计数据
        self.stats = {
            'processed_videos': 0,
            'successful_detections': 0,
            'person_failures': 0,
            'face_failures': 0,
            'total_frames': 0
        }
        
        print(f"📁 真实视频目录: {self.real_folder}")
        print(f"📁 伪造视频目录: {self.fake_folder}")
        print(f"💾 输出目录: {self.output_dir}")
    
    def extract_id_from_filename(self, filename):
        """从文件名提取身份ID"""
        name_without_ext = Path(filename).stem
        parts = name_without_ext.split('_')
        return parts[0] if parts else "unknown"
    
    def _generate_frame_indices(self, video_path, num_frames):
        """生成均匀帧索引"""
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            
            if total_frames <= 0:
                return list(range(num_frames))
            
            if num_frames >= total_frames:
                return list(range(total_frames))
            
            step = total_frames / num_frames
            indices = [int(i * step) for i in range(num_frames)]
            return [min(idx, total_frames - 1) for idx in indices]
            
        except:
            return list(range(num_frames))
    
    def _process_video_frames(self, video_path, frame_indices):
        """处理视频帧 - 优化版"""
        frames_info = []
        
        try:
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                return []
            
            # 预分配内存
            frames_to_process = []
            for frame_idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    frames_to_process.append((frame, frame_idx))
            
            # 批量处理
            for frame, frame_idx in frames_to_process:
                detection_result = self.detector.process_single_frame(frame, frame_idx)
                if detection_result:
                    detection_result['detection_status'] = 'success'
                    frames_info.append(detection_result)
                    
        except Exception as e:
            print(f"处理视频失败 {video_path}: {e}")
            return []
        finally:
            if 'cap' in locals():
                cap.release()
        
        return frames_info
    
    def create_dataset_config(self):
        """创建数据集配置"""
        print("\n🚀 创建数据集配置...")
        
        # 收集视频
        real_videos = list(self.real_folder.glob("*.mp4"))
        fake_videos = list(self.fake_folder.glob("*.mp4"))
        
        print(f"📊 找到 {len(real_videos)} 个真实视频 和 {len(fake_videos)} 个伪造视频")
        
        if not real_videos or not fake_videos:
            raise ValueError("❌ 未找到足够的视频文件")
        
        # 按身份ID分组
        identity_groups = defaultdict(list)
        for video_path in real_videos:
            identity_id = self.extract_id_from_filename(video_path.name)
            identity_groups[identity_id].append(video_path)
        
        # 划分训练/验证集
        random.seed(self.seed)
        identity_keys = list(identity_groups.keys())
        random.shuffle(identity_keys)
        
        num_val_identities = int(len(identity_keys) * self.val_ratio)
        val_identities = set(identity_keys[:num_val_identities])
        
        train_configs, val_configs = [], []
        
        # 处理真实视频 - 按用户要求精确控制
        identity_keys = sorted(identity_groups.keys())
        
        # 前200个身份各20帧，后390个身份各18帧
        for idx, identity_id in enumerate(identity_keys):
            videos = identity_groups[identity_id]
            random.shuffle(videos)
            
            val_size = max(1, int(len(videos) * self.val_ratio))
            val_videos = videos[:val_size]
            train_videos = videos[val_size:]
            
            # 根据身份序号决定帧数
            if idx < 200:
                train_frames = 20  # 前200个身份
            else:
                train_frames = 18  # 后390个身份
            
            val_frames = 2  # 验证集统一2帧
            
            for video_path in train_videos:
                frame_indices = self._generate_frame_indices(video_path, train_frames)
                train_configs.append({
                    'video_path': str(video_path),
                    'label': 0,
                    'identity_id': identity_id,
                    'frame_indices': frame_indices
                })
            
            for video_path in val_videos:
                frame_indices = self._generate_frame_indices(video_path, val_frames)
                val_configs.append({
                    'video_path': str(video_path),
                    'label': 0,
                    'identity_id': identity_id,
                    'frame_indices': frame_indices
                })
        
        # 处理伪造视频 - 5639个MP4文件，每个2帧
        fake_identity_groups = defaultdict(list)
        for video_path in fake_videos:
            name_without_ext = Path(video_path).stem
            parts = name_without_ext.split('_')
            source_id = parts[0] if len(parts) >= 2 else "unknown"
            fake_identity_groups[source_id].append(video_path)

        # 按身份ID排序处理
        fake_identity_keys = sorted(fake_identity_groups.keys())
        
        for source_id in fake_identity_keys:
            videos = fake_identity_groups[source_id]
            random.shuffle(videos)
            
            val_size = max(1, int(len(videos) * self.val_ratio))
            val_videos = videos[:val_size]
            train_videos = videos[val_size:]
            
            # 伪造视频统一2帧
            train_frames = 2
            val_frames = 2
            
            for video_path in train_videos:
                frame_indices = self._generate_frame_indices(video_path, train_frames)
                train_configs.append({
                    'video_path': str(video_path),
                    'label': 1,
                    'identity_id': source_id,
                    'frame_indices': frame_indices
                })
            
            for video_path in val_videos:
                frame_indices = self._generate_frame_indices(video_path, val_frames)
                val_configs.append({
                    'video_path': str(video_path),
                    'label': 1,
                    'identity_id': source_id,
                    'frame_indices': frame_indices
                })
        
        return train_configs, val_configs
    
    def process_dataset(self):
        """处理整个数据集"""
        print("\n🚀 开始处理数据集...")
        
        # 创建配置
        train_configs, val_configs = self.create_dataset_config()
        
        train_data = []
        val_data = []
        
        # 统计身份ID和真假数量
        train_real_ids = set()
        train_fake_ids = set()
        val_real_ids = set()
        val_fake_ids = set()
        
        train_real_frames = 0
        train_fake_frames = 0
        val_real_frames = 0
        val_fake_frames = 0
        
        def process_configs(configs, is_validation):
            nonlocal train_real_ids, train_fake_ids, val_real_ids, val_fake_ids
            nonlocal train_real_frames, train_fake_frames, val_real_frames, val_fake_frames
            
            desc = "验证集" if is_validation else "训练集"
            for config in tqdm(configs, desc=f"处理{desc}"):
                frames_info = self._process_video_frames(
                    config['video_path'], 
                    config['frame_indices']
                )
                
                if frames_info:
                    result = {
                        'video_path': config['video_path'],
                        'label': config['label'],
                        'identity_id': config['identity_id'],
                        'frame_indices': config['frame_indices'],
                        'frames': frames_info
                    }
                    
                    # 统计身份ID和帧数
                    identity_id = config['identity_id']
                    label = config['label']
                    frame_count = len(frames_info)
                    
                    if is_validation:
                        if label == 0:
                            val_real_ids.add(identity_id)
                            val_real_frames += frame_count
                        else:
                            val_fake_ids.add(identity_id)
                            val_fake_frames += frame_count
                        val_data.append(result)
                    else:
                        if label == 0:
                            train_real_ids.add(identity_id)
                            train_real_frames += frame_count
                        else:
                            train_fake_ids.add(identity_id)
                            train_fake_frames += frame_count
                        train_data.append(result)
                    
                    self.stats['processed_videos'] += 1
                    self.stats['successful_detections'] += len([f for f in frames_info if f['detection_status'] == 'success'])
        
        # 处理训练集和验证集
        process_configs(train_configs, False)
        process_configs(val_configs, True)
        
        # 保存结果
        self._save_results(train_data, val_data)
        
        # 打印详细统计信息
        print(f"\n📊 数据集统计信息:")
        print(f"训练集真实身份ID数量: {len(train_real_ids)}")
        print(f"训练集伪造身份ID数量: {len(train_fake_ids)}")
        print(f"验证集真实身份ID数量: {len(val_real_ids)}")
        print(f"验证集伪造身份ID数量: {len(val_fake_ids)}")
        print(f"训练集真实图片帧数: {train_real_frames}")
        print(f"训练集伪造图片帧数: {train_fake_frames}")
        print(f"验证集真实图片帧数: {val_real_frames}")
        print(f"验证集伪造图片帧数: {val_fake_frames}")
        
        # 检查平衡性
        total_train_frames = train_real_frames + train_fake_frames
        total_val_frames = val_real_frames + val_fake_frames
        
        if total_train_frames > 0:
            real_ratio = train_real_frames / total_train_frames
            fake_ratio = train_fake_frames / total_train_frames
            print(f"训练集真假比例: 真实 {real_ratio:.2%}, 伪造 {fake_ratio:.2%}")
        
        if total_val_frames > 0:
            real_ratio = val_real_frames / total_val_frames
            fake_ratio = val_fake_frames / total_val_frames
            print(f"验证集真假比例: 真实 {real_ratio:.2%}, 伪造 {fake_ratio:.2%}")
    
    def _save_results(self, train_data, val_data):
        """保存处理结果"""
        train_path = self.output_dir / "train.json"
        val_path = self.output_dir / "val.json"
        
        with open(train_path, 'w', encoding='utf-8') as f:
            json.dump(train_data, f, indent=2, ensure_ascii=False)
        
        with open(val_path, 'w', encoding='utf-8') as f:
            json.dump(val_data, f, indent=2, ensure_ascii=False)
        
        # 统计报告
        total_train_frames = sum(len(video['frames']) for video in train_data)
        total_val_frames = sum(len(video['frames']) for video in val_data)
        
        print(f"\n📊 处理完成！")
        print(f"💾 训练集: {len(train_data)} 个视频, {total_train_frames} 帧")
        print(f"💾 验证集: {len(val_data)} 个视频, {total_val_frames} 帧")
        print(f"📁 输出文件: {train_path}, {val_path}")

# =============================================================================
# 统一数据加载器创建函数
# =============================================================================

def create_unified_dataloaders(train_json_file, val_json_file, batch_size=16,
                               num_workers=4, use_balanced_sampling=True):
    """创建统一的数据加载器"""
    
    train_transform = transforms.Compose([
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = UnifiedDataset(train_json_file, transform=train_transform)
    val_dataset = UnifiedDataset(val_json_file, transform=val_transform)
    
    print("\n=== 数据集统计 ===")
    train_dist = train_dataset.get_label_distribution()
    val_dist = val_dataset.get_label_distribution()
    
    print(f"训练集: Real={train_dist['real']}, Fake={train_dist['fake']}, 身份数={train_dataset.get_num_identities()}")
    print(f"验证集: Real={val_dist['real']}, Fake={val_dist['fake']}, 身份数={val_dataset.get_num_identities()}")
    
    if use_balanced_sampling:
        train_sampler = BalancedBatchSampler(train_dataset, batch_size, drop_last=True)
        train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, 
                                num_workers=num_workers, pin_memory=torch.cuda.is_available())
    else:
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                                drop_last=True)
    
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                          num_workers=num_workers, pin_memory=torch.cuda.is_available())
    
    print(f"\n训练批次数: {len(train_loader)}")
    print(f"验证批次数: {len(val_loader)}")
    
    return train_loader, val_loader, train_dataset.get_num_identities()

# =============================================================================
# 主函数
# =============================================================================

def main():
    """主函数 - 提供交互式界面"""
    print("🎯 Celeb-DF-v2 统一完整系统")
    print("=" * 50)
    print("1. 数据集处理模式")
    print("2. 数据加载器测试模式")
    print("3. 完整流程模式")
    
    choice = input("请选择模式 (1/2/3): ").strip()
    
    if choice == "1":
        # 数据集处理模式
        real_video_dir = input("请输入真实视频目录路径: ").strip()
        fake_video_dir = input("请输入伪造视频目录路径: ").strip()
        output_dir = input("请输入输出目录路径: ").strip()
        
        if all([real_video_dir, fake_video_dir, output_dir]):
            try:
                processor = UnifiedProcessor(real_video_dir, fake_video_dir, output_dir)
                processor.process_dataset()
                print("\n✅ 数据集处理完成！")
            except Exception as e:
                print(f"❌ 处理失败: {e}")
        else:
            print("❌ 所有路径都是必需的")
    
    elif choice == "2":
        # 数据加载器测试模式
        train_json = input("请输入训练集JSON文件路径: ").strip()
        val_json = input("请输入验证集JSON文件路径: ").strip()
        
        if train_json and val_json and os.path.exists(train_json) and os.path.exists(val_json):
            try:
                train_loader, val_loader, num_identities = create_unified_dataloaders(
                    train_json, val_json, batch_size=4, num_workers=1
                )
                
                print("\n=== 测试数据加载 ===")
                for i, batch in enumerate(train_loader):
                    print(f"\n批次 {i+1}:")
                    print(f"  Face shape: {batch['face'].shape}")
                    print(f"  Body shape: {batch['body'].shape}")
                    print(f"  Identity ID: {batch['identity_id']}")
                    print(f"  Label: {batch['label']}")
                    if i >= 2:
                        break
                print("\n数据加载器测试完成！")
            except Exception as e:
                print(f"❌ 测试失败: {e}")
        else:
            print("❌ JSON文件不存在或路径无效")
    
    elif choice == "3":
        # 完整流程模式
        real_video_dir = input("请输入真实视频目录路径: ").strip()
        fake_video_dir = input("请输入伪造视频目录路径: ").strip()
        output_dir = input("请输入输出目录路径: ").strip()
        
        if all([real_video_dir, fake_video_dir, output_dir]):
            try:
                # 第一步：处理数据集
                processor = UnifiedProcessor(real_video_dir, fake_video_dir, output_dir)
                processor.process_dataset()
                
                # 第二步：测试数据加载器
                train_json = str(Path(output_dir) / "train.json")
                val_json = str(Path(output_dir) / "val.json")
                
                if os.path.exists(train_json) and os.path.exists(val_json):
                    train_loader, val_loader, num_identities = create_unified_dataloaders(
                        train_json, val_json, batch_size=4, num_workers=1
                    )
                    
                    print("\n=== 完整流程测试 ===")
                    for i, batch in enumerate(train_loader):
                        print(f"\n批次 {i+1}:")
                        print(f"  Face shape: {batch['face'].shape}")
                        print(f"  Body shape: {batch['body'].shape}")
                        print(f"  Identity ID: {batch['identity_id']}")
                        print(f"  Label: {batch['label']}")
                        if i >= 1:
                            break
                    print("\n✅ 完整流程完成！")
                else:
                    print("❌ JSON文件未生成")
            except Exception as e:
                print(f"❌ 完整流程失败: {e}")
        else:
            print("❌ 所有路径都是必需的")
    
    else:
        print("❌ 无效的选择")

if __name__ == "__main__":
    main()