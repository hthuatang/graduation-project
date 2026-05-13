import numpy as np
import copy
from core.constants import SKELETON_JOINTS, SKELETON_BONES

class SkeletonModel:
    def __init__(self):
        self.joints = {}
        self.bones = []
        self.original_joints = None
        self.original_bones = None
        self.joint_names_cn = SKELETON_JOINTS
        self.bone_lengths = {}
        self.lock_bone_length = False
        
        # 姿态类型定义
        self.pose_types = ['standing', 'arm_up', 't_pose', 'wide']
    
    def _extract_pose_features(self, point_cloud):
        """从点云中提取姿态特征"""
        features = {}
        
        x_min, x_max = point_cloud[:, 0].min(), point_cloud[:, 0].max()
        y_min, y_max = point_cloud[:, 1].min(), point_cloud[:, 1].max()
        z_min, z_max = point_cloud[:, 2].min(), point_cloud[:, 2].max()
        
        # 计算点云中心点
        center = np.mean(point_cloud, axis=0)
        
        features['height'] = z_max - z_min
        features['width'] = y_max - y_min
        features['depth'] = x_max - x_min
        features['aspect_ratio'] = features['width'] / features['height']
        
        # 上半身区域
        upper_body_mask = point_cloud[:, 2] > z_min + features['height'] * 0.5
        upper_body_points = point_cloud[upper_body_mask]
        
        if len(upper_body_points) > 0:
            features['upper_body_width'] = upper_body_points[:, 1].max() - upper_body_points[:, 1].min()
            features['upper_body_ratio'] = features['upper_body_width'] / features['width']
        else:
            features['upper_body_width'] = 0
            features['upper_body_ratio'] = 0
        
        # 手臂区域检测
        shoulder_z = z_max - features['height'] * 0.16
        arm_mask = np.abs(point_cloud[:, 2] - shoulder_z) < features['height'] * 0.1
        arm_points = point_cloud[arm_mask]
        
        if len(arm_points) > 0:
            features['arm_width'] = arm_points[:, 1].max() - arm_points[:, 1].min()
            features['arm_ratio'] = features['arm_width'] / features['width']
        else:
            features['arm_width'] = 0
            features['arm_ratio'] = 0
        
        # 检测是否有抬手 - 更严格的条件
        head_z = z_max - features['height'] * 0.08
        
        # 头部区域（用于计算头部宽度）
        head_region_mask = np.abs(point_cloud[:, 2] - head_z) < features['height'] * 0.1
        head_region_points = point_cloud[head_region_mask]
        head_width = head_region_points[:, 1].max() - head_region_points[:, 1].min() if len(head_region_points) > 0 else 0
        
        # 头部上方区域（抬手时手会在头部上方）
        above_head_mask = point_cloud[:, 2] > head_z
        above_head_points = point_cloud[above_head_mask]
        
        # 抬手区域：头部周围但超出头部宽度范围的点
        hand_near_head_count = 0
        if len(above_head_points) > 0:
            # 只有超出头部宽度范围的点才可能是手
            for point in above_head_points:
                y_dist_from_center = abs(point[1] - center[1])
                if y_dist_from_center > head_width * 0.4:
                    hand_near_head_count += 1
        
        features['hand_near_head_count'] = hand_near_head_count
        
        # 抬手判断条件（更严格）：
        # 1. 头部上方且超出头部宽度范围的点云比例超过1.5%
        # 2. 上半身宽度比例小于0.55（手臂向上举，不在侧面展开）
        # 3. 整体宽高比小于0.5（站立姿态通常更瘦高）
        has_hand_above_head = hand_near_head_count > len(point_cloud) * 0.015
        has_narrow_upper_body = features['upper_body_ratio'] < 0.55 if features['width'] > 0 else False
        has_vertical_shape = features['aspect_ratio'] < 0.5
        
        features['has_raised_hand'] = has_hand_above_head and has_narrow_upper_body and has_vertical_shape
        
        return features
    
    def _classify_pose(self, point_cloud):
        """根据点云特征判断姿态类型"""
        features = self._extract_pose_features(point_cloud)
        
        # T-pose：双臂水平展开，手臂宽度占比大且整体宽高比大
        if features['arm_ratio'] > 0.65 and features['aspect_ratio'] > 0.55:
            return 't_pose'
        
        # wide姿态：上半身较宽但不是T-pose
        if features['upper_body_ratio'] > 0.65 and features['aspect_ratio'] > 0.45:
            return 'wide'
        
        # arm_up姿态：头部附近有手且上半身较窄
        if features['has_raised_hand']:
            return 'arm_up'
        
        # 默认返回站立姿态
        return 'standing'
    
    def _generate_standing_skeleton(self, center, height, width, depth):
        """生成站立姿态骨架"""
        head_size = height / 8.0
        shoulder_width = head_size * 2.0
        hip_width = head_size * 1.5
        body_depth = head_size * 1.2
        
        head_pos = [center[0] + body_depth * 0.3, center[1], float(center[2] + height * 0.45)]
        neck_pos = [center[0] + body_depth * 0.3, center[1], head_pos[2] - head_size]
        spine_pos = [center[0] + body_depth * 0.2, center[1], head_pos[2] - head_size * 3]
        hip_pos = [center[0] + body_depth * 0.2, center[1], spine_pos[2] - head_size * 2]
        knee_pos_z = hip_pos[2] - head_size * 1.5
        foot_pos_z = knee_pos_z - head_size * 1.5
        
        return {
            'head': head_pos,
            'neck': neck_pos,
            'left_shoulder': [neck_pos[0], neck_pos[1] - shoulder_width/2, neck_pos[2]],
            'right_shoulder': [neck_pos[0], neck_pos[1] + shoulder_width/2, neck_pos[2]],
            'left_elbow': [neck_pos[0] - body_depth * 0.1, neck_pos[1] - shoulder_width*0.7, neck_pos[2] - head_size * 1.5],
            'right_elbow': [neck_pos[0] - body_depth * 0.1, neck_pos[1] + shoulder_width*0.7, neck_pos[2] - head_size * 1.5],
            'left_hand': [neck_pos[0] - body_depth * 0.2, neck_pos[1] - shoulder_width*1.0, neck_pos[2] - head_size * 3],
            'right_hand': [neck_pos[0] - body_depth * 0.2, neck_pos[1] + shoulder_width*1.0, neck_pos[2] - head_size * 3],
            'spine': spine_pos,
            'left_hip': [spine_pos[0], spine_pos[1] - hip_width/2, hip_pos[2]],
            'right_hip': [spine_pos[0], spine_pos[1] + hip_width/2, hip_pos[2]],
            'left_knee': [spine_pos[0], spine_pos[1] - hip_width/2, knee_pos_z],
            'right_knee': [spine_pos[0], spine_pos[1] + hip_width/2, knee_pos_z],
            'left_foot': [spine_pos[0], spine_pos[1] - hip_width/2, foot_pos_z],
            'right_foot': [spine_pos[0], spine_pos[1] + hip_width/2, foot_pos_z],
        }
    
    def _generate_arm_up_skeleton(self, center, height, width, depth):
        """生成举手姿态骨架"""
        head_size = height / 8.0
        shoulder_width = head_size * 1.5
        hip_width = head_size * 1.5
        body_depth = head_size * 1.2
        
        head_pos = [center[0] + body_depth * 0.3, center[1], float(center[2] + height * 0.45)]
        neck_pos = [center[0] + body_depth * 0.3, center[1], float(center[2] + height * 0.35)]
        spine_pos = [center[0] + body_depth * 0.2, center[1], float(center[2] + height * 0.2)]
        hip_pos = [center[0] + body_depth * 0.2, center[1], float(center[2] - height * 0.1)]
        foot_pos = [center[0], center[1], float(center[2] - height * 0.45)]
        
        return {
            'head': head_pos,
            'neck': neck_pos,
            'left_shoulder': [neck_pos[0], neck_pos[1] - shoulder_width/2, neck_pos[2]],
            'right_shoulder': [neck_pos[0], neck_pos[1] + shoulder_width/2, neck_pos[2]],
            'left_elbow': [neck_pos[0], neck_pos[1] - shoulder_width/2, float(center[2] + height * 0.25)],
            'right_elbow': [neck_pos[0], neck_pos[1] + shoulder_width/2, float(center[2] + height * 0.25)],
            'left_hand': [neck_pos[0] - body_depth * 0.1, neck_pos[1] - shoulder_width/2, float(center[2] + height * 0.48)],
            'right_hand': [neck_pos[0] - body_depth * 0.1, neck_pos[1] + shoulder_width/2, float(center[2] + height * 0.48)],
            'spine': spine_pos,
            'left_hip': [spine_pos[0], spine_pos[1] - hip_width/2, hip_pos[2]],
            'right_hip': [spine_pos[0], spine_pos[1] + hip_width/2, hip_pos[2]],
            'left_knee': [spine_pos[0] - body_depth * 0.1, spine_pos[1] - hip_width*0.6, float(center[2] - height * 0.25)],
            'right_knee': [spine_pos[0] - body_depth * 0.1, spine_pos[1] + hip_width*0.6, float(center[2] - height * 0.25)],
            'left_foot': [spine_pos[0] - body_depth * 0.2, spine_pos[1] - hip_width*0.5, foot_pos[2]],
            'right_foot': [spine_pos[0] - body_depth * 0.2, spine_pos[1] + hip_width*0.5, foot_pos[2]],
        }
    
    def _generate_t_pose_skeleton(self, center, height, width, depth):
        """生成T-pose姿态骨架（双臂水平展开）"""
        head_size = height / 8.0
        shoulder_width = width * 0.7
        hip_width = head_size * 1.5
        body_depth = head_size * 1.2
        
        head_pos = [center[0] + body_depth * 0.3, center[1], float(center[2] + height * 0.45)]
        neck_pos = [center[0] + body_depth * 0.3, center[1], head_pos[2] - head_size]
        spine_pos = [center[0] + body_depth * 0.2, center[1], head_pos[2] - head_size * 3]
        hip_pos = [center[0] + body_depth * 0.2, center[1], spine_pos[2] - head_size * 2]
        knee_pos_z = hip_pos[2] - head_size * 1.5
        foot_pos_z = knee_pos_z - head_size * 1.5
        
        return {
            'head': head_pos,
            'neck': neck_pos,
            'left_shoulder': [neck_pos[0], neck_pos[1] - shoulder_width/2, neck_pos[2]],
            'right_shoulder': [neck_pos[0], neck_pos[1] + shoulder_width/2, neck_pos[2]],
            'left_elbow': [neck_pos[0] - body_depth * 0.1, neck_pos[1] - shoulder_width*0.8, neck_pos[2]],
            'right_elbow': [neck_pos[0] - body_depth * 0.1, neck_pos[1] + shoulder_width*0.8, neck_pos[2]],
            'left_hand': [neck_pos[0] - body_depth * 0.2, neck_pos[1] - shoulder_width*1.2, neck_pos[2]],
            'right_hand': [neck_pos[0] - body_depth * 0.2, neck_pos[1] + shoulder_width*1.2, neck_pos[2]],
            'spine': spine_pos,
            'left_hip': [spine_pos[0], spine_pos[1] - hip_width/2, hip_pos[2]],
            'right_hip': [spine_pos[0], spine_pos[1] + hip_width/2, hip_pos[2]],
            'left_knee': [spine_pos[0] - body_depth * 0.1, spine_pos[1] - hip_width*0.6, knee_pos_z],
            'right_knee': [spine_pos[0] - body_depth * 0.1, spine_pos[1] + hip_width*0.6, knee_pos_z],
            'left_foot': [spine_pos[0] - body_depth * 0.2, spine_pos[1] - hip_width*0.5, foot_pos_z],
            'right_foot': [spine_pos[0] - body_depth * 0.2, spine_pos[1] + hip_width*0.5, foot_pos_z],
        }
    
    def _generate_wide_skeleton(self, center, height, width, depth):
        """生成宽姿态骨架"""
        head_size = height / 8.0
        shoulder_width = head_size * 2.5
        hip_width = head_size * 1.8
        body_depth = head_size * 1.2
        leg_width = head_size * 1.0
        
        # 头部在顶部
        head_pos = [center[0] + body_depth * 0.3, center[1], float(center[2] + height * 0.45)]
        # 颈部在头部下方
        neck_pos = [center[0] + body_depth * 0.3, center[1], head_pos[2] - head_size]
        # 脊柱在中间偏上
        spine_pos = [center[0] + body_depth * 0.2, center[1], head_pos[2] - head_size * 3]
        # 髋部在脊柱下方
        hip_pos = [center[0] + body_depth * 0.2, center[1], spine_pos[2] - head_size * 2]
        # 膝盖在髋部下方（保持合理距离）
        knee_pos_z = hip_pos[2] - head_size * 1.5
        # 脚部在膝盖下方（保持合理距离）
        foot_pos_z = knee_pos_z - head_size * 1.5
        
        return {
            'head': head_pos,
            'neck': neck_pos,
            'left_shoulder': [neck_pos[0], neck_pos[1] - shoulder_width/2, neck_pos[2]],
            'right_shoulder': [neck_pos[0], neck_pos[1] + shoulder_width/2, neck_pos[2]],
            'left_elbow': [neck_pos[0] - body_depth * 0.15, neck_pos[1] - shoulder_width*0.6, neck_pos[2] - head_size * 1],
            'right_elbow': [neck_pos[0] - body_depth * 0.15, neck_pos[1] + shoulder_width*0.6, neck_pos[2] - head_size * 1],
            'left_hand': [neck_pos[0] - body_depth * 0.25, neck_pos[1] - shoulder_width*0.85, neck_pos[2] - head_size * 2],
            'right_hand': [neck_pos[0] - body_depth * 0.25, neck_pos[1] + shoulder_width*0.85, neck_pos[2] - head_size * 2],
            'spine': spine_pos,
            'left_hip': [spine_pos[0], spine_pos[1] - hip_width/2, hip_pos[2]],
            'right_hip': [spine_pos[0], spine_pos[1] + hip_width/2, hip_pos[2]],
            'left_knee': [spine_pos[0] - body_depth * 0.15, spine_pos[1] - leg_width*0.75, knee_pos_z],
            'right_knee': [spine_pos[0] - body_depth * 0.15, spine_pos[1] + leg_width*0.75, knee_pos_z],
            'left_foot': [spine_pos[0] - body_depth * 0.25, spine_pos[1] - leg_width*0.85, foot_pos_z],
            'right_foot': [spine_pos[0] - body_depth * 0.25, spine_pos[1] + leg_width*0.85, foot_pos_z],
        }
    
    def generate_default(self, origin, point_cloud=None, scale=None):
        if scale is None:
            scale = 100.0
            if point_cloud is not None:
                min_bounds = np.percentile(point_cloud, 5, axis=0)
                max_bounds = np.percentile(point_cloud, 95, axis=0)
                points_range = max_bounds - min_bounds
                scale = np.max(points_range) / 2
        
        if point_cloud is not None:
            min_bounds = np.percentile(point_cloud, 5, axis=0)
            max_bounds = np.percentile(point_cloud, 95, axis=0)
            
            height = float(max_bounds[2] - min_bounds[2])
            width = float(max_bounds[1] - min_bounds[1])
            depth = float(max_bounds[0] - min_bounds[0])
            
            center = np.mean(point_cloud, axis=0).tolist()
            
            # 姿态分类并生成对应骨架
            pose_type = self._classify_pose(point_cloud)
            
            if pose_type == 'arm_up':
                self.joints = self._generate_arm_up_skeleton(center, height, width, depth)
            elif pose_type == 't_pose':
                self.joints = self._generate_t_pose_skeleton(center, height, width, depth)
            elif pose_type == 'wide':
                self.joints = self._generate_wide_skeleton(center, height, width, depth)
            else:
                self.joints = self._generate_standing_skeleton(center, height, width, depth)
        else:
            height = scale * 2
            head_size = height / 8.0
            shoulder_width = head_size * 2.0
            hip_width = head_size * 1.5
            body_depth = head_size * 1.2
            
            spine_pos = origin
            
            self.joints = {
                'head': [spine_pos[0] + body_depth * 0.3, spine_pos[1], spine_pos[2] + head_size * 4],
                'neck': [spine_pos[0] + body_depth * 0.3, spine_pos[1], spine_pos[2] + head_size * 3],
                'left_shoulder': [spine_pos[0] + body_depth * 0.3, spine_pos[1] - shoulder_width/2, spine_pos[2] + head_size * 3],
                'right_shoulder': [spine_pos[0] + body_depth * 0.3, spine_pos[1] + shoulder_width/2, spine_pos[2] + head_size * 3],
                'left_elbow': [spine_pos[0] + body_depth * 0.2, spine_pos[1] - shoulder_width*0.7, spine_pos[2] + head_size * 1.5],
                'right_elbow': [spine_pos[0] + body_depth * 0.2, spine_pos[1] + shoulder_width*0.7, spine_pos[2] + head_size * 1.5],
                'left_hand': [spine_pos[0] + body_depth * 0.1, spine_pos[1] - shoulder_width*1.0, spine_pos[2] - head_size * 0.5],
                'right_hand': [spine_pos[0] + body_depth * 0.1, spine_pos[1] + shoulder_width*1.0, spine_pos[2] - head_size * 0.5],
                'spine': spine_pos,
                'left_hip': [spine_pos[0] + body_depth * 0.2, spine_pos[1] - hip_width/2, spine_pos[2] - head_size * 2],
                'right_hip': [spine_pos[0] + body_depth * 0.2, spine_pos[1] + hip_width/2, spine_pos[2] - head_size * 2],
                'left_knee': [spine_pos[0] + body_depth * 0.1, spine_pos[1] - hip_width*0.6, spine_pos[2] - head_size * 4],
                'right_knee': [spine_pos[0] + body_depth * 0.1, spine_pos[1] + hip_width*0.6, spine_pos[2] - head_size * 4],
                'left_foot': [spine_pos[0], spine_pos[1] - hip_width*0.5, spine_pos[2] - head_size * 6],
                'right_foot': [spine_pos[0], spine_pos[1] + hip_width*0.5, spine_pos[2] - head_size * 6],
            }
        
        self.bones = list(SKELETON_BONES)
        
        self._save_original_state()
        self._calculate_bone_lengths()
    
    def load_skeleton(self, skeleton_data):
        self.joints = skeleton_data.get('joints', {})
        self.bones = skeleton_data.get('bones', [])
        
        if not self.bones:
            self.bones = list(SKELETON_BONES)
        
        self._save_original_state()
        self._calculate_bone_lengths()
    
    def _save_original_state(self):
        self.original_joints = copy.deepcopy(self.joints)
        self.original_bones = copy.deepcopy(self.bones)
    
    def has_original(self):
        return self.original_joints is not None
    
    def reset_to_original(self):
        if self.original_joints:
            self.joints = copy.deepcopy(self.original_joints)
            self.bones = copy.deepcopy(self.original_bones)
            self._calculate_bone_lengths()
    
    def _calculate_bone_lengths(self):
        self.bone_lengths = {}
        for bone in self.bones:
            if bone[0] in self.joints and bone[1] in self.joints:
                length = np.linalg.norm(
                    np.array(self.joints[bone[0]]) - np.array(self.joints[bone[1]])
                )
                # 将bone转换为元组作为字典键
                bone_key = tuple(bone)
                self.bone_lengths[bone_key] = length
    
    def update_joint_position(self, joint_name, position):
        if joint_name not in self.joints:
            return
        
        old_position = np.array(self.joints[joint_name])
        new_position = np.array(position)
        
        if self.lock_bone_length:
            delta = new_position - old_position
            
            for bone in self.bones:
                bone_key = tuple(bone)
                if bone[0] == joint_name and bone[1] in self.joints:
                    target_length = self.bone_lengths.get(bone_key, 0)
                    current_length = np.linalg.norm(
                        np.array(self.joints[bone[1]]) - new_position
                    )
                    if current_length > 0:
                        scale = target_length / current_length
                        self.joints[bone[1]] = (new_position + 
                            (np.array(self.joints[bone[1]]) - new_position) * scale).tolist()
                
                elif bone[1] == joint_name and bone[0] in self.joints:
                    target_length = self.bone_lengths.get(bone_key, 0)
                    current_length = np.linalg.norm(
                        new_position - np.array(self.joints[bone[0]])
                    )
                    if current_length > 0:
                        scale = target_length / current_length
                        self.joints[bone[0]] = (new_position + 
                            (np.array(self.joints[bone[0]]) - new_position) * scale).tolist()
        
        self.joints[joint_name] = position
        self._calculate_bone_lengths()
    
    def update_joints(self, joints_dict):
        for joint_name, position in joints_dict.items():
            if joint_name in self.joints:
                self.joints[joint_name] = position
        self._calculate_bone_lengths()
    
    def add_joint(self, joint_name, position, joint_type='standard'):
        if joint_name not in self.joints:
            self.joints[joint_name] = position
            self._calculate_bone_lengths()
    
    def remove_joint(self, joint_name):
        if joint_name in self.joints:
            del self.joints[joint_name]
            
            self.bones = [b for b in self.bones if joint_name not in b]
            self._calculate_bone_lengths()
    
    def add_bone(self, joint1, joint2):
        if joint1 in self.joints and joint2 in self.joints:
            bone = tuple(sorted([joint1, joint2]))
            if bone not in self.bones:
                self.bones.append(bone)
                self._calculate_bone_lengths()
    
    def remove_bone(self, joint1, joint2):
        bone = tuple(sorted([joint1, joint2]))
        if bone in self.bones:
            self.bones.remove(bone)
            self._calculate_bone_lengths()
    
    def get_joint(self, joint_name):
        return self.joints.get(joint_name)
    
    def get_joints(self):
        return self.joints.copy()
    
    def get_bones(self):
        return self.bones.copy()
    
    def get_joint_name_cn(self, joint_name):
        return self.joint_names_cn.get(joint_name, joint_name)
    
    def get_skeleton_data(self):
        return {
            'joints': self.joints.copy(),
            'bones': self.bones.copy(),
            'joint_names_cn': self.joint_names_cn
        }
    
    def get_state(self):
        return {
            'joints': copy.deepcopy(self.joints),
            'bones': copy.deepcopy(self.bones)
        }
    
    def restore_state(self, state):
        self.joints = state.get('joints', {})
        self.bones = state.get('bones', [])
        self._calculate_bone_lengths()
    
    def set_lock_bone_length(self, locked):
        self.lock_bone_length = locked
    
    def is_bone_length_locked(self):
        return self.lock_bone_length
    
    def get_connectable_joints(self, joint_name):
        connected = []
        for bone in self.bones:
            if bone[0] == joint_name:
                connected.append(bone[1])
            elif bone[1] == joint_name:
                connected.append(bone[0])
        return connected
    
    def get_connectable_bones(self, joint_name):
        connectable = []
        for bone in self.bones:
            if joint_name not in bone:
                other_joint = bone[0] if bone[1] == joint_name else bone[1]
                if other_joint in self.joints:
                    connectable.append(bone)
        return connectable
    
    def symmetric_z_unify(self, selected_joint=None):
        symmetric_pairs = [
            ('left_shoulder', 'right_shoulder'),
            ('left_elbow', 'right_elbow'),
            ('left_hand', 'right_hand'),
            ('left_hip', 'right_hip'),
            ('left_knee', 'right_knee'),
            ('left_foot', 'right_foot'),
        ]
        
        if selected_joint:
            # 检查选中的关节是否在对称对中
            for left_joint, right_joint in symmetric_pairs:
                if selected_joint == left_joint and right_joint in self.joints:
                    # 右关节向左关节对齐
                    target_z = self.joints[left_joint][2]
                    self.joints[right_joint][2] = target_z
                    break
                elif selected_joint == right_joint and left_joint in self.joints:
                    # 左关节向右关节对齐
                    target_z = self.joints[right_joint][2]
                    self.joints[left_joint][2] = target_z
                    break
        else:
            # 未选中节点时，保持原有逻辑：取平均值
            for left_joint, right_joint in symmetric_pairs:
                if left_joint in self.joints and right_joint in self.joints:
                    left_z = self.joints[left_joint][2]
                    right_z = self.joints[right_joint][2]
                    avg_z = (left_z + right_z) / 2
                    
                    self.joints[left_joint][2] = avg_z
                    self.joints[right_joint][2] = avg_z
        
        self._calculate_bone_lengths()
