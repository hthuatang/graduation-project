import numpy as np
import copy
from src.core.constants import SKELETON_JOINTS, SKELETON_BONES

class SkeletonModel:
    def __init__(self):
        self.joints = {}
        self.bones = []
        self.original_joints = None
        self.original_bones = None
        self.joint_names_cn = SKELETON_JOINTS
        self.bone_lengths = {}
        self.lock_bone_length = False
    
    def generate_default(self, origin, point_cloud=None, scale=None):
        if scale is None:
            scale = 100.0
            if point_cloud is not None:
                # 使用百分位数计算边界，避免离群点影响
                min_bounds = np.percentile(point_cloud, 5, axis=0)
                max_bounds = np.percentile(point_cloud, 95, axis=0)
                points_range = max_bounds - min_bounds
                scale = np.max(points_range) / 2
        
        height = scale * 2
        shoulder_width = scale * 0.5
        hip_width = scale * 0.4
        body_depth = scale * 0.3
        
        # 脊柱节点位置设为点云中心点
        spine_pos = origin
        
        self.joints = {
            'head': [spine_pos[0] + body_depth * 0.5, spine_pos[1], spine_pos[2] + height * 0.4],
            'neck': [spine_pos[0] + body_depth * 0.5, spine_pos[1], spine_pos[2] + height * 0.3],
            'left_shoulder': [spine_pos[0] + body_depth * 0.5, spine_pos[1] - shoulder_width, spine_pos[2] + height * 0.25],
            'right_shoulder': [spine_pos[0] + body_depth * 0.5, spine_pos[1] + shoulder_width, spine_pos[2] + height * 0.25],
            'left_elbow': [spine_pos[0] + body_depth * 0.5, spine_pos[1] - shoulder_width * 1.2, spine_pos[2] + height * 0.05],
            'right_elbow': [spine_pos[0] + body_depth * 0.5, spine_pos[1] + shoulder_width * 1.2, spine_pos[2] + height * 0.05],
            'left_hand': [spine_pos[0] + body_depth * 0.5, spine_pos[1] - shoulder_width * 1.4, spine_pos[2] - height * 0.15],
            'right_hand': [spine_pos[0] + body_depth * 0.5, spine_pos[1] + shoulder_width * 1.4, spine_pos[2] - height * 0.15],
            'spine': spine_pos,
            'left_hip': [spine_pos[0] + body_depth * 0.5, spine_pos[1] - hip_width, spine_pos[2] - height * 0.05],
            'right_hip': [spine_pos[0] + body_depth * 0.5, spine_pos[1] + hip_width, spine_pos[2] - height * 0.05],
            'left_knee': [spine_pos[0] + body_depth * 0.5, spine_pos[1] - hip_width * 0.9, spine_pos[2] - height * 0.3],
            'right_knee': [spine_pos[0] + body_depth * 0.5, spine_pos[1] + hip_width * 0.9, spine_pos[2] - height * 0.3],
            'left_foot': [spine_pos[0] + body_depth * 0.5, spine_pos[1] - hip_width * 0.8, spine_pos[2] - height * 0.5],
            'right_foot': [spine_pos[0] + body_depth * 0.5, spine_pos[1] + hip_width * 0.8, spine_pos[2] - height * 0.5],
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
