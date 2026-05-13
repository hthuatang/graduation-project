import numpy as np
from src.core.constants import SKELETON_BONES

class SkeletonEditor:
    def __init__(self, skeleton_model, viewer_3d):
        self.skeleton_model = skeleton_model
        self.viewer_3d = viewer_3d
        self.selected_joint = None
        self.selected_bone = None
    
    def select_joint(self, joint_name):
        if joint_name in self.skeleton_model.get_joints():
            self.selected_joint = joint_name
            self.selected_bone = None
            self.viewer_3d.highlight_joint(joint_name)
            return True
        return False
    
    def deselect_joint(self):
        self.selected_joint = None
        self.viewer_3d.clear_highlight()
    
    def move_joint(self, joint_name, new_position):
        if joint_name in self.skeleton_model.get_joints():
            self.skeleton_model.update_joint_position(joint_name, new_position)
            return True
        return False
    
    def move_selected_joint(self, delta):
        if self.selected_joint:
            current_pos = np.array(self.skeleton_model.get_joint(self.selected_joint))
            new_pos = current_pos + np.array(delta)
            self.skeleton_model.update_joint_position(self.selected_joint, new_pos.tolist())
            return True
        return False
    
    def fine_tune_selected(self, axis, delta):
        if not self.selected_joint:
            return False
        
        current_pos = self.skeleton_model.get_joint(self.selected_joint)
        new_pos = current_pos.copy()
        
        axis_map = {'x': 0, 'y': 1, 'z': 2}
        if axis in axis_map:
            new_pos[axis_map[axis]] += delta
        
        self.skeleton_model.update_joint_position(self.selected_joint, new_pos)
        return True
    
    def adjust_selected_z(self, delta):
        if self.selected_joint:
            return self.fine_tune_selected('z', delta)
        return False
    
    def lock_selected_bone_length(self):
        self.skeleton_model.set_lock_bone_length(True)
    
    def unlock_selected_bone_length(self):
        self.skeleton_model.set_lock_bone_length(False)
    
    def add_bone_connection(self, joint1, joint2):
        self.skeleton_model.add_bone(joint1, joint2)
    
    def remove_bone_connection(self, joint1, joint2):
        self.skeleton_model.remove_bone(joint1, joint2)
    
    def get_selected_joint(self):
        return self.selected_joint
    
    def get_selected_bone(self):
        return self.selected_bone
    
    def get_connectable_joints(self):
        if self.selected_joint:
            return self.skeleton_model.get_connectable_joints(self.selected_joint)
        return []
    
    def get_joint_position(self, joint_name):
        return self.skeleton_model.get_joint(joint_name)
    
    def highlight_connectable(self):
        if self.selected_joint:
            connectable = self.skeleton_model.get_connectable_joints(self.selected_joint)
            self.viewer_3d.highlight_connectable_joints(connectable)
    
    def clear_connectable_highlight(self):
        self.viewer_3d.clear_connectable_highlight()
    
    def validate_bone_connection(self, joint1, joint2):
        joints = self.skeleton_model.get_joints()
        return joint1 in joints and joint2 in joints
    
    def get_joint_info(self, joint_name):
        position = self.skeleton_model.get_joint(joint_name)
        name_cn = self.skeleton_model.get_joint_name_cn(joint_name)
        connected = self.skeleton_model.get_connectable_joints(joint_name)
        
        return {
            'name': joint_name,
            'name_cn': name_cn,
            'position': position,
            'connected_joints': connected
        }
    
    def auto_align_symmetric(self):
        self.skeleton_model.symmetric_z_unify()
    
    def reset_to_default(self):
        if self.skeleton_model.has_original():
            self.skeleton_model.reset_to_original()
    
    def get_all_joints(self):
        return list(self.skeleton_model.get_joints().keys())
    
    def find_closest_joint(self, position, threshold=10.0):
        joints = self.skeleton_model.get_joints()
        closest = None
        min_dist = threshold
        
        for joint_name, joint_pos in joints.items():
            dist = np.linalg.norm(np.array(joint_pos) - np.array(position))
            if dist < min_dist:
                min_dist = dist
                closest = joint_name
        
        return closest
    
    def find_joints_in_radius(self, position, radius):
        joints = self.skeleton_model.get_joints()
        found = []
        
        for joint_name, joint_pos in joints.items():
            dist = np.linalg.norm(np.array(joint_pos) - np.array(position))
            if dist <= radius:
                found.append({
                    'name': joint_name,
                    'position': joint_pos,
                    'distance': dist
                })
        
        return sorted(found, key=lambda x: x['distance'])
