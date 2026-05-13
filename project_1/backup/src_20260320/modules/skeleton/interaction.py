from PyQt5.QtCore import pyqtSignal, QObject

class InteractionHandler(QObject):
    joint_selected = pyqtSignal(str)
    joint_moved = pyqtSignal(str, list)
    bone_selected = pyqtSignal(tuple)
    skeleton_changed = pyqtSignal(dict)
    view_changed = pyqtSignal(str)
    
    def __init__(self, skeleton_editor, viewer_3d):
        super().__init__()
        self.skeleton_editor = skeleton_editor
        self.viewer_3d = viewer_3d
        
        self.mouse_mode = 'select'
        self.is_dragging = False
        self.last_mouse_pos = None
        
        self._setup_keybindings()
    
    def _setup_keybindings(self):
        self.key_actions = {
            'w': lambda: self._move_selected('y', 1.0),
            's': lambda: self._move_selected('y', -1.0),
            'a': lambda: self._move_selected('x', -1.0),
            'd': lambda: self._move_selected('x', 1.0),
            'q': lambda: self._move_selected('z', -1.0),
            'e': lambda: self._move_selected('z', 1.0),
            'escape': self._deselect,
            'delete': self._delete_selected,
            'r': self._reset_view,
            'f': self._focus_selected,
        }
    
    def set_mouse_mode(self, mode):
        self.mouse_mode = mode
    
    def handle_mouse_press(self, event, ray_origin, ray_direction):
        if event.button() == 1:
            hit_joint = self._raycast_joints(ray_origin, ray_direction)
            if hit_joint:
                self.skeleton_editor.select_joint(hit_joint)
                self.joint_selected.emit(hit_joint)
                self.is_dragging = True
                return True
        return False
    
    def handle_mouse_release(self, event):
        if self.is_dragging and self.skeleton_editor.get_selected_joint():
            self.skeleton_changed.emit(self.skeleton_editor.skeleton_model.get_skeleton_data())
        self.is_dragging = False
    
    def handle_mouse_move(self, event, ray_origin, ray_direction):
        if self.is_dragging and self.skeleton_editor.get_selected_joint():
            hit_point = self._get_ground_intersection(ray_origin, ray_direction)
            if hit_point is not None:
                joint_name = self.skeleton_editor.get_selected_joint()
                self.skeleton_editor.move_joint(joint_name, hit_point)
                self.joint_moved.emit(joint_name, hit_point)
    
    def handle_key_press(self, event):
        key = event.text().lower()
        
        if key in self.key_actions:
            self.key_actions[key]()
            return True
        
        modifiers = event.modifiers()
        if modifiers & 0x01000000:
            step = 10.0 if modifiers & 0x02000000 else 1.0
            if key == 'w':
                self._move_selected('y', step)
            elif key == 's':
                self._move_selected('y', -step)
            elif key == 'a':
                self._move_selected('x', -step)
            elif key == 'd':
                self._move_selected('x', step)
        
        return False
    
    def _move_selected(self, axis, delta):
        if self.skeleton_editor.fine_tune_selected(axis, delta):
            self.skeleton_changed.emit(self.skeleton_editor.skeleton_model.get_skeleton_data())
    
    def _deselect(self):
        self.skeleton_editor.deselect_joint()
    
    def _delete_selected(self):
        selected = self.skeleton_editor.get_selected_joint()
        if selected:
            self.skeleton_editor.skeleton_model.remove_joint(selected)
            self.skeleton_editor.deselect_joint()
            self.skeleton_changed.emit(self.skeleton_editor.skeleton_model.get_skeleton_data())
    
    def _reset_view(self):
        self.viewer_3d.reset_camera()
    
    def _focus_selected(self):
        joint = self.skeleton_editor.get_selected_joint()
        if joint:
            pos = self.skeleton_editor.get_joint_position(joint)
            self.viewer_3d.focus_on_position(pos)
    
    def _raycast_joints(self, ray_origin, ray_direction):
        joints = self.skeleton_editor.skeleton_model.get_joints()
        
        closest_joint = None
        min_dist = float('inf')
        
        for joint_name, joint_pos in joints.items():
            dist = self._point_to_ray_distance(joint_pos, ray_origin, ray_direction)
            if dist < 5.0 and dist < min_dist:
                min_dist = dist
                closest_joint = joint_name
        
        return closest_joint
    
    def _point_to_ray_distance(self, point, ray_origin, ray_direction):
        point = self._to_numpy_array(point)
        ray_origin = self._to_numpy_array(ray_origin)
        ray_direction = self._to_numpy_array(ray_direction)
        
        diff = point - ray_origin
        t = max(0, np.dot(diff, ray_direction))
        closest = ray_origin + t * ray_direction
        
        return np.linalg.norm(point - closest)
    
    def _to_numpy_array(self, lst):
        import numpy as np
        return np.array(lst) if not isinstance(lst, np.ndarray) else lst
    
    def _get_ground_intersection(self, ray_origin, ray_direction):
        import numpy as np
        ray_origin = np.array(ray_origin)
        ray_direction = np.array(ray_direction)
        
        if abs(ray_direction[1]) < 1e-6:
            return None
        
        t = -ray_origin[1] / ray_direction[1]
        if t < 0:
            return None
        
        intersection = ray_origin + t * ray_direction
        return intersection.tolist()
    
    def get_joint_hover_info(self, ray_origin, ray_direction):
        hit_joint = self._raycast_joints(ray_origin, ray_direction)
        if hit_joint:
            return self.skeleton_editor.get_joint_info(hit_joint)
        return None
    
    def get_shortcut_help(self):
        return {
            'W/A/S/D': '上下左右移动选中的关节点',
            'Q/E': '前后移动选中的关节点',
            'Shift+W/A/S/D/Q/E': '更大步长移动',
            'Escape': '取消选择',
            'Delete': '删除选中的关节点',
            'R': '重置视图',
            'F': '聚焦到选中的关节点',
        }
