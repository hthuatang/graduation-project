import numpy as np
import os

class FileLoader:
    def __init__(self):
        self.supported_formats = ['.obj', '.txt', '.json']
    
    def load_point_cloud(self, file_path):
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.obj':
            return self._load_obj(file_path)
        elif ext == '.txt':
            return self._load_txt(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")
    
    def _load_obj(self, file_path):
        vertices = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.startswith('v '):
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        try:
                            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                            vertices.append([x, y, z])
                        except ValueError:
                            continue
        
        if not vertices:
            raise ValueError(f"OBJ文件中未找到顶点数据: {file_path}")
        
        return np.array(vertices, dtype=np.float64)
    
    def _load_txt(self, file_path):
        points = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                parts = line.replace(',', ' ').split()
                if len(parts) >= 3:
                    try:
                        x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                        points.append([x, y, z])
                    except ValueError:
                        continue
        
        if not points:
            raise ValueError(f"TXT文件中未找到点云数据: {file_path}")
        
        return np.array(points, dtype=np.float64)
    
    def load_skeleton(self, file_path):
        import json
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        joints = data.get('joints', {})
        bones = data.get('bones', [])
        
        return {
            'joints': joints,
            'bones': bones,
            'file': file_path
        }
    
    def load_skeleton_from_obj(self, file_path):
        """从OBJ文件加载骨架数据"""
        import re
        
        vertices = []
        lines = []
        vertex_indices = {}
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                
                # 解析顶点
                if line.startswith('v '):
                    parts = line.split()
                    if len(parts) >= 4:
                        try:
                            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                            vertices.append([x, y, z])
                        except ValueError:
                            continue
                
                # 解析骨骼线
                elif line.startswith('l '):
                    parts = line.split()
                    if len(parts) >= 3:
                        try:
                            start_idx = int(parts[1]) - 1  # OBJ索引从1开始
                            end_idx = int(parts[2]) - 1
                            lines.append((start_idx, end_idx))
                        except ValueError:
                            continue
        
        # 生成关节名称
        joint_names = [
            'head', 'neck', 'left_shoulder', 'right_shoulder',
            'left_elbow', 'right_elbow', 'left_hand', 'right_hand',
            'spine', 'left_hip', 'right_hip', 'left_knee', 'right_knee',
            'left_foot', 'right_foot'
        ]
        
        # 创建关节数据
        joints = {}
        for i, vertex in enumerate(vertices):
            if i < len(joint_names):
                joints[joint_names[i]] = vertex
            else:
                joints[f'joint_{i}'] = vertex
        
        # 创建骨骼数据
        bones = []
        for start_idx, end_idx in lines:
            if start_idx < len(joint_names) and end_idx < len(joint_names):
                bones.append([joint_names[start_idx], joint_names[end_idx]])
            else:
                # 使用通用名称
                start_name = f'joint_{start_idx}' if start_idx >= len(joint_names) else joint_names[start_idx]
                end_name = f'joint_{end_idx}' if end_idx >= len(joint_names) else joint_names[end_idx]
                bones.append([start_name, end_name])
        
        return {
            'joints': joints,
            'bones': bones,
            'file': file_path
        }
    
    def load_ply(self, file_path):
        vertices = []
        in_vertex_section = False
        
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line.startswith('end_header'):
                    in_vertex_section = False
                elif in_vertex_section:
                    parts = line.split()
                    if len(parts) >= 3:
                        try:
                            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                            vertices.append([x, y, z])
                        except ValueError:
                            continue
                elif line.startswith('vertex'):
                    in_vertex_section = True
        
        return np.array(vertices, dtype=np.float64)
    
    def validate_file(self, file_path):
        if not os.path.exists(file_path):
            return False, "文件不存在"
        
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self.supported_formats:
            return False, f"不支持的文件格式: {ext}"
        
        try:
            if ext in ['.obj', '.txt']:
                self.load_point_cloud(file_path)
            elif ext == '.json':
                self.load_skeleton(file_path)
        except Exception as e:
            return False, f"文件解析错误: {str(e)}"
        
        return True, "文件有效"
