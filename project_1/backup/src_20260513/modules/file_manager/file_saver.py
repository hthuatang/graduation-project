import json
import xml.etree.ElementTree as ET
import numpy as np
import os

class FileSaver:
    def __init__(self):
        pass
    
    def save(self, annotation, file_path):
        ext = os.path.splitext(file_path)[1].lower()
        
        if ext == '.json':
            self._save_json(annotation, file_path)
        elif ext == '.xml':
            self._save_xml(annotation, file_path)
        else:
            raise ValueError(f"不支持的保存格式: {ext}")
    
    def _save_json(self, annotation, file_path):
        data = {
            'joints': annotation.get('joints', {}),
            'bones': annotation.get('bones', []),
        }
        
        if 'point_cloud' in annotation and annotation['point_cloud'] is not None:
            pc = annotation['point_cloud']
            if isinstance(pc, np.ndarray):
                data['point_cloud'] = pc.tolist()
            else:
                data['point_cloud'] = pc
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def _save_xml(self, annotation, file_path):
        root = ET.Element('annotation')
        
        joints_elem = ET.SubElement(root, 'joints')
        for joint_name, position in annotation.get('joints', {}).items():
            joint_elem = ET.SubElement(joints_elem, 'joint', name=joint_name)
            joint_elem.set('x', str(position[0]))
            joint_elem.set('y', str(position[1]))
            joint_elem.set('z', str(position[2]))
        
        bones_elem = ET.SubElement(root, 'bones')
        for bone in annotation.get('bones', []):
            if isinstance(bone, (list, tuple)) and len(bone) == 2:
                bone_elem = ET.SubElement(bones_elem, 'bone')
                bone_elem.set('from', str(bone[0]))
                bone_elem.set('to', str(bone[1]))
        
        tree = ET.ElementTree(root)
        tree.write(file_path, encoding='utf-8', xml_declaration=True)
    
    def export(self, annotation, file_path, file_type):
        ext = os.path.splitext(file_path)[1].lower()
        
        if 'json' in file_type.lower() or ext == '.json':
            self._save_json(annotation, file_path)
        elif 'xml' in file_type.lower() or ext == '.xml':
            self._save_xml(annotation, file_path)
        elif 'ply' in file_type.lower() or ext == '.ply':
            self._save_ply(annotation, file_path)
        elif 'obj' in file_type.lower() or ext == '.obj':
            self._save_obj(annotation, file_path)
        else:
            raise ValueError(f"不支持的导出格式: {file_type}")
    
    def _save_ply(self, annotation, file_path):
        joints = annotation.get('joints', {})
        
        with open(file_path, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(joints)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
            f.write("end_header\n")
            
            for joint_name, position in joints.items():
                f.write(f"{position[0]} {position[1]} {position[2]} 0 255 0\n")
    
    def _save_obj(self, annotation, file_path):
        joints = annotation.get('joints', {})
        bones = annotation.get('bones', [])
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write("# 骨架模型 - OBJ格式\n")
            f.write(f"# 关节点数量: {len(joints)}\n")
            f.write(f"# 骨骼数量: {len(bones)}\n\n")
            
            joint_list = list(joints.items())
            joint_name_to_index = {name: i + 1 for i, (name, pos) in enumerate(joint_list)}
            
            f.write("# 关节点\n")
            for joint_name, position in joint_list:
                f.write(f"v {position[0]:.6f} {position[1]:.6f} {position[2]:.6f}\n")
            
            f.write("\n# 骨骼线\n")
            for bone in bones:
                if len(bone) >= 2:
                    start_name = bone[0]
                    end_name = bone[1]
                    if start_name in joint_name_to_index and end_name in joint_name_to_index:
                        start_idx = joint_name_to_index[start_name]
                        end_idx = joint_name_to_index[end_name]
                        f.write(f"l {start_idx} {end_idx}\n")
