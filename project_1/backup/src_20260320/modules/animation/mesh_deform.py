import numpy as np

class MeshDeform:
    def __init__(self):
        self.mesh_vertices = None
        self.mesh_faces = None
        self.rest_pose_skeleton = None
        self.current_skeleton = None
        
    def set_mesh(self, vertices, faces):
        self.mesh_vertices = np.array(vertices) if vertices is not None else None
        self.mesh_faces = np.array(faces) if faces is not None else None
    
    def set_skeleton(self, skeleton_data):
        self.current_skeleton = skeleton_data
        
        if self.rest_pose_skeleton is None:
            self.rest_pose_skeleton = self._copy_skeleton(skeleton_data)
    
    def _copy_skeleton(self, skeleton_data):
        return {
            'joints': {k: v[:] for k, v in skeleton_data.get('joints', {}).items()},
            'bones': skeleton_data.get('bones', [])[:],
            'joint_names_cn': skeleton_data.get('joint_names_cn', {}).copy()
        }
    
    def compute_skinning_weights(self, joints, vertex_threshold=50.0):
        if self.mesh_vertices is None or joints is None:
            return None
        
        num_vertices = len(self.mesh_vertices)
        num_joints = len(joints)
        
        weights = np.zeros((num_vertices, min(num_joints, 4)))
        joint_indices = np.zeros((num_vertices, min(num_joints, 4)), dtype=np.int32)
        
        for i, (joint_name, joint_pos) in enumerate(joints.items()):
            if i >= 4:
                break
            
            distances = np.linalg.norm(
                self.mesh_vertices - np.array(joint_pos),
                axis=1
            )
            
            joint_indices[distances < vertex_threshold, i] = 1
            weights[distances < vertex_threshold, i] = np.maximum(
                0,
                1 - distances[distances < vertex_threshold] / vertex_threshold
            )
        
        weight_sums = weights.sum(axis=1, keepdims=True)
        weight_sums[weight_sums == 0] = 1
        weights = weights / weight_sums
        
        return {
            'weights': weights,
            'joint_indices': joint_indices
        }
    
    def apply_linear_blend_skinning(self, skeleton_data, skinning_weights):
        if (self.mesh_vertices is None or 
            skeleton_data is None or 
            skinning_weights is None or
            self.rest_pose_skeleton is None):
            return self.mesh_vertices
        
        deformed_vertices = np.zeros_like(self.mesh_vertices)
        
        joints = skeleton_data.get('joints', {})
        rest_joints = self.rest_pose_skeleton.get('joints', {})
        
        weights = skinning_weights['weights']
        joint_indices = skinning_weights['joint_indices']
        
        for v_idx in range(len(self.mesh_vertices)):
            vertex = self.mesh_vertices[v_idx]
            final_pos = np.zeros(3)
            
            for j_idx in range(weights.shape[1]):
                if joint_indices[v_idx, j_idx] == 0 and weights[v_idx, j_idx] == 0:
                    continue
                
                joint_name = list(joints.keys())[j_idx]
                
                if joint_name not in joints or joint_name not in rest_joints:
                    continue
                
                rest_pos = np.array(rest_joints[joint_name])
                current_pos = np.array(joints[joint_name])
                
                transform = self._compute_rigid_transform(rest_pos, current_pos)
                
                local_vertex = vertex - rest_pos
                transformed = np.dot(transform[:3, :3], local_vertex) + transform[:3, 3]
                
                final_pos += transformed * weights[v_idx, j_idx]
            
            deformed_vertices[v_idx] = final_pos
        
        return deformed_vertices
    
    def _compute_rigid_transform(self, src_pos, dst_pos):
        transform = np.eye(4)
        
        translation = dst_pos - src_pos
        transform[:3, 3] = translation
        
        return transform
    
    def deform_mesh(self, skeleton_data):
        if self.mesh_vertices is None:
            return None
        
        if skeleton_data is None:
            return self.mesh_vertices
        
        joints = skeleton_data.get('joints', {})
        
        skinning_weights = self.compute_skinning_weights(joints)
        
        if skinning_weights is None:
            return self.mesh_vertices
        
        deformed = self.apply_linear_blend_skinning(skeleton_data, skinning_weights)
        
        return deformed
    
    def get_deformed_mesh(self):
        return {
            'vertices': self.mesh_vertices,
            'faces': self.mesh_faces
        }
    
    def reset_to_rest_pose(self):
        if self.rest_pose_skeleton:
            self.current_skeleton = self._copy_skeleton(self.rest_pose_skeleton)
            return self.deform_mesh(self.current_skeleton)
        return self.mesh_vertices
    
    def compute_bounding_box(self):
        if self.mesh_vertices is None:
            return None
        
        min_coords = self.mesh_vertices.min(axis=0)
        max_coords = self.mesh_vertices.max(axis=0)
        
        return {
            'min': min_coords,
            'max': max_coords,
            'center': (min_coords + max_coords) / 2,
            'size': max_coords - min_coords
        }
    
    def center_mesh(self):
        if self.mesh_vertices is None:
            return
        
        bbox = self.compute_bounding_box()
        center = bbox['center']
        
        self.mesh_vertices = self.mesh_vertices - center
        
        if self.rest_pose_skeleton:
            for joint_name in self.rest_pose_skeleton['joints']:
                self.rest_pose_skeleton['joints'][joint_name] = [
                    c - center_i for c, center_i in 
                    zip(self.rest_pose_skeleton['joints'][joint_name], center)
                ]
        
        if self.current_skeleton:
            for joint_name in self.current_skeleton['joints']:
                self.current_skeleton['joints'][joint_name] = [
                    c - center_i for c, center_i in 
                    zip(self.current_skeleton['joints'][joint_name], center)
                ]
    
    def scale_mesh(self, scale_factor):
        if self.mesh_vertices is not None:
            self.mesh_vertices = self.mesh_vertices * scale_factor
        
        if self.rest_pose_skeleton:
            for joint_name in self.rest_pose_skeleton['joints']:
                self.rest_pose_skeleton['joints'][joint_name] = [
                    c * scale_factor for c in self.rest_pose_skeleton['joints'][joint_name]
                ]
        
        if self.current_skeleton:
            for joint_name in self.current_skeleton['joints']:
                self.current_skeleton['joints'][joint_name] = [
                    c * scale_factor for c in self.current_skeleton['joints'][joint_name]
                ]
    
    def export_mesh(self, file_path, format='obj'):
        if self.mesh_vertices is None:
            return False
        
        if format == 'obj':
            return self._export_obj(file_path)
        
        return False
    
    def _export_obj(self, file_path):
        try:
            with open(file_path, 'w') as f:
                for vertex in self.mesh_vertices:
                    f.write(f"v {vertex[0]} {vertex[1]} {vertex[2]}\n")
                
                if self.mesh_faces is not None:
                    for face in self.mesh_faces:
                        f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")
            
            return True
        except Exception as e:
            print(f"导出OBJ失败: {e}")
            return False
