import numpy as np

class PointCloudDownsampling:
    def __init__(self):
        self.history = []
        self.max_history = 10
    
    def apply(self, points, voxel_size=0.01):
        if points is None or len(points) == 0:
            return points
        
        original_points = points.copy()
        
        try:
            import open3d as o3d
            
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            
            downsampled_pcd = pcd.voxel_down_sample(voxel_size)
            
            downsampled_points = np.asarray(downsampled_pcd.points)
            
            self._add_to_history(original_points)
            
            return downsampled_points
            
        except ImportError:
            return self._voxel_grid_downsample(points, voxel_size)
    
    def _voxel_grid_downsample(self, points, voxel_size):
        if voxel_size <= 0:
            return points
        
        min_coords = points.min(axis=0)
        voxel_indices = ((points - min_coords) / voxel_size).astype(np.int32)
        
        unique_voxels = {}
        for i, voxel in enumerate(voxel_indices):
            key = tuple(voxel)
            if key not in unique_voxels:
                unique_voxels[key] = points[i]
        
        downsampled = np.array(list(unique_voxels.values()))
        
        return downsampled
    
    def get_voxel_centers(self, points, voxel_size=0.01):
        min_coords = points.min(axis=0)
        voxel_indices = ((points - min_coords) / voxel_size).astype(np.int32)
        
        centers = {}
        for i, voxel in enumerate(voxel_indices):
            key = tuple(voxel)
            if key not in centers:
                centers[key] = []
            centers[key].append(points[i])
        
        center_points = []
        for voxel_key, voxel_points in centers.items():
            center = np.mean(voxel_points, axis=0)
            center_points.append(center)
        
        return np.array(center_points)
    
    def _add_to_history(self, points):
        self.history.append(points.copy())
        if len(self.history) > self.max_history:
            self.history.pop(0)
    
    def undo(self):
        if self.history:
            return self.history.pop()
        return None
    
    def clear_history(self):
        self.history.clear()
