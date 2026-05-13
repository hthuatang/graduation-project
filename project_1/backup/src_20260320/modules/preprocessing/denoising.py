import numpy as np

class PointCloudDenoising:
    def __init__(self):
        self.history = []
        self.max_history = 10
    
    def apply(self, points, knn=20, std_ratio=2.0):
        if points is None or len(points) == 0:
            return points
        
        original_points = points.copy()
        
        try:
            import open3d as o3d
            
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points)
            
            cl, ind = pcd.remove_statistical_outlier(
                nb_neighbors=knn,
                std_ratio=std_ratio
            )
            
            filtered_points = np.asarray(pcd.points)[ind]
            
            self._add_to_history(original_points)
            
            return filtered_points
            
        except ImportError:
            return self._statistical_filter(points, knn, std_ratio)
    
    def _statistical_filter(self, points, knn=20, std_ratio=2.0):
        if len(points) < knn:
            return points
        
        filtered = []
        
        for i in range(len(points)):
            distances = np.linalg.norm(points - points[i], axis=1)
            sorted_distances = np.sort(distances)[:knn]
            
            mean_dist = np.mean(sorted_distances)
            std_dist = np.std(sorted_distances)
            
            threshold = mean_dist + std_ratio * std_dist
            
            if distances[i] <= threshold:
                filtered.append(points[i])
        
        return np.array(filtered) if filtered else points
    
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
