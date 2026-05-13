import numpy as np
import os

def compute_point_cloud_bounds(points):
    if points is None or len(points) == 0:
        return None
    
    min_coords = points.min(axis=0)
    max_coords = points.max(axis=0)
    
    return {
        'min': min_coords,
        'max': max_coords,
        'center': (min_coords + max_coords) / 2,
        'size': max_coords - min_coords
    }

def center_point_cloud(points):
    if points is None or len(points) == 0:
        return points
    
    center = points.mean(axis=0)
    return points - center

def normalize_point_cloud(points, target_size=100.0):
    if points is None or len(points) == 0:
        return points
    
    bounds = compute_point_cloud_bounds(points)
    current_size = np.max(bounds['size'])
    
    if current_size > 0:
        scale = target_size / current_size
        centered = center_point_cloud(points)
        return centered * scale
    
    return points

def compute_point_distances(points, reference_point=None):
    if points is None or len(points) == 0:
        return np.array([])
    
    if reference_point is None:
        reference_point = points.mean(axis=0)
    
    distances = np.linalg.norm(points - np.array(reference_point), axis=1)
    return distances

def find_outliers(points, method='statistical', **params):
    if points is None or len(points) == 0:
        return np.array([])
    
    if method == 'statistical':
        return _find_statistical_outliers(points, **params)
    elif method == 'radius':
        return _find_radius_outliers(points, **params)
    
    return np.array([])

def _find_statistical_outliers(points, knn=20, std_ratio=2.0):
    outliers = []
    
    for i in range(len(points)):
        distances = np.linalg.norm(points - points[i], axis=1)
        sorted_distances = np.sort(distances)[:knn]
        
        mean_dist = np.mean(sorted_distances)
        std_dist = np.std(sorted_distances)
        
        threshold = mean_dist + std_ratio * std_dist
        
        if distances[i] > threshold:
            outliers.append(i)
    
    return np.array(outliers)

def _find_radius_outliers(points, radius, min_neighbors):
    outliers = []
    
    for i in range(len(points)):
        distances = np.linalg.norm(points - points[i], axis=1)
        neighbors = np.sum(distances < radius) - 1
        
        if neighbors < min_neighbors:
            outliers.append(i)
    
    return np.array(outliers)

def compute_normals(points, k=10):
    if points is None or len(points) == 0:
        return None
    
    normals = []
    
    for i in range(len(points)):
        distances = np.linalg.norm(points - points[i], axis=1)
        nearest_indices = np.argsort(distances)[:k+1]
        nearest_points = points[nearest_indices[1:]]
        
        centered = nearest_points - nearest_points.mean(axis=0)
        
        U, S, Vt = np.linalg.svd(centered)
        normal = Vt[-1]
        
        normals.append(normal)
    
    return np.array(normals)

def downsample_voxel(points, voxel_size):
    if points is None or len(points) == 0 or voxel_size <= 0:
        return points
    
    min_coords = points.min(axis=0)
    voxel_indices = ((points - min_coords) / voxel_size).astype(np.int32)
    
    unique_voxels = {}
    for i, voxel in enumerate(voxel_indices):
        key = tuple(voxel)
        if key not in unique_voxels:
            unique_voxels[key] = points[i]
    
    return np.array(list(unique_voxels.values()))

def downsample_random(points, target_count):
    if points is None or len(points) == 0:
        return points
    
    current_count = len(points)
    
    if target_count >= current_count:
        return points
    
    indices = np.random.choice(current_count, target_count, replace=False)
    return points[indices]

def merge_point_clouds(pc1, pc2):
    if pc1 is None or len(pc1) == 0:
        return pc2
    if pc2 is None or len(pc2) == 0:
        return pc1
    
    return np.vstack([pc1, pc2])

def split_point_cloud(points, ratios=[0.7, 0.3]):
    if points is None or len(points) == 0:
        return None, None
    
    n = len(points)
    split_idx = int(n * ratios[0])
    
    indices = np.random.permutation(n)
    return points[indices[:split_idx]], points[indices[split_idx:]]

def sample_points_by_density(points, bins=20):
    if points is None or len(points) == 0:
        return points
    
    bounds = compute_point_cloud_bounds(points)
    ranges = bounds['max'] - bounds['min']
    
    hist, edges = np.histogramdd(points, bins=bins)
    
    sampled = []
    flat_indices = np.argsort(hist.flatten())[::-1]
    
    target_samples = len(points) // 2
    
    for idx in flat_indices:
        if len(sampled) >= target_samples:
            break
        
        multi_idx = np.unravel_index(idx, hist.shape)
        bin_min = [edges[d][multi_idx[d]] for d in range(3)]
        bin_max = [edges[d][multi_idx[d] + 1] for d in range(3)]
        
        mask = np.ones(len(points), dtype=bool)
        for d in range(3):
            mask &= (points[:, d] >= bin_min[d]) & (points[:, d] < bin_max[d])
        
        bin_points = points[mask]
        if len(bin_points) > 0:
            sampled.append(bin_points[0])
    
    return np.array(sampled) if sampled else points
