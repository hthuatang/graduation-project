# 常量定义
import os

PROJECT_NAME = "人体点云姿态标注工具"
PROJECT_VERSION = "1.0.0"

# 骨骼关节点定义（人体标准骨架）
SKELETON_JOINTS = {
    'head': '头部',
    'neck': '颈部',
    'left_shoulder': '左肩',
    'right_shoulder': '右肩',
    'left_elbow': '左肘',
    'right_elbow': '右肘',
    'left_hand': '左手',
    'right_hand': '右手',
    'spine': '脊椎',
    'left_hip': '左髋',
    'right_hip': '右髋',
    'left_knee': '左膝',
    'right_knee': '右膝',
    'left_foot': '左脚',
    'right_foot': '右脚',
}

# 骨骼连接关系
SKELETON_BONES = [
    ('head', 'neck'),
    ('neck', 'left_shoulder'),
    ('neck', 'right_shoulder'),
    ('neck', 'spine'),
    ('left_shoulder', 'left_elbow'),
    ('left_elbow', 'left_hand'),
    ('right_shoulder', 'right_elbow'),
    ('right_elbow', 'right_hand'),
    ('spine', 'left_hip'),
    ('spine', 'right_hip'),
    ('left_hip', 'left_knee'),
    ('left_knee', 'left_foot'),
    ('right_hip', 'right_knee'),
    ('right_knee', 'right_foot'),
]

# 支持的文件格式
SUPPORTED_POINT_CLOUD_FORMATS = ['.obj', '.txt']
SUPPORTED_SKELETON_FORMATS = ['.json']
SUPPORTED_EXPORT_FORMATS = ['json', 'xml', 'ply']

# 默认点云颜色
DEFAULT_POINT_COLOR = [0.7, 0.7, 0.7]
DEFAULT_SKELETON_COLOR = [1.0, 0.0, 0.0]
DEFAULT_JOINT_COLOR = [0.0, 1.0, 0.0]
SELECTED_JOINT_COLOR = [0.0, 1.0, 0.0]

# 性能参数
MAX_POINTS_DISPLAY = 100000
UNDO_STACK_SIZE = 10

# 视图配置
VIEW_DISTANCE = 500
NEAR_CLIP = 1
FAR_CLIP = 2000
