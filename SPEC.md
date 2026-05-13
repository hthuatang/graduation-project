# 面向人体点云的三维姿态标注工具

## 项目结构

```
project_1/
├── src/
│   ├── main.py                 # 主程序入口
│   ├── core/                   # 核心模块
│   │   ├── __init__.py
│   │   ├── app.py              # 主应用程序类
│   │   ├── main_window.py      # 主窗口（集成辅助标注功能）
│   │   └── constants.py        # 常量定义
│   ├── modules/                # 功能模块
│   │   ├── __init__.py
│   │   ├── file_manager/       # 文件载入与保存模块
│   │   │   ├── __init__.py
│   │   │   ├── file_loader.py  # 点云与骨架文件加载
│   │   │   ├── file_saver.py   # 骨架文件导出
│   │   │   └── data_manager.py # 数据管理
│   │   ├── preprocessing/      # 点云预处理模块
│   │   │   ├── __init__.py
│   │   │   ├── denoising.py    # 统计滤波去噪
│   │   │   ├── downsampling.py # 体素网格降采样
│   │   │   └── operation_manager.py  # 操作撤销管理
│   │   ├── skeleton/           # 骨架编辑与控制模块
│   │   │   ├── __init__.py
│   │   │   ├── skeleton_model.py    # 骨架模型（含姿态分类与模板匹配）
│   │   │   ├── skeleton_editor.py   # 骨架编辑逻辑
│   │   │   └── interaction.py       # 交互处理
│   │   ├── annotation/         # 辅助标注模块
│   │   │   ├── __init__.py
│   │   │   └── contour_based_annotator.py  # 基于轮廓的自动标注算法
│   │   └── animation/          # 运动展示模块
│   │       ├── __init__.py
│   │       ├── animator.py      # 动画播放控制
│   │       └── mesh_deform.py   # 网格变形
│   ├── ui/                     # UI组件
│   │   ├── __init__.py
│   │   └── widgets/
│   │       ├── __init__.py
│   │       ├── viewer3d.py      # 3D查看器（Open3D可视化）
│   │       └── control_panel.py # 控制面板（参数调节、视图切换）
│   └── utils/                  # 工具函数
│       ├── __init__.py
│       └── point_cloud_utils.py # 点云处理工具
├── data/                       # 测试数据目录
├── docs/                       # 文档
│   └── 开发文档.md
├── backup/                     # 备份文件
├── requirements.txt            # 依赖
├── README.md
├── SPEC.md                     # 规格说明
└── 开发进度.md                 # 开发进度记录
```

## 核心功能

### 1. 点云加载与显示
- 支持.obj格式点云文件加载
- 点云去噪（统计滤波算法）
- 点云降采样（体素网格算法）
- 多视图切换（正视图、侧视图、俯视图等）

### 2. 骨架编辑
- 15关节点人体骨架模型
- 关节点拖拽编辑
- 骨架文件导入/导出（.obj, .json格式）
- 3D视图与2D骨架模型同步选中

### 3. 辅助标注（自动标注）
- 基于点云投影轮廓的自动标注算法
- YZ/XZ平面轮廓提取与匹配
- 姿态分类与模板匹配（站立、举手、T-pose、宽姿态）
- 基于当前骨架位置的微调模式

### 4. 动画播放
- 人体点云动画播放
- 骨骼点云动画同步播放
- 播放/暂停/停止控制
- 速度调节与循环播放

## 姿态分类系统

### 支持的姿态类型
| 姿态类型 | 特征描述 | 骨架模板特点 |
|----------|----------|--------------|
| **standing** | 标准站立姿势 | 膝盖、髋、脚在同一直线 |
| **arm_up** | 双手举过头顶 | 手部位置高于头部 |
| **t_pose** | 双臂水平展开 | 肩宽较大，手臂水平 |
| **wide** | 宽姿态（马步） | 肩部和臀部较宽 |

### 分类算法
- 基于点云几何特征（宽高比、上半身比例、手臂区域特征）
- 分类优先级：T-pose → wide → arm_up → standing

## 技术栈
- **语言**: Python 3.12
- **框架**: PyQt5（UI）、Open3D（3D可视化）
- **依赖**: numpy, open3d, pyqt5
