from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QLabel, QPushButton, QSlider, QCheckBox,
    QSpinBox, QDoubleSpinBox, QComboBox,
    QScrollArea, QTabWidget, QFormLayout,
    QLineEdit, QListWidget, QListWidgetItem
)
from PyQt5.QtCore import pyqtSignal, Qt

class ControlPanel(QWidget):
    denoise_requested = pyqtSignal(dict)
    downsampling_requested = pyqtSignal(dict)
    skeleton_updated = pyqtSignal(dict)
    reset_view_requested = pyqtSignal(str)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMaximumWidth(350)
        self._init_ui()
    
    def _init_ui(self):
        layout = QVBoxLayout(self)
        
        self.tabs = QTabWidget()
        
        self.tabs.addTab(self._create_preprocess_tab(), "预处理")
        self.tabs.addTab(self._create_skeleton_tab(), "骨架")
        self.tabs.addTab(self._create_display_tab(), "显示")
        self.tabs.addTab(self._create_files_tab(), "文件")
        
        layout.addWidget(self.tabs)
    
    def _create_preprocess_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        denoise_group = QGroupBox("点云去噪")
        denoise_layout = QFormLayout()
        
        self.knn_spin = QSpinBox()
        self.knn_spin.setRange(5, 100)
        self.knn_spin.setValue(20)
        self.knn_spin.setToolTip("邻域点数")
        denoise_layout.addRow("邻域点数:", self.knn_spin)
        
        self.std_ratio_spin = QDoubleSpinBox()
        self.std_ratio_spin.setRange(0.1, 5.0)
        self.std_ratio_spin.setValue(2.0)
        self.std_ratio_spin.setSingleStep(0.1)
        self.std_ratio_spin.setToolTip("标准差倍数阈值")
        denoise_layout.addRow("标准差阈值:", self.std_ratio_spin)
        
        self.btn_apply_denoise = QPushButton("应用去噪")
        self.btn_apply_denoise.clicked.connect(self._apply_denoise)
        denoise_layout.addRow("", self.btn_apply_denoise)
        
        denoise_group.setLayout(denoise_layout)
        layout.addWidget(denoise_group)
        
        downsample_group = QGroupBox("点云降采样")
        downsample_layout = QFormLayout()
        
        self.voxel_size_spin = QDoubleSpinBox()
        self.voxel_size_spin.setRange(0.001, 1.0)
        self.voxel_size_spin.setValue(0.01)
        self.voxel_size_spin.setSingleStep(0.001)
        self.voxel_size_spin.setToolTip("体素大小")
        downsample_layout.addRow("体素大小:", self.voxel_size_spin)
        
        self.btn_apply_downsample = QPushButton("应用降采样")
        self.btn_apply_downsample.clicked.connect(self._apply_downsampling)
        downsample_layout.addRow("", self.btn_apply_downsample)
        
        downsample_group.setLayout(downsample_layout)
        layout.addWidget(downsample_group)
        
        operation_group = QGroupBox("操作")
        operation_layout = QHBoxLayout()
        
        self.btn_undo = QPushButton("撤销")
        self.btn_redo = QPushButton("重做")
        operation_layout.addWidget(self.btn_undo)
        operation_layout.addWidget(self.btn_redo)
        
        self.btn_reset = QPushButton("重置点云")
        operation_layout.addWidget(self.btn_reset)
        
        operation_group.setLayout(operation_layout)
        layout.addWidget(operation_group)
        
        layout.addStretch()
        
        return widget
    
    def _create_skeleton_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        skeleton_control_group = QGroupBox("骨架控制")
        skeleton_control_layout = QVBoxLayout()
        
        self.btn_generate_skeleton = QPushButton("生成默认骨架")
        skeleton_control_layout.addWidget(self.btn_generate_skeleton)
        
        self.btn_reset_skeleton = QPushButton("重置骨架")
        skeleton_control_layout.addWidget(self.btn_reset_skeleton)
        
        self.btn_symmetric_align = QPushButton("对称Z轴对齐")
        self.btn_symmetric_align.setToolTip("自动对齐左右关节点Z坐标")
        skeleton_control_layout.addWidget(self.btn_symmetric_align)
        
        self.chk_lock_bone = QCheckBox("锁定骨架长度")
        self.chk_lock_bone.setToolTip("移动关节点时保持骨骼长度不变")
        skeleton_control_layout.addWidget(self.chk_lock_bone)
        
        skeleton_control_group.setLayout(skeleton_control_layout)
        layout.addWidget(skeleton_control_group)
        
        joint_group = QGroupBox("关节点列表")
        joint_layout = QVBoxLayout()
        
        self.joint_list = QListWidget()
        self.joint_list.setMaximumHeight(200)
        joint_layout.addWidget(self.joint_list)
        
        joint_info_layout = QFormLayout()
        self.lbl_joint_name = QLabel("-")
        self.lbl_joint_pos = QLabel("-")
        joint_info_layout.addRow("名称:", self.lbl_joint_name)
        joint_info_layout.addRow("位置:", self.lbl_joint_pos)
        
        joint_layout.addLayout(joint_info_layout)
        
        joint_group.setLayout(joint_layout)
        layout.addWidget(joint_group)
        
        fine_tune_group = QGroupBox("关节点微调")
        fine_tune_layout = QFormLayout()
        
        self.spin_x = QDoubleSpinBox()
        self.spin_x.setRange(-1000, 1000)
        self.spin_x.setSingleStep(1.0)
        fine_tune_layout.addRow("X:", self.spin_x)
        
        self.spin_y = QDoubleSpinBox()
        self.spin_y.setRange(-1000, 1000)
        self.spin_y.setSingleStep(1.0)
        fine_tune_layout.addRow("Y:", self.spin_y)
        
        self.spin_z = QDoubleSpinBox()
        self.spin_z.setRange(-1000, 1000)
        self.spin_z.setSingleStep(1.0)
        fine_tune_layout.addRow("Z:", self.spin_z)
        
        self.btn_apply_joint_pos = QPushButton("应用位置")
        fine_tune_layout.addRow("", self.btn_apply_joint_pos)
        
        fine_tune_group.setLayout(fine_tune_layout)
        layout.addWidget(fine_tune_group)
        
        layout.addStretch()
        
        return widget
    
    def _create_display_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        point_cloud_group = QGroupBox("点云显示")
        point_cloud_layout = QFormLayout()
        
        self.spin_point_size = QDoubleSpinBox()
        self.spin_point_size.setRange(0.1, 10.0)
        self.spin_point_size.setValue(1.0)
        point_cloud_layout.addRow("点大小:", self.spin_point_size)
        
        self.chk_show_points = QCheckBox("显示点云")
        self.chk_show_points.setChecked(True)
        point_cloud_layout.addRow("", self.chk_show_points)
        
        point_cloud_group.setLayout(point_cloud_layout)
        layout.addWidget(point_cloud_group)
        
        skeleton_group = QGroupBox("骨架显示")
        skeleton_layout = QFormLayout()
        
        self.combo_joint_color = QComboBox()
        self.combo_joint_color.addItems(["绿色", "红色", "蓝色", "黄色", "白色"])
        skeleton_layout.addRow("节点颜色:", self.combo_joint_color)
        
        self.combo_bone_color = QComboBox()
        self.combo_bone_color.addItems(["红色", "绿色", "蓝色", "黄色", "白色"])
        skeleton_layout.addRow("骨骼颜色:", self.combo_bone_color)
        
        self.spin_bone_width = QSpinBox()
        self.spin_bone_width.setRange(1, 10)
        self.spin_bone_width.setValue(2)
        skeleton_layout.addRow("骨骼粗细:", self.spin_bone_width)
        
        self.chk_show_skeleton = QCheckBox("显示骨架")
        self.chk_show_skeleton.setChecked(True)
        skeleton_layout.addRow("", self.chk_show_skeleton)
        
        skeleton_group.setLayout(skeleton_layout)
        layout.addWidget(skeleton_group)
        
        view_group = QGroupBox("视图设置")
        view_layout = QFormLayout()
        
        self.combo_view = QComboBox()
        self.combo_view.addItems(["3D视图", "正视图", "侧视图", "俯视图"])
        view_layout.addRow("视图:", self.combo_view)
        
        self.btn_reset_view = QPushButton("重置视图")
        self.btn_reset_view.clicked.connect(self._on_reset_view_clicked)
        view_layout.addRow("", self.btn_reset_view)
        
        view_group.setLayout(view_layout)
        layout.addWidget(view_group)
        
        layout.addStretch()
        
        return widget
    
    def _create_files_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        info_group = QGroupBox("文件信息")
        info_layout = QFormLayout()
        
        self.lbl_current_file = QLabel("-")
        info_layout.addRow("当前文件:", self.lbl_current_file)
        
        self.lbl_point_count = QLabel("0")
        info_layout.addRow("点数量:", self.lbl_point_count)
        
        self.lbl_joint_count = QLabel("0")
        info_layout.addRow("关节点:", self.lbl_joint_count)
        
        info_group.setLayout(info_layout)
        layout.addWidget(info_group)
        
        recent_group = QGroupBox("最近文件")
        recent_layout = QVBoxLayout()
        
        self.recent_list = QListWidget()
        recent_layout.addWidget(self.recent_list)
        
        recent_group.setLayout(recent_layout)
        layout.addWidget(recent_group)
        
        layout.addStretch()
        
        return widget
    
    def show_denoise_settings(self):
        self.tabs.setCurrentIndex(0)
    
    def show_downsampling_settings(self):
        self.tabs.setCurrentIndex(0)
    
    def _apply_denoise(self):
        params = {
            'knn': self.knn_spin.value(),
            'std_ratio': self.std_ratio_spin.value()
        }
        self.denoise_requested.emit(params)
    
    def _apply_downsampling(self):
        params = {
            'voxel_size': self.voxel_size_spin.value()
        }
        self.downsampling_requested.emit(params)
    
    def update_point_info(self, point_cloud):
        if point_cloud is not None:
            count = len(point_cloud)
            self.lbl_point_count.setText(str(count))
    
    def update_joint_list(self, joints):
        self.joint_list.clear()
        for name, position in joints.items():
            self.joint_list.addItem(f"{name}: ({position[0]:.1f}, {position[1]:.1f}, {position[2]:.1f})")
    
    def update_skeleton_tab(self, skeleton_data):
        if skeleton_data and 'joints' in skeleton_data:
            self.update_joint_list(skeleton_data['joints'])
            self.lbl_joint_count.setText(str(len(skeleton_data['joints'])))
    
    def set_current_file(self, file_path):
        if file_path:
            self.lbl_current_file.setText(file_path.split('/')[-1])
    
    def get_selected_joint(self):
        current_item = self.joint_list.currentItem()
        if current_item:
            text = current_item.text()
            joint_name = text.split(':')[0]
            return joint_name
        return None
    
    def set_joint_position(self, position):
        if position:
            self.spin_x.setValue(position[0])
            self.spin_y.setValue(position[1])
            self.spin_z.setValue(position[2])
    
    def get_joint_position_input(self):
        return {
            'x': self.spin_x.value(),
            'y': self.spin_y.value(),
            'z': self.spin_z.value()
        }
    
    def update_recent_files(self, files):
        self.recent_list.clear()
        for f in files:
            self.recent_list.addItem(f.split('/')[-1])
    
    def _on_reset_view_clicked(self):
        # 获取当前选择的视图类型并发送信号
        view_map = {
            "3D视图": "3d",
            "正视图": "front",
            "侧视图": "side",
            "俯视图": "top"
        }
        current_view = self.combo_view.currentText()
        view_type = view_map.get(current_view, "3d")
        self.reset_view_requested.emit(view_type)
