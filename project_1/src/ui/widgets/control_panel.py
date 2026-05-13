import os
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox,
    QLabel, QPushButton, QSlider, QCheckBox,
    QSpinBox, QDoubleSpinBox, QComboBox,
    QScrollArea, QTabWidget, QFormLayout,
    QLineEdit, QListWidget, QListWidgetItem
)
from PyQt5.QtGui import QPainter, QPen, QBrush, QColor
from PyQt5.QtCore import pyqtSignal, Qt, QPoint

class SkeletonView(QWidget):
    """二维骨架显示组件"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(200, 200)
        self.setMaximumSize(300, 200)
        self.selected_joint = None
        
        # 定义二维骨架关节点位置
        self.joint_positions = {
            'head': QPoint(100, 20),
            'neck': QPoint(100, 40),
            'left_shoulder': QPoint(70, 40),
            'right_shoulder': QPoint(130, 40),
            'left_elbow': QPoint(50, 80),
            'right_elbow': QPoint(150, 80),
            'left_hand': QPoint(40, 120),
            'right_hand': QPoint(160, 120),
            'spine': QPoint(100, 80),
            'left_hip': QPoint(80, 120),
            'right_hip': QPoint(120, 120),
            'left_knee': QPoint(80, 160),
            'right_knee': QPoint(120, 160),
            'left_foot': QPoint(80, 190),
            'right_foot': QPoint(120, 190)
        }
        
        # 定义骨骼连接
        self.bones = [
            ('head', 'neck'),
            ('neck', 'left_shoulder'),
            ('neck', 'right_shoulder'),
            ('left_shoulder', 'left_elbow'),
            ('right_shoulder', 'right_elbow'),
            ('left_elbow', 'left_hand'),
            ('right_elbow', 'right_hand'),
            ('neck', 'spine'),
            ('spine', 'left_hip'),
            ('spine', 'right_hip'),
            ('left_hip', 'left_knee'),
            ('right_hip', 'right_knee'),
            ('left_knee', 'left_foot'),
            ('right_knee', 'right_foot')
        ]
    
    def set_selected_joint(self, joint_name):
        """设置选中的关节点"""
        self.selected_joint = joint_name
        self.update()
    
    def paintEvent(self, event):
        """绘制二维骨架"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        # 绘制骨骼
        pen = QPen(QColor(100, 100, 100), 2)
        painter.setPen(pen)
        for bone in self.bones:
            if bone[0] in self.joint_positions and bone[1] in self.joint_positions:
                painter.drawLine(self.joint_positions[bone[0]], self.joint_positions[bone[1]])
        
        # 绘制关节点
        for joint_name, position in self.joint_positions.items():
            if joint_name == self.selected_joint:
                # 选中的关节点
                brush = QBrush(QColor(255, 255, 0))  # 黄色
                painter.setBrush(brush)
                painter.drawEllipse(position, 8, 8)
            else:
                # 未选中的关节点
                brush = QBrush(QColor(0, 255, 0))  # 绿色
                painter.setBrush(brush)
                painter.drawEllipse(position, 5, 5)

class ControlPanel(QWidget):
    denoise_requested = pyqtSignal(dict)
    downsampling_requested = pyqtSignal(dict)
    skeleton_updated = pyqtSignal(dict)
    reset_view_requested = pyqtSignal(str)
    generate_skeleton = pyqtSignal()
    reset_skeleton = pyqtSignal()
    symmetric_align = pyqtSignal()
    apply_joint_position = pyqtSignal(list)
    # 操作相关信号
    undo_requested = pyqtSignal()
    redo_requested = pyqtSignal()
    reset_point_cloud = pyqtSignal()
    # 显示设置相关信号
    point_size_changed = pyqtSignal(float)
    show_points_changed = pyqtSignal(bool)
    joint_color_changed = pyqtSignal(str)
    bone_color_changed = pyqtSignal(str)
    bone_width_changed = pyqtSignal(int)
    show_skeleton_changed = pyqtSignal(bool)
    # 最近文件点击信号
    recent_file_clicked = pyqtSignal(str)
    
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
        self.voxel_size_spin.setDecimals(3)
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
        
        # 连接操作按钮信号
        self.btn_undo.clicked.connect(self.undo_requested.emit)
        self.btn_redo.clicked.connect(self.redo_requested.emit)
        self.btn_reset.clicked.connect(self.reset_point_cloud.emit)
        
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
        
        skeleton_control_group.setLayout(skeleton_control_layout)
        layout.addWidget(skeleton_control_group)
        
        joint_group = QGroupBox("关节点列表")
        joint_layout = QVBoxLayout()
        
        # 创建二维骨架显示组件
        self.skeleton_view = SkeletonView()
        joint_layout.addWidget(self.skeleton_view)
        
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
        
        # 连接按钮点击事件到信号
        self.btn_generate_skeleton.clicked.connect(self.generate_skeleton.emit)
        self.btn_reset_skeleton.clicked.connect(self.reset_skeleton.emit)
        self.btn_symmetric_align.clicked.connect(self.symmetric_align.emit)
        self.btn_apply_joint_pos.clicked.connect(self._on_apply_joint_position)
        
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
        self.spin_point_size.valueChanged.connect(self._on_point_size_changed)
        
        self.chk_show_points = QCheckBox("显示点云")
        self.chk_show_points.setChecked(True)
        point_cloud_layout.addRow("", self.chk_show_points)
        self.chk_show_points.stateChanged.connect(self._on_show_points_changed)
        
        point_cloud_group.setLayout(point_cloud_layout)
        layout.addWidget(point_cloud_group)
        
        skeleton_group = QGroupBox("骨架显示")
        skeleton_layout = QFormLayout()
        
        self.combo_joint_color = QComboBox()
        self.combo_joint_color.addItems(["绿色", "红色", "蓝色", "黄色", "白色"])
        skeleton_layout.addRow("节点颜色:", self.combo_joint_color)
        self.combo_joint_color.currentTextChanged.connect(self._on_joint_color_changed)
        
        self.combo_bone_color = QComboBox()
        self.combo_bone_color.addItems(["红色", "绿色", "蓝色", "黄色", "白色"])
        skeleton_layout.addRow("骨骼颜色:", self.combo_bone_color)
        self.combo_bone_color.currentTextChanged.connect(self._on_bone_color_changed)
        
        self.spin_bone_width = QSpinBox()
        self.spin_bone_width.setRange(1, 10)
        self.spin_bone_width.setValue(2)
        skeleton_layout.addRow("骨骼粗细:", self.spin_bone_width)
        self.spin_bone_width.valueChanged.connect(self._on_bone_width_changed)
        
        self.chk_show_skeleton = QCheckBox("显示骨架")
        self.chk_show_skeleton.setChecked(True)
        skeleton_layout.addRow("", self.chk_show_skeleton)
        self.chk_show_skeleton.stateChanged.connect(self._on_show_skeleton_changed)
        
        skeleton_group.setLayout(skeleton_layout)
        layout.addWidget(skeleton_group)
        
        view_group = QGroupBox("视图设置")
        view_layout = QFormLayout()
        
        self.combo_view = QComboBox()
        self.combo_view.addItems(["3D视图", "正视图", "后视图", "侧视图", "左视图", "俯视图", "仰视图"])
        view_layout.addRow("视图:", self.combo_view)
        
        self.btn_reset_view = QPushButton("重置视图")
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
        self.recent_list.itemClicked.connect(self._on_recent_file_clicked)
        # 保存完整文件路径的映射
        self.recent_files_map = {}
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
            import os
            self.lbl_current_file.setText(os.path.basename(file_path))
    
    def get_selected_joint(self):
        """获取当前选中的关节点"""
        if hasattr(self, 'skeleton_view') and self.skeleton_view.selected_joint:
            return self.skeleton_view.selected_joint
        return None
    
    def set_joint_position(self, position):
        if position:
            self.spin_x.setValue(position[0])
            self.spin_y.setValue(position[1])
            self.spin_z.setValue(position[2])
            # 更新关节点位置信息
            pos_str = f"({position[0]:.2f}, {position[1]:.2f}, {position[2]:.2f})"
            self.lbl_joint_pos.setText(pos_str)
        else:
            self.lbl_joint_pos.setText("-")
    
    def select_joint(self, joint_name):
        """选中关节点列表中的指定关节点"""
        # 更新二维骨架视图的选中状态
        if hasattr(self, 'skeleton_view'):
            self.skeleton_view.set_selected_joint(joint_name)
        
        # 更新关节点信息
        if joint_name:
            self.lbl_joint_name.setText(joint_name)
        else:
            self.lbl_joint_name.setText("-")
    
    def get_joint_position_input(self):
        return {
            'x': self.spin_x.value(),
            'y': self.spin_y.value(),
            'z': self.spin_z.value()
        }
    
    def update_recent_files(self, files):
        self.recent_list.clear()
        self.recent_files_map = {}
        for f in files:
            filename = os.path.basename(f)
            self.recent_list.addItem(filename)
            self.recent_files_map[filename] = f
    
    def _on_apply_joint_position(self):
        """应用关节点位置"""
        x = self.spin_x.value()
        y = self.spin_y.value()
        z = self.spin_z.value()
        self.apply_joint_position.emit([x, y, z])
    
    def _on_point_size_changed(self, value):
        """点大小变化"""
        self.point_size_changed.emit(value)
    
    def _on_show_points_changed(self, state):
        """点云显示状态变化"""
        self.show_points_changed.emit(state == 2)  # 2 is Qt.Checked
    
    def _on_joint_color_changed(self, color):
        """节点颜色变化"""
        self.joint_color_changed.emit(color)
    
    def _on_bone_color_changed(self, color):
        """骨骼颜色变化"""
        self.bone_color_changed.emit(color)
    
    def _on_bone_width_changed(self, value):
        """骨骼粗细变化"""
        self.bone_width_changed.emit(value)
    
    def _on_show_skeleton_changed(self, state):
        """骨架显示状态变化"""
        self.show_skeleton_changed.emit(state == 2)  # 2 is Qt.Checked
    
    def _on_recent_file_clicked(self, item):
        """最近文件点击事件"""
        filename = item.text()
        if filename in self.recent_files_map:
            file_path = self.recent_files_map[filename]
            self.recent_file_clicked.emit(file_path)
