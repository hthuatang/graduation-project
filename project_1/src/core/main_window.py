import os
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QMenuBar, QMenu, QAction, QToolBar, QDockWidget,
    QStatusBar, QFileDialog, QMessageBox, QLabel,
    QFrame, QSplitter, QComboBox, QPushButton, QSlider,
    QGroupBox, QCheckBox, QSpinBox, QDoubleSpinBox
)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QKeySequence

from ui.widgets.viewer3d import Viewer3DWidget
from ui.widgets.control_panel import ControlPanel
from modules.file_manager.file_loader import FileLoader
from modules.file_manager.file_saver import FileSaver
from modules.file_manager.data_manager import DataManager
from modules.preprocessing.denoising import PointCloudDenoising
from modules.preprocessing.downsampling import PointCloudDownsampling
from modules.skeleton.skeleton_model import SkeletonModel
from modules.skeleton.skeleton_editor import SkeletonEditor
from modules.animation.animator import Animator
from modules.annotation.contour_based_annotator import ContourBasedAnnotator
from core.constants import *


class MainWindow(QMainWindow):
    point_cloud_loaded = pyqtSignal(object)
    skeleton_updated = pyqtSignal(dict)
    annotation_saved = pyqtSignal()
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{PROJECT_NAME} v{PROJECT_VERSION}")
        self.setMinimumSize(1200, 800)
        
        logo_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'logo.png')
        if os.path.exists(logo_path):
            from PyQt5.QtGui import QIcon
            self.setWindowIcon(QIcon(logo_path))
        
        self.current_file = None
        self.original_point_cloud = None
        self.processed_point_cloud = None
        self.skeleton_data = None
        self.annotation_data = {}
        
        self.file_loader = FileLoader()
        self.file_saver = FileSaver()
        self.data_manager = DataManager()
        self.denoising = PointCloudDenoising()
        self.downsampling = PointCloudDownsampling()
        self.skeleton_model = SkeletonModel()
        self.skeleton_editor = None
        self.animator = None
        self.contour_annotator = ContourBasedAnnotator()

        # 动画播放相关
        self.animation_timer = None
        self.animation_files = []
        self.current_animation_index = 0
        self.is_animation_playing = False
        self.animation_speed = 30  # 帧率
        
        self.undo_stack = []
        self.redo_stack = []
        self.dragging_joint = None  # 当前正在拖动的关节
        self.drag_initial_state = None  # 拖动前的状态
        self.is_dragging = False  # 是否正在拖动
        
        # 文件导航相关
        self.current_folder = None
        self.file_list = []  # 当前文件夹内的文件列表
        self.current_file_index = -1  # 当前文件在列表中的索引
        
        self._init_ui()
        self._create_menus()
        self._create_toolbars()
        self._create_statusbar()
        self._connect_signals()
        
    def _init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        
        self.viewer_3d = Viewer3DWidget()
        self.control_panel = ControlPanel()
        
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self.viewer_3d)
        splitter.addWidget(self.control_panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        
        main_layout.addWidget(splitter)
        
    def _create_menus(self):
        menubar = self.menuBar()
        
        file_menu = menubar.addMenu("文件(&F)")
        
        self.action_open = QAction("打开点云文件...", self)
        self.action_open.setShortcut(QKeySequence.Open)
        file_menu.addAction(self.action_open)
        
        self.action_import_skeleton = QAction("导入骨架文件...", self)
        file_menu.addAction(self.action_import_skeleton)
        
        file_menu.addSeparator()
        
        self.action_export = QAction("导出标注结果...", self)
        file_menu.addAction(self.action_export)
        
        file_menu.addSeparator()
        
        self.action_exit = QAction("退出", self)
        self.action_exit.setShortcut(QKeySequence.Quit)
        file_menu.addAction(self.action_exit)
        
        edit_menu = menubar.addMenu("编辑(&E)")
        
        self.action_undo = QAction("撤销", self)
        self.action_undo.setShortcut(QKeySequence.Undo)
        edit_menu.addAction(self.action_undo)
        
        self.action_redo = QAction("重做", self)
        self.action_redo.setShortcut(QKeySequence.Redo)
        edit_menu.addAction(self.action_redo)
        
        view_menu = menubar.addMenu("视图(&V)")
        
        self.action_reset_view = QAction("重置视图", self)
        view_menu.addAction(self.action_reset_view)
        
        self.action_3d_view = QAction("3D透视图", self)
        view_menu.addAction(self.action_3d_view)
        
        # 视图子菜单
        view_submenu = QMenu("标准视图", self)
        
        self.action_front_view = QAction("正视图", self)
        view_submenu.addAction(self.action_front_view)
        
        self.action_back_view = QAction("后视图", self)
        view_submenu.addAction(self.action_back_view)
        
        self.action_side_view = QAction("侧视图", self)
        view_submenu.addAction(self.action_side_view)
        
        self.action_left_view = QAction("左视图", self)
        view_submenu.addAction(self.action_left_view)
        
        self.action_top_view = QAction("俯视图", self)
        view_submenu.addAction(self.action_top_view)
        
        self.action_bottom_view = QAction("仰视图", self)
        view_submenu.addAction(self.action_bottom_view)
        
        view_menu.addMenu(view_submenu)
        
        preprocess_menu = menubar.addMenu("预处理(&P)")
        
        self.action_denoise = QAction("点云去噪...", self)
        preprocess_menu.addAction(self.action_denoise)
        
        self.action_downsampling = QAction("点云降采样...", self)
        preprocess_menu.addAction(self.action_downsampling)
        
        self.action_reset_pointcloud = QAction("重置点云", self)
        preprocess_menu.addAction(self.action_reset_pointcloud)
        
        skeleton_menu = menubar.addMenu("骨架(&S)")
        
        self.action_generate_skeleton = QAction("生成默认骨架", self)
        skeleton_menu.addAction(self.action_generate_skeleton)
        
        self.action_reset_skeleton = QAction("重置骨架", self)
        skeleton_menu.addAction(self.action_reset_skeleton)
        
        self.action_lock_bone = QAction("锁定骨架长度", self)
        skeleton_menu.addAction(self.action_lock_bone)
        
        self.action_auto_annotate = QAction("辅助标注", self)
        skeleton_menu.addAction(self.action_auto_annotate)

        self.action_enable_contour_annotate = QAction("启用辅助标注", self)
        self.action_enable_contour_annotate.setCheckable(True)
        self.action_enable_contour_annotate.setChecked(True)
        skeleton_menu.addAction(self.action_enable_contour_annotate)

        # 新增展示菜单
        display_menu = menubar.addMenu("展示(&D)")
        
        self.action_point_cloud_animation = QAction("人体点云动画", self)
        display_menu.addAction(self.action_point_cloud_animation)
        
        self.action_skeleton_animation = QAction("骨骼点云动画", self)
        display_menu.addAction(self.action_skeleton_animation)
        
        help_menu = menubar.addMenu("帮助(&H)")
        
        self.action_about = QAction("关于", self)
        help_menu.addAction(self.action_about)
        
        self.action_manual = QAction("使用手册", self)
        help_menu.addAction(self.action_manual)
        
    def _create_toolbars(self):
        self.main_toolbar = self.addToolBar("主工具栏")
        
        self.btn_open = QPushButton("打开")
        self.btn_open.setMaximumWidth(60)
        self.main_toolbar.addWidget(self.btn_open)
        
        # 文件导航按钮
        self.btn_prev = QPushButton("上一个")
        self.btn_prev.setMaximumWidth(60)
        self.main_toolbar.addWidget(self.btn_prev)
        
        self.btn_next = QPushButton("下一个")
        self.btn_next.setMaximumWidth(60)
        self.main_toolbar.addWidget(self.btn_next)
        
        self.main_toolbar.addSeparator()
        
        self.btn_undo = QPushButton("撤销")
        self.btn_undo.setMaximumWidth(60)
        self.main_toolbar.addWidget(self.btn_undo)
        
        self.btn_redo = QPushButton("重做")
        self.btn_redo.setMaximumWidth(60)
        self.main_toolbar.addWidget(self.btn_redo)
        
        self.main_toolbar.addSeparator()
        
        self.combo_view = QComboBox()
        self.combo_view.addItems(["3D视图", "正视图", "后视图", "侧视图", "左视图", "俯视图", "仰视图"])
        self.combo_view.setMaximumWidth(100)
        self.main_toolbar.addWidget(QLabel("视图:"))
        self.main_toolbar.addWidget(self.combo_view)
        
    def _create_statusbar(self):
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        
        self.label_file = QLabel("未加载文件")
        self.label_points = QLabel("点数: 0")
        self.label_joints = QLabel("关节点: 0")
        self.label_status = QLabel("就绪")
        
        self.statusbar.addWidget(self.label_file, 1)
        self.statusbar.addWidget(self.label_points)
        self.statusbar.addWidget(self.label_joints)
        self.statusbar.addWidget(self.label_status)
        
    def _connect_signals(self):
        self.action_open.triggered.connect(self.open_point_cloud_file)
        self.action_import_skeleton.triggered.connect(self.import_skeleton_file)
        self.action_export.triggered.connect(self.export_annotation)
        self.action_exit.triggered.connect(self.close)
        
        self.action_undo.triggered.connect(self.undo)
        self.action_redo.triggered.connect(self.redo)
        
        self.action_reset_view.triggered.connect(self.reset_view)
        self.action_3d_view.triggered.connect(lambda: self.set_view("3d"))
        self.action_front_view.triggered.connect(lambda: self.set_view("front"))
        self.action_back_view.triggered.connect(lambda: self.set_view("back"))
        self.action_side_view.triggered.connect(lambda: self.set_view("side"))
        self.action_left_view.triggered.connect(lambda: self.set_view("left"))
        self.action_top_view.triggered.connect(lambda: self.set_view("top"))
        self.action_bottom_view.triggered.connect(lambda: self.set_view("bottom"))
        
        self.action_denoise.triggered.connect(self.show_denoise_dialog)
        self.action_downsampling.triggered.connect(self.show_downsampling_dialog)
        self.action_reset_pointcloud.triggered.connect(self.reset_point_cloud)
        
        self.action_generate_skeleton.triggered.connect(self.generate_default_skeleton)
        self.action_reset_skeleton.triggered.connect(self.reset_skeleton)
        self.action_auto_annotate.triggered.connect(self.auto_annotate)
        
        self.action_about.triggered.connect(self.show_about)
        
        # 连接展示菜单信号
        self.action_point_cloud_animation.triggered.connect(self.start_point_cloud_animation)
        self.action_skeleton_animation.triggered.connect(self.start_skeleton_animation)
        
        self.combo_view.currentTextChanged.connect(self.on_view_changed)
        
        # 连接工具栏按钮
        self.btn_open.clicked.connect(self.open_point_cloud_file)
        self.btn_prev.clicked.connect(self.prev_file)
        self.btn_next.clicked.connect(self.next_file)
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo.clicked.connect(self.redo)
        
        self.control_panel.denoise_requested.connect(self.apply_denoising)
        self.control_panel.downsampling_requested.connect(self.apply_downsampling)
        self.control_panel.skeleton_updated.connect(self.update_skeleton)
        self.control_panel.reset_view_requested.connect(self.reset_view)
        
        # 连接控制面板骨架控制信号
        self.control_panel.generate_skeleton.connect(self.generate_default_skeleton)
        self.control_panel.reset_skeleton.connect(self.reset_skeleton)
        self.control_panel.symmetric_align.connect(self.auto_align_symmetric)
        self.control_panel.apply_joint_position.connect(self.apply_joint_position)
        
        # 连接控制面板显示设置信号
        self.control_panel.point_size_changed.connect(self.viewer_3d.set_point_size)
        self.control_panel.show_points_changed.connect(self.viewer_3d.set_show_points)
        self.control_panel.joint_color_changed.connect(self.viewer_3d.set_joint_color)
        self.control_panel.bone_color_changed.connect(self.viewer_3d.set_bone_color)
        self.control_panel.bone_width_changed.connect(self.viewer_3d.set_bone_width)
        self.control_panel.show_skeleton_changed.connect(self.viewer_3d.set_show_skeleton)
        
        # 连接最近文件点击信号
        self.control_panel.recent_file_clicked.connect(self.load_point_cloud)
        
        # 连接控制面板操作按钮信号
        self.control_panel.undo_requested.connect(self.undo_preprocessing)
        self.control_panel.redo_requested.connect(self.redo_preprocessing)
        self.control_panel.reset_point_cloud.connect(self.reset_point_cloud)
        
        # 连接3D视图的骨架变化信号
        self.viewer_3d.skeleton_changed.connect(self.update_skeleton)
        
        # 连接关节拖动信号
        self.viewer_3d.joint_drag_started.connect(self.on_joint_drag_started)
        self.viewer_3d.joint_drag_ended.connect(self.on_joint_drag_ended)
        
        # 连接关节点击信号
        self.viewer_3d.joint_clicked.connect(self.on_joint_clicked)
        
    def open_point_cloud_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "打开点云文件", "",
            "点云文件 (*.obj *.txt);;OBJ文件 (*.obj);;TXT文件 (*.txt)"
        )
        if file_path:
            self.load_point_cloud(file_path)
    

    
    def load_point_cloud(self, file_path, preserve_view=False, camera_state=None):
        try:
            self.statusbar.showMessage("正在加载文件...")
            point_cloud = self.file_loader.load_point_cloud(file_path)
            self.original_point_cloud = point_cloud
            self.processed_point_cloud = point_cloud
            self.current_file = file_path
            
            # 扫描当前文件夹的文件
            self._scan_current_folder(file_path)
            
            # 更新3D视图
            self.viewer_3d.set_point_cloud(point_cloud)
            
            # 如果需要保持视图设置
            if preserve_view and camera_state:
                # 恢复相机状态
                self.viewer_3d.set_camera_state(camera_state)
            else:
                # 重置视图视角
                self.viewer_3d.reset_camera()  # 重置视图视角
                self.viewer_3d.set_camera_view('3d')  # 强制刷新为3D视图
            
            # 更新状态栏
            filename = os.path.basename(file_path)
            self.label_file.setText(f"当前文件: {filename}")
            self.label_points.setText(f"点数: {len(point_cloud)}")
            self.label_joints.setText("关节点: 0")
            
            # 检查并自动导入对应骨架文件
            base_name = os.path.splitext(file_path)[0]
            skeleton_obj_path = f"{base_name}_skele.obj"
            skeleton_json_path = f"{base_name}_skele.json"
            
            if os.path.exists(skeleton_obj_path):
                try:
                    # 从OBJ文件加载骨架数据
                    skeleton_data = self.file_loader.load_skeleton_from_obj(skeleton_obj_path)
                    
                    # 尝试加载同名的JSON文件（如果存在）
                    if os.path.exists(skeleton_json_path):
                        json_data = self.file_loader.load_skeleton(skeleton_json_path)
                        # 使用JSON文件中的关节名称和骨骼连接关系
                        if 'joints' in json_data and json_data['joints']:
                            skeleton_data['joints'] = json_data['joints']
                        if 'bones' in json_data and json_data['bones']:
                            skeleton_data['bones'] = json_data['bones']
                    
                    self.skeleton_data = skeleton_data
                    self.skeleton_model.load_skeleton(skeleton_data)
                    self.viewer_3d.set_skeleton(skeleton_data)
                    self.label_joints.setText(f"关节点: {len(skeleton_data.get('joints', {}))}")
                    
                    # 清空撤销栈，因为这是新导入的骨架
                    self.undo_stack.clear()
                    self.redo_stack.clear()
                    
                    # 保存初始状态到撤销栈
                    self.save_undo_state()
                    
                except Exception as e:
                    # 骨架导入失败不影响点云加载
                    print(f"骨架文件导入失败: {str(e)}")
            
            # 更新数据管理器
            self.data_manager.add_recent_file(file_path)
            self.data_manager.set_current_file(file_path)
            
            # 更新控制面板
            self.control_panel.update_point_info(point_cloud)
            self.control_panel.set_current_file(file_path)
            self.control_panel.update_recent_files(self.data_manager.get_recent_files())
            
            self.statusbar.showMessage("文件加载完成", 3000)
            
        except Exception as e:
            QMessageBox.critical(self, "加载错误", f"无法加载文件:\n{str(e)}")
            self.statusbar.showMessage("文件加载失败", 3000)
    
    def _scan_current_folder(self, file_path):
        """扫描当前文件夹的文件并排序"""
        # 确保使用绝对路径
        file_path = os.path.abspath(file_path)
        self.current_folder = os.path.dirname(file_path)
        current_filename = os.path.basename(file_path)
        
        # 获取当前文件的扩展名
        current_ext = os.path.splitext(current_filename)[1].lower()
        
        # 扫描文件夹，只添加与当前文件扩展名相同且不带_skele后缀的文件
        self.file_list = []
        for filename in os.listdir(self.current_folder):
            # 确保只处理文件，不处理文件夹
            file_path_full = os.path.join(self.current_folder, filename)
            file_path_full = os.path.abspath(file_path_full)
            if os.path.isfile(file_path_full):
                ext = os.path.splitext(filename)[1].lower()
                # 检查文件是否带有_skele后缀
                name_without_ext = os.path.splitext(filename)[0]
                if ext == current_ext and '_skele' not in name_without_ext:
                    self.file_list.append(file_path_full)
        
        # 按文件名自然排序
        def natural_sort_key(path):
            import re
            filename = os.path.basename(path)
            # 将文件名分解为字符串和数字部分
            parts = re.split(r'(\d+)', filename)
            # 将数字部分转换为整数，用于排序
            return [int(part) if part.isdigit() else part.lower() for part in parts]
        
        self.file_list.sort(key=natural_sort_key)
        
        # 定位当前文件在列表中的位置
        if file_path in self.file_list:
            self.current_file_index = self.file_list.index(file_path)
        else:
            # 如果当前文件不在列表中，尝试查找相似的文件
            for i, fp in enumerate(self.file_list):
                if os.path.basename(fp) == current_filename:
                    self.current_file_index = i
                    break
            else:
                self.current_file_index = -1
    
    def prev_file(self):
        """打开上一个文件"""
        if not self.file_list:
            QMessageBox.information(self, "提示", "没有可切换的文件")
            return
        
        if self.current_file_index <= 0:
            QMessageBox.information(self, "提示", "当前是第一个文件")
            return
        
        # 保存当前相机状态
        camera_state = self.viewer_3d.get_camera_state()
        
        # 保存当前文件路径（切换前的文件）
        previous_file = self.current_file
        
        # 切换到上一个文件
        self.current_file_index -= 1
        next_file = self.file_list[self.current_file_index]
        
        # 直接加载文件，不重新扫描文件夹
        try:
            self.statusbar.showMessage("正在加载文件...")
            point_cloud = self.file_loader.load_point_cloud(next_file)
            self.original_point_cloud = point_cloud
            self.processed_point_cloud = point_cloud
            self.current_file = next_file
            
            # 更新3D视图
            self.viewer_3d.set_point_cloud(point_cloud)
            
            # 恢复相机状态
            if camera_state:
                self.viewer_3d.set_camera_state(camera_state)
            
            # 检查并加载骨架
            skeleton_loaded = False
            
            # 检查新文件是否有对应骨架
            base_name = os.path.splitext(next_file)[0]
            skeleton_obj = f"{base_name}_skele.obj"
            skeleton_json = f"{base_name}_skele.json"
            
            if os.path.exists(skeleton_obj) or os.path.exists(skeleton_json):
                # 加载新文件的骨架
                self.skeleton_model = SkeletonModel()
                if os.path.exists(skeleton_json):
                    skeleton_data = self.file_loader.load_skeleton(skeleton_json)
                    self.skeleton_model.load_skeleton(skeleton_data)
                elif os.path.exists(skeleton_obj):
                    skeleton_data = self.file_loader.load_skeleton_from_obj(skeleton_obj)
                    self.skeleton_model.load_skeleton(skeleton_data)
                
                # 更新3D视图中的骨架
                skeleton_data = self.skeleton_model.get_skeleton_data()
                self.viewer_3d.set_skeleton(skeleton_data)
                
                # 更新关节点数量
                joint_count = len(skeleton_data.get('joints', {}))
                self.label_joints.setText(f"关节点: {joint_count}")
                skeleton_loaded = True
            
            # 如果新文件没有骨架，检查上一个文件是否有骨架
            if not skeleton_loaded and previous_file:
                prev_base_name = os.path.splitext(previous_file)[0]
                prev_skeleton_obj = f"{prev_base_name}_skele.obj"
                prev_skeleton_json = f"{prev_base_name}_skele.json"
                
                if os.path.exists(prev_skeleton_obj) or os.path.exists(prev_skeleton_json):
                    # 加载上一个文件的骨架
                    self.skeleton_model = SkeletonModel()
                    if os.path.exists(prev_skeleton_json):
                        skeleton_data = self.file_loader.load_skeleton(prev_skeleton_json)
                        self.skeleton_model.load_skeleton(skeleton_data)
                    elif os.path.exists(prev_skeleton_obj):
                        skeleton_data = self.file_loader.load_skeleton_from_obj(prev_skeleton_obj)
                        self.skeleton_model.load_skeleton(skeleton_data)
                    
                    # 更新3D视图中的骨架
                    skeleton_data = self.skeleton_model.get_skeleton_data()
                    self.viewer_3d.set_skeleton(skeleton_data)
                    
                    # 更新关节点数量
                    joint_count = len(skeleton_data.get('joints', {}))
                    self.label_joints.setText(f"关节点: {joint_count}")
                    skeleton_loaded = True
            
            # 如果都没有骨架，保持当前状态
            if not skeleton_loaded:
                # 保持当前骨架状态，只更新文件信息
                pass
            
            # 更新状态栏
            filename = os.path.basename(next_file)
            self.label_file.setText(f"当前文件: {filename}")
            self.label_points.setText(f"点数: {len(point_cloud)}")
            if not skeleton_loaded:
                self.label_joints.setText("关节点: 0")
            
            # 更新数据管理器
            self.data_manager.add_recent_file(next_file)
            self.data_manager.set_current_file(next_file)
            
            # 更新控制面板
            self.control_panel.update_point_info(point_cloud)
            self.control_panel.set_current_file(next_file)
            self.control_panel.update_recent_files(self.data_manager.get_recent_files())
            
            self.statusbar.showMessage("文件加载完成", 3000)
            
        except Exception as e:
            QMessageBox.critical(self, "加载错误", f"无法加载文件:\n{str(e)}")
            self.statusbar.showMessage("文件加载失败", 3000)
    
    def next_file(self):
        """打开下一个文件"""
        if not self.file_list:
            QMessageBox.information(self, "提示", "没有可切换的文件")
            return
        
        if self.current_file_index >= len(self.file_list) - 1:
            QMessageBox.information(self, "提示", "当前是最后一个文件")
            return
        
        # 保存当前相机状态
        camera_state = self.viewer_3d.get_camera_state()
        
        # 保存当前文件路径（切换前的文件）
        previous_file = self.current_file
        
        # 切换到下一个文件
        self.current_file_index += 1
        next_file = self.file_list[self.current_file_index]
        
        # 直接加载文件，不重新扫描文件夹
        try:
            self.statusbar.showMessage("正在加载文件...")
            point_cloud = self.file_loader.load_point_cloud(next_file)
            self.original_point_cloud = point_cloud
            self.processed_point_cloud = point_cloud
            self.current_file = next_file
            
            # 更新3D视图
            self.viewer_3d.set_point_cloud(point_cloud)
            
            # 恢复相机状态
            if camera_state:
                self.viewer_3d.set_camera_state(camera_state)
            
            # 检查并加载骨架
            skeleton_loaded = False
            
            # 检查新文件是否有对应骨架
            base_name = os.path.splitext(next_file)[0]
            skeleton_obj = f"{base_name}_skele.obj"
            skeleton_json = f"{base_name}_skele.json"
            
            if os.path.exists(skeleton_obj) or os.path.exists(skeleton_json):
                # 加载新文件的骨架
                self.skeleton_model = SkeletonModel()
                if os.path.exists(skeleton_json):
                    skeleton_data = self.file_loader.load_skeleton(skeleton_json)
                    self.skeleton_model.load_skeleton(skeleton_data)
                elif os.path.exists(skeleton_obj):
                    skeleton_data = self.file_loader.load_skeleton_from_obj(skeleton_obj)
                    self.skeleton_model.load_skeleton(skeleton_data)
                
                # 更新3D视图中的骨架
                skeleton_data = self.skeleton_model.get_skeleton_data()
                self.viewer_3d.set_skeleton(skeleton_data)
                
                # 更新关节点数量
                joint_count = len(skeleton_data.get('joints', {}))
                self.label_joints.setText(f"关节点: {joint_count}")
                skeleton_loaded = True
            
            # 如果新文件没有骨架，检查上一个文件是否有骨架
            if not skeleton_loaded and previous_file:
                prev_base_name = os.path.splitext(previous_file)[0]
                prev_skeleton_obj = f"{prev_base_name}_skele.obj"
                prev_skeleton_json = f"{prev_base_name}_skele.json"
                
                if os.path.exists(prev_skeleton_obj) or os.path.exists(prev_skeleton_json):
                    # 加载上一个文件的骨架
                    self.skeleton_model = SkeletonModel()
                    if os.path.exists(prev_skeleton_json):
                        skeleton_data = self.file_loader.load_skeleton(prev_skeleton_json)
                        self.skeleton_model.load_skeleton(skeleton_data)
                    elif os.path.exists(prev_skeleton_obj):
                        skeleton_data = self.file_loader.load_skeleton_from_obj(prev_skeleton_obj)
                        self.skeleton_model.load_skeleton(skeleton_data)
                    
                    # 更新3D视图中的骨架
                    skeleton_data = self.skeleton_model.get_skeleton_data()
                    self.viewer_3d.set_skeleton(skeleton_data)
                    
                    # 更新关节点数量
                    joint_count = len(skeleton_data.get('joints', {}))
                    self.label_joints.setText(f"关节点: {joint_count}")
                    skeleton_loaded = True
            
            # 如果都没有骨架，保持当前状态
            if not skeleton_loaded:
                # 保持当前骨架状态，只更新文件信息
                pass
            
            # 更新状态栏
            filename = os.path.basename(next_file)
            self.label_file.setText(f"当前文件: {filename}")
            self.label_points.setText(f"点数: {len(point_cloud)}")
            if not skeleton_loaded:
                self.label_joints.setText("关节点: 0")
            
            # 更新数据管理器
            self.data_manager.add_recent_file(next_file)
            self.data_manager.set_current_file(next_file)
            
            # 更新控制面板
            self.control_panel.update_point_info(point_cloud)
            self.control_panel.set_current_file(next_file)
            self.control_panel.update_recent_files(self.data_manager.get_recent_files())
            
            self.statusbar.showMessage("文件加载完成", 3000)
            
        except Exception as e:
            QMessageBox.critical(self, "加载错误", f"无法加载文件:\n{str(e)}")
            self.statusbar.showMessage("文件加载失败", 3000)
    

    
    def import_skeleton_file(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "导入骨架文件", "",
            "骨架文件 (*.obj)"
        )
        if file_path:
            try:
                # 从OBJ文件加载骨架数据
                skeleton_data = self.file_loader.load_skeleton_from_obj(file_path)
                
                # 尝试加载同名的JSON文件（如果存在）
                json_path = file_path.replace('.obj', '.json')
                if os.path.exists(json_path):
                    json_data = self.file_loader.load_skeleton(json_path)
                    # 使用JSON文件中的关节名称和骨骼连接关系
                    if 'joints' in json_data and json_data['joints']:
                        skeleton_data['joints'] = json_data['joints']
                    if 'bones' in json_data and json_data['bones']:
                        skeleton_data['bones'] = json_data['bones']
                    QMessageBox.information(self, "导入成功", 
                        f"骨架文件已导入:\n{os.path.basename(file_path)}\n{os.path.basename(json_path)}")
                else:
                    QMessageBox.information(self, "导入成功", 
                        f"骨架文件已导入:\n{os.path.basename(file_path)}\n(未找到对应的JSON文件)")
                
                self.skeleton_data = skeleton_data
                self.skeleton_model.load_skeleton(skeleton_data)
                self.viewer_3d.set_skeleton(skeleton_data)
                self.label_joints.setText(f"关节点: {len(skeleton_data.get('joints', {}))}")
                
                # 清空撤销栈，因为这是新导入的骨架
                self.undo_stack.clear()
                self.redo_stack.clear()
                
                # 保存初始状态到撤销栈
                self.save_undo_state()
            except Exception as e:
                QMessageBox.critical(self, "导入错误", f"无法导入骨架文件:\n{str(e)}")
    
    def export_annotation(self):
        if not self.skeleton_data:
            QMessageBox.warning(self, "提示", "没有可导出的骨架数据")
            return
            
        # 获取"0"文件夹路径（假设在当前工作目录下）
        base_dir = os.path.join(os.getcwd(), "0")
        export_dir = os.path.join(base_dir, "测试结果")
        
        # 创建目录（如果不存在）
        os.makedirs(export_dir, exist_ok=True)
        
        # 获取当前点云文件名作为基础名
        if self.current_file:
            base_name = os.path.splitext(os.path.basename(self.current_file))[0]
        else:
            base_name = "annotation"
            
        try:
            # 准备骨架数据
            annotation = {
                'joints': self.skeleton_model.get_joints(),
                'bones': self.skeleton_model.get_bones()
            }
            
            # 保存OBJ文件（骨架点云文件）
            obj_path = os.path.join(export_dir, f"{base_name}_skele.obj")
            self.file_saver.export(annotation, obj_path, "OBJ文件 (*.obj)")
            
            # 保存JSON文件（骨架文件）
            json_path = os.path.join(export_dir, f"{base_name}_skele.json")
            self.file_saver.export(annotation, json_path, "JSON文件 (*.json)")
            
            QMessageBox.information(self, "成功", f"标注结果已导出至:\n{export_dir}\n\n已保存文件:\n- {base_name}_skele.obj (骨架点云)\n- {base_name}_skele.json (骨架数据)")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"无法导出标注结果:\n{str(e)}")
    
    def undo(self):
        if self.undo_stack:
            state = self.undo_stack.pop()
            self.redo_stack.append(self.skeleton_model.get_state())
            self.skeleton_model.restore_state(state)
            self.viewer_3d.update_skeleton(self.skeleton_model.get_skeleton_data())
    
    def redo(self):
        if self.skeleton_model.has_original():
            # 保存当前状态到撤销栈
            self.save_undo_state()
            # 恢复到原始状态
            self.skeleton_model.reset_to_original()
            self.skeleton_data = self.skeleton_model.get_skeleton_data()
            self.viewer_3d.update_skeleton(self.skeleton_data)
            # 清空撤销栈和重做栈
            self.undo_stack.clear()
            self.redo_stack.clear()
    
    def reset_view(self, view_type="3d"):
        # 重置原点位置
        self.viewer_3d.set_origin_position([0, 0, 0])
        # 设置对应的视图
        self.viewer_3d.set_camera_view(view_type)
    
    def set_view(self, view_type):
        self.viewer_3d.set_camera_view(view_type)
    
    def on_view_changed(self, text):
        view_map = {
            "3D视图": "3d",
            "正视图": "front",
            "后视图": "back",
            "侧视图": "side",
            "左视图": "left",
            "俯视图": "top",
            "仰视图": "bottom"
        }
        self.set_view(view_map.get(text, "3d"))
    

    
    def show_denoise_dialog(self):
        self.control_panel.show_denoise_settings()
    
    def show_downsampling_dialog(self):
        self.control_panel.show_downsampling_settings()
    
    def reset_point_cloud(self):
        if self.original_point_cloud is not None:
            self.processed_point_cloud = self.original_point_cloud.copy()
            self.viewer_3d.set_point_cloud(self.processed_point_cloud)
            self.label_points.setText(f"点数: {len(self.processed_point_cloud)}")
    
    def apply_denoising(self, params):
        if self.processed_point_cloud is None:
            return
        
        self.save_undo_state()
        self.processed_point_cloud = self.denoising.apply(
            self.processed_point_cloud,
            params.get('knn', 20),
            params.get('std_ratio', 2.0)
        )
        self.viewer_3d.set_point_cloud(self.processed_point_cloud)
        self.label_points.setText(f"点数: {len(self.processed_point_cloud)}")
    
    def apply_downsampling(self, params):
        if self.processed_point_cloud is None:
            return
        
        self.processed_point_cloud = self.downsampling.apply(
            self.processed_point_cloud,
            params.get('voxel_size', 0.01)
        )
        self.viewer_3d.set_point_cloud(self.processed_point_cloud)
        self.label_points.setText(f"点数: {len(self.processed_point_cloud)}")
    
    def undo_preprocessing(self):
        """撤销点云预处理操作"""
        # 尝试从去噪历史中恢复
        denoised_points = self.denoising.undo()
        if denoised_points is not None:
            self.processed_point_cloud = denoised_points
            self.viewer_3d.set_point_cloud(self.processed_point_cloud)
            self.label_points.setText(f"点数: {len(self.processed_point_cloud)}")
            return
        
        # 尝试从降采样历史中恢复
        downsampled_points = self.downsampling.undo()
        if downsampled_points is not None:
            self.processed_point_cloud = downsampled_points
            self.viewer_3d.set_point_cloud(self.processed_point_cloud)
            self.label_points.setText(f"点数: {len(self.processed_point_cloud)}")
            return
    
    def redo_preprocessing(self):
        """重做点云预处理操作"""
        # 目前点云预处理类没有实现重做功能
        pass
    
    def generate_default_skeleton(self):
        if self.processed_point_cloud is None:
            QMessageBox.warning(self, "提示", "请先加载点云文件")
            return
        
        # 计算点云中心点和边界（使用百分位数方法处理离群点）
        import numpy as np
        
        # 计算点云中心点
        center = np.mean(self.processed_point_cloud, axis=0).tolist()
        
        # 使用百分位数计算边界，避免离群点影响
        min_bounds = np.percentile(self.processed_point_cloud, 5, axis=0)
        max_bounds = np.percentile(self.processed_point_cloud, 95, axis=0)
        
        # 计算点云大小
        size = max_bounds - min_bounds
        scale = np.max(size) / 2.0  # 人体高度大约是点云高度的一半
        
        # 生成默认骨架，使用点云中心点作为原点
        self.skeleton_model.generate_default(center, self.processed_point_cloud, scale)
        self.skeleton_data = self.skeleton_model.get_skeleton_data()
        self.viewer_3d.set_skeleton(self.skeleton_data)
        self.label_joints.setText(f"关节点: {len(self.skeleton_data.get('joints', {}))}")
        
        # 清空撤销栈，因为这是新的骨架
        self.undo_stack.clear()
        self.redo_stack.clear()
        
        # 保存初始状态到撤销栈
        self.save_undo_state()
        
        self.skeleton_editor = SkeletonEditor(self.skeleton_model, self.viewer_3d)
    
    def auto_annotate(self):
        """自动标注：从已有的skeleton文件、轮廓匹配或深度学习模型加载标注数据"""
        if self.current_file is None:
            QMessageBox.warning(self, "提示", "请先加载点云文件")
            return

        # 查找对应的skeleton文件
        skeleton_path = self.file_loader.find_skeleton_file(self.current_file)

        if skeleton_path is not None:
            # 找到骨架文件，加载它
            self._load_skeleton_from_file(skeleton_path)
        else:
            # 没有找到骨架文件，尝试基于轮廓的自动标注
            if self.action_enable_contour_annotate.isChecked():
                if self._auto_annotate_with_contour():
                    return

                QMessageBox.warning(self, "提示",
                    "未找到对应的骨架文件，轮廓自动标注失败\n\n"
                    "系统将使用默认方法生成骨架")
                self.generate_default_skeleton()
            else:
                self.generate_default_skeleton()

    def _auto_annotate_with_contour(self):
        """使用基于轮廓的自动标注（结合姿态分类与模板匹配）"""
        try:
            import os

            # 检查是否有处理过的点云数据
            if self.processed_point_cloud is None:
                QMessageBox.warning(self, "提示", "请先加载点云文件")
                return False

            if len(self.processed_point_cloud) < 100:
                QMessageBox.warning(self, "提示", "点云点数过少，无法进行轮廓自动标注")
                return False

            # 获取当前骨架数据（如果有）
            initial_joints = None
            if self.skeleton_data is not None and 'joints' in self.skeleton_data and len(self.skeleton_data['joints']) > 0:
                initial_joints = self.skeleton_data['joints'].copy()

            # 使用基于轮廓的标注器进行调整（结合姿态检测）
            adjusted_joints = self.contour_annotator.annotate_with_pose_detection(
                self.processed_point_cloud,
                initial_joints=initial_joints,
                enable_auto=True
            )

            # 更新骨架数据
            skeleton_data = {
                'joints': adjusted_joints,
                'bones': self.skeleton_model.bones if hasattr(self.skeleton_model, 'bones') else []
            }

            self.skeleton_model.load_skeleton(skeleton_data)
            self.skeleton_data = self.skeleton_model.get_skeleton_data()
            self.viewer_3d.set_skeleton(self.skeleton_data)
            self.label_joints.setText(f"关节点: {len(self.skeleton_data.get('joints', {}))}")

            # 清空撤销栈
            self.undo_stack.clear()
            self.redo_stack.clear()

            # 保存初始状态到撤销栈
            self.save_undo_state()

            # 重新初始化骨架编辑器
            self.skeleton_editor = SkeletonEditor(self.skeleton_model, self.viewer_3d)

            QMessageBox.information(self, "自动标注",
                "已使用轮廓匹配方法完成自动标注\n"
                "该方法根据点云投影轮廓调整骨架节点位置")

            return True

        except Exception as e:
            QMessageBox.warning(self, "轮廓自动标注失败",
                f"使用轮廓自动标注时出错:\n{str(e)}")
            return False

    def _load_skeleton_from_file(self, skeleton_path):
        """从骨架文件加载标注数据"""
        try:
            import os
            import json
            
            # 根据文件类型选择加载方法
            if skeleton_path.endswith('.json'):
                # 尝试加载数字索引格式的JSON文件
                if '_skeleton.json' in skeleton_path or '_skele.json' in skeleton_path:
                    # 检查是数字索引格式还是英文名称格式
                    with open(skeleton_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        joints = data.get('joints', {})
                        
                        # 检查关节点键的类型（数字索引 vs 英文名称）
                        sample_keys = list(joints.keys())[:5]
                        if all(key.isdigit() for key in sample_keys):
                            # 数字索引格式，使用专门的加载方法
                            skeleton_data = self.file_loader.load_skeleton_with_index(skeleton_path)
                            QMessageBox.information(self, "自动标注",
                                f"已从骨架文件加载标注数据\n"
                                f"文件: {os.path.basename(skeleton_path)}")
                        else:
                            # 已经是英文名称格式
                            skeleton_data = self.file_loader.load_skeleton(skeleton_path)
                            QMessageBox.information(self, "自动标注",
                                f"已从骨架文件加载标注数据\n"
                                f"文件: {os.path.basename(skeleton_path)}")
                else:
                    skeleton_data = self.file_loader.load_skeleton(skeleton_path)
            else:
                # OBJ文件
                skeleton_data = self.file_loader.load_skeleton_from_obj(skeleton_path)
            
            # 更新骨架数据
            self.skeleton_model.load_skeleton(skeleton_data)
            self.skeleton_data = self.skeleton_model.get_skeleton_data()
            self.viewer_3d.set_skeleton(self.skeleton_data)
            self.label_joints.setText(f"关节点: {len(self.skeleton_data.get('joints', {}))}")
            
            # 清空撤销栈
            self.undo_stack.clear()
            self.redo_stack.clear()
            
            # 保存初始状态到撤销栈
            self.save_undo_state()
            
            # 重新初始化骨架编辑器
            self.skeleton_editor = SkeletonEditor(self.skeleton_model, self.viewer_3d)
            
        except Exception as e:
            QMessageBox.critical(self, "自动标注失败",
                f"加载骨架文件时出错:\n{str(e)}\n\n"
                f"将使用默认方法生成骨架")
            # 出错时使用默认方法
            self.generate_default_skeleton()
    
    def reset_skeleton(self):
        if self.skeleton_model.has_original():
            self.save_undo_state()
            self.skeleton_model.reset_to_original()
            self.skeleton_data = self.skeleton_model.get_skeleton_data()
            self.viewer_3d.update_skeleton(self.skeleton_data)
    
    def auto_align_symmetric(self):
        """自动对称Z轴对齐"""
        if not self.skeleton_data:
            QMessageBox.warning(self, "提示", "请先生成骨架")
            return
        
        # 获取选中的关节点
        selected_joint = self.control_panel.get_selected_joint()
        
        self.save_undo_state()
        self.skeleton_model.symmetric_z_unify(selected_joint)
        self.skeleton_data = self.skeleton_model.get_skeleton_data()
        self.viewer_3d.update_skeleton(self.skeleton_data)
    
    def apply_joint_position(self, position):
        """应用关节点位置"""
        selected_joint = self.control_panel.get_selected_joint()
        if not selected_joint:
            QMessageBox.warning(self, "提示", "请先选择一个关节点")
            return
        
        if not self.skeleton_data:
            QMessageBox.warning(self, "提示", "请先生成骨架")
            return
        
        self.save_undo_state()
        self.skeleton_model.update_joint_position(selected_joint, position)
        self.skeleton_data = self.skeleton_model.get_skeleton_data()
        self.viewer_3d.update_skeleton(self.skeleton_data)
    
    def update_skeleton(self, skeleton_data):
        # 只有在非拖动状态下才保存撤销状态
        if not self.is_dragging:
            self.save_undo_state()
        self.skeleton_model.update_joints(skeleton_data.get('joints', {}))
        self.skeleton_data = self.skeleton_model.get_skeleton_data()
        self.viewer_3d.update_skeleton(self.skeleton_data)
    
    def on_joint_drag_started(self, joint_name, initial_state):
        # 开始拖动时保存初始状态
        self.dragging_joint = joint_name
        self.drag_initial_state = initial_state
        self.is_dragging = True
        
        # 保存拖动前的状态到撤销栈
        self.save_undo_state()
    
    def on_joint_drag_ended(self, joint_name, final_state):
        # 结束拖动
        self.is_dragging = False
        
        # 检查是否有实际移动
        if self.drag_initial_state:
            initial_joints = self.drag_initial_state.get('joints', {})
            final_joints = final_state.get('joints', {})
            
            # 检查所有关节的位置是否有变化
            moved = False
            for joint, position in final_joints.items():
                if joint in initial_joints:
                    # 检查位置是否有变化
                    for i in range(3):
                        if abs(position[i] - initial_joints[joint][i]) > 0.001:
                            moved = True
                            break
                    if moved:
                        break
            
            if not moved:
                # 如果没有移动，从撤销栈中移除刚才保存的状态
                if self.undo_stack:
                    self.undo_stack.pop()
        
        # 重置拖动状态
        self.dragging_joint = None
        self.drag_initial_state = None
    
    def on_joint_clicked(self, joint_name):
        """处理关节点点击事件"""
        print(f"收到关节点点击事件: {joint_name}")
        # 更新控制面板中的关节点选中状态
        print(f"调用select_joint: {joint_name}")
        self.control_panel.select_joint(joint_name)
        
        # 更新关节点位置输入框
        if joint_name in self.skeleton_data.get('joints', {}):
            position = self.skeleton_data['joints'][joint_name]
            print(f"调用set_joint_position: {position}")
            self.control_panel.set_joint_position(position)
        
        # 重置拖动状态
        self.dragging_joint = None
        self.drag_initial_state = None
    
    def save_undo_state(self):
        if len(self.undo_stack) >= UNDO_STACK_SIZE:
            self.undo_stack.pop(0)
        self.undo_stack.append(self.skeleton_model.get_state())
        self.redo_stack.clear()
    
    def show_about(self):
        QMessageBox.about(
            self, "关于",
            f"{PROJECT_NAME}\n"
            f"版本: {PROJECT_VERSION}\n\n"
            "面向人体点云的三维姿态标注工具\n"
            "用于人体点云数据的关节点标注与骨架构建"
        )
    
    def start_point_cloud_animation(self):
        """开始人体点云动画"""
        if not self.current_file:
            QMessageBox.information(self, "提示", "请先打开一个点云文件")
            return
        
        # 获取当前文件夹中的所有点云文件
        self._scan_current_folder(self.current_file)
        
        if len(self.file_list) < 2:
            QMessageBox.information(self, "提示", "当前文件夹中文件数量不足，无法播放动画")
            return
        
        # 创建并显示动画播放窗口
        animation_window = AnimationWindow(self.file_list, is_skeleton=False, parent=self)
        animation_window.show()
        
        self.statusbar.showMessage("已打开人体点云动画窗口")
    
    def start_skeleton_animation(self):
        """开始骨骼点云动画"""
        if not self.current_file:
            QMessageBox.information(self, "提示", "请先打开一个点云文件")
            return
        
        # 获取当前文件夹中的所有点云文件
        self._scan_current_folder(self.current_file)
        
        if len(self.file_list) < 2:
            QMessageBox.information(self, "提示", "当前文件夹中文件数量不足，无法播放动画")
            return
        
        # 过滤出有对应骨架文件的点云文件
        valid_files = []
        for file_path in self.file_list:
            base_name = os.path.splitext(file_path)[0]
            skeleton_obj = f"{base_name}_skele.obj"
            skeleton_json = f"{base_name}_skele.json"
            if os.path.exists(skeleton_obj) or os.path.exists(skeleton_json):
                valid_files.append(file_path)
        
        if not valid_files:
            QMessageBox.information(self, "提示", "当前文件夹中没有对应的骨架文件，无法播放骨骼点云动画")
            return
        
        # 检查当前文件是否在有效文件列表中，如果不在，从第一个有效文件开始
        if self.current_file not in valid_files:
            # 从第一个有骨架文件的点云开始
            self.current_file = valid_files[0]
        
        # 创建并显示动画播放窗口
        animation_window = AnimationWindow(valid_files, is_skeleton=True, parent=self)
        animation_window.show()
        
        self.statusbar.showMessage("已打开骨骼点云动画窗口")
    

    
    def closeEvent(self, event):
        if self.data_manager.has_unsaved_changes():
            reply = QMessageBox.question(
                self, "退出确认",
                "有未保存的更改，确定要退出吗？",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.No:
                event.ignore()
                return
        event.accept()


class AnimationWindow(QMainWindow):
    """动画播放窗口"""
    def __init__(self, animation_files, is_skeleton=False, parent=None):
        super().__init__(parent)
        self.setWindowTitle("动画播放" if not is_skeleton else "骨骼点云动画")
        self.setMinimumSize(1000, 800)
        
        self.animation_files = animation_files
        self.is_skeleton = is_skeleton
        self.current_animation_index = 0
        self.is_animation_playing = False
        self.animation_speed = 30  # 帧率
        self.animation_timer = None
        self.is_first_frame = True  # 标记是否是第一帧
        
        self.file_loader = FileLoader()
        self.skeleton_model = SkeletonModel()
        
        # 初始化UI
        self._init_ui()
        
        # 启动动画
        self.start_animation()
    
    def _init_ui(self):
        """初始化UI"""
        # 中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 主布局
        main_layout = QVBoxLayout(central_widget)
        
        # 3D视图
        self.viewer_3d = Viewer3DWidget()
        main_layout.addWidget(self.viewer_3d)
        
        # 控制面板
        control_layout = QHBoxLayout()
        
        # 播放/暂停按钮
        self.btn_play_pause = QPushButton("暂停")
        self.btn_play_pause.clicked.connect(self.toggle_animation)
        control_layout.addWidget(self.btn_play_pause)
        
        # 停止按钮
        self.btn_stop = QPushButton("停止")
        self.btn_stop.clicked.connect(self.stop_animation)
        control_layout.addWidget(self.btn_stop)
        
        # 速度控制
        control_layout.addWidget(QLabel("速度:"))
        self.speed_slider = QSlider(Qt.Horizontal)
        self.speed_slider.setRange(1, 60)
        self.speed_slider.setValue(self.animation_speed)
        self.speed_slider.valueChanged.connect(self.set_animation_speed)
        control_layout.addWidget(self.speed_slider)
        
        # 循环播放
        self.checkbox_loop = QCheckBox("循环播放")
        self.checkbox_loop.setChecked(True)
        control_layout.addWidget(self.checkbox_loop)
        
        # 状态栏
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        
        main_layout.addLayout(control_layout)
    
    def start_animation(self):
        """开始动画"""
        if not self.animation_files:
            QMessageBox.information(self, "提示", "没有动画文件")
            return
        
        self.is_animation_playing = True
        self.animation_timer = QTimer(self)
        self.animation_timer.timeout.connect(self.update_animation)
        self.animation_timer.start(1000 // self.animation_speed)
        
        self.btn_play_pause.setText("暂停")
        self.status_bar.showMessage("动画播放中...")
    
    def toggle_animation(self):
        """切换动画播放状态"""
        if self.is_animation_playing:
            # 暂停
            if self.animation_timer:
                self.animation_timer.stop()
            self.is_animation_playing = False
            self.btn_play_pause.setText("播放")
            self.status_bar.showMessage("动画已暂停")
        else:
            # 继续
            if self.animation_timer:
                self.animation_timer.start(1000 // self.animation_speed)
            self.is_animation_playing = True
            self.btn_play_pause.setText("暂停")
            self.status_bar.showMessage("动画播放中...")
    
    def stop_animation(self):
        """停止动画"""
        if self.animation_timer:
            self.animation_timer.stop()
            self.animation_timer = None
        
        self.is_animation_playing = False
        self.current_animation_index = 0
        self.btn_play_pause.setText("播放")
        self.status_bar.showMessage("动画已停止")
    
    def set_animation_speed(self, speed):
        """设置动画速度"""
        self.animation_speed = speed
        if self.animation_timer and self.is_animation_playing:
            self.animation_timer.stop()
            self.animation_timer.start(1000 // self.animation_speed)
    
    def update_animation(self):
        """更新动画"""
        if not self.is_animation_playing or not self.animation_files:
            return
        
        # 加载当前帧
        current_file = self.animation_files[self.current_animation_index]
        try:
            # 加载点云
            point_cloud = self.file_loader.load_point_cloud(current_file)
            
            # 更新3D视图
            self.viewer_3d.set_point_cloud(point_cloud)
            
            # 根据是否是第一帧决定如何居中点云
            if self.is_first_frame:
                # 第一帧：使用完整的居中函数，初始化相机位置
                self.viewer_3d.web_view.page().runJavaScript("centerAndScalePointCloud();")
                self.is_first_frame = False
            else:
                # 后续帧：只居中点云，保持相机位置
                self.viewer_3d.web_view.page().runJavaScript("centerPointCloudForAnimation();")
            
            # 如果是骨骼点云动画，加载对应的骨架
            if self.is_skeleton:
                base_name = os.path.splitext(current_file)[0]
                skeleton_obj = f"{base_name}_skele.obj"
                skeleton_json = f"{base_name}_skele.json"
                
                if os.path.exists(skeleton_obj) or os.path.exists(skeleton_json):
                    # 加载骨架
                    self.skeleton_model = SkeletonModel()
                    if os.path.exists(skeleton_json):
                        # 使用FileLoader加载JSON文件
                        skeleton_data = self.file_loader.load_skeleton(skeleton_json)
                        self.skeleton_model.load_skeleton(skeleton_data)
                    elif os.path.exists(skeleton_obj):
                        # 使用FileLoader加载OBJ文件
                        skeleton_data = self.file_loader.load_skeleton_from_obj(skeleton_obj)
                        self.skeleton_model.load_skeleton(skeleton_data)
                    
                    # 更新3D视图中的骨架
                    skeleton_data = self.skeleton_model.get_skeleton_data()
                    self.viewer_3d.set_skeleton(skeleton_data)
            
            # 更新状态栏
            filename = os.path.basename(current_file)
            self.status_bar.showMessage(f"正在播放: {filename} ({self.current_animation_index + 1}/{len(self.animation_files)})")
            
            # 移动到下一帧
            self.current_animation_index += 1
            
            # 检查是否循环播放
            if self.current_animation_index >= len(self.animation_files):
                if self.checkbox_loop.isChecked():
                    self.current_animation_index = 0
                    # 循环播放时不重置摄像头位置
                else:
                    self.stop_animation()
                    return
            
        except Exception as e:
            QMessageBox.critical(self, "动画播放错误", f"无法加载动画帧:\n{str(e)}")
            self.stop_animation()
    
    def closeEvent(self, event):
        """关闭事件"""
        # 停止动画播放
        if self.is_animation_playing:
            self.stop_animation()
        event.accept()
