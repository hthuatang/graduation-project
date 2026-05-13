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

from src.ui.widgets.viewer3d import Viewer3DWidget
from src.ui.widgets.control_panel import ControlPanel
from src.modules.file_manager.file_loader import FileLoader
from src.modules.file_manager.file_saver import FileSaver
from src.modules.file_manager.data_manager import DataManager
from src.modules.preprocessing.denoising import PointCloudDenoising
from src.modules.preprocessing.downsampling import PointCloudDownsampling
from src.modules.skeleton.skeleton_model import SkeletonModel
from src.modules.skeleton.skeleton_editor import SkeletonEditor
from src.modules.animation.animator import Animator
from src.core.constants import *


class MainWindow(QMainWindow):
    point_cloud_loaded = pyqtSignal(object)
    skeleton_updated = pyqtSignal(dict)
    annotation_saved = pyqtSignal()
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"{PROJECT_NAME} v{PROJECT_VERSION}")
        self.setMinimumSize(1200, 800)
        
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
        
        self.action_open_batch = QAction("批量打开点云文件...", self)
        file_menu.addAction(self.action_open_batch)
        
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
        
        self.action_front_view = QAction("正视图", self)
        view_menu.addAction(self.action_front_view)
        
        self.action_side_view = QAction("侧视图", self)
        view_menu.addAction(self.action_side_view)
        
        self.action_top_view = QAction("俯视图", self)
        view_menu.addAction(self.action_top_view)
        
        self.action_3d_view = QAction("3D透视图", self)
        view_menu.addAction(self.action_3d_view)
        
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
        self.combo_view.addItems(["3D视图", "正视图", "侧视图", "俯视图"])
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
        self.action_open_batch.triggered.connect(self.open_batch_files)
        self.action_import_skeleton.triggered.connect(self.import_skeleton_file)
        self.action_export.triggered.connect(self.export_annotation)
        self.action_exit.triggered.connect(self.close)
        
        self.action_undo.triggered.connect(self.undo)
        self.action_redo.triggered.connect(self.redo)
        
        self.action_reset_view.triggered.connect(self.reset_view)
        self.action_front_view.triggered.connect(lambda: self.set_view("front"))
        self.action_side_view.triggered.connect(lambda: self.set_view("side"))
        self.action_top_view.triggered.connect(lambda: self.set_view("top"))
        self.action_3d_view.triggered.connect(lambda: self.set_view("3d"))
        
        self.action_denoise.triggered.connect(self.show_denoise_dialog)
        self.action_downsampling.triggered.connect(self.show_downsampling_dialog)
        self.action_reset_pointcloud.triggered.connect(self.reset_point_cloud)
        
        self.action_generate_skeleton.triggered.connect(self.generate_default_skeleton)
        self.action_reset_skeleton.triggered.connect(self.reset_skeleton)
        
        self.action_about.triggered.connect(self.show_about)
        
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
    
    def open_batch_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "批量打开点云文件", "",
            "点云文件 (*.obj *.txt)"
        )
        if files:
            self.load_batch_files(files)
    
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
            
            # 不自动生成骨架，需要用户手动生成
            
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
        
        # 扫描文件夹，只添加与当前文件扩展名相同的文件
        self.file_list = []
        for filename in os.listdir(self.current_folder):
            # 确保只处理文件，不处理文件夹
            file_path_full = os.path.join(self.current_folder, filename)
            file_path_full = os.path.abspath(file_path_full)
            if os.path.isfile(file_path_full):
                ext = os.path.splitext(filename)[1].lower()
                if ext == current_ext:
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
            
            # 更新状态栏
            filename = os.path.basename(next_file)
            self.label_file.setText(f"当前文件: {filename}")
            self.label_points.setText(f"点数: {len(point_cloud)}")
            self.label_joints.setText("关节点: 0")
            
            # 不自动生成骨架，需要用户手动生成
            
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
            
            # 更新状态栏
            filename = os.path.basename(next_file)
            self.label_file.setText(f"当前文件: {filename}")
            self.label_points.setText(f"点数: {len(point_cloud)}")
            self.label_joints.setText("关节点: 0")
            
            # 不自动生成骨架，需要用户手动生成
            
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
    
    def load_batch_files(self, files):
        for file_path in files:
            try:
                point_cloud = self.file_loader.load_point_cloud(file_path)
                self.data_manager.add_file(point_cloud, file_path)
            except Exception as e:
                print(f"加载文件失败: {file_path}, 错误: {e}")
        
        if files:
            self.load_point_cloud(files[0])
    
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
            "侧视图": "side",
            "俯视图": "top"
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
        
        self.save_undo_state()
        self.processed_point_cloud = self.downsampling.apply(
            self.processed_point_cloud,
            params.get('voxel_size', 0.01)
        )
        self.viewer_3d.set_point_cloud(self.processed_point_cloud)
        self.label_points.setText(f"点数: {len(self.processed_point_cloud)}")
    
    def generate_default_skeleton(self):
        if self.processed_point_cloud is None:
            QMessageBox.warning(self, "提示", "请先加载点云文件")
            return
        
        origin = self.viewer_3d.get_origin_position()
        self.skeleton_model.generate_default(origin, self.processed_point_cloud)
        self.skeleton_data = self.skeleton_model.get_skeleton_data()
        self.viewer_3d.set_skeleton(self.skeleton_data)
        self.label_joints.setText(f"关节点: {len(self.skeleton_data.get('joints', {}))}")
        
        # 清空撤销栈，因为这是新的骨架
        self.undo_stack.clear()
        self.redo_stack.clear()
        
        # 保存初始状态到撤销栈
        self.save_undo_state()
        
        self.skeleton_editor = SkeletonEditor(self.skeleton_model, self.viewer_3d)
    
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
