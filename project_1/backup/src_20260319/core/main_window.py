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
        
        self.action_save = QAction("保存", self)
        self.action_save.setShortcut(QKeySequence.Save)
        file_menu.addAction(self.action_save)
        
        self.action_save_as = QAction("另存为...", self)
        self.action_save_as.setShortcut(QKeySequence.SaveAs)
        file_menu.addAction(self.action_save_as)
        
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
        
        self.btn_save = QPushButton("保存")
        self.btn_save.setMaximumWidth(60)
        self.main_toolbar.addAction(self.action_save)
        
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
        self.action_save.triggered.connect(self.save_annotation)
        self.action_save_as.triggered.connect(self.save_annotation_as)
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
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo.clicked.connect(self.redo)
        
        self.control_panel.denoise_requested.connect(self.apply_denoising)
        self.control_panel.downsampling_requested.connect(self.apply_downsampling)
        self.control_panel.skeleton_updated.connect(self.update_skeleton)
        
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
    
    def load_point_cloud(self, file_path):
        try:
            self.statusbar.showMessage("正在加载文件...")
            point_cloud = self.file_loader.load_point_cloud(file_path)
            self.original_point_cloud = point_cloud
            self.processed_point_cloud = point_cloud
            self.current_file = file_path
            
            # 更新3D视图
            self.viewer_3d.set_point_cloud(point_cloud)
            self.viewer_3d.reset_camera()  # 重置视图视角
            self.viewer_3d.set_camera_view('3d')  # 强制刷新为3D视图
            
            # 更新控制面板
            self.control_panel.update_point_info(point_cloud)
            self.control_panel.set_current_file(file_path)
            self.control_panel.update_recent_files(self.data_manager.get_recent_files())
            
            # 更新状态栏
            filename = os.path.basename(file_path)
            self.label_file.setText(f"当前文件: {filename}")
            self.label_points.setText(f"点数: {len(point_cloud)}")
            self.label_joints.setText("关节点: 0")
            
            # 不自动生成骨架，需要用户手动生成
            
            # 更新数据管理器
            self.data_manager.add_recent_file(file_path)
            self.data_manager.set_current_file(file_path)
            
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
            "骨架文件 (*.json)"
        )
        if file_path:
            try:
                skeleton_data = self.file_loader.load_skeleton(file_path)
                self.skeleton_data = skeleton_data
                self.skeleton_model.load_skeleton(skeleton_data)
                self.viewer_3d.set_skeleton(skeleton_data)
                self.label_joints.setText(f"关节点: {len(skeleton_data.get('joints', {}))}")
            except Exception as e:
                QMessageBox.critical(self, "导入错误", f"无法导入骨架文件:\n{str(e)}")
    
    def save_annotation(self):
        if not self.current_file:
            QMessageBox.warning(self, "保存提示", "请先加载点云文件")
            return
        
        try:
            annotation = {
                'file': self.current_file,
                'joints': self.skeleton_model.get_joints(),
                'bones': self.skeleton_model.get_bones(),
                'point_cloud': self.processed_point_cloud.tolist() if self.processed_point_cloud is not None else None
            }
            save_path = self.data_manager.save_annotation(annotation, self.current_file)
            self.statusbar.showMessage(f"已保存: {save_path}", 3000)
        except Exception as e:
            QMessageBox.critical(self, "保存错误", f"保存失败:\n{str(e)}")
    
    def save_annotation_as(self):
        if not self.current_file:
            QMessageBox.warning(self, "保存提示", "请先加载点云文件")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存标注", "",
            "JSON文件 (*.json);;XML文件 (*.xml)"
        )
        if file_path:
            try:
                annotation = {
                    'file': self.current_file,
                    'joints': self.skeleton_model.get_joints(),
                    'bones': self.skeleton_model.get_bones(),
                    'point_cloud': self.processed_point_cloud.tolist() if self.processed_point_cloud is not None else None
                }
                self.file_saver.save(annotation, file_path)
                self.statusbar.showMessage(f"已保存: {file_path}", 3000)
            except Exception as e:
                QMessageBox.critical(self, "保存错误", f"保存失败:\n{str(e)}")
    
    def export_annotation(self):
        file_path, file_type = QFileDialog.getSaveFileName(
            self, "导出标注结果", "",
            "JSON文件 (*.json);;XML文件 (*.xml);;PLY文件 (*.ply)"
        )
        if file_path:
            try:
                annotation = {
                    'joints': self.skeleton_model.get_joints(),
                    'bones': self.skeleton_model.get_bones()
                }
                self.file_saver.export(annotation, file_path, file_type)
                QMessageBox.information(self, "导出成功", f"标注结果已导出至:\n{file_path}")
            except Exception as e:
                QMessageBox.critical(self, "导出错误", f"导出失败:\n{str(e)}")
    
    def undo(self):
        if self.undo_stack:
            state = self.undo_stack.pop()
            self.redo_stack.append(self.skeleton_model.get_state())
            self.skeleton_model.restore_state(state)
            self.viewer_3d.update_skeleton(self.skeleton_model.get_skeleton_data())
    
    def redo(self):
        if self.redo_stack:
            state = self.redo_stack.pop()
            self.undo_stack.append(self.skeleton_model.get_state())
            self.skeleton_model.restore_state(state)
            self.viewer_3d.update_skeleton(self.skeleton_model.get_skeleton_data())
    
    def reset_view(self):
        self.viewer_3d.reset_camera()
    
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
        
        center = self.processed_point_cloud.mean(axis=0)
        self.skeleton_model.generate_default(center, self.processed_point_cloud)
        self.skeleton_data = self.skeleton_model.get_skeleton_data()
        self.viewer_3d.set_skeleton(self.skeleton_data)
        self.label_joints.setText(f"关节点: {len(self.skeleton_data.get('joints', {}))}")
        
        self.skeleton_editor = SkeletonEditor(self.skeleton_model, self.viewer_3d)
    
    def reset_skeleton(self):
        if self.skeleton_model.has_original():
            self.save_undo_state()
            self.skeleton_model.reset_to_original()
            self.skeleton_data = self.skeleton_model.get_skeleton_data()
            self.viewer_3d.update_skeleton(self.skeleton_data)
    
    def update_skeleton(self, skeleton_data):
        self.save_undo_state()
        self.skeleton_model.update_joints(skeleton_data.get('joints', {}))
        self.skeleton_data = self.skeleton_model.get_skeleton_data()
        self.viewer_3d.update_skeleton(self.skeleton_data)
    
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
