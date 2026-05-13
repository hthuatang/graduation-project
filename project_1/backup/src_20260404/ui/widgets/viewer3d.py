from PyQt5.QtWidgets import QWidget, QVBoxLayout
from PyQt5.QtCore import Qt, pyqtSignal, QObject, pyqtSlot
from PyQt5.QtWebEngineWidgets import QWebEngineView
from PyQt5.QtWebChannel import QWebChannel
import json
import os

class Viewer3DWidget(QWidget):
    joint_clicked = pyqtSignal(str)
    skeleton_changed = pyqtSignal(dict)
    joint_drag_started = pyqtSignal(str, dict)  # 关节拖动开始信号 (关节名称, 拖动前状态)
    joint_drag_ended = pyqtSignal(str, dict)  # 关节拖动结束信号 (关节名称, 拖动后状态)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(600, 400)
        
        self._init_ui()
        self.current_point_cloud = None
        self.current_skeleton = None
        self.selected_joint = None
        self.highlighted_joints = []
        self.connectable_highlight = []
        self._origin_position = [0.0, 0.0, 0.0]
        
    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        
        self.web_view = QWebEngineView()
        self.web_channel = QWebChannel()
        self.web_view.page().setWebChannel(self.web_channel)
        
        self._setup_javascript_bridge()
        self._load_html()
        
        layout.addWidget(self.web_view)
    
    def _setup_javascript_bridge(self):
        self.js_bridge = JSBridge(self)
        self.js_bridge.jointSelected.connect(self._on_joint_selected)
        self.js_bridge.skeletonChanged.connect(self._on_skeleton_changed)
        self.js_bridge.viewChanged.connect(self._on_view_changed)
        self.js_bridge.originChanged.connect(self._on_origin_changed)
        self.js_bridge.jointDragStarted.connect(self._on_joint_drag_started)
        self.js_bridge.jointDragEnded.connect(self._on_joint_drag_ended)
        
        self.web_channel.registerObject('bridge', self.js_bridge)
    
    def _load_html(self):
        html_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))),
            'web', 'index.html'
        )
        
        if os.path.exists(html_path):
            self.web_view.setUrl(f"file:///{html_path.replace(os.sep, '/')}")
        else:
            self._load_embedded_html()
    
    def _load_embedded_html(self):
        html = self._get_default_html()
        self.web_view.setHtml(html)
    
    def _get_default_html(self):
        return """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>3D Viewer</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { overflow: hidden; background: #1a1a1a; }
        #container { width: 100vw; height: 100vh; }
        #tooltip {
            position: absolute;
            background: rgba(0, 0, 0, 0.8);
            color: white;
            padding: 8px 12px;
            border-radius: 4px;
            font-size: 14px;
            display: none;
            pointer-events: none;
            z-index: 1000;
        }
        #info {
            position: absolute;
            top: 10px;
            left: 10px;
            color: #ccc;
            font-family: Arial, sans-serif;
            font-size: 12px;
        }
        #origin-panel {
            position: absolute;
            top: 10px;
            right: 10px;
            background: rgba(0, 0, 0, 0.7);
            color: white;
            padding: 10px;
            border-radius: 4px;
            font-family: Arial, sans-serif;
            font-size: 12px;
        }
        #origin-panel label {
            display: block;
            margin-bottom: 5px;
        }
        #origin-panel input {
            width: 60px;
            margin-right: 5px;
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid #444;
            color: white;
            padding: 3px 5px;
            border-radius: 3px;
        }
        #origin-panel input:focus {
            outline: none;
            border-color: #666;
        }
        #axes-panel {
            position: absolute;
            bottom: 10px;
            right: 10px;
            width: 120px;
            height: 120px;
            background: white;
            border: 1px solid #ccc;
            border-radius: 4px;
            overflow: hidden;
            z-index: 1000;
        }
        #axes-canvas {
            width: 100%;
            height: 100%;
        }
    </style>
    <script src="qrc:///qtwebchannel/qwebchannel.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
</head>
<body>
    <div id="container"></div>
    <div id="tooltip"></div>
    <div id="info">
        <div>左键: 选中关节点 | 右键: 旋转视角</div>
        <div>滚轮: 缩放 | 方向键: 移动原点</div>
    </div>
    <div id="origin-panel">
        <label>原点坐标:</label>
        <label><span style="color: #ff0000;">X</span>: <input type="number" id="origin-x" value="0" step="1"></label>
        <label><span style="color: #00ff00;">Y</span>: <input type="number" id="origin-y" value="0" step="1"></label>
        <label><span style="color: #0000ff;">Z</span>: <input type="number" id="origin-z" value="0" step="1"></label>
    </div>
    <div id="axes-panel">
        <canvas id="axes-canvas"></canvas>
    </div>
    
    <script>
        let scene, camera, renderer, controls;
        let pointCloud = null;
        let skeleton = { joints: {}, bones: [] };
        let jointMeshes = {};
        let boneLines = [];
        let selectedJoint = null;
        let selectedJointOriginalColor = null;
        let highlightedJoints = [];
        let connectableHighlight = [];
        
        // XYZ轴小窗口
        let axesScene, axesCamera, axesRenderer;
        let axesGroup;
        
        const jointNamesCN = {
            'head': '头部', 'neck': '颈部',
            'left_shoulder': '左肩', 'right_shoulder': '右肩',
            'left_elbow': '左肘', 'right_elbow': '右肘',
            'left_hand': '左手', 'right_hand': '右手',
            'spine': '脊椎', 'left_hip': '左髋', 'right_hip': '右髋',
            'left_knee': '左膝', 'right_knee': '右膝',
            'left_foot': '左脚', 'right_foot': '右脚'
        };
        
        let bridge = null;
        
        // 全局相机控制变量
        let isRotating = false;
        let isPanning = false;
        let isDraggingJoint = false;
        let draggedJoint = null;
        let dragPlane = null;
        let previousMousePosition = { x: 0, y: 0 };
        let theta = 0; // 水平角度（绕z轴）
        let phi = Math.PI / 4; // 垂直角度（绕画布的水平轴）
        let zoom = 400;
        let pan = { x: 0, y: 0, z: 0 };
        
        function updateCamera() {
            // 使用球坐标系计算相机位置
            const x = zoom * Math.sin(phi) * Math.cos(theta);
            const y = zoom * Math.sin(phi) * Math.sin(theta);
            const z = zoom * Math.cos(phi);
            
            camera.position.set(x + pan.x, y + pan.y, z + pan.z);
            camera.lookAt(pan.x, pan.y, pan.z);
            
            // 动态计算up向量，让z轴随着旋转而改变方向
            const upX = -Math.cos(phi) * Math.cos(theta);
            const upY = -Math.cos(phi) * Math.sin(theta);
            const upZ = Math.sin(phi);
            camera.up.set(upX, upY, upZ);
        }
        
        function init() {
            const container = document.getElementById('container');
            
            scene = new THREE.Scene();
            scene.background = new THREE.Color(0xffffff);
            
            camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.1, 2000);
            camera.position.set(200, 200, 200);
            camera.lookAt(0, 0, 0);
            
            renderer = new THREE.WebGLRenderer({ antialias: true });
            renderer.setSize(window.innerWidth, window.innerHeight);
            container.appendChild(renderer.domElement);
            
            const ambientLight = new THREE.AmbientLight(0xffffff, 0.6);
            scene.add(ambientLight);
            
            const directionalLight = new THREE.DirectionalLight(0xffffff, 0.8);
            directionalLight.position.set(100, 200, 100);
            scene.add(directionalLight);
            
            // 添加坐标轴辅助线 (X-红色, Y-绿色, Z-蓝色)
            const axesHelper = new THREE.AxesHelper(50);
            scene.add(axesHelper);
            
            // 初始化XYZ轴小窗口
            initAxesPanel();
            
            setupControls();
            setupEventListeners();
            animate();
            
            new QWebChannel(qt.webChannelTransport, function(channel) {
                bridge = channel.objects.bridge;
            });
        }
        
        function initAxesPanel() {
            const axesCanvas = document.getElementById('axes-canvas');
            
            // 创建XYZ轴小窗口的场景
            axesScene = new THREE.Scene();
            axesScene.background = new THREE.Color(0xffffff);
            
            // 创建XYZ轴小窗口的相机
            axesCamera = new THREE.PerspectiveCamera(50, 1, 0.1, 100);
            axesCamera.position.set(3, 3, 3);
            axesCamera.lookAt(0, 0, 0);
            axesCamera.up.set(0, 0, 1);
            
            // 创建XYZ轴小窗口的渲染器
            axesRenderer = new THREE.WebGLRenderer({ 
                canvas: axesCanvas, 
                antialias: true 
            });
            axesRenderer.setSize(120, 120);
            
            // 创建坐标轴组
            axesGroup = new THREE.Group();
            
            // 添加坐标轴
            const axesHelper = new THREE.AxesHelper(2);
            axesGroup.add(axesHelper);
            
            // 添加轴标签 - 使用黑色文字
            const labelMaterial = new THREE.SpriteMaterial({ 
                color: 0x000000, // 黑色
                map: createLabelTexture('X'),
                transparent: true
            });
            const xLabel = new THREE.Sprite(labelMaterial);
            xLabel.position.set(2.5, 0.3, 0);
            xLabel.scale.set(0.5, 0.25, 1);
            axesGroup.add(xLabel);
            
            const yLabelMaterial = new THREE.SpriteMaterial({ 
                color: 0x000000, // 黑色
                map: createLabelTexture('Y'),
                transparent: true
            });
            const yLabel = new THREE.Sprite(yLabelMaterial);
            yLabel.position.set(0.3, 2.5, 0);
            yLabel.scale.set(0.5, 0.25, 1);
            axesGroup.add(yLabel);
            
            const zLabelMaterial = new THREE.SpriteMaterial({ 
                color: 0x000000, // 黑色
                map: createLabelTexture('Z'),
                transparent: true
            });
            const zLabel = new THREE.Sprite(zLabelMaterial);
            zLabel.position.set(0.3, 0, 2.5);
            zLabel.scale.set(0.5, 0.25, 1);
            axesGroup.add(zLabel);
            
            axesScene.add(axesGroup);
        }
        
        function createLabelTexture(text) {
            const canvas = document.createElement('canvas');
            canvas.width = 64;
            canvas.height = 32;
            const ctx = canvas.getContext('2d');
            ctx.fillStyle = 'white';
            ctx.font = 'bold 24px Arial';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(text, 32, 16);
            
            const texture = new THREE.CanvasTexture(canvas);
            return texture;
        }
        
        function updateAxesPanel() {
            if (!axesGroup || !axesCamera) return;
            
            // 同步小窗口相机与主相机
            // 将主相机的位置归一化后乘以固定距离，保持小窗口视角一致
            const mainCameraDirection = camera.position.clone().sub(new THREE.Vector3(pan.x, pan.y, pan.z)).normalize();
            axesCamera.position.copy(mainCameraDirection.multiplyScalar(5));
            axesCamera.up.copy(camera.up);
            axesCamera.lookAt(0, 0, 0);
            
            // 渲染XYZ轴小窗口
            axesRenderer.render(axesScene, axesCamera);
        }
        
        function setupControls() {
            
            renderer.domElement.addEventListener('contextmenu', e => e.preventDefault());
            
            renderer.domElement.addEventListener('mousedown', function(e) {
                if (e.button === 2) isRotating = true;
                if (e.button === 1) isPanning = true;
                if (e.button === 0) {
                    // 左键点击：检测是否点击了骨架节点
                    const raycaster = new THREE.Raycaster();
                    const mouse = new THREE.Vector2(
                        (e.clientX / window.innerWidth) * 2 - 1,
                        -(e.clientY / window.innerHeight) * 2 + 1
                    );
                    raycaster.setFromCamera(mouse, camera);
                    
                    const jointMeshArray = Object.values(jointMeshes);
                    const intersects = raycaster.intersectObjects(jointMeshArray);
                    
                    if (intersects.length > 0) {
                        // 点击了骨架节点，开始拖动
                        isDraggingJoint = true;
                        draggedJoint = intersects[0].object;
                        
                        // 保存拖动前的状态
                        const jointName = draggedJoint.userData.jointName;
                        const initialState = JSON.parse(JSON.stringify(skeleton));
                        
                        // 通知Python端节点被选中
                        if (window.bridge && window.bridge.onJointSelected) {
                            window.bridge.onJointSelected(jointName);
                        }
                        
                        // 通知Python端拖动开始
                        if (bridge && bridge.onJointDragStarted) {
                            bridge.onJointDragStarted(jointName, JSON.stringify(initialState));
                        }
                        
                        // 创建一个与相机视线垂直的平面
                        const cameraDirection = new THREE.Vector3();
                        camera.getWorldDirection(cameraDirection);
                        dragPlane = new THREE.Plane(cameraDirection, -cameraDirection.dot(draggedJoint.position));
                        
                        e.preventDefault();
                    }
                }
                previousMousePosition = { x: e.clientX, y: e.clientY };
            });
            
            renderer.domElement.addEventListener('mousemove', function(e) {
                const deltaX = e.clientX - previousMousePosition.x;
                const deltaY = e.clientY - previousMousePosition.y;
                
                if (isDraggingJoint && draggedJoint && dragPlane) {
                    // 拖动骨架节点
                    const raycaster = new THREE.Raycaster();
                    const mouse = new THREE.Vector2(
                        (e.clientX / window.innerWidth) * 2 - 1,
                        -(e.clientY / window.innerHeight) * 2 + 1
                    );
                    raycaster.setFromCamera(mouse, camera);
                    
                    // 计算射线与平面的交点
                    const intersection = new THREE.Vector3();
                    raycaster.ray.intersectPlane(dragPlane, intersection);
                    
                    if (intersection) {
                        // 更新节点位置
                        draggedJoint.position.copy(intersection);
                        
                        // 更新骨架数据
                        const jointName = draggedJoint.userData.jointName;
                        if (jointName && skeleton.joints[jointName]) {
                            skeleton.joints[jointName] = [intersection.x, intersection.y, intersection.z];
                        }
                        
                        // 更新骨骼线
                        updateSkeletonVisuals();
                        
                        // 通知Python端骨架已更新
                        if (bridge && bridge.onSkeletonChanged) {
                            bridge.onSkeletonChanged(JSON.stringify(skeleton));
                        }
                    }
                } else if (isRotating) {
                    theta -= deltaX * 0.01; // 左右移动改变水平角度
                    phi -= deltaY * 0.01; // 上下移动改变垂直角度
                    
                    // 限制phi的范围，避免万向节死锁
                    phi = Math.max(0.01, Math.min(Math.PI - 0.01, phi));
                    
                    // 限制theta的范围在[-π, π]之间
                    while (theta > Math.PI) theta -= 2 * Math.PI;
                    while (theta < -Math.PI) theta += 2 * Math.PI;
                    
                    updateCamera();
                } else if (isPanning) {
                    pan.x -= deltaX * 0.5;
                    pan.y += deltaY * 0.5;
                    updateCamera();
                }
                
                previousMousePosition = { x: e.clientX, y: e.clientY };
                
                checkJointHover(e);
            });
            
            renderer.domElement.addEventListener('mouseup', function(e) {
                if (isDraggingJoint && draggedJoint) {
                    // 拖动结束，发送结束信号
                    const jointName = draggedJoint.userData.jointName;
                    const finalState = JSON.parse(JSON.stringify(skeleton));
                    
                    // 通知Python端拖动结束
                    if (bridge && bridge.onJointDragEnded) {
                        bridge.onJointDragEnded(jointName, JSON.stringify(finalState));
                    }
                }
                
                isRotating = false;
                isPanning = false;
                isDraggingJoint = false;
                draggedJoint = null;
                dragPlane = null;
            });
            
            renderer.domElement.addEventListener('wheel', function(e) {
                zoom += e.deltaY * 0.01;
                zoom = Math.max(1.5, Math.min(2000, zoom)); // 扩大zoom范围，允许更大的缩放范围
                updateCamera();
            });
            
            // 原点输入框的滚轮事件
            const originInputs = ['origin-x', 'origin-y', 'origin-z'];
            originInputs.forEach(id => {
                const input = document.getElementById(id);
                input.addEventListener('wheel', function(e) {
                    e.preventDefault();
                    const step = e.shiftKey ? 1 : 0.1; // 按住Shift键时步长为1，否则为0.1
                    const delta = e.deltaY > 0 ? -step : step;
                    const currentValue = parseFloat(input.value) || 0;
                    input.value = (currentValue + delta).toFixed(1);
                    updateOriginFromInputs();
                });
            });
            
            // 键盘方向键移动原点
            document.addEventListener('keydown', function(e) {
                const step = e.shiftKey ? 10 : 1; // 按住Shift键时步长为10
                let deltaX = 0;
                let deltaY = 0;
                let deltaZ = 0;
                
                switch(e.key) {
                    case 'ArrowUp':
                        deltaY = step;
                        break;
                    case 'ArrowDown':
                        deltaY = -step;
                        break;
                    case 'ArrowLeft':
                        deltaX = -step;
                        break;
                    case 'ArrowRight':
                        deltaX = step;
                        break;
                    default:
                        return; // 不是方向键，直接返回
                }
                
                e.preventDefault();
                
                // 只更新原点坐标，点云和骨架保持不动
                pan.x += deltaX;
                pan.y += deltaY;
                pan.z += deltaZ;
                
                updateOriginInputs();
                updateCamera();
                // 通知Python端原点位置已改变
                if (bridge && bridge.onOriginChanged) {
                    bridge.onOriginChanged(JSON.stringify([pan.x, pan.y, pan.z]));
                }
            });
            
            // 输入框变化时更新原点
            function updateOriginFromInputs() {
                // 只更新原点坐标，点云和骨架保持不动
                pan.x = parseFloat(document.getElementById('origin-x').value) || 0;
                pan.y = parseFloat(document.getElementById('origin-y').value) || 0;
                pan.z = parseFloat(document.getElementById('origin-z').value) || 0;
                updateCamera();
                // 通知Python端原点位置已改变
                if (bridge && bridge.onOriginChanged) {
                    bridge.onOriginChanged(JSON.stringify([pan.x, pan.y, pan.z]));
                }
            }
            
            // 更新输入框的值
            function updateOriginInputs() {
                document.getElementById('origin-x').value = pan.x.toFixed(1);
                document.getElementById('origin-y').value = pan.y.toFixed(1);
                document.getElementById('origin-z').value = pan.z.toFixed(1);
            }
            
            renderer.domElement.addEventListener('click', function(e) {
                const raycaster = new THREE.Raycaster();
                const mouse = new THREE.Vector2(
                    (e.clientX / window.innerWidth) * 2 - 1,
                    -(e.clientY / window.innerHeight) * 2 + 1
                );
                raycaster.setFromCamera(mouse, camera);
                
                const jointMeshArray = Object.values(jointMeshes);
                const intersects = raycaster.intersectObjects(jointMeshArray);
                
                if (intersects.length > 0) {
                    const jointName = intersects[0].object.userData.jointName;
                    
                    // 恢复之前选中节点的颜色
                    if (selectedJoint && jointMeshes[selectedJoint] && selectedJointOriginalColor !== null) {
                        jointMeshes[selectedJoint].material.color.setHex(selectedJointOriginalColor);
                    }
                    
                    // 高亮新选中的节点
                    if (jointMeshes[jointName]) {
                        selectedJointOriginalColor = jointMeshes[jointName].material.color.getHex();
                        jointMeshes[jointName].material.color.setHex(0xffff00); // 黄色高亮
                        selectedJoint = jointName;
                    }
                    
                    // 通知Python端节点被选中
                    console.log('点击了节点:', jointName);
                    console.log('bridge:', bridge);
                    console.log('bridge.onJointSelected:', bridge ? bridge.onJointSelected : 'undefined');
                    if (bridge && bridge.onJointSelected) {
                        console.log('调用onJointSelected:', jointName);
                        bridge.onJointSelected(jointName);
                    } else {
                        console.log('无法调用onJointSelected');
                    }
                }
            });
            
            window.addEventListener('resize', function() {
                camera.aspect = window.innerWidth / window.innerHeight;
                camera.updateProjectionMatrix();
                renderer.setSize(window.innerWidth, window.innerHeight);
            });
            
            this.setCameraView = function(view) {
                console.log('setCameraView called with view:', view);
                
                // 计算合适的相机距离
                let dist = 400;
                if (pointCloud) {
                    const box = new THREE.Box3().setFromObject(pointCloud);
                    const size = box.getSize(new THREE.Vector3());
                    const diagonal = size.length();
                    const fov = camera.fov * (Math.PI / 180);
                    
                    // 根据视图类型设置不同的距离系数
                    let distanceFactor = 2.5; // 3D视图的距离系数
                    if (['front', 'side', 'top'].includes(view)) {
                        distanceFactor = 2.5; // 三视图的距离系数
                    }
                    
                    dist = diagonal / (2 * Math.tan(fov / 2)) * distanceFactor;
                }
                
                // 确保距离至少是滚轮能够调整到的最小距离
                dist = Math.max(1.5, dist);
                
                console.log('Calculated distance:', dist);
                
                // 直接设置相机位置和up向量
                let camX, camY, camZ, upX, upY, upZ;
                
                switch(view) {
                    case 'front':
                        // 正视图：相机在x轴正向，z轴朝上
                        camX = dist; camY = 0; camZ = 0;
                        upX = 0; upY = 0; upZ = 1;
                        theta = 0; phi = Math.PI / 2;
                        break;
                    case 'back':
                        // 后视图：相机在x轴负向，z轴朝上
                        camX = -dist; camY = 0; camZ = 0;
                        upX = 0; upY = 0; upZ = 1;
                        theta = Math.PI; phi = Math.PI / 2;
                        break;
                    case 'left':
                        // 左视图：相机在y轴负向，z轴朝上
                        camX = 0; camY = -dist; camZ = 0;
                        upX = 0; upY = 0; upZ = 1;
                        theta = -Math.PI / 2; phi = Math.PI / 2;
                        break;
                    case 'right':
                        // 右视图：相机在y轴正向，z轴朝上
                        camX = 0; camY = dist; camZ = 0;
                        upX = 0; upY = 0; upZ = 1;
                        theta = Math.PI / 2; phi = Math.PI / 2;
                        break;
                    case 'top':
                        // 俯视图：相机在z轴正向，x轴朝下
                        camX = 0; camY = 0; camZ = dist;
                        upX = -1; upY = 0; upZ = 0;
                        theta = 0; phi = 0.001;
                        break;
                    case 'side':
                        // 侧视图：相机在y轴正向，z轴朝上
                        camX = 0; camY = dist; camZ = 0;
                        upX = 0; upY = 0; upZ = 1;
                        theta = Math.PI / 2; phi = Math.PI / 2;
                        break;
                    case 'bottom':
                        // 底视图：相机在z轴负向，x轴朝上
                        camX = 0; camY = 0; camZ = -dist;
                        upX = 1; upY = 0; upZ = 0;
                        theta = 0; phi = Math.PI - 0.001;
                        break;
                    default:
                        // 3D视图：使用球坐标系
                        camX = dist * Math.sin(Math.PI / 4) * Math.cos(Math.PI / 4);
                        camY = dist * Math.sin(Math.PI / 4) * Math.sin(Math.PI / 4);
                        camZ = dist * Math.cos(Math.PI / 4);
                        upX = -Math.cos(Math.PI / 4) * Math.cos(Math.PI / 4);
                        upY = -Math.cos(Math.PI / 4) * Math.sin(Math.PI / 4);
                        upZ = Math.sin(Math.PI / 4);
                        theta = Math.PI / 4; phi = Math.PI / 4;
                }
                
                console.log('Set camera position to:', camX + pan.x, camY + pan.y, camZ + pan.z);
                console.log('Set up vector to:', upX, upY, upZ);
                
                // 直接设置相机位置和up向量
                camera.position.set(camX + pan.x, camY + pan.y, camZ + pan.z);
                camera.up.set(upX, upY, upZ);
                camera.lookAt(pan.x, pan.y, pan.z);
                camera.updateMatrixWorld(true); // 强制更新相机的内部状态
                
                zoom = dist;
            };
            
            this.focusOnPosition = function(pos) {
                pan = { x: pos[0], y: pos[1], z: pos[2] };
                
                // 更新原点输入框的显示值
                const originXInput = document.getElementById('origin-x');
                const originYInput = document.getElementById('origin-y');
                const originZInput = document.getElementById('origin-z');
                if (originXInput) originXInput.value = pos[0].toFixed(1);
                if (originYInput) originYInput.value = pos[1].toFixed(1);
                if (originZInput) originZInput.value = pos[2].toFixed(1);
                
                updateCamera();
            };
            
            this.getOriginPosition = function() {
                return [pan.x, pan.y, pan.z];
            };
            
            this.getCameraState = function() {
                return {
                    theta: theta,
                    phi: phi,
                    zoom: zoom,
                    pan: pan
                };
            };
            
            this.setCameraState = function(state) {
                if (state) {
                    // 先设置所有参数
                    if (state.theta !== undefined) theta = state.theta;
                    if (state.phi !== undefined) phi = state.phi;
                    if (state.zoom !== undefined) zoom = state.zoom;
                    if (state.pan !== undefined) pan = state.pan;
                    
                    // 强制同步更新相机
                    setTimeout(function() {
                        updateCamera();
                        // 再次更新确保状态稳定
                        setTimeout(function() {
                            updateCamera();
                        }, 100);
                    }, 0);
                }
            };
            
            updateCamera();
        }
        
        function setupEventListeners() {
            // 创建window.app对象
            window.app = {
                currentPoints: null
            };
            
            window.bridge = {
                setPointCloud: setPointCloud,
                setSkeleton: setSkeleton,
                updateSkeleton: updateSkeleton,
                highlightJoint: highlightJoint,
                clearHighlight: clearHighlight,
                highlightConnectable: highlightConnectable,
                clearConnectableHighlight: clearConnectableHighlight,
                resetCamera: resetCamera,
                setCameraView: setCameraView,
                focusOnPosition: focusOnPosition,
                getCameraState: getCameraState,
                setCameraState: setCameraState,
                setPointSize: setPointSize,
                setShowPoints: setShowPoints,
                setJointColor: setJointColor,
                setBoneColor: setBoneColor,
                setBoneWidth: setBoneWidth,
                setShowSkeleton: setShowSkeleton
            };
        }
        
        function setPointCloud(points) {
            if (pointCloud) scene.remove(pointCloud);
            
            // 保存当前点云数据
            window.app.currentPoints = points;
            
            // 使用球体实例来渲染点云
            const sphereGeometry = new THREE.SphereGeometry(0.01, 8, 8); // 再缩小5倍
            const sphereMaterial = new THREE.MeshBasicMaterial({ color: 0x333333 });
            
            pointCloud = new THREE.InstancedMesh(sphereGeometry, sphereMaterial, points.length);
            
            const dummy = new THREE.Object3D();
            for (let i = 0; i < points.length; i++) {
                dummy.position.set(points[i][0], points[i][1], points[i][2]);
                dummy.updateMatrix();
                pointCloud.setMatrixAt(i, dummy.matrix);
            }
            
            pointCloud.instanceMatrix.needsUpdate = true;
            scene.add(pointCloud);
            
            // 不自动调整点云位置和相机，保持当前视图
        }
        
        function centerPointCloud() {
            if (!pointCloud) return;
            
            const box = new THREE.Box3().setFromObject(pointCloud);
            const center = box.getCenter(new THREE.Vector3());
            pointCloud.position.sub(center);
            
            for (let name in jointMeshes) {
                jointMeshes[name].position.sub(center);
            }
            
            // 不重新创建骨架，加载时先不显示骨架
        }
        
        function centerAndScalePointCloud() {
            if (!pointCloud) return;
            
            // 计算点云的边界框
            const box = new THREE.Box3().setFromObject(pointCloud);
            const center = box.getCenter(new THREE.Vector3());
            
            // 计算点云的大小（对角线长度）
            const size = box.getSize(new THREE.Vector3());
            const diagonal = size.length();
            
            // 计算合适的相机距离
            const fov = camera.fov * (Math.PI / 180);
            const distance = diagonal / (2 * Math.tan(fov / 2)) * 2.5; // 使用2.5的距离系数
            
            // 使用滚轮能够调整到的最小距离
            const finalDistance = Math.max(1.5, distance);
            
            // 居中点云
            pointCloud.position.sub(center);
            
            // 重置旋转和平移
            theta = Math.PI / 4;
            phi = Math.PI / 4;
            pan = { x: 0, y: 0, z: 0 };
            zoom = finalDistance;
            
            // 更新原点输入框的值
            const originXInput = document.getElementById('origin-x');
            const originYInput = document.getElementById('origin-y');
            const originZInput = document.getElementById('origin-z');
            if (originXInput) originXInput.value = '0';
            if (originYInput) originYInput.value = '0';
            if (originZInput) originZInput.value = '0';
            
            // 更新相机位置
            updateCamera();
            
            // 重新创建骨架（如果存在）
            for (let line of boneLines) {
                scene.remove(line);
            }
            boneLines = [];
            if (skeleton.joints && skeleton.bones) {
                createSkeleton(skeleton);
            }
            
            // 更新渲染
            renderer.render(scene, camera);
        }
        
        // 用于动画播放的居中函数 - 只居中点云，不重置相机
        function centerPointCloudForAnimation() {
            if (!pointCloud) return;
            
            // 计算点云的边界框
            const box = new THREE.Box3().setFromObject(pointCloud);
            const center = box.getCenter(new THREE.Vector3());
            
            // 计算点云的大小（对角线长度）
            const size = box.getSize(new THREE.Vector3());
            const diagonal = size.length();
            
            // 计算合适的相机距离
            const fov = camera.fov * (Math.PI / 180);
            const distance = diagonal / (2 * Math.tan(fov / 2)) * 2.5; // 使用2.5的距离系数
            
            // 使用滚轮能够调整到的最小距离
            const finalDistance = Math.max(1.5, distance);
            
            // 居中点云（将点云中心移到原点）
            pointCloud.position.sub(center);
            
            // 清除现有的骨架（节点和线条）
            clearSkeleton();
            
            // 如果存在骨架数据，创建调整后的骨架
            if (skeleton.joints && skeleton.bones) {
                // 创建一个新的骨架对象，调整关节点位置
                const adjustedSkeleton = {
                    joints: {},
                    bones: skeleton.bones,
                    joint_names_cn: skeleton.joint_names_cn
                };
                
                // 调整每个关节点的位置
                for (let name in skeleton.joints) {
                    const joint = skeleton.joints[name];
                    adjustedSkeleton.joints[name] = [
                        joint[0] - center.x,
                        joint[1] - center.y,
                        joint[2] - center.z
                    ];
                }
                
                // 使用调整后的骨架数据创建骨架
                createSkeleton(adjustedSkeleton);
            }
            
            // 保持相机当前角度，调整到合适的距离
            zoom = finalDistance;
            
            // 更新相机位置和lookAt到原点（点云中心）
            updateCamera();
            
            // 更新渲染
            renderer.render(scene, camera);
        }
        
        function resetCamera() {
            // 重置原点位置到(0,0,0)
            pan = { x: 0, y: 0, z: 0 };
            
            // 更新原点输入框的值为0
            const originXInput = document.getElementById('origin-x');
            const originYInput = document.getElementById('origin-y');
            const originZInput = document.getElementById('origin-z');
            if (originXInput) originXInput.value = '0';
            if (originYInput) originYInput.value = '0';
            if (originZInput) originZInput.value = '0';
            
            // 调用setCameraView('3d')实现与选择"3D视图"相同的效果
            setCameraView('3d');
        }
        
        function setSkeleton(data) {
            skeleton = data;
            clearSkeleton();
            createSkeleton(data);
        }
        
        function setPointSize(size) {
            if (pointCloud && window.app.currentPoints) {
                // 保存当前点云数据
                const currentPoints = window.app.currentPoints;
                
                // 清除现有点云
                scene.remove(pointCloud);
                
                // 使用新的大小创建点云
                const sphereGeometry = new THREE.SphereGeometry(0.01 * size, 8, 8);
                const sphereMaterial = new THREE.MeshBasicMaterial({ color: 0x333333 });
                
                pointCloud = new THREE.InstancedMesh(sphereGeometry, sphereMaterial, currentPoints.length);
                
                const dummy = new THREE.Object3D();
                for (let i = 0; i < currentPoints.length; i++) {
                    dummy.position.set(currentPoints[i][0], currentPoints[i][1], currentPoints[i][2]);
                    dummy.updateMatrix();
                    pointCloud.setMatrixAt(i, dummy.matrix);
                }
                
                pointCloud.instanceMatrix.needsUpdate = true;
                scene.add(pointCloud);
                
                renderer.render(scene, camera);
            }
        }
        
        function setShowPoints(show) {
            if (pointCloud) {
                pointCloud.visible = show;
                renderer.render(scene, camera);
            }
        }
        
        function setJointColor(color) {
            const colorMap = {
                '绿色': 0x00ff00,
                '红色': 0xff0000,
                '蓝色': 0x0000ff,
                '黄色': 0xffff00,
                '白色': 0xffffff
            };
            
            const hexColor = colorMap[color] || 0x00ff00;
            
            for (const jointName in jointMeshes) {
                if (jointMeshes.hasOwnProperty(jointName)) {
                    // 保存原始颜色
                    if (selectedJoint !== jointName) {
                        jointMeshes[jointName].material.color.setHex(hexColor);
                    }
                }
            }
            
            renderer.render(scene, camera);
        }
        
        function setBoneColor(color) {
            const colorMap = {
                '红色': 0xff0000,
                '绿色': 0x00ff00,
                '蓝色': 0x0000ff,
                '黄色': 0xffff00,
                '白色': 0xffffff
            };
            
            const hexColor = colorMap[color] || 0xff0000;
            
            boneLines.forEach(line => {
                line.material.color.setHex(hexColor);
            });
            
            renderer.render(scene, camera);
        }
        
        function setBoneWidth(width) {
            // 清除现有骨骼线
            boneLines.forEach(line => scene.remove(line));
            boneLines = [];
            
            // 重新创建骨骼线
            if (skeleton && skeleton.bones) {
                skeleton.bones.forEach(bone => {
                    const joint1 = skeleton.joints[bone[0]];
                    const joint2 = skeleton.joints[bone[1]];
                    
                    if (joint1 && joint2) {
                        const geometry = new THREE.BufferGeometry().setFromPoints([
                            new THREE.Vector3(...joint1),
                            new THREE.Vector3(...joint2)
                        ]);
                        
                        const material = new THREE.LineBasicMaterial({ 
                            color: boneLines.length > 0 ? boneLines[0].material.color : 0xff0000,
                            linewidth: width
                        });
                        
                        const line = new THREE.Line(geometry, material);
                        scene.add(line);
                        boneLines.push(line);
                    }
                });
            }
            
            renderer.render(scene, camera);
        }
        
        function setShowSkeleton(show) {
            // 显示/隐藏关节点
            for (const jointName in jointMeshes) {
                if (jointMeshes.hasOwnProperty(jointName)) {
                    jointMeshes[jointName].visible = show;
                }
            }
            
            // 显示/隐藏骨骼线
            boneLines.forEach(line => {
                line.visible = show;
            });
            
            renderer.render(scene, camera);
        }
        
        function updateSkeleton(data) {
            skeleton = data;
            updateSkeletonVisuals();
        }
        
        function clearSkeleton() {
            for (let name in jointMeshes) {
                scene.remove(jointMeshes[name]);
            }
            jointMeshes = {};
            
            for (let line of boneLines) {
                scene.remove(line);
            }
            boneLines = [];
        }
        
        function createSkeleton(data) {
            if (!data || !data.joints) return;
            
            const jointGeometry = new THREE.SphereGeometry(0.05, 16, 16);
            const jointMaterial = new THREE.MeshPhongMaterial({ color: 0x00ff00 });
            const selectedMaterial = new THREE.MeshPhongMaterial({ color: 0xffff00 });
            
            for (let name in data.joints) {
                const pos = data.joints[name];
                const mesh = new THREE.Mesh(jointGeometry, jointMaterial.clone());
                mesh.position.set(pos[0], pos[1], pos[2]);
                mesh.userData.jointName = name;
                scene.add(mesh);
                jointMeshes[name] = mesh;
            }
            
            const boneMaterial = new THREE.LineBasicMaterial({ color: 0xff0000, linewidth: 2 });
            
            for (let bone of data.bones) {
                if (data.joints[bone[0]] && data.joints[bone[1]]) {
                    const points = [
                        new THREE.Vector3(...data.joints[bone[0]]),
                        new THREE.Vector3(...data.joints[bone[1]])
                    ];
                    const geometry = new THREE.BufferGeometry().setFromPoints(points);
                    const line = new THREE.Line(geometry, boneMaterial.clone());
                    scene.add(line);
                    boneLines.push(line);
                }
            }
        }
        
        function updateSkeletonVisuals() {
            for (let name in jointMeshes) {
                if (skeleton.joints[name]) {
                    jointMeshes[name].position.set(...skeleton.joints[name]);
                }
            }
            
            let lineIndex = 0;
            for (let bone of skeleton.bones) {
                if (skeleton.joints[bone[0]] && skeleton.joints[bone[1]]) {
                    if (lineIndex < boneLines.length) {
                        const points = [
                            new THREE.Vector3(...skeleton.joints[bone[0]]),
                            new THREE.Vector3(...skeleton.joints[bone[1]])
                        ];
                        boneLines[lineIndex].geometry.setFromPoints(points);
                    }
                    lineIndex++;
                }
            }
        }
        
        function highlightJoint(jointName) {
            clearHighlight();
            if (jointMeshes[jointName]) {
                jointMeshes[jointName].material.color.setHex(0xffff00);
                selectedJoint = jointName;
            }
        }
        
        function clearHighlight() {
            for (let name in jointMeshes) {
                jointMeshes[name].material.color.setHex(0x00ff00);
            }
            selectedJoint = null;
        }
        
        function highlightConnectable(jointNames) {
            clearConnectableHighlight();
            for (let name of jointNames) {
                if (jointMeshes[name]) {
                    jointMeshes[name].material.color.setHex(0x00ffff);
                    connectableHighlight.push(name);
                }
            }
        }
        
        function clearConnectableHighlight() {
            for (let name of connectableHighlight) {
                if (jointMeshes[name]) {
                    jointMeshes[name].material.color.setHex(0x00ff00);
                }
            }
            connectableHighlight = [];
        }
        
        function checkJointHover(e) {
            const raycaster = new THREE.Raycaster();
            const mouse = new THREE.Vector2(
                (e.clientX / window.innerWidth) * 2 - 1,
                -(e.clientY / window.innerHeight) * 2 + 1
            );
            raycaster.setFromCamera(mouse, camera);
            
            const jointMeshArray = Object.values(jointMeshes);
            const intersects = raycaster.intersectObjects(jointMeshArray);
            
            const tooltip = document.getElementById('tooltip');
            
            if (intersects.length > 0) {
                const jointName = intersects[0].object.userData.jointName;
                const jointCN = jointNamesCN[jointName] || jointName;
                
                tooltip.style.display = 'block';
                tooltip.style.left = (e.clientX + 10) + 'px';
                tooltip.style.top = (e.clientY + 10) + 'px';
                tooltip.textContent = jointCN;
            } else {
                tooltip.style.display = 'none';
            }
        }
        
        function animate() {
            requestAnimationFrame(animate);
            renderer.render(scene, camera);
            updateAxesPanel();
        }
        
        window.onload = init;
    </script>
</body>
</html>
        """
    
    def set_point_cloud(self, points):
        self.current_point_cloud = points
        if points is not None:
            points_list = points.tolist() if hasattr(points, 'tolist') else list(points)
            self._call_js('setPointCloud', points_list)
    
    def set_skeleton(self, skeleton_data):
        self.current_skeleton = skeleton_data
        self._call_js('setSkeleton', skeleton_data)
    
    def update_skeleton(self, skeleton_data):
        self.current_skeleton = skeleton_data
        self._call_js('updateSkeleton', skeleton_data)
    
    def highlight_joint(self, joint_name):
        self.selected_joint = joint_name
        self._call_js('highlightJoint', joint_name)
    
    def clear_highlight(self):
        self.selected_joint = None
        self._call_js('clearHighlight')
    
    def highlight_connectable_joints(self, joint_names):
        self.connectable_highlight = joint_names
        self._call_js('highlightConnectable', joint_names)
    
    def clear_connectable_highlight(self):
        self.connectable_highlight = []
        self._call_js('clearConnectableHighlight')
    
    def reset_camera(self):
        self._call_js('resetCamera')
    
    def set_camera_view(self, view_type):
        self._call_js('setCameraView', view_type)
    
    def focus_on_position(self, position):
        self._call_js('focusOnPosition', position)
    
    def get_origin_position(self):
        # 返回存储的原点位置
        return self._origin_position
    
    def set_origin_position(self, position):
        self._origin_position = list(position)
        self._call_js('focusOnPosition', position)
    
    def set_point_size(self, size):
        """设置点云大小"""
        self._call_js('setPointSize', size)
    
    def set_show_points(self, show):
        """设置是否显示点云"""
        self._call_js('setShowPoints', show)
    
    def set_joint_color(self, color):
        """设置节点颜色"""
        self._call_js('setJointColor', color)
    
    def set_bone_color(self, color):
        """设置骨骼颜色"""
        self._call_js('setBoneColor', color)
    
    def set_bone_width(self, width):
        """设置骨骼粗细"""
        self._call_js('setBoneWidth', width)
    
    def set_show_skeleton(self, show):
        """设置是否显示骨架"""
        self._call_js('setShowSkeleton', show)
    
    def get_camera_state(self):
        """获取相机状态"""
        # 使用QEventLoop实现同步调用
        from PyQt5.QtCore import QEventLoop
        loop = QEventLoop()
        result = None
        
        def callback(value):
            nonlocal result
            result = value
            loop.quit()
        
        self.web_view.page().runJavaScript("window.bridge.getCameraState()", callback)
        loop.exec_()
        return result
    
    def set_camera_state(self, state):
        """设置相机状态"""
        self._call_js('setCameraState', state)
    
    def _call_js(self, func_name, *args):
        import json
        if args:
            args_str = json.dumps(args[0]) if len(args) == 1 else json.dumps(args)
            self.web_view.page().runJavaScript(f"window.bridge.{func_name}({args_str})")
        else:
            self.web_view.page().runJavaScript(f"window.bridge.{func_name}()")
    
    def _on_joint_selected(self, joint_name):
        self.joint_clicked.emit(joint_name)
    
    def _on_skeleton_changed(self, skeleton_data):
        self.skeleton_changed.emit(skeleton_data)
    
    def _on_view_changed(self, view_type):
        pass

    def _on_origin_changed(self, origin_data):
        self._origin_position = origin_data

    def _on_joint_drag_started(self, joint_name, initial_state):
        # 转发拖动开始信号
        self.joint_drag_started.emit(joint_name, initial_state)

    def _on_joint_drag_ended(self, joint_name, final_state):
        # 转发拖动结束信号
        self.joint_drag_ended.emit(joint_name, final_state)


class JSBridge(QObject):
    jointSelected = pyqtSignal(str)
    skeletonChanged = pyqtSignal(dict)
    viewChanged = pyqtSignal(str)
    originChanged = pyqtSignal(list)
    jointDragStarted = pyqtSignal(str, dict)  # 关节拖动开始信号
    jointDragEnded = pyqtSignal(str, dict)    # 关节拖动结束信号

    def __init__(self, parent=None):
        super().__init__(parent)

    @pyqtSlot(str)
    def onJointSelected(self, joint_name):
        self.jointSelected.emit(joint_name)

    @pyqtSlot(str)
    def onSkeletonChanged(self, skeleton_json):
        import json
        data = json.loads(skeleton_json)
        self.skeletonChanged.emit(data)

    @pyqtSlot(str)
    def onViewChanged(self, view_type):
        self.viewChanged.emit(view_type)

    @pyqtSlot(str)
    def onOriginChanged(self, origin_json):
        import json
        data = json.loads(origin_json)
        self.originChanged.emit(data)

    @pyqtSlot(str, str)
    def onJointDragStarted(self, joint_name, initial_state_json):
        import json
        initial_state = json.loads(initial_state_json)
        self.jointDragStarted.emit(joint_name, initial_state)

    @pyqtSlot(str, str)
    def onJointDragEnded(self, joint_name, final_state_json):
        import json
        final_state = json.loads(final_state_json)
        self.jointDragEnded.emit(joint_name, final_state)
