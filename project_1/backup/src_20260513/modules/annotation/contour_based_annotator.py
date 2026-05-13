import numpy as np

class ContourBasedAnnotator:
    def __init__(self):
        self.joint_names = [
            'head', 'neck',
            'right_shoulder', 'left_shoulder',
            'right_elbow', 'left_elbow',
            'right_hand', 'left_hand',
            'spine',
            'right_hip', 'left_hip',
            'right_knee', 'left_knee',
            'right_foot', 'left_foot'
        ]

    def extract_yz_contour(self, point_cloud, bin_size=0.01):
        """提取YZ平面轮廓：对每个z坐标（分箱后）保留y最大和最小的点"""
        z_coords = point_cloud[:, 2]
        y_coords = point_cloud[:, 1]

        z_min, z_max = z_coords.min(), z_coords.max()
        num_bins = max(20, int((z_max - z_min) / bin_size))

        bins = np.linspace(z_min, z_max, num_bins)
        bin_indices = np.digitize(z_coords, bins)

        contour_points = []

        for bin_idx in range(1, len(bins)):
            mask = bin_indices == bin_idx
            if not mask.any():
                continue

            y_vals = y_coords[mask]
            z_vals = z_coords[mask]

            y_min = y_vals.min()
            y_max = y_vals.max()
            z_mean = z_vals.mean()

            contour_points.append([y_min, z_mean])
            contour_points.append([y_max, z_mean])

        return np.array(contour_points)

    def extract_xz_contour(self, point_cloud, bin_size=0.01):
        """提取XZ平面轮廓：对每个z坐标（分箱后）保留x最大和最小的点"""
        z_coords = point_cloud[:, 2]
        x_coords = point_cloud[:, 0]

        z_min, z_max = z_coords.min(), z_coords.max()
        num_bins = max(20, int((z_max - z_min) / bin_size))

        bins = np.linspace(z_min, z_max, num_bins)
        bin_indices = np.digitize(z_coords, bins)

        contour_points = []

        for bin_idx in range(1, len(bins)):
            mask = bin_indices == bin_idx
            if not mask.any():
                continue

            x_vals = x_coords[mask]
            z_vals = z_coords[mask]

            x_min = x_vals.min()
            x_max = x_vals.max()
            z_mean = z_vals.mean()

            contour_points.append([x_min, z_mean])
            contour_points.append([x_max, z_mean])

        return np.array(contour_points)

    def extract_xy_contour(self, point_cloud, bin_size=0.01):
        """提取XY平面轮廓（俯视图）：对每个y坐标（分箱后）保留x最大和最小的点"""
        y_coords = point_cloud[:, 1]
        x_coords = point_cloud[:, 0]

        y_min, y_max = y_coords.min(), y_coords.max()
        num_bins = max(10, int((y_max - y_min) / bin_size))

        bins = np.linspace(y_min, y_max, num_bins)
        bin_indices = np.digitize(y_coords, bins)

        contour_points = []

        for bin_idx in range(1, len(bins)):
            mask = bin_indices == bin_idx
            if not mask.any():
                continue

            x_vals = x_coords[mask]
            y_mean = y_coords[mask].mean()

            x_min = x_vals.min()
            x_max = x_vals.max()

            contour_points.append([x_min, y_mean])
            contour_points.append([x_max, y_mean])

        return np.array(contour_points)

    def get_y_bounds_at_z(self, contour_points, z, tolerance=0.02):
        """获取特定z高度处的y边界"""
        mask = np.abs(contour_points[:, 1] - z) <= tolerance
        if not mask.any():
            return None, None

        relevant_points = contour_points[mask]
        y_min = relevant_points[:, 0].min()
        y_max = relevant_points[:, 0].max()

        margin = (y_max - y_min) * 0.1
        return y_min + margin, y_max - margin

    def get_x_bounds_at_z(self, contour_points, z, tolerance=0.02):
        """获取特定z高度处的x边界"""
        mask = np.abs(contour_points[:, 1] - z) <= tolerance
        if not mask.any():
            return None, None

        relevant_points = contour_points[mask]
        x_min = relevant_points[:, 0].min()
        x_max = relevant_points[:, 0].max()

        margin = (x_max - x_min) * 0.1
        return x_min + margin, x_max - margin

    def get_x_bounds_at_y(self, contour_points, y, tolerance=0.02):
        """获取特定y位置处的x边界（俯视图）"""
        mask = np.abs(contour_points[:, 1] - y) <= tolerance
        if not mask.any():
            return None, None

        relevant_points = contour_points[mask]
        x_min = relevant_points[:, 0].min()
        x_max = relevant_points[:, 0].max()

        margin = (x_max - x_min) * 0.1
        return x_min + margin, x_max - margin

    def scale_skeleton(self, joints, point_cloud):
        """根据点云z范围等比例缩放骨架"""
        if not joints:
            return joints

        joint_z_coords = np.array([joints[name][2] for name in self.joint_names if name in joints])
        skeleton_z_min, skeleton_z_max = joint_z_coords.min(), joint_z_coords.max()
        skeleton_z_range = skeleton_z_max - skeleton_z_min

        point_cloud_z_min = point_cloud[:, 2].min()
        point_cloud_z_max = point_cloud[:, 2].max()
        point_cloud_z_range = point_cloud_z_max - point_cloud_z_min

        if skeleton_z_range > point_cloud_z_range * 1.1:
            scale_factor = point_cloud_z_range / skeleton_z_range
            scale_factor = max(0.5, min(scale_factor, 0.95))

            skeleton_z_center = (skeleton_z_min + skeleton_z_max) / 2

            for name in joints:
                if name in self.joint_names:
                    dz = joints[name][2] - skeleton_z_center
                    joints[name][2] = skeleton_z_center + dz * scale_factor

        return joints

    def adjust_joints_yz(self, joints, yz_contour):
        """调整骨架节点的y坐标，使骨架在YZ轮廓内（只调整超出边界的点）"""
        if not joints or yz_contour.size == 0:
            return joints

        adjusted_joints = joints.copy()

        for name in self.joint_names:
            if name not in adjusted_joints:
                continue

            current_y = adjusted_joints[name][1]
            current_z = adjusted_joints[name][2]
            y_min, y_max = self.get_y_bounds_at_z(yz_contour, current_z)

            if y_min is not None and y_max is not None:
                if current_y < y_min:
                    adjusted_joints[name][1] = y_min + (y_max - y_min) * 0.05
                elif current_y > y_max:
                    adjusted_joints[name][1] = y_max - (y_max - y_min) * 0.05

        return adjusted_joints

    def adjust_joints_xz(self, joints, xz_contour):
        """调整骨架节点的x坐标，使骨架在XZ轮廓内（只调整超出边界的点）"""
        if not joints or xz_contour.size == 0:
            return joints

        adjusted_joints = joints.copy()

        for name in self.joint_names:
            if name not in adjusted_joints:
                continue

            current_x = adjusted_joints[name][0]
            current_z = adjusted_joints[name][2]
            x_min, x_max = self.get_x_bounds_at_z(xz_contour, current_z)

            if x_min is not None and x_max is not None:
                if current_x < x_min:
                    adjusted_joints[name][0] = x_min + (x_max - x_min) * 0.05
                elif current_x > x_max:
                    adjusted_joints[name][0] = x_max - (x_max - x_min) * 0.05

        return adjusted_joints

    def adjust_joints_xy(self, joints, xy_contour):
        """调整骨架节点的x坐标，使骨架在XY轮廓内（俯视图约束，只调整超出边界的点）"""
        if not joints or xy_contour.size == 0:
            return joints

        adjusted_joints = joints.copy()

        for name in self.joint_names:
            if name not in adjusted_joints:
                continue

            current_x = adjusted_joints[name][0]
            current_y = adjusted_joints[name][1]
            x_min, x_max = self.get_x_bounds_at_y(xy_contour, current_y)

            if x_min is not None and x_max is not None:
                if current_x < x_min:
                    adjusted_joints[name][0] = x_min + (x_max - x_min) * 0.05
                elif current_x > x_max:
                    adjusted_joints[name][0] = x_max - (x_max - x_min) * 0.05

        return adjusted_joints

    def annotate(self, point_cloud, initial_joints=None, enable_auto=True):
        """执行基于轮廓的自动标注（多视图融合）"""
        if not enable_auto:
            return initial_joints if initial_joints else self._create_default_joints(point_cloud)

        if initial_joints is None:
            initial_joints = self._create_default_joints(point_cloud)

        joints = initial_joints.copy()

        # 提取三个视图的轮廓
        yz_contour = self.extract_yz_contour(point_cloud)
        xz_contour = self.extract_xz_contour(point_cloud)
        xy_contour = self.extract_xy_contour(point_cloud)

        # 第一步：等比例缩放骨架到点云高度范围
        joints = self.scale_skeleton(joints, point_cloud)

        # 多视图融合迭代优化（3轮）
        # 通过多次迭代让三个视图的约束互相协调
        for iteration in range(3):
            # 正视图调整（YZ）- 调整y坐标
            joints = self.adjust_joints_yz(joints, yz_contour)

            # 侧视图调整（XZ）- 调整x坐标
            joints = self.adjust_joints_xz(joints, xz_contour)

            # 俯视图调整（XY）- 进一步约束x坐标
            joints = self.adjust_joints_xy(joints, xy_contour)

        return joints

    def _create_default_joints(self, point_cloud):
        """创建默认的关节点位置（基于点云范围的人体比例）"""
        x_min, x_max = point_cloud[:, 0].min(), point_cloud[:, 0].max()
        y_min, y_max = point_cloud[:, 1].min(), point_cloud[:, 1].max()
        z_min, z_max = point_cloud[:, 2].min(), point_cloud[:, 2].max()

        width = x_max - x_min
        height = z_max - z_min
        depth = y_max - y_min

        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        center_z = (z_min + z_max) / 2

        joints = {}

        joints['head'] = [center_x, center_y, z_max - height * 0.08]
        joints['neck'] = [center_x, center_y, z_max - height * 0.13]

        shoulder_width = width * 0.6
        joints['right_shoulder'] = [center_x, center_y - shoulder_width/2, z_max - height * 0.16]
        joints['left_shoulder'] = [center_x, center_y + shoulder_width/2, z_max - height * 0.16]

        arm_length = height * 0.25
        joints['right_elbow'] = [center_x, center_y - shoulder_width/2 - arm_length*0.3, z_max - height * 0.30]
        joints['left_elbow'] = [center_x, center_y + shoulder_width/2 + arm_length*0.3, z_max - height * 0.30]

        joints['right_hand'] = [center_x, center_y - shoulder_width/2 - arm_length*0.5, z_max - height * 0.42]
        joints['left_hand'] = [center_x, center_y + shoulder_width/2 + arm_length*0.5, z_max - height * 0.42]

        spine_length = height * 0.25
        joints['spine'] = [center_x, center_y, z_max - height * 0.25]

        hip_width = width * 0.4
        joints['right_hip'] = [center_x, center_y - hip_width/2, z_max - height * 0.48]
        joints['left_hip'] = [center_x, center_y + hip_width/2, z_max - height * 0.48]

        leg_length = height * 0.45
        joints['right_knee'] = [center_x, center_y - hip_width/2, z_max - height * 0.68]
        joints['left_knee'] = [center_x, center_y + hip_width/2, z_max - height * 0.68]

        joints['right_foot'] = [center_x, center_y - hip_width/2, z_min + height * 0.05]
        joints['left_foot'] = [center_x, center_y + hip_width/2, z_min + height * 0.05]

        return joints

    # ========== 姿态分类与模板匹配 ==========

    def extract_pose_features(self, point_cloud):
        """从点云中提取姿态特征"""
        features = {}

        # 计算整体尺寸
        x_min, x_max = point_cloud[:, 0].min(), point_cloud[:, 0].max()
        y_min, y_max = point_cloud[:, 1].min(), point_cloud[:, 1].max()
        z_min, z_max = point_cloud[:, 2].min(), point_cloud[:, 2].max()

        features['height'] = z_max - z_min
        features['width'] = y_max - y_min
        features['depth'] = x_max - x_min
        features['aspect_ratio'] = features['width'] / features['height']

        # 上半身区域（上半部分50%）
        upper_body_mask = point_cloud[:, 2] > z_min + features['height'] * 0.5
        upper_body_points = point_cloud[upper_body_mask]
        
        if len(upper_body_points) > 0:
            features['upper_body_width'] = upper_body_points[:, 1].max() - upper_body_points[:, 1].min()
            features['upper_body_depth'] = upper_body_points[:, 0].max() - upper_body_points[:, 0].min()
            features['upper_body_ratio'] = features['upper_body_width'] / features['width']
        else:
            features['upper_body_width'] = 0
            features['upper_body_depth'] = 0
            features['upper_body_ratio'] = 0

        # 手臂区域检测（肩部高度附近）
        shoulder_z = z_max - features['height'] * 0.16
        arm_mask = np.abs(point_cloud[:, 2] - shoulder_z) < features['height'] * 0.1
        arm_points = point_cloud[arm_mask]
        
        if len(arm_points) > 0:
            features['arm_width'] = arm_points[:, 1].max() - arm_points[:, 1].min()
            features['arm_ratio'] = features['arm_width'] / features['width']
        else:
            features['arm_width'] = 0
            features['arm_ratio'] = 0

        # 检测是否有抬手（手在头附近）
        head_z = z_max - features['height'] * 0.08
        hand_near_head_mask = np.abs(point_cloud[:, 2] - head_z) < features['height'] * 0.15
        hand_near_head_points = point_cloud[hand_near_head_mask]
        
        features['hand_near_head_count'] = len(hand_near_head_points)
        features['has_raised_hand'] = features['hand_near_head_count'] > len(point_cloud) * 0.01

        return features

    def classify_pose(self, point_cloud):
        """根据点云特征判断姿态类型"""
        features = self.extract_pose_features(point_cloud)

        # 规则1：T-pose检测 - 手臂水平展开，上半身宽度接近整体宽度
        if features['arm_ratio'] > 0.7 and features['aspect_ratio'] > 0.6:
            return 't_pose'
        
        # 规则2：举手姿态检测 - 有手在头部附近
        if features['has_raised_hand']:
            return 'arm_up'
        
        # 规则3：宽姿态检测 - 上半身较宽
        if features['upper_body_ratio'] > 0.7 and features['aspect_ratio'] > 0.5:
            return 'wide'
        
        # 默认：站立姿态
        return 'standing'

    def _create_arm_up_skeleton(self, point_cloud):
        """创建举手姿态的骨架模板"""
        x_min, x_max = point_cloud[:, 0].min(), point_cloud[:, 0].max()
        y_min, y_max = point_cloud[:, 1].min(), point_cloud[:, 1].max()
        z_min, z_max = point_cloud[:, 2].min(), point_cloud[:, 2].max()

        width = x_max - x_min
        height = z_max - z_min

        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        center_z = (z_min + z_max) / 2

        joints = {}

        # 头部和颈部
        joints['head'] = [center_x, center_y, z_max - height * 0.08]
        joints['neck'] = [center_x, center_y, z_max - height * 0.18]

        # 肩部（较窄）
        shoulder_width = width * 0.4
        joints['right_shoulder'] = [center_x, center_y - shoulder_width/2, z_max - height * 0.20]
        joints['left_shoulder'] = [center_x, center_y + shoulder_width/2, z_max - height * 0.20]

        # 肘部（抬起）
        arm_length = height * 0.3
        joints['right_elbow'] = [center_x, center_y - shoulder_width/2, z_max - height * 0.35]
        joints['left_elbow'] = [center_x, center_y + shoulder_width/2, z_max - height * 0.35]

        # 手部（举过头顶）
        joints['right_hand'] = [center_x, center_y - shoulder_width/2, z_max - height * 0.05]
        joints['left_hand'] = [center_x, center_y + shoulder_width/2, z_max - height * 0.05]

        # 脊柱
        joints['spine'] = [center_x, center_y, z_max - height * 0.35]

        # 髋部
        hip_width = width * 0.4
        joints['right_hip'] = [center_x, center_y - hip_width/2, z_max - height * 0.55]
        joints['left_hip'] = [center_x, center_y + hip_width/2, z_max - height * 0.55]

        # 膝盖和脚部
        leg_length = height * 0.4
        joints['right_knee'] = [center_x, center_y - hip_width/2, z_max - height * 0.75]
        joints['left_knee'] = [center_x, center_y + hip_width/2, z_max - height * 0.75]

        joints['right_foot'] = [center_x, center_y - hip_width/2, z_min + height * 0.05]
        joints['left_foot'] = [center_x, center_y + hip_width/2, z_min + height * 0.05]

        return joints

    def _create_t_pose_skeleton(self, point_cloud):
        """创建T-pose姿态的骨架模板（双臂水平展开）"""
        x_min, x_max = point_cloud[:, 0].min(), point_cloud[:, 0].max()
        y_min, y_max = point_cloud[:, 1].min(), point_cloud[:, 1].max()
        z_min, z_max = point_cloud[:, 2].min(), point_cloud[:, 2].max()

        width = x_max - x_min
        height = z_max - z_min

        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        center_z = (z_min + z_max) / 2

        joints = {}

        # 头部和颈部
        joints['head'] = [center_x, center_y, z_max - height * 0.08]
        joints['neck'] = [center_x, center_y, z_max - height * 0.15]

        # 肩部（较宽，接近身体边缘）
        shoulder_width = width * 0.8
        joints['right_shoulder'] = [center_x, center_y - shoulder_width/2, z_max - height * 0.20]
        joints['left_shoulder'] = [center_x, center_y + shoulder_width/2, z_max - height * 0.20]

        # 肘部（伸直，与肩部同高度）
        arm_length = height * 0.25
        joints['right_elbow'] = [center_x, center_y - shoulder_width/2 - arm_length*0.5, z_max - height * 0.20]
        joints['left_elbow'] = [center_x, center_y + shoulder_width/2 + arm_length*0.5, z_max - height * 0.20]

        # 手部（完全展开）
        joints['right_hand'] = [center_x, center_y - shoulder_width/2 - arm_length, z_max - height * 0.20]
        joints['left_hand'] = [center_x, center_y + shoulder_width/2 + arm_length, z_max - height * 0.20]

        # 脊柱
        joints['spine'] = [center_x, center_y, z_max - height * 0.35]

        # 髋部
        hip_width = width * 0.5
        joints['right_hip'] = [center_x, center_y - hip_width/2, z_max - height * 0.55]
        joints['left_hip'] = [center_x, center_y + hip_width/2, z_max - height * 0.55]

        # 膝盖和脚部
        leg_length = height * 0.4
        joints['right_knee'] = [center_x, center_y - hip_width/2, z_max - height * 0.75]
        joints['left_knee'] = [center_x, center_y + hip_width/2, z_max - height * 0.75]

        joints['right_foot'] = [center_x, center_y - hip_width/2, z_min + height * 0.05]
        joints['left_foot'] = [center_x, center_y + hip_width/2, z_min + height * 0.05]

        return joints

    def _create_wide_skeleton(self, point_cloud):
        """创建宽姿态的骨架模板（比站立姿势更宽）"""
        x_min, x_max = point_cloud[:, 0].min(), point_cloud[:, 0].max()
        y_min, y_max = point_cloud[:, 1].min(), point_cloud[:, 1].max()
        z_min, z_max = point_cloud[:, 2].min(), point_cloud[:, 2].max()

        width = x_max - x_min
        height = z_max - z_min

        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        center_z = (z_min + z_max) / 2

        joints = {}

        # 头部和颈部
        joints['head'] = [center_x, center_y, z_max - height * 0.08]
        joints['neck'] = [center_x, center_y, z_max - height * 0.15]

        # 肩部（较宽）
        shoulder_width = width * 0.7
        joints['right_shoulder'] = [center_x, center_y - shoulder_width/2, z_max - height * 0.20]
        joints['left_shoulder'] = [center_x, center_y + shoulder_width/2, z_max - height * 0.20]

        # 肘部（略微弯曲）
        arm_length = height * 0.25
        joints['right_elbow'] = [center_x, center_y - shoulder_width/2 - arm_length*0.4, z_max - height * 0.35]
        joints['left_elbow'] = [center_x, center_y + shoulder_width/2 + arm_length*0.4, z_max - height * 0.35]

        # 手部
        joints['right_hand'] = [center_x, center_y - shoulder_width/2 - arm_length*0.7, z_max - height * 0.45]
        joints['left_hand'] = [center_x, center_y + shoulder_width/2 + arm_length*0.7, z_max - height * 0.45]

        # 脊柱
        joints['spine'] = [center_x, center_y, z_max - height * 0.35]

        # 髋部（较宽）
        hip_width = width * 0.5
        joints['right_hip'] = [center_x, center_y - hip_width/2, z_max - height * 0.55]
        joints['left_hip'] = [center_x, center_y + hip_width/2, z_max - height * 0.55]

        # 膝盖和脚部
        leg_length = height * 0.4
        joints['right_knee'] = [center_x, center_y - hip_width/2, z_max - height * 0.75]
        joints['left_knee'] = [center_x, center_y + hip_width/2, z_max - height * 0.75]

        joints['right_foot'] = [center_x, center_y - hip_width/2, z_min + height * 0.05]
        joints['left_foot'] = [center_x, center_y + hip_width/2, z_min + height * 0.05]

        return joints

    def annotate_with_pose_detection(self, point_cloud, initial_joints=None, enable_auto=True):
        """结合姿态分类的自动标注"""
        if not enable_auto:
            return initial_joints if initial_joints else self._create_default_joints(point_cloud)

        # 如果已有骨架，直接进行轮廓调整
        if initial_joints is not None and len(initial_joints) > 0:
            return self.annotate(point_cloud, initial_joints, enable_auto=True)

        # 姿态分类
        pose_type = self.classify_pose(point_cloud)

        # 根据姿态类型选择骨架模板
        if pose_type == 'arm_up':
            joints = self._create_arm_up_skeleton(point_cloud)
        elif pose_type == 't_pose':
            joints = self._create_t_pose_skeleton(point_cloud)
        elif pose_type == 'wide':
            joints = self._create_wide_skeleton(point_cloud)
        else:
            joints = self._create_default_joints(point_cloud)

        # 应用轮廓约束调整
        joints = self.annotate(point_cloud, joints, enable_auto=True)

        return joints