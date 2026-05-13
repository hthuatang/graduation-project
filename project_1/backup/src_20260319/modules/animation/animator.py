import numpy as np
import copy

class Animator:
    def __init__(self):
        self.animation_frames = []
        self.current_frame = 0
        self.is_playing = False
        self.playback_speed = 1.0
        self.playback_direction = 1
        
        self.point_cloud_frames = []
        self.skeleton_frames = []
        
        self.on_frame_change = None
        self.on_playback_state_change = None
    
    def add_frame(self, point_cloud, skeleton_data):
        self.point_cloud_frames.append(copy.deepcopy(point_cloud))
        self.skeleton_frames.append(copy.deepcopy(skeleton_data))
    
    def set_frames(self, point_clouds, skeletons):
        self.point_cloud_frames = list(point_clouds)
        self.skeleton_frames = list(skeletons)
        self.current_frame = 0
    
    def clear_frames(self):
        self.point_cloud_frames.clear()
        self.skeleton_frames.clear()
        self.current_frame = 0
        self.is_playing = False
    
    def get_frame_count(self):
        return len(self.point_cloud_frames)
    
    def get_current_frame(self):
        if 0 <= self.current_frame < len(self.point_cloud_frames):
            return {
                'frame_index': self.current_frame,
                'point_cloud': self.point_cloud_frames[self.current_frame],
                'skeleton': self.skeleton_frames[self.current_frame]
            }
        return None
    
    def set_current_frame(self, index):
        if 0 <= index < len(self.point_cloud_frames):
            self.current_frame = index
            if self.on_frame_change:
                self.on_frame_change(self.get_current_frame())
    
    def next_frame(self):
        if self.current_frame < len(self.point_cloud_frames) - 1:
            self.current_frame += 1
            if self.on_frame_change:
                self.on_frame_change(self.get_current_frame())
            return True
        return False
    
    def previous_frame(self):
        if self.current_frame > 0:
            self.current_frame -= 1
            if self.on_frame_change:
                self.on_frame_change(self.get_current_frame())
            return True
        return False
    
    def play(self):
        if len(self.point_cloud_frames) > 1:
            self.is_playing = True
            if self.on_playback_state_change:
                self.on_playback_state_change(True)
    
    def pause(self):
        self.is_playing = False
        if self.on_playback_state_change:
            self.on_playback_state_change(False)
    
    def stop(self):
        self.is_playing = False
        self.current_frame = 0
        if self.on_playback_state_change:
            self.on_playback_state_change(False)
    
    def toggle_play_pause(self):
        if self.is_playing:
            self.pause()
        else:
            self.play()
    
    def set_playback_speed(self, speed):
        self.playback_speed = max(0.5, min(2.0, speed))
    
    def get_playback_speed(self):
        return self.playback_speed
    
    def set_playback_direction(self, direction):
        self.playback_direction = 1 if direction >= 0 else -1
    
    def update(self):
        if not self.is_playing:
            return
        
        if self.playback_direction > 0:
            if not self.next_frame():
                self.stop()
        else:
            if not self.previous_frame():
                self.stop()
    
    def get_frame_at_index(self, index):
        if 0 <= index < len(self.point_cloud_frames):
            return {
                'frame_index': index,
                'point_cloud': self.point_cloud_frames[index],
                'skeleton': self.skeleton_frames[index]
            }
        return None
    
    def get_frames_in_range(self, start, end):
        frames = []
        for i in range(start, min(end, len(self.point_cloud_frames))):
            frames.append(self.get_frame_at_index(i))
        return frames
    
    def get_skeleton_at_frame(self, frame_index):
        if 0 <= frame_index < len(self.skeleton_frames):
            return self.skeleton_frames[frame_index]
        return None
    
    def get_point_cloud_at_frame(self, frame_index):
        if 0 <= frame_index < len(self.point_cloud_frames):
            return self.point_cloud_frames[frame_index]
        return None
    
    def interpolate_skeleton(self, frame1, frame2, t):
        if frame1 not in self.skeleton_frames or frame2 not in self.skeleton_frames:
            return None
        
        skeleton1 = self.skeleton_frames[frame1]
        skeleton2 = self.skeleton_frames[frame2]
        
        if not skeleton1 or not skeleton2:
            return None
        
        interpolated_joints = {}
        
        joints1 = skeleton1.get('joints', {})
        joints2 = skeleton2.get('joints', {})
        
        for joint_name in joints1.keys():
            if joint_name in joints2:
                pos1 = np.array(joints1[joint_name])
                pos2 = np.array(joints2[joint_name])
                interpolated_joints[joint_name] = (pos1 + (pos2 - pos1) * t).tolist()
            else:
                interpolated_joints[joint_name] = joints1[joint_name]
        
        return {
            'joints': interpolated_joints,
            'bones': skeleton1.get('bones', []),
            'joint_names_cn': skeleton1.get('joint_names_cn', {})
        }
    
    def export_frames(self, output_dir):
        import os
        exported_files = []
        
        for i in range(len(self.point_cloud_frames)):
            frame_data = {
                'frame_index': i,
                'point_cloud': self.point_cloud_frames[i].tolist() if self.point_cloud_frames[i] is not None else None,
                'skeleton': self.skeleton_frames[i]
            }
            
            filename = os.path.join(output_dir, f"frame_{i:04d}.json")
            import json
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(frame_data, f, indent=2)
            exported_files.append(filename)
        
        return exported_files
    
    def import_frames(self, input_dir):
        import os
        import json
        
        self.clear_frames()
        
        files = sorted([f for f in os.listdir(input_dir) if f.endswith('.json')])
        
        for filename in files:
            filepath = os.path.join(input_dir, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                frame_data = json.load(f)
            
            pc = frame_data.get('point_cloud')
            point_cloud = np.array(pc) if pc else None
            skeleton = frame_data.get('skeleton', {})
            
            self.add_frame(point_cloud, skeleton)
