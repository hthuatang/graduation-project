import json
import os
import time
from datetime import datetime

class DataManager:
    def __init__(self, default_save_dir=None):
        if default_save_dir is None:
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            self.default_save_dir = os.path.join(project_root, "0", "测试结果")
        else:
            self.default_save_dir = default_save_dir
        os.makedirs(self.default_save_dir, exist_ok=True)
        
        self.annotations = {}
        self.recent_files = []
        self.current_file = None
        self.max_recent_files = 20
        self.auto_save_enabled = True
        self.auto_save_interval = 60
        
        self._load_recent_files()
    
    def _get_save_path(self, original_file_path):
        base_name = os.path.splitext(os.path.basename(original_file_path))[0]
        return os.path.join(self.default_save_dir, f"{base_name}_annotation.json")
    
    def save_annotation(self, annotation, original_file_path):
        save_path = self._get_save_path(original_file_path)
        
        data = {
            'original_file': original_file_path,
            'saved_at': datetime.now().isoformat(),
            'joints': annotation.get('joints', {}),
            'bones': annotation.get('bones', []),
            'point_cloud': annotation.get('point_cloud'),
            'metadata': {
                'version': '1.0',
                'tool': '人体点云姿态标注工具'
            }
        }
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        self.annotations[original_file_path] = {
            'path': save_path,
            'data': data,
            'modified': False
        }
        
        self._add_recent_file(original_file_path)
        
        return save_path
    
    def load_annotation(self, original_file_path):
        if original_file_path in self.annotations:
            return self.annotations[original_file_path]['data']
        
        save_path = self._get_save_path(original_file_path)
        if os.path.exists(save_path):
            with open(save_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            self.annotations[original_file_path] = {
                'path': save_path,
                'data': data,
                'modified': False
            }
            return data
        
        return None
    
    def has_annotation(self, file_path):
        save_path = self._get_save_path(file_path)
        return os.path.exists(save_path)
    
    def delete_annotation(self, file_path):
        if file_path in self.annotations:
            del self.annotations[file_path]
        
        save_path = self._get_save_path(file_path)
        if os.path.exists(save_path):
            os.remove(save_path)
    
    def _add_recent_file(self, file_path):
        if file_path in self.recent_files:
            self.recent_files.remove(file_path)
        
        self.recent_files.insert(0, file_path)
        
        if len(self.recent_files) > self.max_recent_files:
            self.recent_files = self.recent_files[:self.max_recent_files]
        
        self._save_recent_files()
    
    def _load_recent_files(self):
        recent_file_path = os.path.join(self.default_save_dir, 'recent_files.json')
        if os.path.exists(recent_file_path):
            try:
                with open(recent_file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    # 确保加载的是列表类型
                    if isinstance(data, list):
                        self.recent_files = data
                    else:
                        self.recent_files = []
            except:
                self.recent_files = []
    
    def _save_recent_files(self):
        recent_file_path = os.path.join(self.default_save_dir, 'recent_files.json')
        try:
            with open(recent_file_path, 'w', encoding='utf-8') as f:
                json.dump(self.recent_files, f, indent=2)
        except:
            pass
    
    def get_recent_files(self):
        valid_files = []
        for f in self.recent_files:
            if os.path.exists(f):
                valid_files.append(f)
        return valid_files
    
    def add_recent_file(self, file_path):
        self._add_recent_file(file_path)
    
    def search_annotations(self, keyword=None, start_date=None, end_date=None):
        results = []
        
        for file_path, info in self.annotations.items():
            data = info['data']
            
            if keyword:
                base_name = os.path.basename(file_path).lower()
                if keyword.lower() not in base_name:
                    continue
            
            if start_date or end_date:
                saved_at = data.get('saved_at', '')
                try:
                    dt = datetime.fromisoformat(saved_at)
                    if start_date and dt < start_date:
                        continue
                    if end_date and dt > end_date:
                        continue
                except:
                    pass
            
            results.append({
                'file': file_path,
                'saved_at': data.get('saved_at'),
                'joints_count': len(data.get('joints', {})),
                'bones_count': len(data.get('bones', []))
            })
        
        return results
    
    def has_unsaved_changes(self):
        for info in self.annotations.values():
            if info.get('modified', False):
                return True
        return False
    
    def add_file(self, point_cloud, file_path):
        self.current_file = file_path
        self._add_recent_file(file_path)
    
    def get_current_file(self):
        return self.current_file
    
    def set_current_file(self, file_path):
        self.current_file = file_path
    
    def get_default_save_dir(self):
        return self.default_save_dir
    
    def set_default_save_dir(self, directory):
        self.default_save_dir = directory
        os.makedirs(self.default_save_dir, exist_ok=True)
