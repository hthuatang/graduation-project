import sys
import os

# 添加当前目录到sys.path
base_dir = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, base_dir)

def get_resource_path(relative_path):
    """获取资源文件的绝对路径"""
    if getattr(sys, 'frozen', False):
        base_path = sys._MEIPASS
    else:
        base_path = base_dir
    return os.path.join(base_path, relative_path)

def main():
    from core.app import PoseAnnotatorApp
    app = PoseAnnotatorApp()
    app.run()

if __name__ == "__main__":
    main()
