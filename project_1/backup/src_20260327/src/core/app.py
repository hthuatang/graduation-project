import sys
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from src.core.main_window import MainWindow

class PoseAnnotatorApp:
    def __init__(self):
        self.app = QApplication(sys.argv)
        self.app.setApplicationName("人体点云姿态标注工具")
        self.app.setApplicationVersion("1.0.0")
        self.window = None
    
    def run(self):
        self.window = MainWindow()
        self.window.show()
        return self.app.exec_()

if __name__ == "__main__":
    app = PoseAnnotatorApp()
    sys.exit(app.run())
