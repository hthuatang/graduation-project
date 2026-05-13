# Human Point Cloud 3D Pose Annotation Tool

An interactive 3D pose annotation and skeleton editing tool designed for human point cloud data.

## Project Overview

This tool is primarily used for annotating skeletal systems on 3D point cloud data, supporting manual editing, automatic annotation, and pose classification. It is suitable for applications such as human pose analysis, motion capture data processing, and action recognition.

## Core Features

### Point Cloud Loading and Display
- Supports loading multiple point cloud formats (OBJ, TXT, PLY, etc.)
- Interactive 3D visualization
- Multi-angle view switching (front, back, left, right, top, bottom)
- Camera view control and reset

### Skeleton Editing
- Automatic generation of default human skeleton template
- Drag-and-drop editing of joint nodes
- Management and constraint of bone connections
- Bone length locking
- Symmetric auto-alignment
- Undo/redo support

### Auxiliary Annotation
- Automatic pose annotation based on contour lines
- Pose feature extraction and classification recognition
- Support for multiple standard pose templates (T-pose, A-pose, standing pose, etc.)

### Preprocessing Functions
- Point cloud denoising (statistical filtering)
- Point cloud downsampling (voxel grid)

### Animation Playback
- Multi-frame point cloud sequence animation
- Skeleton animation playback
- Adjustable playback speed
- Playback direction control

### File Management
- Batch loading of point cloud files
- Export of annotation results (JSON, XML formats)
- Recent file history

## Technology Stack

- **Language**: Python
- **GUI Framework**: PyQt5
- **3D Rendering**: Web-based interactive 3D viewer (JavaScript/HTML5)
- **Data Processing**: NumPy

## Installation Dependencies

```bash
pip install -r requirements.txt
```

Main dependencies include:
- NumPy
- PyQt5

## Running the Program

```bash
cd project_1/src
python main.py
```

## Usage Instructions

### Loading Point Clouds
Load point cloud files via the menu: `File -> Open Point Cloud`. Supports batch processing by scanning multiple files in the same directory.

### Editing Skeleton
1. Use `Skeleton -> Generate Default Skeleton` to create an initial skeleton.
2. Edit joint nodes by dragging them in the 3D view.
3. Precisely position joints using the control panel.

### Automatic Annotation
Use `Skeleton -> Automatic Annotation` to generate skeletons automatically based on contour lines.

### Exporting Annotations
Save annotation results via `File -> Export Annotation` in JSON or XML format.

## Keyboard Shortcuts

- **Ctrl+Z**: Undo
- **Ctrl+Y**: Redo
- **Ctrl+O**: Open file
- **Ctrl+S**: Save annotations
- **Number keys 1-6**: Switch views

## Project Structure

```
project_1/
├── src/
│   ├── core/           # Core application modules
│   ├── modules/        # Functional modules
│   │   ├── animation/  # Animation module
│   │   ├── annotation/ # Annotation module
│   │   ├── file_manager/ # File management module
│   │   ├── preprocessing/ # Preprocessing module
│   │   └── skeleton/   # Skeleton module
│   ├── ui/             # User interface
│   └── utils/          # Utility functions
```

## License

This project is a graduation design project. For specific licensing information, please refer to the project repository.