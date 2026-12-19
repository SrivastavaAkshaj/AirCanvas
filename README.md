# Air Canvas — Intelligent Gesture-Based Virtual Drawing

Air Canvas is a real-time, touchless drawing and writing application that uses computer vision, hand gesture recognition, and adaptive motion filtering to transform hand movements into digital artwork.

The project explores human-computer interaction, signal processing, computer vision, and deep learning to create an intuitive virtual drawing environment using a standard webcam.

## Features

- Real-time hand tracking using MediaPipe
- Touchless drawing and writing
- Pinch-based precision writing
- Gesture-controlled colour and tool selection
- Dynamic brush and eraser size adjustment
- Adaptive Kalman filtering for motion stabilization
- Tracking jump rejection and stroke interpolation
- Undo and redo functionality
- Whiteboard mode with writing guidelines
- Geometric shape recognition and correction
- Image export functionality
- Experimental CNN-based handwritten digit recognition

## Technology Stack

| Technology | Application |
|---|---|
| Python | Core application development |
| OpenCV | Image processing and computer vision |
| MediaPipe | Hand landmark detection |
| NumPy | Numerical and matrix operations |
| Kalman Filter | Motion estimation and stabilization |
| TensorFlow / Keras | Experimental deep learning component |
| MNIST | Handwritten digit model training |

## System Architecture

```text
Webcam Input
      |
Hand Landmark Detection
      |
Gesture Recognition
      |
Adaptive Kalman Filtering
      |
Precision Stroke Engine
      |
Virtual Canvas
      |
Geometric Shape Recognition
      |
Image Export
```

## Installation

Python 3.11 is recommended.

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/AirCanvas.git
cd AirCanvas
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate the virtual environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python air_canvas.py
```

## Gesture Controls

| Gesture | Function |
|---|---|
| Thumb and index finger pinch | Precision writing |
| Release pinch | Stop writing |
| Index finger raised | Freehand drawing mode |
| Index and middle fingers raised | Tool selection |
| Index, middle and ring fingers raised | Brush size adjustment |

## Keyboard Controls

| Key | Function |
|---|---|
| W | Precision writing mode |
| D | Freehand drawing mode |
| B | Whiteboard mode |
| G | Writing guidelines |
| L | Toggle hand landmarks |
| K | Toggle Kalman filtering |
| Z | Undo |
| Y | Redo |
| H | Geometric shape recognition |
| C | Clear canvas |
| S | Save drawing |
| Q | Exit application |

## Technical Concepts

### Adaptive Kalman Filtering

A position-velocity state-space model estimates fingertip motion and reduces tracking noise. Process noise is adjusted according to estimated movement speed to balance responsiveness and stability.

### Precision Writing Engine

The writing engine combines normalized pinch detection, gesture hysteresis, motion filtering, stroke interpolation, dead-zone filtering and tracking jump rejection.

### Geometric Shape Recognition

The shape recognition module uses contour extraction, morphological operations, polygon approximation, circularity analysis and principal direction estimation to classify and reconstruct hand-drawn geometric shapes.

The current implementation supports single-shape recognition.

### Deep Learning

An experimental convolutional neural network has been developed for handwritten digit recognition using the MNIST dataset.

Model training and image preprocessing scripts are included. Model serialization troubleshooting and application integration are currently in progress.

To install the experimental ML dependencies:

```bash
python -m pip install -r requirements-ml.txt
```

To train the digit recognition model:

```bash
python train_digit_model.py
```

## Future Improvements

- Complete CNN-based handwritten digit recognition
- Handwritten letter recognition using EMNIST
- Multi-character recognition
- Mathematical expression recognition
- Multiple-shape recognition
- Improved handwriting stabilization
- Enhanced graphical user interface
- Performance optimization

## Author

**Akshaj Srivastava**

Electrical and Computer Engineering Student

Interested in Machine Learning, Deep Learning, Computer Vision, Signal Processing and Embedded Systems.