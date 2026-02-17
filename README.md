# CIFAR-10 Classifier — TensorFlow.js + React

A web-based image classification application that identifies objects from the CIFAR-10 dataset using TensorFlow.js and React. Upload or drag-and-drop an image to get real-time predictions with confidence scores.

## Features

- **Real-time Image Classification**: Classify images into 10 CIFAR-10 categories with instant feedback
- **Drag-and-Drop UI**: Intuitive interface for uploading images
- **Confidence Scores**: View prediction confidence for all 10 classes
- **Emoji Indicators**: Visual representation of classified objects
- **Browser-Based Inference**: Runs entirely in the browser with TensorFlow.js—no server required

## Supported Classes

- ✈️ Airplane
- 🚗 Automobile
- 🐦 Bird
- 🐱 Cat
- 🦌 Deer
- 🐶 Dog
- 🐸 Frog
- 🐴 Horse
- 🚢 Ship
- 🚚 Truck

## Prerequisites

- **Node.js** (v16 or higher)
- **npm** or **yarn**

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd test_cifar10
```

2. Install dependencies:
```bash
npm install
```

## Usage

### Development Server

Start the development server with hot reload:
```bash
npm run dev
```

Open [http://localhost:5173](http://localhost:5173) in your browser.

### Production Build

Build the application for production:
```bash
npm run build
```

The optimized files will be in the `dist/` directory.

### Preview Production Build

Preview the production build locally:
```bash
npm run preview
```

## Project Structure

```
test_cifar10/
├── index.html                 # Main HTML entry point
├── package.json              # Dependencies and scripts
├── vite.config.js            # Vite configuration
├── src/
│   ├── main.jsx             # React app entry point
│   ├── app.jsx              # Main application component
│   └── index.css            # Styles
├── model/
│   ├── cifar10.keras        # Original trained Keras model
│   ├── model.tflite         # TensorFlow Lite format
│   ├── convert_to_tfjs.py   # Script to convert models to TensorFlow.js format
│   └── training_cifar10.ipynb # Jupyter notebook for model training
└── tfjs_model/
    └── model.json           # TensorFlow.js model & weights
```

## Model Details

The pre-trained CIFAR-10 model is included in the `tfjs_model/` directory and automatically loaded when the app starts.

### Model Conversion

The original model was trained using Keras and converted to TensorFlow.js format. To regenerate the model files:

```bash
python model/convert_to_tfjs.py
```

### Training

To retrain the model, use the provided Jupyter notebook:
```bash
jupyter notebook model/training_cifar10.ipynb
```

## Technologies Used

- **[TensorFlow.js](https://www.tensorflow.org/js)** - Machine learning in JavaScript
- **[React](https://react.dev/)** - UI library
- **[Vite](https://vitejs.dev/)** - Build tool and dev server
- **[TensorFlow/Keras](https://tensorflow.org/)** - Model training framework

## Dependencies

- `@tensorflow/tfjs@^4.22.0` - Core TensorFlow.js library
- `react@^19.0.0` - React framework
- `react-dom@^19.0.0` - React DOM rendering

## Getting Started Quick Guide

1. Install dependencies: `npm install`
2. Start dev server: `npm run dev`
3. Open browser to `http://localhost:5173`
4. Upload an image or drag-and-drop to classify

## Notes

- Images are processed in the browser—no data is sent to external servers
- Best results with images similar to CIFAR-10 dataset (32x32 pixel objects)
- Model is ~5-10MB and loads on first visit (cached by browser afterward)

## License

This project is provided as-is for educational purposes.

## Contributing

Contributions are welcome! Feel free to submit issues or pull requests to improve the application.
