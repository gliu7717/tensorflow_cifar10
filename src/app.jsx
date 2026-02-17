import { useState, useRef, useCallback, useEffect } from 'react';
import * as tf from '@tensorflow/tfjs';


const CLASS_NAMES = [
    'Airplane',
    'Automobile',
    'Bird',
    'Cat',
    'Deer',
    'Dog',
    'Frog',
    'Horse',
    'Ship',
    'Truck',
];


const CLASS_EMOJIS = {
    Airplane: '✈️',
    Automobile: '🚗',
    Bird: '🐦',
    Cat: '🐱',
    Deer: '🦌',
    Dog: '🐶',
    Frog: '🐸',
    Horse: '🐴',
    Ship: '🚢',
    Truck: '🚚',
};


const MODEL_URL = '/tfjs_model/model.json';


export default function App() {
    const [model, setModel] = useState(null);
    const [modelStatus, setModelStatus] = useState('loading');
    const [imageUrl, setImageUrl] = useState(null);
    const [prediction, setPrediction] = useState(null);
    const [confidences, setConfidences] = useState(null);
    const [isPredicting, setIsPredicting] = useState(false);
    const [dragActive, setDragActive] = useState(false);


    const imageRef = useRef(null);
    const fileInputRef = useRef(null);


    useEffect(() => {
        let cancelled = false;


        async function load() {
            try {
                const loadedModel = await tf.loadLayersModel(MODEL_URL);
                if (!cancelled) {
                    setModel(loadedModel);
                    setModelStatus('ready');
                    console.log('Model loaded successfully');
                }
            } catch (err) {
                console.error('Failed to load model:', err);
                if (!cancelled) {
                    setModelStatus('error');
                }
            }
        }


        load();
        return () => {
            cancelled = true;
        };
    }, []);


    const handleFileSelect = useCallback((file) => {
        if (!file || !file.type.startsWith('image/')) return;
        const url = URL.createObjectURL(file);
        setImageUrl(url);
        setPrediction(null);
        setConfidences(null);
    }, []);


    const handleInputChange = useCallback(
        (e) => {
            const file = e.target.files?.[0];
            handleFileSelect(file);
        },
        [handleFileSelect]
    );


    const handleDrag = useCallback((e) => {
        e.preventDefault();
        e.stopPropagation();
        if (e.type === 'dragenter' || e.type === 'dragover') {
            setDragActive(true);
        } else if (e.type === 'dragleave') {
            setDragActive(false);
        }
    }, []);


    const handleDrop = useCallback(
        (e) => {
            e.preventDefault();
            e.stopPropagation();
            setDragActive(false);
            const file = e.dataTransfer.files?.[0];
            handleFileSelect(file);
        },
        [handleFileSelect]
    );


    const handlePredict = useCallback(async () => {
        if (!model || !imageRef.current) return;


        setIsPredicting(true);
        setPrediction(null);
        setConfidences(null);


        try {
            await new Promise((r) => setTimeout(r, 50));


            const tensor = tf.tidy(() => {
                return tf.browser
                    .fromPixels(imageRef.current)
                    .resizeNearestNeighbor([32, 32])
                    .toFloat()
                    .div(255.0)
                    .expandDims(0);
            });


            const predictions = model.predict(tensor);
            const probabilities = await predictions.data();
            tensor.dispose();
            predictions.dispose();


            const maxIndex = probabilities.indexOf(Math.max(...probabilities));
            const className = CLASS_NAMES[maxIndex];


            const allConfidences = CLASS_NAMES.map((name, i) => ({
                name,
                emoji: CLASS_EMOJIS[name],
                probability: probabilities[i],
            })).sort((a, b) => b.probability - a.probability);


            setPrediction(className);
            setConfidences(allConfidences);
        } catch (err) {
            console.error('Prediction failed:', err);
        } finally {
            setIsPredicting(false);
        }
    }, [model]);


    const handleReset = useCallback(() => {
        setImageUrl(null);
        setPrediction(null);
        setConfidences(null);
        if (fileInputRef.current) fileInputRef.current.value = '';
    }, []);


    return (
        <div className="app">
            <header className="header">
                <div className="header-content">
                    <h1>CIFAR-10 Image Classifier</h1>
                    <p className="subtitle">
                        Powered by TensorFlow.js — runs entirely in your browser
                    </p>
                    <ModelStatusBadge status={modelStatus} />
                </div>
            </header>


            <main className="main">
                <div className="card">
                    <h2>Upload an Image</h2>
                    <p className="card-description">
                        Upload any image and the model will classify it into one of 10
                        categories: airplane, automobile, bird, cat, deer, dog, frog, horse,
                        ship, or truck.
                    </p>


                    <div
                        className={`dropzone ${dragActive ? 'dropzone--active' : ''} ${imageUrl ? 'dropzone--has-image' : ''}`}
                        onDragEnter={handleDrag}
                        onDragLeave={handleDrag}
                        onDragOver={handleDrag}
                        onDrop={handleDrop}
                        onClick={() => fileInputRef.current?.click()}
                    >
                        <input
                            ref={fileInputRef}
                            type="file"
                            accept="image/*"
                            onChange={handleInputChange}
                            className="file-input"
                        />


                        {imageUrl ? (
                            <img
                                ref={imageRef}
                                src={imageUrl}
                                alt="Uploaded preview"
                                className="preview-image"
                                crossOrigin="anonymous"
                            />
                        ) : (
                            <div className="dropzone-placeholder">
                                <svg
                                    width="48"
                                    height="48"
                                    viewBox="0 0 24 24"
                                    fill="none"
                                    stroke="currentColor"
                                    strokeWidth="1.5"
                                    strokeLinecap="round"
                                    strokeLinejoin="round"
                                >
                                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                                    <polyline points="17 8 12 3 7 8" />
                                    <line x1="12" y1="3" x2="12" y2="15" />
                                </svg>
                                <span>Drop an image here or click to browse</span>
                            </div>
                        )}
                    </div>


                    <div className="actions">
                        <button
                            className="btn btn--primary"
                            onClick={handlePredict}
                            disabled={!imageUrl || !model || isPredicting}
                        >
                            {isPredicting ? (
                                <>
                                    <span className="spinner" />
                                    Predicting…
                                </>
                            ) : (
                                'Predict'
                            )}
                        </button>


                        {imageUrl && (
                            <button className="btn btn--secondary" onClick={handleReset}>
                                Clear
                            </button>
                        )}
                    </div>
                </div>


                {prediction && confidences && (
                    <div className="card results-card">
                        <h2>
                            {CLASS_EMOJIS[prediction]} Prediction: {prediction}
                        </h2>
                        <p className="confidence-lead">
                            {(confidences[0].probability * 100).toFixed(1)}% confidence
                        </p>


                        <div className="confidence-bars">
                            {confidences.map(({ name, emoji, probability }) => (
                                <div key={name} className="confidence-row">
                                    <span className="confidence-label">
                                        {emoji} {name}
                                    </span>
                                    <div className="confidence-track">
                                        <div
                                            className="confidence-fill"
                                            style={{ width: `${(probability * 100).toFixed(1)}%` }}
                                        />
                                    </div>
                                    <span className="confidence-value">
                                        {(probability * 100).toFixed(1)}%
                                    </span>
                                </div>
                            ))}
                        </div>
                    </div>
                )}
            </main>


            <footer className="footer">
                <p>
                    Model trained on the{' '}
                    <a
                        href="https://www.cs.toronto.edu/~kriz/cifar.html"
                        target="_blank"
                        rel="noopener noreferrer"
                    >
                        CIFAR-10 dataset
                    </a>{' '}
                    — React + Vite + TensorFlow.js
                </p>
            </footer>
        </div>
    );
}


function ModelStatusBadge({ status }) {
    const config = {
        loading: { label: 'Loading model…', className: 'badge--loading' },
        ready: { label: 'Model ready', className: 'badge--ready' },
        error: { label: 'Model failed to load', className: 'badge--error' },
    };


    const { label, className } = config[status];


    return (
        <span className={`badge ${className}`}>
            {status === 'loading' && <span className="spinner spinner--small" />}
            {label}
        </span>
    );
}