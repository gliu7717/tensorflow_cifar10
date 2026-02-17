"""
Convert a Keras .keras model to TensorFlow.js LayersModel format.
Does NOT require the tensorflowjs pip package — uses raw TF + JSON/struct.

Usage:
    python3 convert_to_tfjs.py
"""

import tensorflow as tf
import json
import struct
import os
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'cifar10.keras')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'tfjs_model')

# Mapping from numpy/TF dtype to TF.js dtype string
DTYPE_MAP = {
    'float32': 'float32',
    'float64': 'float32',  # downcast
    'int32': 'int32',
    'int64': 'int32',      # downcast
    'bool': 'bool',
    'uint8': 'int32',
}


def get_tfjs_dtype(np_dtype):
    name = str(np_dtype)
    return DTYPE_MAP.get(name, 'float32')


def convert_config_for_tfjs(config):
    """
    Recursively convert a Keras 3.x model config dict to TF.js-compatible format.
    Handles:
      - batch_shape -> batch_input_shape
      - DTypePolicy objects -> dtype strings
      - Removes module / registered_name fields
      - Converts initializer/regularizer/constraint format
    """
    if isinstance(config, list):
        return [convert_config_for_tfjs(item) for item in config]

    if not isinstance(config, dict):
        return config

    result = {}
    for key, value in config.items():
        # Skip Keras 3.x-only keys
        if key in ('module', 'registered_name'):
            continue

        # Convert DTypePolicy to plain string
        if key == 'dtype' and isinstance(value, dict):
            cls = value.get('class_name', '')
            if cls == 'DTypePolicy':
                result['dtype'] = value.get('config', {}).get('name', 'float32')
                continue
            else:
                result[key] = convert_config_for_tfjs(value)
                continue

        # InputLayer: batch_shape -> batch_input_shape
        if key == 'batch_shape':
            result['batch_input_shape'] = value
            continue

        # Strip 'ragged' key (not in TF.js InputLayer)
        if key == 'ragged':
            continue

        # Recursively convert nested dicts / lists (initializers, etc.)
        if isinstance(value, dict):
            # If it has 'module' and 'class_name', it's a Keras 3.x serialized object
            if 'module' in value and 'class_name' in value:
                result[key] = {
                    'class_name': value['class_name'],
                    'config': convert_config_for_tfjs(value.get('config', {})),
                }
            else:
                result[key] = convert_config_for_tfjs(value)
            continue

        if isinstance(value, list):
            result[key] = convert_config_for_tfjs(value)
            continue

        result[key] = value

    return result


def convert():
    print(f"Loading model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    model.summary()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Collect weights
    weights_manifest = []
    weight_entries = []
    weight_bytes = bytearray()

    for layer in model.layers:
        for w in layer.weights:
            # Keras 3.x uses short names like "kernel", "bias"
            # TF.js expects "layer_name/kernel", "layer_name/bias"
            raw_name = w.name
            if '/' not in raw_name:
                name = f'{layer.name}/{raw_name}'
            else:
                name = raw_name
            arr = w.numpy()

            # Convert to float32 if needed
            tfjs_dtype = get_tfjs_dtype(arr.dtype)
            if tfjs_dtype == 'float32' and arr.dtype != np.float32:
                arr = arr.astype(np.float32)
            elif tfjs_dtype == 'int32' and arr.dtype != np.int32:
                arr = arr.astype(np.int32)

            weight_entries.append({
                'name': name,
                'shape': list(arr.shape),
                'dtype': tfjs_dtype,
            })

            weight_bytes.extend(arr.tobytes())

    # Write binary weights
    shard_filename = 'group1-shard1of1.bin'
    bin_path = os.path.join(OUTPUT_DIR, shard_filename)
    with open(bin_path, 'wb') as f:
        f.write(weight_bytes)
    print(f"Wrote weights: {bin_path} ({len(weight_bytes)} bytes)")

    weights_manifest.append({
        'paths': [shard_filename],
        'weights': weight_entries,
    })

    # Build model topology from config, converting Keras 3.x format to TF.js-compatible format
    model_config = model.get_config()
    model_class = model.__class__.__name__
    model_config = convert_config_for_tfjs(model_config)

    # Build the model.json
    model_json = {
        'format': 'layers-model',
        'generatedBy': 'custom-converter',
        'convertedBy': 'convert_to_tfjs.py',
        'modelTopology': {
            'class_name': model_class,
            'config': model_config,
            'keras_version': '2.15.0',
            'backend': 'tensorflow',
        },
        'weightsManifest': weights_manifest,
    }

    json_path = os.path.join(OUTPUT_DIR, 'model.json')
    with open(json_path, 'w') as f:
        json.dump(model_json, f, indent=2, default=str)
    print(f"Wrote model topology: {json_path}")
    print("Done! TF.js model saved to:", OUTPUT_DIR)


if __name__ == '__main__':
    convert()
