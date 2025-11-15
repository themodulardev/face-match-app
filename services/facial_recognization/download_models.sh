#!/usr/bin/env bash
set -e

MODELS_DIR=models
mkdir -p "$MODELS_DIR"

# TFLite model for Raspberry Pi (mobilefacenet 128)
echo "Downloading TFLite model..."
TFLITE_URL=https://storage.googleapis.com/face-models/mobilefacenet_128.tflite
curl -L -o "$MODELS_DIR/mobilefacenet_128.tflite" "$TFLITE_URL"

# TensorFlow SavedModel (macOS)
echo "Downloading TensorFlow SavedModel (zip)..."
TF_ZIP_URL=https://storage.googleapis.com/face-models/facenet_saved_model.zip
curl -L -o /tmp/facenet_saved_model.zip "$TF_ZIP_URL"
unzip -o /tmp/facenet_saved_model.zip -d "$MODELS_DIR"
echo "Models downloaded into $MODELS_DIR"
