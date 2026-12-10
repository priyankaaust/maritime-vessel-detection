# AI-Powered Maritime Vessel Detection

## Overview

A computer vision application that detects maritime
vessels in images using deep learning and PyTorch.

This project explores the integration of artificial
intelligence and software engineering to address
practical maritime challenges.

## Features

- Interactive image upload interface
- Automated vessel detection
- Bounding box visualization
- Adjustable confidence thresholds
- Vessel counting and confidence reporting
- CPU and GPU support
- Automated batch inference
- Inference performance measurement
- CSV-based evaluation reports

## Technologies

- Python
- PyTorch
- Torchvision
- Faster R-CNN
- ResNet-50
- Streamlit
- Pillow

## System Architecture

Image Input
    -> Image Preprocessing
    -> Faster R-CNN Model
    -> Object Detection
    -> Confidence Filtering
    -> Bounding Box Visualization
    -> Results and Performance Reporting

## Experimental Results

The model was evaluated across three test images
using four confidence thresholds.

| Image | 30% | 50% | 70% | 90% | Inference Time |
|---|---:|---:|---:|---:|---:|
| Non-maritime image | 0 | 0 | 0 | 0 | 2.054s |
| Ferry image | 11 | 7 | 6 | 2 | 2.517s |
| Yacht image | 3 | 2 | 2 | 1 | 1.901s |

## Key Findings

- Average inference time: 2.157 seconds per image.
- Completed 12 confidence threshold comparisons.
- At a 90% threshold, the ferry image produced two
  detections with an average confidence of 99.34%.
- The yacht image produced one detection with an
  average confidence of 98.28%.
- No vessel detections were recorded in the
  non-maritime test image.
- Predictions were reused across thresholds to
  avoid redundant model inference.

## Project Structure

- app.py: Interactive Streamlit application
- test_model.py: Automated batch inference
- requirements.txt: Project dependencies
- test_results/: Experimental results
- README.md: Project documentation

## Installation

Create a virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    pip install -r requirements.txt

## Run the Application

    streamlit run app.py

## Run Batch Testing

Place JPG or PNG test images in ~/vessel-test-images.

    python test_model.py

Results are saved in the test_results directory.

## Key Learning

This project demonstrates practical experience in
computer vision, deep learning inference, software
development, automated testing, confidence threshold
analysis and performance reporting.

## Limitations

The model uses pretrained COCO weights and has not
been fine-tuned on a maritime-specific dataset.

The initial evaluation contains only three images.
Confidence scores do not represent detection accuracy.

Ground-truth validation and larger datasets are
required for comprehensive model evaluation.

## Future Improvements

- Maritime-specific model fine-tuning
- Detectron2 integration
- ONNX Runtime deployment
- FastAPI integration
- Docker containerization
- Precision, recall and mAP evaluation
- Real-time video detection

## Author

Priyanka Saha
