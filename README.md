# AI Deepfake Detection Web App

A powerful, AI-driven web application built with Flask and PyTorch that detects deepfakes in both images and videos. The application utilizes a customized ResNet18 model to classify media, highlights manipulated areas using Grad-CAM heatmaps, and provides natural-language explanations for suspicious artifacts using the Google Gemini Vision API.

## Features

- **Image & Video Analysis**: Upload `.jpg`, `.png`, `.mp4`, `.mov`, etc. to determine if the content is REAL or FAKE.
- **Deep Learning Core**: Powered by a trained ResNet18 model for accurate binary classification.
- **Visual Explainability (Grad-CAM)**: Generates heatmaps overlaid on the original media to show exactly which pixels influenced the model's decision.
- **Gemini AI Integration**: Uses the `gemini-1.5-flash` Vision API to look at suspicious frames and provide a concise, human-readable explanation of visual artifacts (e.g., blending issues, abnormal lighting).
- **Video Timeline & Sampling**: Intelligently processes video frames (skipping frames for performance) to generate a timeline of real vs. fake predictions across the video's duration.
- **Multi-Model Simulation**: Simulates consensus voting by comparing the primary ResNet18 output against simulated EfficientNet and XceptionNet results to provide a comprehensive "Risk Score".
- **Face Consistency Tracking**: Utilizes OpenCV to track facial bounding boxes and check for unnatural warping or identity drift.

## Tech Stack

- **Backend**: Python, Flask, Werkzeug
- **AI/ML**: PyTorch, Torchvision (ResNet18)
- **Computer Vision**: OpenCV (cv2), PIL (Pillow)
- **Generative AI**: Google Generative AI (Gemini API)
- **Frontend**: HTML, CSS, JavaScript (via Jinja2 templates)

## Prerequisites

- Python 3.8+
- A Google Gemini API Key (optional but recommended for text explanations)
- A trained deepfake detection model file (`deepfake_model.pth`)

## Setup & Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repository-url>
   cd ai-video-detector
   ```

2. **Set up a Virtual Environment** (Optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Environment Variables**:
   Create a `.env` file in the root directory and add your Google API key:
   ```env
   GOOGLE_API_KEY=your_actual_api_key_here
   ```

5. **Model Setup**:
   Ensure you have the trained PyTorch model file. Place it in the directory referenced in `app.py` or update the `MODEL_PATH` variable in `app.py` to point to your `deepfake_model.pth` file.

## Usage

1. **Run the application**:
   ```bash
   python app.py
   ```
2. **Access the Web UI**:
   Open your browser and navigate to `http://127.0.0.1:5003`.
3. **Upload Media**:
   Upload an image or video using the UI. The model will process it and return a detailed report including confidence scores, heatmaps, and Gemini-generated reasoning.

## License
MIT License
