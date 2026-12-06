# RoadVision AI — Smart Pothole & Road Crack Detection

RoadVision AI is a Flask-based computer vision web application for automated road surface distress detection (**potholes** and **asphalt cracks**) in images, dashcam videos, and live webcam monitoring streams. It combines **YOLOv8** object detection, OpenCV preprocessing, centroid tracking, **Google Gemini** engineering analysis, SQLite session history, and automated **PDF inspection report** generation.

---

## Features

- **Image & Video Road Inspection (`/predict`)**: Detects potholes and road cracks using a trained YOLOv8 model (`best.pt`) enhanced with CIE LAB CLAHE contrast normalization, unsharp masking, sliced window inference, and Non-Maximum Suppression (NMS).
- **Video Tracking & H.264 Export**: Tracks defects across video frames via `CentroidTracker` and transcodes annotated outputs to web-compatible H.264 MP4 using `imageio-ffmpeg`.
- **Live Webcam Monitoring Sessions**: Start/stop monitoring sessions, capture live road frames, upload recorded clips, and inspect session results via REST endpoints.
- **AI Safety Analysis & Cost Estimation**: Uses Google Gemini Vision (with a built-in local fallback generator when the API is unavailable) to produce structural severity assessments, repair procedures, and workforce/cost estimates in INR.
- **Road Safety AI Advisor (`/chat`)**: Interactive chatbot for pavement maintenance, defensive driving, and road safety questions.
- **PDF Inspection Reports**: Generates structured multi-page PDF engineering reports (`report_generator.py`) using ReportLab and Matplotlib.
- **Session History & Authentication**: Persists sessions, media records, and reports in SQLite (`database.py`), protected by Gmail SMTP OTP login (with dev fallback and `/demo-login`).

---

## Tech Stack

- **Backend**: Python 3.12, Flask, Gunicorn
- **Computer Vision & ML**: Ultralytics YOLOv8 (`best.pt`), PyTorch (CPU), OpenCV (`opencv-python-headless`), Pillow, ImageIO-FFmpeg
- **AI & Reporting**: Google Gemini API, ReportLab, Matplotlib
- **Database**: SQLite (`roadvision.db`)
- **Frontend**: HTML, CSS, JavaScript (`templates/`, `static/`)

---

## Project Structure

```text
├── app.py                        # Main Flask application, YOLOv8 pipeline, Gemini integration & API routes
├── database.py                   # SQLite schema and CRUD helpers for sessions, media, and reports
├── report_generator.py           # PDF report builder using ReportLab & Matplotlib
├── best.pt                       # Trained YOLOv8 weights for pothole & crack detection
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Container setup for Render / Hugging Face Spaces
├── Procfile                      # Gunicorn start command
├── .python-version               # Python 3.12 version pin
├── PROJECT_ALGORITHM_REPORT.md   # Technical & algorithmic report
├── static/                       # CSS, JS, and sample road images/video
├── templates/                    # Flask HTML templates (index.html, login.html)
├── vit_project_model_train.py    # Model training script
└── vit_projectpredtict_images.py # Standalone image prediction script
```

---

## Local Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/AbhishekChitriv/Smart-Pothole-Detection.git
   cd Smart-Pothole-Detection
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux / macOS
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**

   Create a `.env` file in the project root:
   ```env
   SECRET_KEY=your-flask-secret-key
   GEMINI_API_KEY=your-gemini-api-key
   SMTP_EMAIL=your-gmail-address@gmail.com
   SMTP_PASSWORD=your-gmail-app-password
   PORT=5000
   ```

5. **Run the application**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.

---

## Deployment (Docker / Render)

This repository includes a `Dockerfile` and `Procfile` configured with Gunicorn (`--workers 1 --threads 4 --timeout 180`) for containerized deployment on **Render** or **Hugging Face Spaces**:

1. Connect the GitHub repository as a **Docker** Web Service.
2. Add `SECRET_KEY`, `GEMINI_API_KEY`, `SMTP_EMAIL`, and `SMTP_PASSWORD` in your platform's **Environment Variables** (do not hardcode `PORT` on Render; it is injected automatically).
3. Deploy from branch `main`.
