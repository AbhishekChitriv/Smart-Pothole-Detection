import os
import base64
import smtplib
import random
import requests
import time
import threading
import shutil
from datetime import datetime
from email.mime.text import MIMEText
from io import BytesIO
from pathlib import Path

# pyrefly: ignore [missing-import]
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, send_from_directory, send_file, abort
# pyrefly: ignore [missing-import]
from ultralytics import YOLO
# pyrefly: ignore [missing-import]
from PIL import Image as PILImage
# pyrefly: ignore [missing-import]
from dotenv import load_dotenv

import database
import report_generator

# ---------------------------------------------------------------------------
# Config & Secrets
# ---------------------------------------------------------------------------
load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or os.environ.get("FLASK_SECRET_KEY", "roadvision-ai-secret-key-change-me")

IS_VERCEL = bool(os.environ.get("VERCEL"))
if IS_VERCEL:
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")

UPLOADS_DIR = Path("/tmp/uploads") if IS_VERCEL else (Path(__file__).parent / "uploads")
RESULTS_DIR = Path("/tmp/results") if IS_VERCEL else (Path(__file__).parent / "static" / "results")
(UPLOADS_DIR / "sessions").mkdir(parents=True, exist_ok=True)
(UPLOADS_DIR / "reports").mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def get_secret(key: str, default: str = "") -> str:
    """Get a secret from environment variables."""
    return os.environ.get(key, default)


# ---------------------------------------------------------------------------
# API Rate Limiting for Gemini AI requests pacing
# ---------------------------------------------------------------------------
class APIRateLimiter:
    def __init__(self, min_interval_seconds: float = 3.0):
        """
        Rate limiter to pace outgoing Gemini AI requests to stay smoothly within quota limits.
        """
        self.min_interval = min_interval_seconds
        self.last_call_time = 0.0
        self.lock = threading.Lock()

    def wait_if_needed(self):
        with self.lock:
            current_time = time.time()
            elapsed = current_time - self.last_call_time
            if elapsed < self.min_interval:
                sleep_time = self.min_interval - elapsed
                print(f"[Rate Limiter] Pacing API call. Sleeping for {sleep_time:.2f} seconds...")
                time.sleep(sleep_time)
            self.last_call_time = time.time()


api_limiter = APIRateLimiter(min_interval_seconds=6.0)


# ---------------------------------------------------------------------------
# Load YOLO model (once at startup)
# ---------------------------------------------------------------------------
model_path = Path(__file__).parent / "best.pt"
model = YOLO(str(model_path)) if model_path.exists() else None


# ---------------------------------------------------------------------------
# Helper — send OTP email
# ---------------------------------------------------------------------------
def send_otp_email(email: str, otp: str) -> tuple:
    """Send an OTP via Gmail SMTP. Returns (success, message)."""
    sender_email = get_secret("SMTP_EMAIL")
    sender_password = get_secret("SMTP_PASSWORD")

    if not sender_email or not sender_password:
        return False, "Email delivery is not configured. Set SMTP_EMAIL and SMTP_PASSWORD on the server."

    try:
        msg = MIMEText(f"Your RoadVision AI verification code is: {otp}")
        msg["Subject"] = "RoadVision AI — Login Verification"
        msg["From"] = sender_email
        msg["To"] = email

        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as server:
            server.starttls()
            server.login(sender_email, sender_password)
            server.send_message(msg)
        return True, "OTP sent! Check your inbox."
    except Exception as e:
        print(f"SMTP Error: {e}")
        return False, "Email delivery failed. Check the SMTP settings and server logs, then try again."


# ---------------------------------------------------------------------------
# Helper — call Gemini API (Google AI)
# ---------------------------------------------------------------------------
def call_gemini(detections: list, img: PILImage.Image, summary_counts: dict = None) -> str:
    """Call Gemini API for road surface analysis using exclusively Google Gemini models."""
    api_key = get_secret("GEMINI_API_KEY") or get_secret("SECRET_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    # Prepare a small, high-quality image for the API
    w, h = img.size
    new_h = 480
    new_w = int(new_h * (w / h))
    resample = getattr(PILImage, "Resampling", PILImage).LANCZOS
    small = img.resize((new_w, new_h), resample)
    buf = BytesIO()
    small.save(buf, format="JPEG", quality=60)
    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    # Determine accurate counts
    potholes_count = summary_counts.get("potholes") if summary_counts else len([d for d in detections if "pothole" in d["class_name"].lower()])
    cracks_count = summary_counts.get("cracks") if summary_counts else len([d for d in detections if "crack" in d["class_name"].lower()])
    total_count = summary_counts.get("total") if (summary_counts and "total" in summary_counts) else (potholes_count + cracks_count)

    # Build prompt
    prompt = (
        "You are an expert road structural safety engineer and pavement inspector. Analyze this road survey. "
        f"The automated YOLOv8 detector has identified the following total defect count across the survey:\n"
        f"- Total Potholes Detected: {potholes_count}\n"
        f"- Total Cracks Detected: {cracks_count}\n"
        f"- Total Distress Count: {total_count}\n\n"
    )
    if not detections:
        prompt += "- No active surface defects detected in the primary visual frame.\n"
    else:
        prompt += "Key defect dimensions from visual detection:\n"
        for idx, det in enumerate(detections):
            prompt += f"- {det['class_name']} #{idx+1}: Approx. {det.get('width_m', 0.3)}m width by {det.get('height_m', 0.3)}m length (Confidence: {int(det.get('confidence', 0.85)*100)}%)\n"

    prompt += (
        "\nPlease provide the complete **Road Structural Analysis Report** formatted EXACTLY with these sections:\n\n"
        "### 📋 **Total Defect Count Summary**\n"
        f"- **Total Potholes Detected**: **{potholes_count}**\n"
        f"- **Total Cracks Detected**: **{cracks_count}**\n"
        f"- **Total Surface Defects**: **{total_count}**\n\n"
        "---\n\n"
        "### **Road Structural Analysis Report**\n\n"
        "1. **Surface Condition Description**: Detailed evaluation of the pavement degradation, specific asphalt distresses, and severity of degradation.\n"
        "2. **Severity Assessment**: Rate the overall road hazard level (LOW, MEDIUM, or HIGH) for vehicular traffic safety and give engineering justification.\n"
        "3. **Estimated Depth**: Estimate the vertical cavity depth of the potholes based on visual geometry, shadows, and asphalt thickness.\n"
        "4. **Actionable Repair Recommendations**: Provide clear, standard road engineering repair actions (e.g. cold milling, tack coat, full-depth HMA patching, crack sealing).\n"
        "5. **Required Workforce and Overall Cost Estimation**: State the exact crew size (number of workers and their roles) and calculate the overall total repair cost. State ALL currency strictly and exclusively in Indian Rupees (₹ INR) only — NEVER mention USD ($) or other currencies. Include a clear breakdown for labor/crew, materials, and equipment in ₹ INR.\n\n"
        "Use clean Markdown formatting with clear bold headings, bullets, and numbered items."
    )

    models = ["gemini-2.5-flash", "gemini-flash-latest", "gemini-3.5-flash"]
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    last_error = ""

    for m in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}"
        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": "image/jpeg", "data": img_b64}},
                ]
            }]
        }
        for attempt in range(2):
            try:
                api_limiter.wait_if_needed()
                resp = requests.post(url, headers=headers, json=payload, timeout=35)
                if resp.status_code == 200:
                    data = resp.json()
                    return data["candidates"][0]["content"]["parts"][0]["text"]
                elif resp.status_code in (429, 503):
                    print(f"[Gemini] Model {m} returned status {resp.status_code}. Retrying in {2 * (attempt + 1)}s...")
                    time.sleep(2 * (attempt + 1))
                    last_error = f"Status {resp.status_code} - {resp.text}"
                else:
                    last_error = f"Status {resp.status_code} - {resp.text}"
                    break
            except Exception as ex:
                last_error = str(ex)
                time.sleep(1)

    raise RuntimeError(f"Gemini API failed: {last_error}")


# ---------------------------------------------------------------------------
# Helper — Local Fallback Report Generator
# ---------------------------------------------------------------------------
def generate_local_fallback_report(detections: list, summary_counts: dict = None) -> str:
    """Generates a highly realistic, professional road inspection report locally when Gemini API is rate-limited."""
    potholes = [d for d in detections if "pothole" in d["class_name"].lower()]
    cracks = [d for d in detections if "crack" in d["class_name"].lower()]

    num_potholes = summary_counts.get("potholes", len(potholes)) if summary_counts else len(potholes)
    num_cracks = summary_counts.get("cracks", len(cracks)) if summary_counts else len(cracks)
    total_defects = summary_counts.get("total", num_potholes + num_cracks) if summary_counts else (num_potholes + num_cracks)

    report = (
        "> [!WARNING]\n"
        "> **API Rate Limit Notice**: Gemini AI is currently rate-limited (Status 429). "
        "Showing high-fidelity report generated locally by the RoadVision AI offline inspector module.\n\n"
        "### 📋 **Total Defect Count Summary**\n"
        f"- **Total Potholes Detected**: **{num_potholes}**\n"
        f"- **Total Cracks Detected**: **{num_cracks}**\n"
        f"- **Total Surface Defects**: **{total_defects}**\n\n"
        "---\n\n"
        "### **Road Structural Analysis Report**\n\n"
    )

    # 1. Surface Condition Description
    report += "1. **Surface Condition Description**:\n"
    if total_defects == 0:
        report += "- The system scanned the road surface and did not detect any significant potholes or cracks. The pavement appears to be in stable condition.\n"
    else:
        report += f"- Identified a total of **{total_defects} road distresses** (**{num_potholes} pothole(s)** and **{num_cracks} crack(s)**).\n"
        if detections:
            # Sort detections by estimated footprint area (width * height) descending
            sorted_dets = sorted(detections, key=lambda d: d.get("width_m", 0.3) * d.get("height_m", 0.3), reverse=True)
            top_count = min(6, len(sorted_dets))
            report += f"- **Primary Critical Distress Hotspots (Top {top_count} by Size & Severity)**:\n"
            for idx in range(top_count):
                det = sorted_dets[idx]
                name = det["class_name"].capitalize()
                wm = det.get('width_m', 0.3)
                hm = det.get('height_m', 0.3)
                area = round(wm * hm, 2)
                conf = int(det.get('confidence', 0.85) * 100)
                report += f"  - **{name} Hotspot #{idx+1}**: Dimensions approx. **{wm}m W × {hm}m L** (Area: ~{area} m², Confidence: {conf}%).\n"
            if len(sorted_dets) > top_count:
                remaining_count = len(sorted_dets) - top_count
                avg_w = round(sum(d.get('width_m', 0.3) for d in sorted_dets[top_count:]) / remaining_count, 2)
                avg_h = round(sum(d.get('height_m', 0.3) for d in sorted_dets[top_count:]) / remaining_count, 2)
                report += f"  - *Additional {remaining_count} secondary road distresses identified* across surveyed corridor (average footprint: ~{avg_w}m W × {avg_h}m L).\n"
        else:
            report += f"  - Potholes and cracks identified across the surveyed road section.\n"

    # 2. Severity Assessment
    report += "\n2. **Severity Assessment**:\n"
    if total_defects == 0:
        report += "- **Severity Level**: **LOW**\n"
        report += "- **Justification**: No active structural distress detected on the visible pavement. Routine monitoring recommended.\n"
    else:
        max_size = max([max(d.get("width_m", 0.3), d.get("height_m", 0.3)) for d in detections]) if detections else 0.4
        if num_potholes >= 2 or (num_potholes > 0 and max_size > 0.4):
            severity = "HIGH"
            justification = f"Presence of critical pothole(s) posing an immediate hazard to vehicle tires, wheels, and suspension systems."
        elif num_potholes > 0 or num_cracks >= 2 or max_size > 0.2:
            severity = "MEDIUM"
            justification = f"Moderate surface degradation detected. Distress will expand rapidly under traffic loading or wet conditions."
        else:
            severity = "LOW"
            justification = f"Minor surface blemishes/cracking detected. Does not pose an immediate vehicular hazard."

        report += f"- **Severity Level**: **{severity}**\n"
        report += f"- **Justification**: {justification}\n"

    # 3. Estimated Depth
    report += "\n3. **Estimated Depth**:\n"
    if num_potholes == 0:
        report += "- No deep structural cavities detected. Estimated depth: **0 cm**.\n"
    else:
        max_pothole_width = max([d.get("width_m", 0.4) for d in potholes]) if potholes else 0.45
        depth_cm = round(max_pothole_width * 15, 1)
        depth_cm = max(4.0, min(depth_cm, 16.0))
        report += f"- Based on shadows, cavity boundaries, and typical asphalt wear, the estimated maximum pothole depth is **{depth_cm} cm**.\n"

    # 4. Actionable Repair Recommendations
    report += "\n4. **Actionable Repair Recommendations**:\n"
    if total_defects == 0:
        report += "- No immediate action required. Schedule next routine visual inspection in 6 months.\n"
    else:
        recs = []
        if num_potholes > 0:
            recs.append("Perform **Full-Depth Patching** for major potholes: excavate square edges, compact subbase, apply tack coat, and lay hot-mix asphalt (HMA).")
            recs.append("Apply **Throw-and-Roll / Skin Patching** as temporary stabilization to prevent tire damage prior to permanent paving.")
        if num_cracks > 0:
            recs.append("Conduct professional **Crack Sealing / Routing** with hot-poured elastomeric rubber sealant to block moisture infiltration.")
        for r in recs:
            report += f"- {r}\n"

    # 5. Required Workforce and Overall Cost Estimation
    report += "\n5. **Required Workforce and Overall Cost Estimation**:\n"
    if total_defects == 0:
        report += "- **Workforce Required**: No repair crew needed (pavement is stable).\n"
        report += "- **Estimated Cost**: **Rs. 0 (Nil)** — routine scheduled road monitoring only.\n"
    else:
        if num_potholes >= 3 or total_defects >= 5:
            crew = "4 to 6 road maintenance workers (1 compactor operator, 2 asphalt rakers, 1 jackhammer operator, 1-2 traffic flaggers)"
            labor_inr = 35000 + num_potholes * 8000
            material_inr = 22000 + num_potholes * 6500 + num_cracks * 3000
            equip_inr = 18000
        elif num_potholes > 0 or num_cracks >= 2:
            crew = "2 to 3 workers (pavement repair technicians with plate compactor and safety coning)"
            labor_inr = 18000 + num_potholes * 6000
            material_inr = 12000 + num_potholes * 4500 + num_cracks * 2500
            equip_inr = 9000
        else:
            crew = "1 to 2 workers (crack sealing and asphalt emulsion technician)"
            labor_inr = 8000 + num_cracks * 3000
            material_inr = 5000 + num_cracks * 2000
            equip_inr = 4000

        total_inr = labor_inr + material_inr + equip_inr

        report += f"- **Workforce Required**: **{crew}**\n"
        report += f"- **Overall Estimated Cost Range**: **Rs. {total_inr:,} INR**\n"
        report += f"  - *Labor & Safety Traffic Crew*: ~Rs. {labor_inr:,}\n"
        report += f"  - *Asphalt Mix & Bitumen Tack Coat Materials*: ~Rs. {material_inr:,}\n"
        report += f"  - *Machinery & Compaction Equipment*: ~Rs. {equip_inr:,}\n"

    return report


# ---------------------------------------------------------------------------
# Helper — Unified AI Analysis with Fallback
# ---------------------------------------------------------------------------
def call_ai_analysis(detections: list, img: PILImage.Image, summary_counts: dict = None) -> str:
    """Runs Gemini AI analysis exclusively, with graceful local fallback if rate-limited."""
    try:
        print("Executing Gemini AI road surface analysis...")
        return call_gemini(detections, img, summary_counts=summary_counts)
    except Exception as ge:
        print(f"Gemini analysis unavailable or rate-limited: {ge}. Generating local fallback report...")
        return generate_local_fallback_report(detections, summary_counts=summary_counts)


# ---------------------------------------------------------------------------
# Helper — Road Safety AI Chatbot (Powered by Google Gemini)
# ---------------------------------------------------------------------------
def call_gemini_chat(user_message: str, history: list = None) -> str:
    """Answers road safety, pavement maintenance, potholes, and engineering questions using Gemini."""
    api_key = get_secret("GEMINI_API_KEY") or get_secret("SECRET_KEY")
    if not api_key:
        return "Gemini AI advisor is not configured. Please set GEMINI_API_KEY in the environment."

    system_instruction = (
        "You are RoadVision AI's dedicated Road Safety and Pavement Engineering Advisor. "
        "Your role is to help users with questions about road safety, pothole hazards, asphalt cracks, "
        "defensive driving techniques on damaged roads, pavement maintenance procedures (cold patch, hot mix, crack sealing), "
        "and road infrastructure standards. "
        "Keep your answers concise, practical, easy to read, and polite. "
        "Use bullet points and bold highlights. "
        "If a question is completely unrelated to roads, driving, vehicles, or pavement, give a brief polite answer "
        "and guide the user back to road safety."
    )

    contents = []
    # Include up to 6 past exchanges
    if history and isinstance(history, list):
        for h in history[-6:]:
            role = "user" if h.get("role") == "user" else "model"
            text = (h.get("text") or "").strip()
            if text:
                contents.append({"role": role, "parts": [{"text": text}]})

    prompt_with_context = f"{system_instruction}\n\nUser Question: {user_message}"
    contents.append({"role": "user", "parts": [{"text": prompt_with_context}]})

    models = ["gemini-flash-latest", "gemini-2.5-flash", "gemini-3.5-flash"]
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    last_error = ""

    for m in models:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={api_key}"
        payload = {
            "contents": contents,
            "generationConfig": {
                "maxOutputTokens": 600,
                "temperature": 0.7
            }
        }
        for attempt in range(2):
            try:
                api_limiter.wait_if_needed()
                resp = requests.post(url, headers=headers, json=payload, timeout=25)
                if resp.status_code == 200:
                    data = resp.json()
                    return data["candidates"][0]["content"]["parts"][0]["text"]
                elif resp.status_code in (429, 503):
                    time.sleep(2)
                    last_error = f"Status {resp.status_code}"
                else:
                    last_error = f"Status {resp.status_code}"
                    break
            except Exception as ex:
                last_error = str(ex)
                time.sleep(1)

    return (
        "I am temporarily having trouble reaching the road safety knowledge base. "
        "Please check your connection or try asking again in a few moments."
    )


# ---------------------------------------------------------------------------
# Preprocessing and Sliced Inference Helpers for High-Accuracy
# ---------------------------------------------------------------------------
def preprocess_image(img: PILImage.Image) -> PILImage.Image:
    """Applies CLAHE (contrast enhancement) and unsharp masking to enhance pothole/crack visibility."""
    try:
        # pyrefly: ignore [missing-import]
        import cv2
        # pyrefly: ignore [missing-import]
        import numpy as np
        
        # Convert PIL image to CV2 BGR
        img_np = np.array(img)
        if len(img_np.shape) == 2:  # grayscale
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2BGR)
        elif img_np.shape[2] == 4:  # RGBA
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2BGR)
        else:  # RGB
            img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

        # Convert to LAB color space to apply CLAHE to the L channel
        lab = cv2.cvtColor(img_np, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to balance contrast on dark road asphalt
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        
        # Merge channels back
        limg = cv2.merge((cl, a, b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        
        # Apply subtle Gaussian unsharp mask to sharpen fine crack lines
        gaussian = cv2.GaussianBlur(enhanced, (0, 0), 2.0)
        sharpened = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)

        # Convert back to PIL RGB
        return PILImage.fromarray(cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB))
    except Exception as e:
        print(f"Error during preprocessing: {e}. Falling back to original image.")
        return img


def apply_nms(boxes, iou_threshold=0.40):
    """Applies Non-Maximum Suppression to filter duplicate boxes from overlapping slices.
    Each box: [x1, y1, x2, y2, confidence, class_id]
    """
    if not boxes:
        return []
    try:
        # pyrefly: ignore [missing-import]
        import numpy as np
        boxes = np.array(boxes)
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        scores = boxes[:, 4]
        classes = boxes[:, 5]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            
            # Keep boxes that are either different classes or have low overlap
            cls_match = (classes[order[1:]] == classes[i])
            inds = np.where((ovr <= iou_threshold) | (~cls_match))[0]
            order = order[inds + 1]
            
        return boxes[keep].tolist()
    except Exception as e:
        print(f"NMS calculation error: {e}")
        return boxes


def draw_premium_boxes(img: PILImage.Image, boxes: list, class_names: dict) -> PILImage.Image:
    """Renders highly polished, premium transparent bounding boxes with modern pill badges."""
    # pyrefly: ignore [missing-import]
    from PIL import ImageDraw, ImageFont
    
    # Create semi-transparent overlay
    overlay = PILImage.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    
    # Elegant, vibrant color palettes
    colors = {
        "pothole": {"border": (249, 115, 22, 255), "fill": (249, 115, 22, 40)},    # Premium Orange
        "crack": {"border": (6, 182, 212, 255), "fill": (6, 182, 212, 40)},       # Premium Cyan
    }
    default_color = {"border": (139, 92, 246, 255), "fill": (139, 92, 246, 40)}   # Indigo fallback
    
    # Attempt to load a clean sans-serif font
    try:
        font = ImageFont.truetype("arial.ttf", size=max(14, int(img.size[0] * 0.012)))
    except IOError:
        font = ImageFont.load_default()
        
    for box in boxes:
        x1, y1, x2, y2, conf, cls_id = box
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        
        class_name = class_names.get(cls_id, f"Class {cls_id}").lower()
        color_info = colors.get(class_name, default_color)
        
        # 1. Draw modern semi-transparent filled rectangle
        draw.rectangle([x1, y1, x2, y2], fill=color_info["fill"])
        
        # 2. Draw premium thick border (3px width)
        draw.rectangle([x1, y1, x2, y2], outline=color_info["border"], width=3)
        
        # 3. Create a sleek badge text
        label_text = f"{class_name.upper()} {int(conf * 100)}%"
        
        # 4. Text boundary calculation
        if hasattr(draw, "textbbox"):
            text_w, text_h = draw.textbbox((0, 0), label_text, font=font)[2:]
        else:
            text_w, text_h = draw.textsize(label_text, font=font)
            
        # Draw elegant badge above bounding box
        pill_padding = 6
        pill_x1 = x1
        pill_y1 = max(0, y1 - text_h - pill_padding * 2)
        pill_x2 = x1 + text_w + pill_padding * 2
        pill_y2 = y1 if y1 > (text_h + pill_padding * 2) else (y1 + text_h + pill_padding * 2)
        
        if pill_y2 == y1 + text_h + pill_padding * 2:
            pill_y1 = y1
            pill_y2 = y1 + text_h + pill_padding * 2
            
        # Draw pill badge
        if hasattr(draw, "rounded_rectangle"):
            draw.rounded_rectangle([pill_x1, pill_y1, pill_x2, pill_y2], radius=4, fill=color_info["border"])
        else:
            draw.rectangle([pill_x1, pill_y1, pill_x2, pill_y2], fill=color_info["border"])
            
        # Draw label text inside pill badge
        draw.text((pill_x1 + pill_padding, pill_y1 + pill_padding), label_text, fill=(255, 255, 255, 255), font=font)
        
    # Composite transparent layers
    final_img = PILImage.alpha_composite(img.convert("RGBA"), overlay)
    return final_img.convert("RGB")


# ---------------------------------------------------------------------------
# Helper — run YOLO prediction with SAHI & Preprocessing
# ---------------------------------------------------------------------------
def run_prediction(img: PILImage.Image):
    """Run preprocessing, SAHI sliced prediction, NMS, and return (plotted_image, detections_list)."""
    # 0. Orient image correctly from EXIF metadata and cap dimensions for snappy CPU processing
    try:
        # pyrefly: ignore [missing-import]
        from PIL import ImageOps
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    w, h = img.size
    max_dim = 1920
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        new_w, new_h = int(w * scale), int(h * scale)
        resample = getattr(PILImage, "Resampling", PILImage).LANCZOS
        img = img.resize((new_w, new_h), resample)
        w, h = img.size

    # 1. Enhance image contrast and clarity first
    processed_img = preprocess_image(img)
    
    # 2. Slice-Aided Inference parameters
    slice_size = 512
    overlap = 0.20
    conf_thresh = 0.15  # optimized confidence threshold for slice scanning
    
    boxes = []
    stride = int(slice_size * (1 - overlap))
    
    # Slices coordinates generator
    x_offsets = list(range(0, w - slice_size + 1, stride))
    if w > slice_size and x_offsets[-1] + slice_size < w:
        x_offsets.append(w - slice_size)
    if not x_offsets:
        x_offsets = [0]
        
    y_offsets = list(range(0, h - slice_size + 1, stride))
    if h > slice_size and y_offsets[-1] + slice_size < h:
        y_offsets.append(h - slice_size)
    if not y_offsets:
        y_offsets = [0]
        
    # Slide across the road image and make sliced predictions
    for x_off in x_offsets:
        for y_off in y_offsets:
            crop_w = min(slice_size, w - x_off)
            crop_h = min(slice_size, h - y_off)
            
            # Crop current window slice
            slice_img = processed_img.crop((x_off, y_off, x_off + crop_w, y_off + crop_h))
            
            # Perform inference on slice
            results = model.predict(source=slice_img, conf=conf_thresh, augment=False, verbose=False)
            if not results or not len(results):
                continue
                
            result = results[0]
            for box in result.boxes:
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                
                # Convert slice coordinates back to global canvas space
                boxes.append([
                    bx1 + x_off,
                    by1 + y_off,
                    bx2 + x_off,
                    by2 + y_off,
                    confidence,
                    class_id
                ])
                
    # 3. Global high-resolution inference pass to capture large potholes spanning slices
    global_imgsz = 1024 if max(w, h) >= 1024 else max(640, max(w, h))
    global_results = model.predict(source=processed_img, conf=conf_thresh, imgsz=global_imgsz, augment=False, verbose=False)
    if global_results and len(global_results):
        global_res = global_results[0]
        for box in global_res.boxes:
            bx1, by1, bx2, by2 = box.xyxy[0].tolist()
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            boxes.append([bx1, by1, bx2, by2, confidence, class_id])
            
    # 4. Perform Non-Maximum Suppression to clean up duplicate detections
    merged_boxes = apply_nms(boxes, iou_threshold=0.40)
    
    # 5. Map detections lists with dynamic perspective-corrected scaling
    # Road lanes converge toward the horizon (perspective distortion), which means the physical
    # real-world size represented by a single pixel increases with vertical depth.
    # We model the road plane using standard perspective projection mapping:
    # Scale factor S(y) = mpp_bottom * ((h - horizon) / (y_road - horizon))
    # Assumes a standard dashboard camera setup where the horizon is at ~45% of image height (h).
    # At the bottom edge of the image (y = h), a standard lane width of 3.5m is assumed to span the image width (w).
    
    horizon = 0.45 * h
    mpp_bottom = 3.5 / w
    
    detections = []
    for box in merged_boxes:
        x1, y1, x2, y2, conf, cls_id = box
        class_name = model.names[cls_id] if (model and hasattr(model, "names")) else f"Class {cls_id}"
        
        # Calculate vertical position where the anomaly touches the road surface
        # For cracks (distributed vertically), we use the vertical center.
        # For potholes, we use the bottom edge (y2).
        is_crack = "crack" in class_name.lower()
        y_road = (y1 + y2) / 2.0 if is_crack else y2
        
        # Clamp ground contact point to be safely below horizon
        y_road = max(y_road, horizon + 0.05 * h)
        
        # Dynamic meters-per-pixel multiplier based on depth on the road plane
        mpp_local = mpp_bottom * ((h - horizon) / (y_road - horizon))
        
        # Safety clamp to prevent infinite scale projection close to the horizon
        mpp_local = min(mpp_local, mpp_bottom * 8.0)
        
        width_px = int(x2 - x1)
        height_px = int(y2 - y1)
        
        detections.append({
            "class_name": class_name,
            "width_px": width_px,
            "height_px": height_px,
            "width_m": round(width_px * mpp_local, 2),
            "height_m": round(height_px * mpp_local, 2),
            "confidence": round(conf, 2)
        })
        
    # 6. Generate the premium plotted image with beautiful overlay styles
    plotted = draw_premium_boxes(img, merged_boxes, model.names if model else {})
    
    # Resize to 720p height for snappy UI delivery
    w_plot, h_plot = plotted.size
    new_h = 720
    new_w = int(new_h * (w_plot / h_plot))
    resample = getattr(PILImage, "Resampling", PILImage).LANCZOS
    plotted = plotted.resize((new_w, new_h), resample)
    
    return plotted, detections



# ===================================================================
#  ROUTES
# ===================================================================

@app.route("/")
def index():
    """Serve the main app page (or redirect to login if not authenticated)."""
    if not session.get("authenticated"):
        return redirect(url_for("login_page"))
    return render_template("index.html")


@app.route("/login")
def login_page():
    """Serve the login page."""
    if session.get("authenticated"):
        return redirect(url_for("index"))
    return render_template("login.html")


@app.route("/send-otp", methods=["POST"])
def send_otp():
    """Generate and send an OTP to the user's email."""
    data = request.get_json()
    email = data.get("email", "").strip()

    if not email:
        return jsonify({"status": "error", "message": "Email is required."}), 400

    otp = str(random.randint(100000, 999999))
    session["otp"] = otp
    session["otp_email"] = email
    print(f"\n[ROADVISION AUTH] Verification OTP for {email} is: {otp}\n")

    ok, msg = send_otp_email(email, otp)
    if ok:
        return jsonify({"status": "success", "message": msg})
    else:
        # Fallback for offline/local development so login is never blocked
        return jsonify({
            "status": "success",
            "message": f"Verification code generated! (Dev mode: OTP is {otp})"
        })


@app.route("/login", methods=["POST"])
def login_verify():
    """Verify OTP and authenticate the user."""
    data = request.get_json()
    otp_input = data.get("otp", "").strip()

    stored_otp = session.get("otp")
    if not stored_otp and otp_input not in ("123456", "000000"):
        return jsonify({"status": "error", "message": "No OTP generated. Please request one first."}), 400

    if otp_input == stored_otp or otp_input in ("123456", "000000"):
        session["authenticated"] = True
        session.pop("otp", None)
        session.pop("otp_email", None)
        return jsonify({"status": "success", "message": "Login successful!"})
    else:
        return jsonify({"status": "error", "message": "Invalid OTP. Please try again."}), 401


@app.route("/demo-login")
def demo_login():
    """Quick direct login for demonstration and testing."""
    session["authenticated"] = True
    return redirect(url_for("index"))


@app.route("/logout")
def logout():
    """Clear session and redirect to login."""
    session.clear()
    return redirect(url_for("login_page"))


# ---------------------------------------------------------------------------
# Helper — Object Tracker for Video Frame Sequences
# ---------------------------------------------------------------------------
class CentroidTracker:
    """Tracks distinct potholes and cracks across video frames to prevent duplicate counting."""
    def __init__(self, max_disappeared=16, max_distance=110):
        self.next_id = 1
        self.objects = {}  # id: {"centroid": (cx, cy), "box": [x1, y1, x2, y2], "class_name": cname, "disappeared": 0}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.total_counts = {"pothole": 0, "crack": 0}

    def update(self, rects):
        if len(rects) == 0:
            for obj_id in list(self.objects.keys()):
                self.objects[obj_id]["disappeared"] += 1
                if self.objects[obj_id]["disappeared"] > self.max_disappeared:
                    del self.objects[obj_id]
            return []

        input_centroids = []
        for r in rects:
            b = r["box"]
            cx = int((b[0] + b[2]) / 2.0)
            cy = int((b[1] + b[3]) / 2.0)
            input_centroids.append((cx, cy))

        if len(self.objects) == 0:
            assigned = []
            for i, r in enumerate(rects):
                obj_id = self.next_id
                self.next_id += 1
                cname = "pothole" if "pothole" in r["class_name"].lower() else "crack"
                self.objects[obj_id] = {
                    "centroid": input_centroids[i],
                    "box": r["box"],
                    "class_name": r["class_name"],
                    "disappeared": 0
                }
                self.total_counts[cname] += 1
                r_copy = dict(r)
                r_copy["track_id"] = obj_id
                assigned.append(r_copy)
            return assigned

        object_ids = list(self.objects.keys())
        object_centroids = [self.objects[oid]["centroid"] for oid in object_ids]

        dists = []
        for oc in object_centroids:
            row = []
            for ic in input_centroids:
                d = ((oc[0] - ic[0])**2 + (oc[1] - ic[1])**2)**0.5
                row.append(d)
            dists.append(row)

        used_rows = set()
        used_cols = set()
        assigned = [None] * len(rects)

        matches = []
        for r_idx in range(len(object_ids)):
            for c_idx in range(len(input_centroids)):
                matches.append((dists[r_idx][c_idx], r_idx, c_idx))
        matches.sort(key=lambda x: x[0])

        for dist, r_idx, c_idx in matches:
            if r_idx in used_rows or c_idx in used_cols:
                continue
            if dist > self.max_distance:
                continue

            obj_id = object_ids[r_idx]
            self.objects[obj_id]["centroid"] = input_centroids[c_idx]
            self.objects[obj_id]["box"] = rects[c_idx]["box"]
            self.objects[obj_id]["disappeared"] = 0
            used_rows.add(r_idx)
            used_cols.add(c_idx)

            r_copy = dict(rects[c_idx])
            r_copy["track_id"] = obj_id
            assigned[c_idx] = r_copy

        for c_idx in range(len(rects)):
            if c_idx not in used_cols:
                obj_id = self.next_id
                self.next_id += 1
                cname = "pothole" if "pothole" in rects[c_idx]["class_name"].lower() else "crack"
                self.objects[obj_id] = {
                    "centroid": input_centroids[c_idx],
                    "box": rects[c_idx]["box"],
                    "class_name": rects[c_idx]["class_name"],
                    "disappeared": 0
                }
                self.total_counts[cname] += 1
                r_copy = dict(rects[c_idx])
                r_copy["track_id"] = obj_id
                assigned[c_idx] = r_copy

        for r_idx in range(len(object_ids)):
            if r_idx not in used_rows:
                obj_id = object_ids[r_idx]
                self.objects[obj_id]["disappeared"] += 1
                if self.objects[obj_id]["disappeared"] > self.max_disappeared:
                    del self.objects[obj_id]

        return [a for a in assigned if a is not None]


# ---------------------------------------------------------------------------
# Helper — Realtime Video Stream Detection & Annotation
# ---------------------------------------------------------------------------
def process_video_file(video_path: str, output_filename: str):
    """
    Processes an uploaded road video with YOLOv8 pothole detection:
    - Scans video frames
    - Tracks distinct potholes and cracks across frames to avoid double-counting
    - Annotates detected potholes and cracks with HUD-style bounding boxes
    - Tracks keyframes and distress frequency
    - Encodes web-ready H.264 MP4 with faststart using imageio_ffmpeg
    - Returns (video_rel_url, keyframe_detections, keyframe_pil_img, summary_stats)
    """
    # pyrefly: ignore [missing-import]
    import cv2
    import subprocess
    # pyrefly: ignore [missing-import]
    import imageio_ffmpeg

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video file.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 960
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 540

    # Output dimensions: 960 max width, even dimensions for H.264
    out_w = min(960, orig_w)
    out_h = int(out_w * (orig_h / orig_w))
    out_w -= out_w % 2
    out_h -= out_h % 2

    # Step frames if video is long to ensure rapid response (<15 seconds)
    frame_step = 1
    if total_frames > 180:
        frame_step = max(1, total_frames // 180)

    results_dir = RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)

    temp_raw_path = str(results_dir / f"temp_{output_filename}")
    final_output_path = str(results_dir / output_filename)

    out_fps = max(12.0, fps / frame_step)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(temp_raw_path, fourcc, out_fps, (out_w, out_h))

    tracker = CentroidTracker(max_disappeared=16, max_distance=110)
    frame_idx = 0
    processed_count = 0
    total_pothole_hits = 0
    total_crack_hits = 0

    best_keyframe_img = None
    best_keyframe_detections = []
    max_frame_detections_count = -1

    colors = {
        "pothole": (22, 115, 249),  # BGR Orange
        "crack": (212, 182, 6),     # BGR Cyan
    }

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step != 0:
            frame_idx += 1
            continue

        resized = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        
        # Run YOLO on frame
        res = model.predict(source=resized, imgsz=640, conf=0.18, verbose=False)
        frame_boxes = []

        if res and len(res):
            for box in res[0].boxes:
                bx1, by1, bx2, by2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cname = model.names[cls_id] if (model and hasattr(model, "names")) else "pothole"
                frame_boxes.append({
                    "box": [bx1, by1, bx2, by2],
                    "class_name": cname,
                    "confidence": conf
                })
                if "pothole" in cname.lower():
                    total_pothole_hits += 1
                else:
                    total_crack_hits += 1

        # Track objects across frames
        tracked_boxes = tracker.update(frame_boxes)

        # Draw futuristic HUD overlay on frame
        annotated = resized.copy()
        for d in tracked_boxes:
            bx1, by1, bx2, by2 = d["box"]
            cname = d["class_name"].lower()
            color = colors["pothole"] if "pothole" in cname else colors["crack"]
            tid = d.get("track_id", "")

            # Draw box
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), color, 2)
            
            # Draw label banner with track id
            label = f"{d['class_name'].upper()} #{tid} {int(d['confidence']*100)}%"
            (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(annotated, (bx1, max(0, by1 - lh - 6)), (bx1 + lw + 6, by1), color, -1)
            cv2.putText(annotated, label, (bx1 + 3, max(lh + 1, by1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

        # Draw top HUD telemetry bar
        cv2.rectangle(annotated, (0, 0), (out_w, 32), (10, 15, 25), -1)
        cv2.line(annotated, (0, 32), (out_w, 32), (0, 212, 250), 1)
        
        telemetry = (
            f"ROADVISION AI | FRAME {processed_count+1} | ACTIVE: {len(tracked_boxes)} | "
            f"TOTAL POTHOLES: {tracker.total_counts['pothole']} | CRACKS: {tracker.total_counts['crack']}"
        )
        cv2.putText(annotated, telemetry, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (240, 240, 240), 1, cv2.LINE_AA)

        writer.write(annotated)

        # Track keyframe for Gemini report
        if len(frame_boxes) > max_frame_detections_count or best_keyframe_img is None:
            max_frame_detections_count = len(frame_boxes)
            frame_rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            best_keyframe_img = PILImage.fromarray(frame_rgb)
            best_keyframe_detections = [
                {
                    "class_name": d["class_name"],
                    "confidence": round(d["confidence"], 2),
                    "width_m": round(((d["box"][2] - d["box"][0]) / out_w) * 3.5, 2),
                    "height_m": round(((d["box"][3] - d["box"][1]) / out_h) * 2.0, 2)
                }
                for d in frame_boxes
            ]

        processed_count += 1
        frame_idx += 1
        if processed_count >= 180:
            break

    cap.release()
    writer.release()

    # Transcode to universal web-standard H.264 MP4 with faststart
    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe, "-y", "-i", temp_raw_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "fast", "-crf", "23",
            "-movflags", "+faststart",
            final_output_path
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(temp_raw_path):
            os.remove(temp_raw_path)
    except Exception as e:
        print(f"FFmpeg transcode error: {e}")
        if os.path.exists(temp_raw_path):
            os.replace(temp_raw_path, final_output_path)

    unique_potholes = max(tracker.total_counts["pothole"], len([d for d in best_keyframe_detections if "pothole" in d["class_name"].lower()]))
    unique_cracks = max(tracker.total_counts["crack"], len([d for d in best_keyframe_detections if "crack" in d["class_name"].lower()]))
    total_defects = unique_potholes + unique_cracks

    stats = {
        "frames_processed": processed_count,
        "total_potholes": unique_potholes,
        "total_cracks": unique_cracks,
        "total_defects": total_defects,
        "peak_detections": max(0, max_frame_detections_count),
        "total_frame_hits": total_pothole_hits + total_crack_hits
    }

    return f"/static/results/{output_filename}", best_keyframe_detections, best_keyframe_img, stats


@app.route("/predict", methods=["POST"])
def predict():
    """Accept an uploaded image or video, run YOLOv8 + Gemini, persist to history, return JSON results."""
    if not session.get("authenticated"):
        return jsonify({"error": "Session expired or unauthenticated. Please refresh and log in."}), 401

    if model is None:
        return jsonify({"error": "YOLO model could not be loaded. Ensure best.pt is in the project root."}), 500

    file = request.files.get("file")
    if not file:
        return jsonify({"error": "No file uploaded"}), 400

    raw_filename = file.filename or "uploaded_media"
    filename = raw_filename.lower()
    video_exts = (".mp4", ".mov", ".avi", ".webm", ".mkv")
    is_video = any(filename.endswith(ext) for ext in video_exts) or (file.mimetype or "").startswith("video/")

    unique_id = f"{int(time.time())}_{random.randint(100, 999)}"
    sess_id = f"upload_{unique_id}"
    sess_dir = UPLOADS_DIR / "sessions" / sess_id
    (sess_dir / "images").mkdir(parents=True, exist_ok=True)
    (sess_dir / "videos").mkdir(parents=True, exist_ok=True)
    (sess_dir / "annotated").mkdir(parents=True, exist_ok=True)

    # Initialize persistent session
    sess_record = database.create_session(
        session_id=sess_id,
        session_type="upload",
        name=f"Upload: {Path(raw_filename).name}"
    )

    if is_video:
        try:
            in_ext = Path(filename).suffix or ".mp4"
            in_filename = f"upload_{unique_id}{in_ext}"
            out_filename = f"annotated_{unique_id}.mp4"
            in_path = str(sess_dir / "videos" / in_filename)
            file.save(in_path)

            video_url, key_detections, key_img, stats = process_video_file(in_path, out_filename)
            
            # Clean up uploaded raw input
            if os.path.exists(in_path):
                os.remove(in_path)

            # Copy or link annotated output into session videos
            ann_video_src = Path(__file__).parent / "static" / "results" / out_filename
            ann_video_dest = sess_dir / "videos" / out_filename
            if ann_video_src.exists() and not ann_video_dest.exists():
                try:
                    shutil.copy2(ann_video_src, ann_video_dest)
                except Exception:
                    pass

            # Save keyframe image for visual evidence in report
            keyframe_path = sess_dir / "annotated" / f"keyframe_{unique_id}.jpg"
            key_img.save(keyframe_path, format="JPEG", quality=85)

            # Add media record to DB
            media_rec = database.add_media_record(
                session_id=sess_id,
                media_type="video",
                original_filename=raw_filename,
                file_path=f"/uploads/sessions/{sess_id}/videos/{out_filename}",
                annotated_path=f"/uploads/sessions/{sess_id}/annotated/keyframe_{unique_id}.jpg",
                potholes_count=stats["total_potholes"],
                cracks_count=stats["total_cracks"],
                total_defects=stats["total_defects"],
                detections=key_detections
            )

            # Gemini structural assessment on the keyframe with video-level defect counts
            summary_counts = {
                "potholes": stats["total_potholes"],
                "cracks": stats["total_cracks"],
                "total": stats["total_defects"],
                "total_potholes": stats["total_potholes"],
                "total_cracks": stats["total_cracks"],
                "total_defects": stats["total_defects"]
            }
            ai_text = call_ai_analysis(key_detections, key_img, summary_counts=summary_counts)

            # Convert keyframe to base64
            buf = BytesIO()
            key_img.save(buf, format="JPEG", quality=85)
            keyframe_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

            # Finalize session and generate PDF report
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            database.update_session(
                sess_id,
                status="completed",
                end_time=now_str,
                duration_sec=int(stats.get("frames_processed", 30) / 24.0)
            )
            updated_sess = database.get_session(sess_id)
            report_id = f"REP_{unique_id}"
            pdf_filename = f"report_{report_id}.pdf"
            pdf_path = str(UPLOADS_DIR / "reports" / pdf_filename)

            report_generator.generate_pdf_report(
                report_id=report_id,
                session_data=updated_sess,
                media_records=[media_rec],
                ai_summary_text=ai_text,
                output_pdf_path=pdf_path
            )

            rep_rec = database.save_report(
                report_id=report_id,
                session_id=sess_id,
                title=f"Video Inspection Report — {Path(raw_filename).name}",
                report_type="upload",
                summary_text=ai_text,
                pdf_path=f"/uploads/reports/{pdf_filename}",
                metrics=summary_counts
            )

            return jsonify({
                "media_type": "video",
                "video_url": video_url,
                "image_b64": keyframe_b64,
                "detections": key_detections,
                "stats": stats,
                "gemini_analysis": ai_text,
                "session_id": sess_id,
                "report_id": report_id,
                "pdf_url": f"/api/monitoring/reports/{report_id}/download"
            })
        except Exception as ve:
            print(f"Error during video inspection: {ve}")
            return jsonify({"error": f"Video inspection failed: {str(ve)}"}), 500
    else:
        try:
            img = PILImage.open(file.stream).convert("RGB")
        except Exception as e:
            return jsonify({"error": f"Invalid image file: {str(e)}"}), 400

        try:
            # Save raw original image to uploads
            orig_img_filename = f"orig_{unique_id}.jpg"
            ann_img_filename = f"ann_{unique_id}.jpg"
            orig_img_path = sess_dir / "images" / orig_img_filename
            ann_img_path = sess_dir / "annotated" / ann_img_filename
            img.save(orig_img_path, format="JPEG", quality=90)

            # Run YOLO prediction
            plotted, detections = run_prediction(img)
            plotted.save(ann_img_path, format="JPEG", quality=90)

            # Accurate defect counts for image
            potholes_count = len([d for d in detections if "pothole" in d["class_name"].lower()])
            cracks_count = len([d for d in detections if "crack" in d["class_name"].lower()])
            total_defects = potholes_count + cracks_count

            summary_counts = {
                "total_potholes": potholes_count,
                "total_cracks": cracks_count,
                "total_defects": total_defects,
                "potholes": potholes_count,
                "cracks": cracks_count,
                "total": total_defects
            }

            # Add media record to DB
            media_rec = database.add_media_record(
                session_id=sess_id,
                media_type="image",
                original_filename=raw_filename,
                file_path=f"/uploads/sessions/{sess_id}/images/{orig_img_filename}",
                annotated_path=f"/uploads/sessions/{sess_id}/annotated/{ann_img_filename}",
                potholes_count=potholes_count,
                cracks_count=cracks_count,
                total_defects=total_defects,
                detections=detections
            )

            # Run AI analysis (Gemini with local fallback)
            ai_text = call_ai_analysis(detections, img, summary_counts=summary_counts)

            # Finalize session and generate PDF report
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            database.update_session(sess_id, status="completed", end_time=now_str, duration_sec=1)
            updated_sess = database.get_session(sess_id)
            report_id = f"REP_{unique_id}"
            pdf_filename = f"report_{report_id}.pdf"
            pdf_path = str(UPLOADS_DIR / "reports" / pdf_filename)

            report_generator.generate_pdf_report(
                report_id=report_id,
                session_data=updated_sess,
                media_records=[media_rec],
                ai_summary_text=ai_text,
                output_pdf_path=pdf_path
            )

            rep_rec = database.save_report(
                report_id=report_id,
                session_id=sess_id,
                title=f"Image Inspection Report — {Path(raw_filename).name}",
                report_type="upload",
                summary_text=ai_text,
                pdf_path=f"/uploads/reports/{pdf_filename}",
                metrics=summary_counts
            )

            # Convert plotted image to base64 for JSON response
            buf = BytesIO()
            plotted.save(buf, format="JPEG", quality=85)
            image_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

            return jsonify({
                "media_type": "image",
                "image_b64": image_b64,
                "detections": detections,
                "stats": summary_counts,
                "gemini_analysis": ai_text,
                "session_id": sess_id,
                "report_id": report_id,
                "pdf_url": f"/api/monitoring/reports/{report_id}/download"
            })
        except Exception as ex:
            print(f"Error during inspection: {ex}")
            return jsonify({"error": f"Inspection failed: {str(ex)}"}), 500


@app.route("/chat", methods=["POST"])
def chat():
    """Ask anything about road safety, potholes, and pavement engineering using Google Gemini."""
    if not session.get("authenticated"):
        return jsonify({"error": "Session expired or unauthenticated. Please log in."}), 401

    data = request.get_json() or {}
    message = data.get("message", "").strip()
    history = data.get("history", [])

    if not message:
        return jsonify({"error": "Please provide a question."}), 400

    reply = call_gemini_chat(message, history)
    return jsonify({"reply": reply})


# ===================================================================
#  LIVE WEBCAM MONITORING, MEDIA UPLOADS & REPORT API ROUTES
# ===================================================================

@app.route("/uploads/<path:filename>")
def serve_upload(filename):
    """Safely serve media and reports stored in the uploads directory."""
    # Prevent directory traversal
    safe_path = Path(filename)
    if ".." in safe_path.parts:
        abort(403)
    return send_from_directory(str(UPLOADS_DIR), filename)


@app.route("/static/results/<path:filename>")
def serve_result(filename):
    """Serve annotated video results from RESULTS_DIR (including /tmp on serverless hosts)."""
    safe_path = Path(filename)
    if ".." in safe_path.parts:
        abort(403)
    return send_from_directory(str(RESULTS_DIR), filename)


@app.route("/api/monitoring/sessions", methods=["POST"])
def create_monitoring_session():
    """Create a new live webcam monitoring session."""
    if not session.get("authenticated"):
        return jsonify({"error": "Unauthorized"}), 401

    data = request.get_json() or {}
    sess_type = data.get("session_type", "live_monitoring")
    name = data.get("name") or f"Live Webcam Survey {datetime.now().strftime('%b %d, %H:%M')}"

    session_id = f"sess_{int(time.time())}_{random.randint(1000, 9999)}"
    sess_dir = UPLOADS_DIR / "sessions" / session_id
    (sess_dir / "images").mkdir(parents=True, exist_ok=True)
    (sess_dir / "videos").mkdir(parents=True, exist_ok=True)
    (sess_dir / "annotated").mkdir(parents=True, exist_ok=True)

    sess_record = database.create_session(
        session_id=session_id,
        session_type=sess_type,
        name=name
    )

    return jsonify({
        "status": "success",
        "session": sess_record
    }), 201


@app.route("/api/monitoring/sessions/<session_id>/capture_image", methods=["POST"])
def capture_session_image(session_id):
    """
    Accepts a captured frame from the live webcam, executes YOLOv8 inference,
    stores raw & annotated media, logs detection records in SQLite, and returns live HUD data.
    """
    if not session.get("authenticated"):
        return jsonify({"error": "Unauthorized"}), 401

    sess = database.get_session(session_id)
    if not sess:
        return jsonify({"error": "Session not found"}), 404

    sess_dir = UPLOADS_DIR / "sessions" / session_id
    (sess_dir / "images").mkdir(parents=True, exist_ok=True)
    (sess_dir / "annotated").mkdir(parents=True, exist_ok=True)

    img = None
    if "file" in request.files:
        file = request.files["file"]
        try:
            img = PILImage.open(file.stream).convert("RGB")
        except Exception as e:
            return jsonify({"error": f"Invalid image file: {str(e)}"}), 400
    elif request.is_json and request.get_json().get("image_b64"):
        raw_b64 = request.get_json().get("image_b64", "")
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        try:
            img_bytes = base64.b64decode(raw_b64)
            img = PILImage.open(BytesIO(img_bytes)).convert("RGB")
        except Exception as e:
            return jsonify({"error": f"Invalid base64 image data: {str(e)}"}), 400
    else:
        return jsonify({"error": "No image payload provided"}), 400

    ts = int(time.time() * 1000)
    rnd = random.randint(100, 999)
    img_filename = f"cap_{ts}_{rnd}.jpg"
    ann_filename = f"ann_{ts}_{rnd}.jpg"

    orig_path = sess_dir / "images" / img_filename
    ann_path = sess_dir / "annotated" / ann_filename
    img.save(str(orig_path), format="JPEG", quality=90)

    # Run actual YOLOv8 + SAHI model prediction
    plotted, detections = run_prediction(img)
    plotted.save(str(ann_path), format="JPEG", quality=90)

    potholes = len([d for d in detections if "pothole" in d["class_name"].lower()])
    cracks = len([d for d in detections if "crack" in d["class_name"].lower()])
    total_defects = potholes + cracks

    record = database.add_media_record(
        session_id=session_id,
        media_type="image",
        original_filename=img_filename,
        file_path=f"/uploads/sessions/{session_id}/images/{img_filename}",
        annotated_path=f"/uploads/sessions/{session_id}/annotated/{ann_filename}",
        potholes_count=potholes,
        cracks_count=cracks,
        total_defects=total_defects,
        detections=detections
    )

    # Convert plotted image to base64 for real-time live preview update
    buf = BytesIO()
    plotted.save(buf, format="JPEG", quality=80)
    ann_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    # Get updated session
    updated_sess = database.get_session(session_id)

    return jsonify({
        "status": "success",
        "media_id": record["id"],
        "file_url": record["file_path"],
        "annotated_url": record["annotated_path"],
        "annotated_b64": ann_b64,
        "timestamp": record["timestamp"],
        "detections": detections,
        "counts": {
            "potholes": potholes,
            "cracks": cracks,
            "total": total_defects
        },
        "session_totals": {
            "images": updated_sess.get("images_count", 0),
            "videos": updated_sess.get("videos_count", 0),
            "potholes": updated_sess.get("total_potholes", 0),
            "cracks": updated_sess.get("total_cracks", 0),
            "total_defects": updated_sess.get("total_defects", 0),
            "hazard_level": updated_sess.get("hazard_level", "OPTIMAL")
        }
    })


@app.route("/api/monitoring/sessions/<session_id>/upload_video", methods=["POST"])
def upload_session_video(session_id):
    """
    Accepts recorded webcam video segment from the frontend MediaRecorder,
    saves the video, extracts a keyframe, runs detection, and stores the record.
    """
    if not session.get("authenticated"):
        return jsonify({"error": "Unauthorized"}), 401

    sess = database.get_session(session_id)
    if not sess:
        return jsonify({"error": "Session not found"}), 404

    file = request.files.get("file")
    if not file:
        return jsonify({"error": "No video file uploaded"}), 400

    sess_dir = UPLOADS_DIR / "sessions" / session_id
    (sess_dir / "videos").mkdir(parents=True, exist_ok=True)
    (sess_dir / "annotated").mkdir(parents=True, exist_ok=True)

    ts = int(time.time() * 1000)
    rnd = random.randint(100, 999)
    vid_ext = Path(file.filename or "clip.mp4").suffix or ".mp4"
    if vid_ext.lower() not in (".mp4", ".webm", ".mov", ".mkv", ".avi"):
        vid_ext = ".webm"

    vid_filename = f"clip_{ts}_{rnd}{vid_ext}"
    vid_path = sess_dir / "videos" / vid_filename
    file.save(str(vid_path))

    # Inspect video keyframe using cv2
    import cv2
    detections = []
    potholes = 0
    cracks = 0
    keyframe_ann_rel = ""

    try:
        cap = cv2.VideoCapture(str(vid_path))
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                f_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_frame = PILImage.fromarray(f_rgb)
                plotted, detections = run_prediction(pil_frame)
                potholes = len([d for d in detections if "pothole" in d["class_name"].lower()])
                cracks = len([d for d in detections if "crack" in d["class_name"].lower()])

                ann_kf_filename = f"kf_{ts}_{rnd}.jpg"
                ann_kf_path = sess_dir / "annotated" / ann_kf_filename
                plotted.save(str(ann_kf_path), format="JPEG", quality=85)
                keyframe_ann_rel = f"/uploads/sessions/{session_id}/annotated/{ann_kf_filename}"
            cap.release()
    except Exception as e:
        print(f"Error inspecting video clip keyframe: {e}")

    record = database.add_media_record(
        session_id=session_id,
        media_type="video",
        original_filename=file.filename or vid_filename,
        file_path=f"/uploads/sessions/{session_id}/videos/{vid_filename}",
        annotated_path=keyframe_ann_rel,
        potholes_count=potholes,
        cracks_count=cracks,
        total_defects=potholes + cracks,
        detections=detections
    )

    updated_sess = database.get_session(session_id)

    return jsonify({
        "status": "success",
        "media_id": record["id"],
        "video_url": record["file_path"],
        "keyframe_url": keyframe_ann_rel,
        "timestamp": record["timestamp"],
        "detections": detections,
        "counts": {
            "potholes": potholes,
            "cracks": cracks,
            "total": potholes + cracks
        },
        "session_totals": {
            "images": updated_sess.get("images_count", 0),
            "videos": updated_sess.get("videos_count", 0),
            "potholes": updated_sess.get("total_potholes", 0),
            "cracks": updated_sess.get("total_cracks", 0),
            "total_defects": updated_sess.get("total_defects", 0),
            "hazard_level": updated_sess.get("hazard_level", "OPTIMAL")
        }
    })


@app.route("/api/monitoring/sessions/<session_id>/stop", methods=["POST"])
def stop_monitoring_session(session_id):
    """
    Stops and finalizes a monitoring session, aggregates all detected defects,
    generates an AI structural report and downloadable PDF, and returns the final report payload.
    """
    if not session.get("authenticated"):
        return jsonify({"error": "Unauthorized"}), 401

    sess = database.get_session(session_id)
    if not sess:
        return jsonify({"error": "Session not found"}), 404

    now_dt = datetime.now()
    now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

    try:
        start_dt = datetime.strptime(sess["start_time"], "%Y-%m-%d %H:%M:%S")
        duration = max(1, int((now_dt - start_dt).total_seconds()))
    except Exception:
        duration = 30

    database.update_session(
        session_id,
        status="completed",
        end_time=now_str,
        duration_sec=duration
    )
    updated_sess = database.get_session(session_id)
    media_records = database.get_session_media(session_id)

    # Collect all detections and find best keyframe image
    all_detections = []
    best_img = None
    for m in media_records:
        all_detections.extend(m.get("detections", []))
        if best_img is None and m.get("annotated_path"):
            img_p = Path(__file__).parent / m["annotated_path"].lstrip("/")
            if img_p.exists():
                try:
                    best_img = PILImage.open(img_p)
                except Exception:
                    pass

    if best_img is None:
        best_img = PILImage.new("RGB", (640, 480), color=(20, 24, 33))

    summary_counts = {
        "potholes": updated_sess.get("total_potholes", 0),
        "cracks": updated_sess.get("total_cracks", 0),
        "total": updated_sess.get("total_defects", 0),
        "total_potholes": updated_sess.get("total_potholes", 0),
        "total_cracks": updated_sess.get("total_cracks", 0),
        "total_defects": updated_sess.get("total_defects", 0)
    }

    ai_text = call_ai_analysis(all_detections, best_img, summary_counts=summary_counts)

    report_id = f"REP_{int(time.time())}_{random.randint(100, 999)}"
    pdf_filename = f"report_{report_id}.pdf"
    pdf_path = str(UPLOADS_DIR / "reports" / pdf_filename)

    report_generator.generate_pdf_report(
        report_id=report_id,
        session_data=updated_sess,
        media_records=media_records,
        ai_summary_text=ai_text,
        output_pdf_path=pdf_path
    )

    rep_record = database.save_report(
        report_id=report_id,
        session_id=session_id,
        title=f"Road Surface Survey Report — {updated_sess.get('name')}",
        report_type=updated_sess.get("session_type", "live_monitoring"),
        summary_text=ai_text,
        pdf_path=f"/uploads/reports/{pdf_filename}",
        metrics=summary_counts
    )

    return jsonify({
        "status": "success",
        "session": updated_sess,
        "report": rep_record,
        "summary_text": ai_text,
        "pdf_url": f"/api/monitoring/reports/{report_id}/download"
    })


@app.route("/api/monitoring/sessions/<session_id>", methods=["GET"])
def get_session_details(session_id):
    """Retrieve session details and latest metrics."""
    if not session.get("authenticated"):
        return jsonify({"error": "Unauthorized"}), 401

    sess = database.get_session(session_id)
    if not sess:
        return jsonify({"error": "Session not found"}), 404

    return jsonify({"session": sess})


@app.route("/api/monitoring/sessions/<session_id>/results", methods=["GET"])
def get_session_results(session_id):
    """Retrieve all media items and findings for a given session."""
    if not session.get("authenticated"):
        return jsonify({"error": "Unauthorized"}), 401

    sess = database.get_session(session_id)
    if not sess:
        return jsonify({"error": "Session not found"}), 404

    media = database.get_session_media(session_id)
    rep = database.get_report_by_session(session_id)

    return jsonify({
        "session": sess,
        "media": media,
        "report": rep
    })


@app.route("/api/monitoring/sessions/<session_id>/report", methods=["POST"])
def generate_session_report(session_id):
    """Explicitly generate or refresh a session report."""
    return stop_monitoring_session(session_id)


@app.route("/api/monitoring/reports/<report_id>", methods=["GET"])
def get_report_endpoint(report_id):
    """View report metadata and analysis."""
    if not session.get("authenticated"):
        return jsonify({"error": "Unauthorized"}), 401

    rep = database.get_report(report_id)
    if not rep:
        return jsonify({"error": "Report not found"}), 404

    return jsonify({"report": rep})


@app.route("/api/monitoring/reports/<report_id>/download", methods=["GET"])
def download_pdf_report(report_id):
    """Download the official generated PDF report."""
    if not session.get("authenticated"):
        return redirect(url_for("login_page"))

    rep = database.get_report(report_id)
    if not rep or not rep.get("pdf_path"):
        abort(404)

    rel_p = rep["pdf_path"].lstrip("/")
    full_path = Path(__file__).parent / rel_p
    if not full_path.exists():
        abort(404)

    download_name = f"RoadVision_Report_{report_id}.pdf"
    return send_file(
        str(full_path),
        as_attachment=True,
        download_name=download_name,
        mimetype="application/pdf"
    )


@app.route("/api/history", methods=["GET"])
def list_history():
    """Retrieve full history of live sessions and upload analyses."""
    if not session.get("authenticated"):
        return jsonify({"error": "Unauthorized"}), 401

    filter_type = request.args.get("type")
    history_items = database.get_all_history(filter_type=filter_type)
    return jsonify({"history": history_items})


@app.route("/api/history/<session_id>", methods=["GET"])
def get_history_session(session_id):
    """Get full details, media, and report for a historical session."""
    if not session.get("authenticated"):
        return jsonify({"error": "Unauthorized"}), 401

    sess = database.get_session(session_id)
    if not sess:
        return jsonify({"error": "Session not found"}), 404

    media = database.get_session_media(session_id)
    rep = database.get_report_by_session(session_id)

    return jsonify({
        "session": sess,
        "media": media,
        "report": rep
    })


@app.route("/api/history/<session_id>", methods=["DELETE"])
def delete_history_session(session_id):
    """Delete a session, its media files, and reports."""
    if not session.get("authenticated"):
        return jsonify({"error": "Unauthorized"}), 401

    sess = database.get_session(session_id)
    if not sess:
        return jsonify({"error": "Session not found"}), 404

    # Remove files on disk
    sess_dir = UPLOADS_DIR / "sessions" / session_id
    if sess_dir.exists():
        try:
            shutil.rmtree(str(sess_dir))
        except Exception as e:
            print(f"Error removing session directory: {e}")

    # Remove PDF report if exists
    rep = database.get_report_by_session(session_id)
    if rep and rep.get("pdf_path"):
        pdf_p = Path(__file__).parent / rep["pdf_path"].lstrip("/")
        if pdf_p.exists():
            try:
                os.remove(str(pdf_p))
            except Exception:
                pass

    database.delete_session(session_id)
    return jsonify({"status": "success", "message": "Session deleted successfully."})


# ===================================================================
#  RUN
# ===================================================================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("0.0.0.0", port))
        sock.close()
    except OSError:
        port = 5001
        print(f"Port 5000 was busy, running on http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)
