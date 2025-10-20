from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict, Optional
import os, time
import fitz  # PyMuPDF
import spacy
from sentence_transformers import SentenceTransformer, util

nlp = spacy.load("en_core_web_sm")
model = SentenceTransformer('all-MiniLM-L6-v2')

# FastAPI setup
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins for testing
    allow_methods=["*"],
    allow_headers=["*"]
)

# Upload folder
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# File Handling
async def save_file(upload_file: UploadFile) -> str:
    timestamp = int(time.time())
    file_path = os.path.join(UPLOAD_DIR, f"{timestamp}_{upload_file.filename}")
    with open(file_path, "wb") as f:
        f.write(await upload_file.read())
    return file_path

def extract_pdf_text(file_path: str) -> str:
    doc = fitz.open(file_path)
    return "\n".join([page.get_text("text") for page in doc]).strip()


# ATS Scoring

def preprocess(text):
    return [token.text.lower() for token in nlp(text) if token.pos_ in ["NOUN", "PROPN"]]

def ats_score(resume_words, job_words, threshold=0.7):
    # Exact match
    matched = [kw for kw in job_words if kw in resume_words]
    remaining_job_words = [kw for kw in job_words if kw not in matched]

    # Semantic match
    if remaining_job_words and resume_words:
        resume_embeds = model.encode(resume_words, convert_to_tensor=True)
        job_embeds = model.encode(remaining_job_words, convert_to_tensor=True)
        sim_matrix = util.cos_sim(resume_embeds, job_embeds)
        for i, kw in enumerate(remaining_job_words):
            if any(sim_matrix[:, i] >= threshold):
                matched.append(kw)

    missing = [kw for kw in job_words if kw not in matched]
    score = (len(matched) / len(job_words) * 100) if job_words else 0
    return round(score, 2), matched, missing


# API Endpoint

@app.post("/analyze_resume/")
async def analyze_resume(
    resume: UploadFile = File(...),
    job_description: Optional[UploadFile] = File(None),
    job_description_text: Optional[str] = Form(None)
) -> Dict:
    # Save & extract resume
    resume_path = await save_file(resume)
    resume_text = extract_pdf_text(resume_path)
    
    # Extract job description
    if job_description:
        job_path = await save_file(job_description)
        job_text = extract_pdf_text(job_path)
    elif job_description_text:
        job_text = job_description_text.strip()
    else:
        return {"error": "Provide either a job description file or text."}

    # Preprocess text
    resume_words = preprocess(resume_text)
    job_words = preprocess(job_text)

    # Calculate ATS score
    score, matched, missing = ats_score(resume_words, job_words)

    # Recommendations
    recommendations = f"Add missing skills: {missing}" if missing else "Great match!"

    return {
        "ATS Score": score,
        "Matched Keywords": matched,
        "Missing Keywords": missing,
        "Recommendations": recommendations
    }
