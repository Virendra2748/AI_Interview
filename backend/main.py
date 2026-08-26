"""
AI Interview Coach — FastAPI Backend Main Application
------------------------------------------------------
Run with: uvicorn backend.main:app --reload
"""

import os
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware

from backend.models.database import init_db, get_connection
from backend.models.schemas import (
    SkillGapRequest,
    SkillGapResponse,
    QuestionGenerateRequest,
    AnswerEvaluateRequest,
    AnswerEvaluateResponse,
    ResumeAnalyzeResponse,
    SpeechAnalyzeResponse,
)
from backend.services.resume_service import analyse_resume
from backend.services.skill_gap_service import analyse_skill_gap, get_role_skills
from backend.services.interview_service import generate_questions, evaluate_answer
from backend.services.speech_service import analyse_speech


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise database schema on startup."""
    init_db()
    yield


app = FastAPI(
    title="AI Interview Coach API",
    description="Backend API powering resume analysis, skill gap detection, AI interview question generation, answer evaluation, and speech analysis.",
    version="1.0.0",
    lifespan=lifespan,
)

# ─── CORS Middleware ─────────────────────────────────────────────────────────
# Enables communication between FastAPI backend and Streamlit frontend (or any web client)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── System Endpoints ────────────────────────────────────────────────────────
@app.get("/", tags=["System"])
def root():
    return {
        "message": "AI Interview Coach API is running",
        "status": "success"
    }


@app.get("/health", tags=["System"])
def health():
    return {
        "status": "healthy"
    }


# ─── Resume Services ─────────────────────────────────────────────────────────
@app.post("/api/resume/analyze", response_model=ResumeAnalyzeResponse, tags=["Resume"])
async def analyze_resume_endpoint(file: UploadFile = File(...)):
    """Extract text and skills from an uploaded PDF resume."""
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported."
        )

    try:
        content = await file.read()
        raw_text, skills = analyse_resume(content, file.filename)

        # Store in database
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO resumes (filename, raw_text) VALUES (?, ?)",
            (file.filename, raw_text),
        )
        resume_id = cursor.lastrowid
        for skill in skills:
            cursor.execute(
                "INSERT INTO skills (resume_id, skill) VALUES (?, ?)",
                (resume_id, skill),
            )
        conn.commit()
        conn.close()

        return {
            "filename": file.filename,
            "raw_text": raw_text,
            "skills": skills,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process resume: {str(exc)}"
        )


# ─── Skill Gap Analysis ──────────────────────────────────────────────────────
@app.post("/api/skill-gap/analyze", response_model=SkillGapResponse, tags=["Skill Gap"])
def analyze_skill_gap_endpoint(payload: SkillGapRequest):
    """Compare candidate skills against target job role requirements using semantic matching."""
    try:
        threshold = payload.similarity_threshold if payload.similarity_threshold is not None else 0.65
        result = analyse_skill_gap(
            candidate_skills=payload.candidate_skills,
            job_role=payload.job_role,
            similarity_threshold=threshold,
        )
        return result
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Skill gap analysis failed: {str(exc)}"
        )


@app.get("/api/skill-gap/roles/{job_role}", tags=["Skill Gap"])
def get_role_skills_endpoint(job_role: str):
    """Retrieve required skills list for a specified job role."""
    skills = get_role_skills(job_role)
    return {
        "job_role": job_role,
        "required_skills": skills,
    }


# ─── Interview Services ──────────────────────────────────────────────────────
@app.post("/api/interview/generate-questions", tags=["Interview"])
def generate_questions_endpoint(payload: QuestionGenerateRequest):
    """Generate a balanced set of HR and Technical interview questions for a job role."""
    try:
        questions = generate_questions(
            job_role=payload.job_role,
            num_hr=payload.num_hr,
            num_tech=payload.num_tech,
        )
        return {
            "job_role": payload.job_role,
            "count": len(questions),
            "questions": questions,
        }
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate questions: {str(exc)}"
        )


@app.post("/api/interview/evaluate-answer", response_model=AnswerEvaluateResponse, tags=["Interview"])
def evaluate_answer_endpoint(payload: AnswerEvaluateRequest):
    """Evaluate a candidate's answer based on length, relevance, and keyword presence."""
    try:
        evaluation = evaluate_answer(
            question=payload.question,
            answer=payload.answer,
        )
        return evaluation
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to evaluate answer: {str(exc)}"
        )


# ─── Speech Analysis ─────────────────────────────────────────────────────────
@app.post("/api/speech/analyze", response_model=SpeechAnalyzeResponse, tags=["Speech"])
async def analyze_speech_endpoint(file: UploadFile = File(...)):
    """Transcribe spoken audio and analyze filler words, confidence score, and word count."""
    ext = os.path.splitext(file.filename)[1] or ".wav"
    try:
        content = await file.read()
        result = analyse_speech(content, file_ext=ext)
        return result
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Speech analysis failed: {str(exc)}"
        )
