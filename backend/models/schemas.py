"""
Pydantic schemas for API request and response validation.
"""

from typing import List, Dict, Optional, Any
from pydantic import BaseModel, Field


class SkillGapRequest(BaseModel):
    candidate_skills: List[str] = Field(..., description="List of skills possessed by the candidate")
    job_role: str = Field(..., description="Target job role")
    similarity_threshold: Optional[float] = Field(0.65, description="Cosine similarity threshold for skill matching")


class SkillGapResponse(BaseModel):
    matched_skills: List[str]
    missing_skills: List[str]
    match_score: float
    required_skills: List[str]


class QuestionGenerateRequest(BaseModel):
    job_role: str = Field(..., description="Target job role for interview questions")
    num_hr: int = Field(4, description="Number of HR questions")
    num_tech: int = Field(6, description="Number of Technical questions")


class AnswerEvaluateRequest(BaseModel):
    question: str = Field(..., description="The interview question asked")
    answer: str = Field(..., description="The candidate's spoken or written answer")


class EvaluationBreakdown(BaseModel):
    length_score: float
    relevance_score: float
    keyword_score: float


class AnswerEvaluateResponse(BaseModel):
    score: float
    feedback: str
    suggestions: List[str]
    breakdown: EvaluationBreakdown


class ResumeAnalyzeResponse(BaseModel):
    filename: str
    raw_text: str
    skills: List[str]


class SpeechAnalyzeResponse(BaseModel):
    transcript: str
    filler_words: Dict[str, int]
    confidence_score: float
    word_count: int
