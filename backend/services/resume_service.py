"""
Resume Analysis Service
-----------------------
Handles PDF text extraction and skill identification using spaCy.
"""

import io
import json
import re
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Comprehensive skill vocabulary — covers tech, soft skills, and domains
# ---------------------------------------------------------------------------
SKILL_DB = {
    # Programming languages
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust",
    "kotlin", "swift", "ruby", "php", "scala", "r", "matlab", "bash", "shell",
    # Web
    "html", "css", "react", "angular", "vue", "node.js", "express", "django",
    "flask", "fastapi", "next.js", "tailwind", "bootstrap", "graphql", "rest api",
    # Data / ML
    "machine learning", "deep learning", "nlp", "natural language processing",
    "computer vision", "data science", "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "keras", "transformers", "hugging face", "spark",
    "hadoop", "kafka", "airflow", "mlflow", "langchain",
    # Databases
    "sql", "mysql", "postgresql", "mongodb", "redis", "elasticsearch",
    "sqlite", "cassandra", "dynamodb", "neo4j",
    # Cloud / DevOps
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ci/cd",
    "jenkins", "github actions", "linux", "git", "devops", "ansible",
    # Soft skills
    "leadership", "communication", "teamwork", "problem solving", "agile",
    "scrum", "project management", "critical thinking", "presentation",
    # Other tech
    "microservices", "api", "system design", "data structures", "algorithms",
    "object oriented programming", "oop", "solid principles", "tdd", "testing",
    "selenium", "junit", "pytest", "figma", "tableau", "power bi",
}

from functools import lru_cache

@lru_cache(maxsize=1)
def _load_spacy():
    try:
        import spacy
        try:
            return spacy.load("en_core_web_sm")
        except OSError:
            # Blank model if the trained model is not installed
            return spacy.blank("en")
    except Exception:
        return None


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """
    Extract raw text from a PDF file provided as bytes.
    Uses PyPDF2; returns concatenated page text.
    """
    try:
        import PyPDF2

        reader = PyPDF2.PdfReader(io.BytesIO(file_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()
    except Exception as exc:
        raise ValueError(f"PDF extraction failed: {exc}") from exc


def extract_skills(text: str) -> List[str]:
    """
    Identify skills present in the resume text.

    Strategy:
    1. Lowercase + tokenise with spaCy for lemmatisation.
    2. Build n-grams (1-3 words) from the text.
    3. Match n-grams against SKILL_DB.
    4. Deduplicate and return sorted list.
    """
    lower_text = text.lower()

    # Use spaCy tokens for lemmatisation
    nlp = _load_spacy()
    found: set = set()

    if nlp is not None:
        doc = nlp(lower_text[:100_000])  # cap at 100k chars for speed
        tokens = [token.lemma_ for token in doc if not token.is_punct]
        for token in tokens:
            if token in SKILL_DB:
                found.add(token)

    # Check multi-word skills via raw text scan
    for skill in SKILL_DB:
        if " " in skill and skill in lower_text:
            found.add(skill)

    # Additional regex pass for compound terms with special chars (e.g. "node.js")
    for skill in SKILL_DB:
        if re.search(r"\b" + re.escape(skill) + r"\b", lower_text):
            found.add(skill)

    return sorted(found)


def analyse_resume(file_bytes: bytes, filename: str) -> Tuple[str, List[str]]:
    """
    Full resume pipeline: extract text → identify skills.
    Returns (raw_text, skills_list).
    """
    raw_text = extract_text_from_pdf(file_bytes)
    if not raw_text:
        raise ValueError("No text could be extracted from the PDF.")
    skills = extract_skills(raw_text)
    return raw_text, skills
