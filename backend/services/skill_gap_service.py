"""
Skill Gap Detection Service
---------------------------
Compares candidate skills against a role-specific required skill set.
Uses Sentence Transformers for semantic similarity matching so that
synonyms and related terms are handled gracefully.
"""

import json
from typing import Dict, List, Tuple

from sentence_transformers import SentenceTransformer, util

# ---------------------------------------------------------------------------
# Role → required skills mapping
# Add more roles here to expand coverage.
# ---------------------------------------------------------------------------
ROLE_SKILLS: Dict[str, List[str]] = {
    "software engineer": [
        "python", "java", "javascript", "data structures", "algorithms",
        "system design", "sql", "git", "rest api", "oop",
        "testing", "docker", "agile",
    ],
    "data scientist": [
        "python", "machine learning", "deep learning", "pandas", "numpy",
        "scikit-learn", "sql", "data science", "statistics", "matplotlib",
        "nlp", "tensorflow", "pytorch", "mlflow",
    ],
    "frontend developer": [
        "javascript", "typescript", "react", "html", "css", "vue",
        "next.js", "tailwind", "graphql", "git", "figma", "testing",
    ],
    "backend developer": [
        "python", "java", "node.js", "sql", "postgresql", "mongodb",
        "rest api", "docker", "kubernetes", "microservices", "redis", "git",
    ],
    "devops engineer": [
        "docker", "kubernetes", "terraform", "aws", "ci/cd", "linux",
        "bash", "ansible", "git", "jenkins", "github actions", "monitoring",
    ],
    "machine learning engineer": [
        "python", "machine learning", "deep learning", "tensorflow", "pytorch",
        "mlflow", "docker", "sql", "spark", "transformers", "git",
    ],
    "full stack developer": [
        "javascript", "react", "node.js", "python", "sql", "html", "css",
        "rest api", "git", "docker", "mongodb", "testing",
    ],
    "data analyst": [
        "sql", "python", "tableau", "power bi", "excel", "pandas",
        "data science", "statistics", "communication", "presentation",
    ],
    "product manager": [
        "agile", "scrum", "project management", "communication", "leadership",
        "critical thinking", "presentation", "sql", "figma",
    ],
}

# Normalise role names for lookup
ROLE_SKILLS = {k.lower(): v for k, v in ROLE_SKILLS.items()}

from functools import lru_cache

@lru_cache(maxsize=1)
def _load_sentence_transformer():
    return SentenceTransformer("all-MiniLM-L6-v2")


def _get_model() -> SentenceTransformer:
    return _load_sentence_transformer()


def get_role_skills(job_role: str) -> List[str]:
    """Return required skills for a job role (closest match)."""
    role_key = job_role.lower().strip()
    if role_key in ROLE_SKILLS:
        return ROLE_SKILLS[role_key]

    # Fuzzy match using sentence similarity
    model = _get_model()
    role_emb = model.encode(role_key, convert_to_tensor=True)
    best_score, best_role = 0.0, "software engineer"
    for known_role in ROLE_SKILLS:
        emb = model.encode(known_role, convert_to_tensor=True)
        score = float(util.cos_sim(role_emb, emb))
        if score > best_score:
            best_score, best_role = score, known_role

    return ROLE_SKILLS[best_role]


def analyse_skill_gap(
    candidate_skills: List[str],
    job_role: str,
    similarity_threshold: float = 0.65,
) -> Dict:
    """
    Compare candidate skills against role requirements.

    Returns:
        {
            matched_skills: list of skills the candidate has,
            missing_skills: list of required skills the candidate lacks,
            match_score: percentage (0–100),
        }
    """
    required_skills = get_role_skills(job_role)
    model = _get_model()

    matched: List[str] = []
    missing: List[str] = []

    if not candidate_skills:
        return {
            "matched_skills": [],
            "missing_skills": required_skills,
            "match_score": 0.0,
            "required_skills": required_skills,
        }

    # Encode all candidate and required skills in batch
    cand_embeddings = model.encode(candidate_skills, convert_to_tensor=True)
    req_embeddings = model.encode(required_skills, convert_to_tensor=True)

    # For each required skill, find the best matching candidate skill
    similarity_matrix = util.cos_sim(req_embeddings, cand_embeddings)  # [req x cand]

    for idx, req_skill in enumerate(required_skills):
        best_match_score = float(similarity_matrix[idx].max())
        if best_match_score >= similarity_threshold:
            matched.append(req_skill)
        else:
            missing.append(req_skill)

    match_score = round(len(matched) / len(required_skills) * 100, 1) if required_skills else 0.0

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "match_score": match_score,
        "required_skills": required_skills,
    }
