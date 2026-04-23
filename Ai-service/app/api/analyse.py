from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import Optional
from app.services.pdf_parser import download_and_parse_pdf
from app.services.gemini_service import call_gemini
from app.services.job_fetcher import fetch_live_job_descriptions
from app.prompts.analysis_prompt import build_analysis_prompt
import logging

logger = logging.getLogger(__name__)
router = APIRouter()

class AnalyseRequest(BaseModel):
    analysisId: str
    fileUrl: str
    jobRole: str
    targetCompany: Optional[str] = None
    userId: str

def _mock_result(job_role: str) -> dict:
    """Return a realistic mock analysis when all AI providers are unavailable."""
    return {
        "ats_score": 72,
        "hm_score": 68,
        "personality_fingerprint": "Solid technical generalist with growth potential. Strong foundational skills but needs to better quantify impact.",
        "missing_skills": [
            {"skill": "System Design", "demand_pct": 88, "priority": "high", "salary_impact_inr": 300000},
            {"skill": "Docker / Kubernetes", "demand_pct": 76, "priority": "high", "salary_impact_inr": 250000},
            {"skill": "CI/CD Pipelines", "demand_pct": 71, "priority": "medium", "salary_impact_inr": 150000},
            {"skill": "Cloud (AWS/GCP/Azure)", "demand_pct": 82, "priority": "high", "salary_impact_inr": 350000},
        ],
        "red_flags": [
            {"type": "Missing Metrics", "description": "Bullet points lack quantifiable achievements (e.g., improved performance by X%)", "severity": "medium"},
            {"type": "Generic Summary", "description": "Professional summary is too vague and not tailored to the target role", "severity": "low"},
        ],
        "suggestions": [
            {
                "section": "Experience",
                "original": "Worked on backend development tasks",
                "rewritten": "Engineered RESTful APIs serving 50K+ daily requests, reducing average response time by 35% through query optimization and Redis caching",
                "type": "quantify_impact"
            },
            {
                "section": "Skills",
                "original": "Python, JavaScript",
                "rewritten": "Add cloud certifications and container technologies to match current market demand for this role",
                "type": "add_skills"
            }
        ],
        "salary_range_before": {"min": 800000, "max": 1200000, "currency": "INR"},
        "salary_range_after": {"min": 1200000, "max": 1800000, "currency": "INR"},
        "roadmap": [
            {"skill": "Docker & Kubernetes", "week": 1, "resources": ["Docker official docs (docs.docker.com)", "KodeKloud free course"]},
            {"skill": "System Design basics", "week": 2, "resources": ["Grokking the System Design Interview", "ByteByteGo YouTube"]},
            {"skill": f"Cloud fundamentals for {job_role}", "week": 3, "resources": ["AWS Free Tier", "Google Cloud Skills Boost free tier"]},
        ],
        "_mock": True,
        "_mock_reason": "AI service quota exhausted — showing demo analysis. Results are illustrative."
    }

@router.post("/analyse")
async def analyse_resume(request: AnalyseRequest):
    """
    Full resume analysis pipeline:
    1. Parse PDF → extract text
    2. Fetch live JDs for the role
    3. Build Gemini prompt
    4. Call Gemini Flash (with HuggingFace fallback)
    5. Return structured JSON (or mock if all AI unavailable)
    """
    try:
        logger.info(f"[Analyse] Starting analysis {request.analysisId} for role: {request.jobRole}")

        # Step 1: Parse PDF
        parsed = await download_and_parse_pdf(request.fileUrl)
        if parsed["extraction_quality"] < 5:
            logger.warning("[Analyse] Warning: Low text extraction quality")

        # Step 2: Fetch live job data
        live_jds = await fetch_live_job_descriptions(request.jobRole, count=8)

        from app.services.nlp_scorer import compute_nlp_score
        import re
        
        jd_text = " ".join(live_jds)
        # extract keywords from live_jds as a flat list of words
        jd_keywords = list(set(re.findall(r'\b[a-zA-Z-]+\b', jd_text)))
        nlp_result = compute_nlp_score(parsed, jd_keywords)

        # Step 3: Build prompt
        prompt = build_analysis_prompt(
            resume_text=parsed["raw_text"],
            job_role=request.jobRole,
            company_type=request.targetCompany or "Indian Product Company",
            live_jds=live_jds,
        )

        # Step 4: Call Gemini Flash (with caching + HuggingFace fallback)
        try:
            result = call_gemini(prompt, use_cache=True, ttl=86400)
        except RuntimeError as ai_err:
            # Both Gemini and HuggingFace failed (quota exhausted / no token)
            logger.warning(f"[Analyse] All AI providers unavailable: {ai_err}. Returning mock result.")
            result = _mock_result(request.jobRole)

        # Merge new nlp scores
        result["ats_score"] = nlp_result["ats_score"]
        
        # Only override missing_skills that Gemini flagged but are 
        # actually present in the resume — remove false positives
        if "missing_skills" in result:
            result["missing_skills"] = [
                s for s in result["missing_skills"]
                if s["skill"].lower() in nlp_result["verified_missing_skills"]
            ]

        # Step 5: Add metadata
        result["extraction_quality"] = parsed["extraction_quality"]
        result["sections_found"] = list(parsed["sections"].keys())

        logger.info(f"[Analyse] Complete — ATS: {result.get('ats_score')}, HM: {result.get('hm_score')}")
        return result

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[Analyse] Failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
