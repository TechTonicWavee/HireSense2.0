import logging
import math

logger = logging.getLogger(__name__)

def compute_nlp_score(parsed_resume: dict, jd_keywords: list[str]) -> dict:
    raw_text = parsed_resume.get("raw_text", "")
    raw_text_lower = raw_text.lower()
    
    total_keywords = len(jd_keywords)
    if total_keywords == 0:
        return {
            "ats_score": 0,
            "matched_keywords": [],
            "verified_missing_skills": []
        }

    matched_keywords = []
    unmatched_keywords = []

    try:
        import spacy
        from sentence_transformers import SentenceTransformer, util
        
        # Load models
        nlp = spacy.load("en_core_web_sm")
        encoder = SentenceTransformer("all-MiniLM-L6-v2")
        
        doc = nlp(raw_text_lower)
        resume_lemmas = " ".join([token.lemma_ for token in doc])
        resume_sentences = [sent.text for sent in doc.sents]
        if not resume_sentences:
            resume_sentences = [raw_text_lower]
            
        resume_embeddings = encoder.encode(resume_sentences, convert_to_tensor=True)
        
        for kw in jd_keywords:
            kw_lower = kw.lower()
            
            # 1. Exact lowercase match
            if kw_lower in raw_text_lower:
                matched_keywords.append(kw)
                continue
                
            # 2. Lemma match
            kw_doc = nlp(kw_lower)
            kw_lemmas = " ".join([token.lemma_ for token in kw_doc])
            if kw_lemmas in resume_lemmas:
                matched_keywords.append(kw)
                continue
                
            # 3. Semantic similarity
            kw_embedding = encoder.encode(kw_lower, convert_to_tensor=True)
            cos_scores = util.cos_sim(kw_embedding, resume_embeddings)[0]
            max_score = cos_scores.max().item()
            
            if max_score >= 0.72:
                matched_keywords.append(kw)
            else:
                unmatched_keywords.append(kw)
                
    except ImportError as e:
        logger.warning(f"[NLPScorer] Library missing, fallback to string matching: {e}")
        _basic_match(raw_text_lower, jd_keywords, matched_keywords, unmatched_keywords)
    except OSError as e:
        logger.warning(f"[NLPScorer] Model missing, fallback to string matching: {e}")
        _basic_match(raw_text_lower, jd_keywords, matched_keywords, unmatched_keywords)
    except Exception as e:
        logger.warning(f"[NLPScorer] Error in advanced matching, fallback to string matching: {e}")
        _basic_match(raw_text_lower, jd_keywords, matched_keywords, unmatched_keywords)

    verified_missing_skills = []
    for kw in unmatched_keywords:
        # One final hard lowercase check (just to be safe and avoid false positives)
        if kw.lower() not in raw_text_lower:
            verified_missing_skills.append(kw.lower())

    ats_score = round((len(matched_keywords) / total_keywords) * 100)
    
    return {
        "ats_score": ats_score,
        "matched_keywords": matched_keywords,
        "verified_missing_skills": verified_missing_skills
    }

def _basic_match(raw_text_lower: str, jd_keywords: list[str], matched_keywords: list[str], unmatched_keywords: list[str]):
    matched_keywords.clear()
    unmatched_keywords.clear()
    for kw in jd_keywords:
        if kw.lower() in raw_text_lower:
            matched_keywords.append(kw)
        else:
            unmatched_keywords.append(kw)
