"""
Live job market data fetcher using JSearch API (RapidAPI).
Results cached in Redis for 6 hours to stay within API limits.
Falls back to in-memory cache when Redis is unavailable.
"""
import json
import logging
import httpx
from app.config import settings

logger = logging.getLogger(__name__)
CACHE_TTL = 6 * 60 * 60  # 6 hours

# ── Redis / in-memory fallback cache ─────────────────────────────────────────
_redis = None
_mem_cache: dict[str, str] = {}   # simple fallback when Redis is down

try:
    import redis as redis_lib
    _redis = redis_lib.from_url(settings.redis_url, decode_responses=True)
    _redis.ping()
    logger.info("[JobFetcher] Redis connected successfully")
except Exception as exc:
    logger.warning(f"[JobFetcher] Redis unavailable ({exc}), using in-memory cache")
    _redis = None


def _cache_get(key: str) -> str | None:
    if _redis:
        try:
            return _redis.get(key)
        except Exception:
            pass
    return _mem_cache.get(key)


def _cache_set(key: str, value: str, ttl: int = CACHE_TTL) -> None:
    if _redis:
        try:
            _redis.setex(key, ttl, value)
            return
        except Exception:
            pass
    _mem_cache[key] = value


async def fetch_live_job_descriptions(job_role: str, count: int = 10) -> list[str]:
    """Fetch live JDs for a role. Returns list of JD text excerpts."""
    cache_key = f"jobs:{job_role}:{count}"
    cached = _cache_get(cache_key)
    if cached:
        logger.info(f"[JobFetcher] Cache HIT for {job_role}")
        return json.loads(cached)

    logger.info(f"[JobFetcher] Fetching live jobs for: {job_role}")

    if not settings.jsearch_api_key:
        logger.warning("[JobFetcher] No JSearch API key — using placeholder data")
        return [f"Sample job description for {job_role} requiring strong technical skills."]

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.get(
                "https://jsearch.p.rapidapi.com/search",
                headers={"X-RapidAPI-Key": settings.jsearch_api_key, "X-RapidAPI-Host": "jsearch.p.rapidapi.com"},
                params={"query": f"{job_role} India", "num_pages": "1", "date_posted": "week"},
            )
            response.raise_for_status()
            data = response.json()

        jds = []
        for job in data.get("data", [])[:count]:
            desc = job.get("job_description", "")[:800]  # Limit per JD to save tokens
            if desc:
                jds.append(desc)

        _cache_set(cache_key, json.dumps(jds))
        return jds

    except Exception as e:
        logger.error(f"[JobFetcher] API call failed: {e}")
        return []
