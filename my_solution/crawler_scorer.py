"""
Alternative Crawler Prioritization Module using Rule-Based Scoring.
"""

from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
import pandas as pd


@dataclass
class CrawlScore:
    """Structured crawl decision."""
    url: str
    pagerank_score: float
    content_quality_score: float
    permission_allowed: bool
    final_score: float
    reasoning: str


class QualityScorer:
    """Rule-based quality scoring (different from multiplier approach)."""
    
    # Define quality rules with point-based scoring
    QUALITY_RULES = {
        "content_paths": {
            "patterns": ["/docs", "/api", "/reference", "/guide", "/paper", "/research", "/article"],
            "points": 30,
        },
        "utility_penalty": {
            "patterns": ["/login", "/logout", "/admin", "/checkout", "/cart", "/signup", "/signin"],
            "points": -50,
        },
        "blog_content": {
            "patterns": ["/blog", "/post", "/article"],
            "points": 25,
        },
        "search_penalty": {
            "patterns": ["?q=", "&q=", "/search", "?page=", "&page="],
            "points": -30,
        },
    }
    
    @staticmethod
    def compute_quality_score(
        url: str,
        content_length: int = 0,
        content_type: Optional[str] = None,
        has_noindex: bool = False,
    ) -> Tuple[float, List[str]]:
        """
        Compute quality score using rule-based approach (0-100 scale).
        Different from multiplier: additive scoring with explicit point system.
        """
        score = 50.0  # Baseline
        reasons = []
        
        lower_url = url.lower()
        
        # Apply path-based rules
        for rule_name, rule_config in QualityScorer.QUALITY_RULES.items():
            for pattern in rule_config["patterns"]:
                if pattern in lower_url:
                    score += rule_config["points"]
                    reasons.append(f"{rule_name}: +{rule_config['points']} pts")
                    break
        
        # Content length bonus
        if content_length >= 2000:
            score += 20
            reasons.append("Long-form content: +20 pts")
        elif content_length >= 1000:
            score += 10
            reasons.append("Medium content: +10 pts")
        elif 0 < content_length < 300:
            score -= 15
            reasons.append("Thin content: -15 pts")
        
        # Content type bonus
        if content_type and content_type.lower() in ["research", "academic", "technical"]:
            score += 15
            reasons.append(f"Content type ({content_type}): +15 pts")
        
        # Noindex penalty
        if has_noindex:
            score -= 30
            reasons.append("Noindex tag: -30 pts")
        
        # Clamp score to 0-100
        score = max(0, min(100, score))
        
        return score, reasons
    
    @staticmethod
    def prioritize_urls(
        url_to_pagerank: Dict[str, float],
        url_metadata: Optional[Dict[str, Dict]] = None,
        robots_allowed: Optional[Dict[str, bool]] = None,
        top_k: int = 10,
    ) -> pd.DataFrame:
        """
        Prioritize crawling URLs using: PageRank + Quality Score + Permission.
        """
        results = []
        
        for url, pr_score in url_to_pagerank.items():
            # Get metadata
            metadata = url_metadata.get(url, {}) if url_metadata else {}
            content_len = metadata.get("content_length", 0)
            content_type = metadata.get("content_type", None)
            has_noindex = metadata.get("noindex", False)
            
            # Quality score (0-100)
            quality_score, quality_reasons = QualityScorer.compute_quality_score(
                url, content_len, content_type, has_noindex
            )
            
            # Permission check
            allowed = robots_allowed.get(url, True) if robots_allowed else True
            
            # Final score: combine PageRank (0-1) and quality (0-100)
            # Normalize: PR * 50 + Quality/2 = 0-100 scale mixed
            final_score = (pr_score * 50) + (quality_score / 2)
            
            # If not allowed, demote significantly
            if not allowed:
                final_score *= 0.1
            
            reason = f"PR={pr_score:.4f} | Quality={quality_score:.1f}/100 | Allowed={allowed} | Reasoning: {'; '.join(quality_reasons)}"
            
            results.append(
                CrawlScore(
                    url=url,
                    pagerank_score=pr_score,
                    content_quality_score=quality_score,
                    permission_allowed=allowed,
                    final_score=final_score,
                    reasoning=reason,
                )
            )
        
        # Convert to DataFrame and sort
        df = pd.DataFrame(
            [
                {
                    "rank": i + 1,
                    "url": r.url,
                    "pagerank": r.pagerank_score,
                    "quality_score": r.content_quality_score,
                    "permission": r.permission_allowed,
                    "final_score": r.final_score,
                    "reasoning": r.reasoning,
                }
                for i, r in enumerate(
                    sorted(results, key=lambda x: x.final_score, reverse=True)[:top_k]
                )
            ]
        )
        
        return df
