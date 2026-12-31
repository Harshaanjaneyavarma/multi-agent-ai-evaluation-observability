from agents.reviewer_agent import ReviewScores


def evaluate_response(review: dict) -> dict:
    r = ReviewScores.model_validate(review)
    score = (
        r.relevance
        + r.clarity
        + r.completeness
        + 10
        - r.factual_errors
        + 10
        - r.unsupported_claims
    ) / 5
    passed = score >= 7 and max(r.factual_errors, r.unsupported_claims) <= 3
    return {
        **r.model_dump(),
        "overall_score": round(score, 2),
        "verdict": "PASS" if passed else "NEEDS REVIEW",
    }
