from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from settings import OPTIONS


class ReviewScores(BaseModel):
    relevance: int = Field(strict=True, ge=0, le=10)
    clarity: int = Field(strict=True, ge=0, le=10)
    completeness: int = Field(strict=True, ge=0, le=10)
    factual_errors: int = Field(strict=True, ge=0, le=10)
    unsupported_claims: int = Field(strict=True, ge=0, le=10)
    feedback: str = Field(min_length=1)


llm = ChatOllama(
    **OPTIONS, temperature=0, format=ReviewScores.model_json_schema(), num_predict=400
)


def reviewer_agent(topic: str, article: str) -> dict:

    prompt = f"""
    You are an AI quality reviewer.

    Question:
    {topic}

    Article:
    {article}

    Evaluate the article using these scoring rules.

    relevance, clarity, completeness:
    0 means very poor.
    5 means average.
    10 means excellent.

    factual_errors, unsupported_claims:
    0 means no problems detected.
    5 means moderate problems.
    10 means severe problems.

    Assess each criterion independently.

    Provide brief feedback explaining your scores.
    Flag uncertain claims.

    Return one JSON object only.
    """

    response = llm.invoke(prompt)

    review = ReviewScores.model_validate_json(response.content)

    return review.model_dump()
