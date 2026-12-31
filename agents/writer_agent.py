from langchain_ollama import ChatOllama

from settings import OPTIONS

llm = ChatOllama(**OPTIONS, num_predict=800, temperature=0.3)


def writer_agent(research: str) -> str:
    prompt = f"""
    You are a professional technical writer.

    Convert the following research into a
    clear and structured article.

    Include:
    1. Title
    2. Introduction
    3. Main explanation
    4. Practical examples
    5. Conclusion

    Use simple language.
    Avoid unnecessary repetition.
    Do not invent new facts.
    Preserve any uncertainty.

    Research:

    {research}
    """

    response = llm.invoke(prompt)

    if not response.content.strip():
        raise ValueError("Empty model response")
    return response.content
