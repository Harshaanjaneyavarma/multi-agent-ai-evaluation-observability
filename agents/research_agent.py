from langchain_ollama import ChatOllama

from settings import OPTIONS

llm = ChatOllama(**OPTIONS, num_predict=800, temperature=0)


def research_agent(topic: str) -> str:
    prompt = f"""
    You are a research assistant.

    Research the following topic: {topic}

    Provide:
    1. Definition
    2. Key concepts
    3. Real-world applications
    4. Limitations

    Clearly identify any uncertainty.
    """

    response = llm.invoke(prompt)

    if not response.content.strip():
        raise ValueError("Empty model response")
    return response.content
