
from app.llm.ollama_service import OllamaService

ollama = OllamaService()

question = "What is Retrieval Augmented Generation (RAG)?"

context = """
Retrieval Augmented Generation (RAG) is an architecture
that combines information retrieval with Large Language Models.
It retrieves relevant information from a knowledge source
and uses that information to generate an answer.
"""

try:
    answer = ollama.generate_answer(
        question=question,
        context=context,
    )

    print("\nQuestion:")
    print(question)

    print("\nGenerated Answer:")
    print(answer)

except Exception as error:
    print("\nOllama test failed:")
    print(error)
