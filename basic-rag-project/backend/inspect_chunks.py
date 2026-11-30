
from pathlib import Path

from app.ingestion.pipeline import process_document


file_path = Path("sample_knowledge.txt")

result = process_document(
    filename=file_path.name,
    content=file_path.read_bytes()
)

print("Total characters:", result["total_characters"])
print("Total chunks:", result["total_chunks"])

for index, chunk in enumerate(result["chunks"]):

    print()
    print(
        f"--- Chunk {index} "
        f"({len(chunk)} characters) ---"
    )

    print(chunk)
