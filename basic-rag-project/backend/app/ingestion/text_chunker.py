
import re


def split_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> list[str]:

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "Chunk overlap must be smaller than chunk size"
        )

    if not text or not text.strip():
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        if end < text_length:

            minimum_boundary = start + int(chunk_size * 0.7)

            # 1. Prefer sentence boundaries.
            sentence_matches = list(
                re.finditer(r'[.!?](?:["\']?)\s+', text[minimum_boundary:end])
            )

            if sentence_matches:
                end = (
                    minimum_boundary
                    + sentence_matches[-1].end()
                )

            else:
                # 2. Prefer paragraph boundaries.
                paragraph_boundary = text.rfind(
                    "\n\n",
                    minimum_boundary,
                    end
                )

                if paragraph_boundary > start:
                    end = paragraph_boundary + 2

                else:
                    # 3. Prefer newline boundaries.
                    newline_boundary = text.rfind(
                        "\n",
                        minimum_boundary,
                        end
                    )

                    if newline_boundary > start:
                        end = newline_boundary + 1

                    else:
                        # 4. Fall back to word boundaries.
                        word_boundary = text.rfind(
                            " ",
                            minimum_boundary,
                            end
                        )

                        if word_boundary > start:
                            end = word_boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        # Calculate the next chunk's starting position.
        next_start = end - chunk_overlap
        
        # Prefer a sentence boundary within the overlap region.
        if start < next_start < end:

            overlap_text = text[start:next_start]

            sentence_matches = list(
                re.finditer(r'[.!?](?:["\']?)\s+', overlap_text)
            )

            if sentence_matches:
                # Start the next chunk after the last complete sentence.
                next_start = (
                    start + sentence_matches[-1].end()
                )

            else:
                # Fall back to the previous word boundary.
                word_boundary = text.rfind(
                    " ",
                    start,
                    next_start
                )

                newline_boundary = text.rfind(
                    "\n",
                    start,
                    next_start
                )

                boundaries = [
                    boundary
                    for boundary in [word_boundary, newline_boundary]
                    if boundary != -1
                ]

                if boundaries:
                    next_start = max(boundaries) + 1

        start = max(next_start, start + 1)

    return chunks
