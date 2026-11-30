
import re


def clean_text(text: str) -> str:
    """
    Clean extracted document text.

    Args:
        text: Raw extracted text.

    Returns:
        Normalized text.
    """

    if not text or not text.strip():
        return ""

    # Normalize Windows and Mac line endings
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    # Remove null characters
    text = text.replace("\x00", "")

    # Replace tabs with spaces
    text = text.replace("\t", " ")

    # Remove excessive spaces within lines
    text = re.sub(r"[ ]+", " ", text)

    # Remove spaces at the beginning and end of lines
    lines = [line.strip() for line in text.split("\n")]

    # Keep paragraph separation but remove excessive blank lines
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()
