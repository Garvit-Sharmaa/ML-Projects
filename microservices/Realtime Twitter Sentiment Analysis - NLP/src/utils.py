import re

def preprocess_text(text: str) -> str:
    """Cleans the tweet text before passing it to the sentiment model."""
    # convert to lower case
    text = text.lower()
    # remove user handle
    text = re.sub(r"@[\w]*", "", text)
    # remove http links
    text = re.sub(r"http\S+", "", text)
    # remove digits and spl characters
    text = re.sub(r"[^a-zA-Z#]", " ", text)
    # remove rt characters
    text = re.sub(r"\brt\b", "", text)
    # remove additional spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text
