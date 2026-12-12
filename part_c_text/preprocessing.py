import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# HTML tags such as <p>, <br/>, <a href="...">...</a>
_HTML_RE = re.compile(r"<[^>]+>")
# Anything that is not a lowercase letter or a space (after lowercasing this removes punctuation, digits and symbols).
_NON_LETTERS_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")

# frozenset for O(1) lookup; 318 common English words.
STOPWORDS = ENGLISH_STOP_WORDS


def clean_text(text: str) -> str:
    """Clean one article. Returns a lowercase string of content words.

    Example:
        >>> clean_text("<p>Man Utd 2-0 Man City: Rooney scores!</p>")
        'man utd man city rooney scores'
    """
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()  # 1. lowercasing
    text = _HTML_RE.sub(" ", text)  # 2. remove HTML tags
    text = _NON_LETTERS_RE.sub(" ", text)  # 3. remove punctuation/numbers
    # 4. remove stopwords, 5. collapse whitespace
    words = [word for word in text.split() if word not in STOPWORDS]
    return " ".join(words)
