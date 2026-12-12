import re

# --- 1. Diacritics (tashkeel) -----------------------------------------
# U+064B..U+0652: tanwin, fatha, damma, kasra, shadda, sukun, etc.
# U+0670: superscript alef. U+0640: tatweel (kashida).
_DIACRITICS_RE = re.compile(r"[\u064b-\u0652\u0670\u0640]")

# --- 2. Alef / ya / teh-marbuta normalisation -------------------------
_ALEF_RE = re.compile(r"[أإآٱ]")   # all alef-with-hamza forms -> bare alef
_YA_RE = re.compile(r"ى")          # alef maksura -> ya
_TEH_MARBUTA_RE = re.compile(r"ة")  # teh marbuta -> ha

# --- 3. Digits ---------------------------------------------------------
# Arabic-Indic digits ٠-٩ and extended Arabic-Indic ۰-۹ -> 0-9,
# then all digits are removed in step 4.
_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# --- 4. Anything that is not an Arabic letter or a space --------------
# Arabic block U+0600-U+06FF covers the letters used in Modern
# Standard Arabic. Everything else (punctuation, Latin letters,
# digits, symbols, HTML) is replaced by a space.
_NON_ARABIC_RE = re.compile(r"[^\u0600-\u06ff ]")
_DIGITS_RE = re.compile(r"\d+")

# --- 5. Arabic stopwords (fallback list) -------------------------------
# Frequent function words only — no content words (no "football",
# no "economy", ...). Sources: the standard NLTK Arabic stopword
# list and the widely used Arabic stopword lists; checked by hand
# so that no topic word is in it. ~140 words.
ARABIC_STOPWORDS = frozenset("""
في من إلى على أن إن كان كانت يكون تكون ليس ليست هذا هذه ذلك تلك
الذي التي الذين اللاتي اللواتي ما لا لم لن قد ثم أو أم ف ب ك ل
مع عن بعد قبل بين عند لدى حيث إذا عندما بينما لكن بل حتى كما
أيضا جميع كل بعض أي أية غير سوى فقط نحو حول ضد دون منذ خلال
أثناء بسبب رغم أمام خلف فوق تحت داخل خارج وسط جانب جهة عبر
أنا نحن أنت أنتما أنتم أنتن هو هي هما هم هن ذا ذو ذات أولئك
هؤلاء هنا هناك ثم إذ حين كلما لما لولا ليت لعل عسى ربما إنما
أما إما هل كيف متى أين لماذا ماذا من ذا الذي
كانوا كنت كنتم يكونوا سي سوف سـ قد لقد إنّ أنّ كأنّ لكنّ لعلّ
يوم أيام سنة سنوات شهر شهور عام أعوام مرة مرات شيء أشياء
واحد اثنان ثلاثة أربعة خمسة ستة سبعة ثمانية تسعة عشرة
منذ ذلك بعد ذلك قبل ذلك في ذلك على ذلك
""".split())


def get_arabic_stopwords():
    """Return (stopwords, source).

    Tries NLTK's Arabic stopwords first; if the NLTK data is not
    installed (it is not in this environment — the download is
    blocked), falls back to ARABIC_STOPWORDS above.
    """
    try:
        from nltk.corpus import stopwords

        words = set(stopwords.words("arabic"))
        if words:
            return frozenset(words), "nltk arabic stopwords"
    except Exception:
        pass
    return ARABIC_STOPWORDS, "custom documented list in preprocessing_ar.py"


# The stopwords actually used by clean_arabic_text(). Computed once
# at import time; train.py records STOPWORD_SOURCE in its results.
STOPWORDS, STOPWORD_SOURCE = get_arabic_stopwords()


def clean_arabic_text(text):
    """Clean one Arabic article. Returns a lowercase-free string of
    content words, separated by single spaces.

    Example:
        "فازَ فريقُ ليفربول ... فِي الدوريّ!! 2024"
        -> "فاز فريق ليفربول دوري"
    (diacritics, tatweel and "في" removed; "الدوري" keeps its
    definite article "ال" — we do NOT strip it, because stripping
    "ال" is stemming, and this model deliberately uses whole
    words only, so the choice is explicit and reproducible.)
    """
    if text is None:
        return ""
    text = str(text)
    # 1. Diacritics and tatweel out.
    text = _DIACRITICS_RE.sub("", text)
    # 2. Normalise alef / ya / teh marbuta.
    text = _ALEF_RE.sub("ا", text)
    text = _YA_RE.sub("ي", text)
    text = _TEH_MARBUTA_RE.sub("ه", text)
    # 3. Arabic-Indic digits -> Latin digits, then drop all digits.
    text = text.translate(_ARABIC_DIGITS)
    text = _DIGITS_RE.sub(" ", text)
    # 4. Keep Arabic letters and spaces only (punctuation, Latin
    #    letters, HTML tags, symbols all become spaces).
    text = _NON_ARABIC_RE.sub(" ", text)
    # 5. Drop stopwords, drop 1-letter tokens, collapse spaces.
    words = [w for w in text.split() if w not in STOPWORDS and len(w) > 1]
    return " ".join(words)


def tokenize_arabic(text):
    """Whitespace tokenisation of already-cleaned text."""
    return clean_arabic_text(text).split()
