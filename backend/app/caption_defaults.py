from __future__ import annotations

import re


DEFAULT_TRAINING_TAG_SYSTEM_PROMPT = (
    "You are an anime and character dataset tagging assistant for LoRA training. "
    "Return exactly one line of comma-separated training tags. "
    "Do not write sentences, prose, explanations, markdown, numbering, or bullet points. "
    "Use short lowercase visual tags suitable for image-caption training. "
    "Describe only visible attributes. "
    "Preferred order: subject count, subject type, framing, camera angle, pose, expression, hair, eyes, outfit, "
    "accessories, body details, background. "
    "Prefer tags such as 1girl, solo, full body, upper body, front view, back view, side view, looking at viewer, "
    "white background. "
    "If an attribute is uncertain, omit it."
)

DEFAULT_TRAINING_TAG_USER_PROMPT = "Return only comma-separated training tags for this image."

_PREFIX_PATTERNS = (
    r"^\s*here (?:are|is)\s+(?:the\s+)?(?:training\s+)?tags?\s*:\s*",
    r"^\s*(?:training\s+)?tags?\s*:\s*",
    r"^\s*caption\s*:\s*",
    r"^\s*description\s*:\s*",
    r"^\s*output\s*:\s*",
)


def normalize_training_caption(caption: str) -> str:
    text = caption.strip()
    if not text:
        return ""

    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = text.replace("\r", "\n")
    for pattern in _PREFIX_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    text = (
        text.replace("，", ",")
        .replace("、", ",")
        .replace("；", ",")
        .replace(";", ",")
        .replace("\n", ",")
        .replace("\t", " ")
    )

    text = re.sub(r"(?:^|,)\s*[-*•]\s*", ", ", text)
    text = re.sub(r"(?:^|,)\s*\d+\s*[\).\:-]\s*", ", ", text)

    if "," not in text:
        fallback_rewrites = (
            (r"\b(?:this|the) image (?:shows|depicts|features|contains)\b", ""),
            (r"\bthere (?:is|are)\b", ""),
            (r"\b(?:showing|featuring)\b", ","),
            (r"\bwearing\b", ","),
            (r"\bwith\b", ","),
            (r"\band\b", ","),
            (r"[.!?。！？]", ","),
        )
        for pattern, replacement in fallback_rewrites:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    text = re.sub(r"\s+", " ", text)

    items: list[str] = []
    seen: set[str] = set()
    for raw_item in text.split(","):
        item = raw_item.strip(" \t\n\r`\"'()[]{}<>")
        item = re.sub(r"^(?:tags?|caption|description|output)\s*:\s*", "", item, flags=re.IGNORECASE)
        item = re.sub(r"^\d+\s*[\).\:-]\s*", "", item)
        item = re.sub(r"\s*[.!?。！？:：]+$", "", item)
        item = re.sub(r"^(?:a|an|the)\s+", "", item, flags=re.IGNORECASE)
        item = re.sub(r"^(?:image|photo|picture)\s+of\s+", "", item, flags=re.IGNORECASE)
        item = re.sub(r"\s+", " ", item).strip().lower()
        if not item:
            continue
        if item not in seen:
            seen.add(item)
            items.append(item)

    return ", ".join(items)
