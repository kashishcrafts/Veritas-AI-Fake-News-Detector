"""Text cleaning shared by training, evaluation and the app.

In the ISOT dataset 99% of the real articles open with a Reuters dateline
("WASHINGTON (Reuters) - ...") and almost none of the fake ones do. A model
trained on the raw text learns to look for that line and nothing else. Every
step of the project now goes through clean(), so the publisher's fingerprints
are gone before the model sees a word.
"""

import re

DATELINE = re.compile(r"^.{0,120}?\((?:reuters|ap|afp)\)\s*[-\u2013\u2014]*\s*", re.S | re.I)
OUTLET = re.compile(r"\b(?:thomson\s+)?reuters\b", re.I)
CREDITS = re.compile(
    r"\b(?:featured image|image|photo|images?)\s+(?:via|by|credit|courtesy of)\b[^.\n]{0,80}"
    r"|\bgetty images\b|\bread more\s*:?|\b21st century wire(?: says)?\b|\(?\bvideo\)?\s*$",
    re.I,
)
LINKS = re.compile(r"https?://\S+|www\.\S+|pic\.twitter\.com/\S+|@\w+", re.I)


def clean(text: str) -> str:
    text = DATELINE.sub("", text or "", count=1)
    for pattern in (LINKS, CREDITS, OUTLET):
        text = pattern.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip().lower()
