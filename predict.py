"""Score one article from the command line: python predict.py "text", or pipe a file in."""

import sys

from veritas.model import load


def main():
    text = " ".join(sys.argv[1:]) or sys.stdin.read()
    if len(text.split()) < 20:
        sys.exit("Give at least 20 words of article text.")
    score = float(load().probability_real([text])[0])
    sure = max(score, 1 - score)
    amount = "over 99%" if sure > 0.99 else f"{sure:.0%}"
    print(f"Reads more like the {'real' if score >= 0.5 else 'fake'} articles it was trained on ({amount} sure).")
    print("This is about writing style. It does not check whether anything is true.")


if __name__ == "__main__":
    main()
