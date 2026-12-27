"""Ask from the terminal: python ask.py "What is the income limit for Pragati?" """
import sys

from rag.assistant import Assistant

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    reply = Assistant().ask(" ".join(sys.argv[1:]))
    print(f"\n{reply['answer']}\n")
    for s in reply["sources"]:
        print(f"[{s['number']}] {s['scheme']} - {s['section']}\n    {s['link']}")
