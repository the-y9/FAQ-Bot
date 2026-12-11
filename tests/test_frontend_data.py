"""The browser bot reads frontend/faq_data.json; the Python bot reads v1/faq_data.py. Keep them identical."""
import json
from pathlib import Path

from v1.faq_data import faq_data


def test_frontend_faq_data_matches_python():
    path = Path(__file__).resolve().parent.parent / "frontend" / "faq_data.json"
    browser = json.loads(path.read_text(encoding="utf-8"))
    # Compare only question/answer: v2.faq_data adds an "embedding" to the same dicts at import time.
    python = [{"q": f["q"], "a": f["a"]} for f in faq_data]
    assert browser == python
