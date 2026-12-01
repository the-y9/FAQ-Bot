"""Behavioural tests for FAQ-Bot. They load the real embedding model (downloaded on first run)."""
from fastapi.testclient import TestClient

from fastapi_wrapper import app
from v2.faq_bot import FAQBot
from v2.faq_data import faq_data

bot = FAQBot()
client = TestClient(app)
FALLBACK = "Sorry, I couldn't find an answer"


def answer(question):
    chat, *_ = bot.get_answer(question)
    return chat["answer"]


def test_exact_questions_return_their_own_answer():
    for faq in faq_data:
        assert answer(faq["q"]) == faq["a"], faq["q"]


def test_paraphrase_matches_intended_faq():
    reset = next(f for f in faq_data if "reset my password" in f["q"])
    assert answer("I forgot my password") == reset["a"]


def test_falls_back_when_no_faq_clears_the_threshold(monkeypatch):
    # How well real out-of-scope questions are refused is measured in eval/evaluate.py;
    # here we only check the fallback branch itself.
    import v2.faq_bot as faq_bot
    monkeypatch.setattr(faq_bot, "THRESHOLD", 1.01)
    assert answer("How do I reset my password?").startswith(FALLBACK)


def test_ask_endpoint_returns_answer_and_score():
    res = client.post("/ask", json={"question": "How do I reset my password?"})
    assert res.status_code == 200
    body = res.json()
    assert "Forgot Password" in body["answer"]
    assert 0.0 <= body["score"] <= 1.0001


def test_ask_endpoint_rejects_bad_payload():
    assert client.post("/ask", json={}).status_code == 422
