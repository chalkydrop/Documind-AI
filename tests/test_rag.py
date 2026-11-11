import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from rag import split_text
from evaluate import token_f1


def test_split_text_returns_chunks():
    chunks = split_text("alpha beta gamma " * 100, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(chunks)


def test_split_text_empty():
    assert split_text("   ") == []


def test_split_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        split_text("hello", chunk_size=10, overlap=10)


def test_token_f1_perfect_match():
    assert token_f1("The quick fox", "quick fox") == pytest.approx(0.8)


def test_token_f1_no_overlap():
    assert token_f1("apple", "orange") == 0.0
