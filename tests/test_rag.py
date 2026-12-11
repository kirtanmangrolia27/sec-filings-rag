import pytest

from rag.edgar import html_to_text
from rag.qa import contains_truth, correct, parse_answer
from rag.retrieval import BM25, chunk, rrf


def test_chunk_covers_text_with_bounded_size():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(200))
    parts = chunk(text, size=500, overlap=100)
    assert all(len(p) <= 600 for p in parts)
    assert "line 0 " in parts[0] and "line 199 " in parts[-1]


def test_chunk_splits_very_long_lines():
    parts = chunk("a" * 5000, size=1000, overlap=100)
    assert len(parts) >= 5 and all(len(p) <= 1100 for p in parts)


def test_bm25_ranks_matching_doc_first():
    docs = ["total net sales were 478,834", "the weather was nice", "sales of iphone grew"]
    s = BM25(docs).scores("total net sales")
    assert s.argmax() == 0 and s[1] == 0


def test_rrf_rewards_agreement():
    assert rrf([[1, 2, 3], [2, 1, 3]])[:2] in ([1, 2], [2, 1])
    assert rrf([[5, 1], [1, 6]])[0] == 1


def test_parse_answer_units():
    assert parse_answer("ANSWER: 478,834\nSOURCE: [1]") == 478_834e6
    assert parse_answer("ANSWER: $132.2 billion") == pytest.approx(132.2e9)
    assert parse_answer("ANSWER: 1,250 thousand") == 1.25e6
    assert parse_answer("I am not sure") is None


def test_correct_tolerance():
    assert correct(478_800e6, 478_834e6)
    assert not correct(416_161e6, 478_834e6)
    assert not correct(None, 1.0)


def test_contains_truth_millions_and_thousands():
    assert contains_truth("Total net sales | $ | 478,834 | 15 %", 478_834_000_000)
    assert contains_truth("Total assets 12,345,678", 12_345_678_000)
    assert not contains_truth("Total net sales 416,161", 478_834_000_000)


def test_html_to_text_keeps_table_cells_apart():
    t = html_to_text("<table><tr><td>Net sales</td><td>478,834</td></tr></table><p>Next</p>")
    assert "Net sales | 478,834" in t and "Next" in t
