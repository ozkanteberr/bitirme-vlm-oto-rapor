"""Tek cümlelik istem kuralı."""
from src.captioning import sentence_trial as st


def test_target_uses_train_ratio():
    assert st.target_words(["a b c d", "a b c d e f"], [("one two three four", "bir iki üç")]) == (3.75, 0.75)


def test_sentence_count():
    assert st.sentences("İnsanlar sahada futbol oynuyor.") == 1
    assert st.sentences("Bir yol var. Araçlar geçiyor.") == 2


def test_rule():
    r = lambda pid, gap, **c: {"prompt_id": pid, "complete": True, "markdown": 0, "multi_sentence": 0,
                              "length_gap": gap, "median_words": 7, **c}
    assert st.choose([r("a", 0.0, multi_sentence=1), r("b", 0.2), r("c", 0.1), r("d", 0.4)]) == "c"
    assert st.choose([r("a", 0.3)]) is None
