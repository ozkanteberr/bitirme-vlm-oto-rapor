"""Çeviri hattını gerçek API olmadan sınar."""
import asyncio
import csv
import types

import pytest

from src.common.io import read_jsonl
from src.data.translate import (_clean, build_prompt, glossary_for, postprocess, quality_flags,
                                text_key, translate_all, write_outputs)
from src.evren.client import EvrenClient

CHK = {"min_len_ratio": 0.5, "max_len_ratio": 2.0, "max_english_ratio": 0.3}
CFG = {"prompt": "{glossary}İngilizce: {text}", "temperature": 0, "max_tokens": 50, "checks": CHK}
GLOSS = {"small vehicle": "küçük taşıt", "vehicle": "taşıt", "top-left": "sol üst", "harbor": "liman"}


def test_glossary_longest_first():
    hits = glossary_for("Two small vehicles at the top-left of a harbor.", GLOSS)
    assert hits == {"small vehicle": "küçük taşıt", "top-left": "sol üst", "harbor": "liman"}
    assert glossary_for("a small-vehicle, top left", GLOSS) == {"small vehicle": "küçük taşıt", "top-left": "sol üst"}
    assert "vehicle" not in hits  # 'small vehicle' içinde kaldı
    assert "Terim karşılıkları" in build_prompt(CFG["prompt"], "a harbor", GLOSS)
    assert "Terim" not in build_prompt(CFG["prompt"], "a road", GLOSS)


def test_clean_and_postprocess():
    assert _clean("many planes  are parked .") == "many planes are parked."
    assert postprocess('Çeviri: "Bir liman."') == "Bir liman."


def test_quality_flags():
    en = "There are 3 ships in the harbor."
    assert quality_flags(en, "Limanda 3 gemi var.", CHK) == []
    assert "sayı" in quality_flags(en, "Limanda 4 gemi var.", CHK)
    assert "çevrilmemiş" in quality_flags(en, "There are 3 ships in the harbor.", CHK)
    assert quality_flags(en, "", CHK) == ["boş"]


class FakeClient:
    def __init__(self, fail_on=()):
        self.calls, self.fail_on, self.active, self.peak = 0, set(fail_on), 0, 0

    async def chat(self, model, messages, return_finish=False, **kw):
        self.calls += 1
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.001)
        self.active -= 1
        text = messages[0]["content"].split("İngilizce: ")[-1]
        if text in self.fail_on:
            raise RuntimeError("geçici hata")
        if text == "Cut.":
            return ("TR(yarı", "length")
        return (f"TR({text})", "stop") if return_finish else f"TR({text})"


def test_translate_resume_and_outputs(tmp_path):
    refs = {"rsicd_eval_300": {"a.jpg": ["A harbor.", "A harbor.", "Two ships."], "b.jpg": ["A road."]}}
    unique = ["A harbor.", "Two ships.", "A road."]
    out = tmp_path / "translations.jsonl"

    c1 = FakeClient(fail_on={"A road."})
    asyncio.run(translate_all(unique, c1, "m", CFG, GLOSS, out))
    assert {r["en"] for r in read_jsonl(out)} == {"A harbor.", "Two ships."}

    # ikinci çalıştırma yalnızca eksik olanı çevirir
    done = {r["key"] for r in read_jsonl(out)}
    todo = [e for e in unique if text_key(e) not in done]
    c2 = FakeClient()
    asyncio.run(translate_all(todo, c2, "m", CFG, GLOSS, out))
    assert c2.calls == 1

    stats = write_outputs(refs, tmp_path, {"n": 10, "seed": 42})
    assert stats["rsicd_eval_300"] == {"örnek": 2, "eksik_çeviri": 0}
    row = next(read_jsonl(tmp_path / "refs_tr" / "rsicd_eval_300.jsonl"))
    assert row["refs_tr"] == ["TR(A harbor.)", "TR(A harbor.)", "TR(Two ships.)"]
    with open(tmp_path / "manual_check.csv", encoding="utf-8-sig") as f:
        assert len(list(csv.reader(f, delimiter=";"))) == 1 + 3

    # elle doldurulmuş tablo sonraki çalıştırmada silinmez
    (tmp_path / "manual_check.csv").write_text("dolu", encoding="utf-8")
    write_outputs(refs, tmp_path, {"n": 10, "seed": 42})
    assert (tmp_path / "manual_check.csv").read_text(encoding="utf-8") == "dolu"


def test_truncated_marked_for_retry(tmp_path):
    from src.data.translate import RETRY_FLAGS
    out = tmp_path / "t.jsonl"
    asyncio.run(translate_all(["Cut.", "Fine."], FakeClient(), "m", CFG, GLOSS, out))
    rows = {r["en"]: r for r in read_jsonl(out)}
    assert "kesildi" in rows["Cut."]["flags"] and RETRY_FLAGS & set(rows["Cut."]["flags"])
    assert not RETRY_FLAGS & set(rows["Fine."]["flags"])


def test_client_concurrency_limit():
    class Inner:
        active = peak = 0

        async def create(self, **kw):
            Inner.active += 1
            Inner.peak = max(Inner.peak, Inner.active)
            await asyncio.sleep(0.01)
            Inner.active -= 1
            msg = types.SimpleNamespace(content=" merhaba ")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], usage=None)

    fake = types.SimpleNamespace(chat=types.SimpleNamespace(completions=Inner()))

    async def run():
        c = EvrenClient("x", "y", max_concurrency=8, _client=fake)
        return await asyncio.gather(*(c.chat("m", []) for _ in range(30)))

    assert asyncio.run(run()) == ["merhaba"] * 30
    assert Inner.peak <= 8


def test_client_rejects_too_many():
    with pytest.raises(ValueError):
        EvrenClient("x", "y", max_concurrency=9, _client=object())
