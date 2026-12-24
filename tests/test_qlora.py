"""QLoRA hattı, indirme gerektirmeyen küçük rastgele bir Qwen3-VL ile uçtan uca."""
import json

import pytest
import torch
import yaml
from PIL import Image

pytest.importorskip("peft")
transformers = pytest.importorskip("transformers", minversion="4.57")

from src.captioning import qlora, vlm
from src.captioning.dataset import ROOT
from src.captioning.infer_vlm import main as infer
from src.common.config import load_config

TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{% for c in m['content'] %}{% if c['type'] == 'image' %}"
            "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ c['text'] }}{% endif %}{% endfor %}<|im_end|>\n"
            "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    folder = tmp_path_factory.mktemp("model")
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
    tok.train_from_iterator(["Kırmızı alan. Mavi alan."], trainers.BpeTrainer(
        vocab_size=300, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                                    additional_special_tokens=specials[1:])
    token = tokenizer.convert_tokens_to_ids
    config = transformers.Qwen3VLConfig(
        text_config={"vocab_size": len(tokenizer), "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
                     "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 16,
                     "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [4, 2, 2]}},
        vision_config={"depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 32,
                       "num_position_embeddings": 64, "deepstack_visual_indexes": [0]},
        image_token_id=token("<|image_pad|>"), video_token_id=token("<|video_pad|>"),
        vision_start_token_id=token("<|vision_start|>"), vision_end_token_id=token("<|vision_end|>"))
    torch.manual_seed(0)
    transformers.Qwen3VLForConditionalGeneration(config).save_pretrained(folder)
    size = {"shortest_edge": 64 * 64, "longest_edge": 128 * 128}
    common = {"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2, "size": size}
    transformers.Qwen3VLProcessor(transformers.Qwen2VLImageProcessor(**common), tokenizer,
                                  transformers.Qwen3VLVideoProcessor(**common), chat_template=TEMPLATE).save_pretrained(folder)
    return folder


@pytest.fixture
def setup(tiny_model, tmp_path, monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(vlm, "load_prompt", lambda cfg: ("caption_tr_v1", "Betimle."))
    cfg = load_config(ROOT / "configs/qlora.yaml")
    cfg["model"].update(id=str(tiny_model), load_in_4bit=False, min_pixels=4096, max_pixels=16384)
    cfg["lora"].update(dropout=0.1)
    cfg["train"].update(epochs=2, gradient_accumulation=2, learning_rate=0.02, save_every_updates=1)
    cfg["search"].update(learning_rates=[0.02, 0.000001], train_samples=4)
    cfg["generate"]["max_new_tokens"] = 40
    config = tmp_path / "qlora.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    for name, n in (("train", 6), ("validation", 2)):
        rows = []
        for i in range(n):
            path = tmp_path / f"{name}{i}.png"
            Image.new("RGB", (96, 96), "red" if i % 2 else "blue").save(path)
            rows.append({"id": path.name, "dataset": "vrsbench", "media_type": "image", "path": str(path),
                         "source_split": "train", "refs_tr": ["Kırmızı alan." if i % 2 else "Mavi alan."]})
        (data / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return tmp_path, config, data, cfg


def test_loss_covers_only_caption_and_end(setup):
    tmp, _, _, cfg = setup
    processor = transformers.AutoProcessor.from_pretrained(cfg["model"]["id"])
    batch = vlm.training_example(processor, tmp / "train0.png", "Betimle.", "Mavi alan.", cfg)
    kept = batch["labels"][batch["labels"] != -100].tolist()
    assert processor.tokenizer.decode(kept) == "Mavi alan.<|im_end|>"
    assert batch["labels"].shape == batch["input_ids"].shape == batch["attention_mask"].shape
    assert batch["input_ids"][0, -len(kept):].tolist() == kept


def test_train_resume_and_infer(setup, monkeypatch):
    tmp, config, data, _ = setup
    args = ["--data", str(data), "--config", str(config)]
    assert qlora.main(args + ["--out", str(tmp / "full")]) == 0
    history = json.loads((tmp / "full/history.json").read_text())
    assert history[0]["epoch"] == 0 and history[-1]["validation_loss"] < history[0]["validation_loss"]
    assert history[-1]["train_loss"] < history[1]["train_loss"]
    # Kesilen eğitim, kesintisiz olanla aynı sonuca varır.
    original, calls = qlora.save_torch, []
    def interrupted(state, path):
        original(state, path)
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
    monkeypatch.setattr(qlora, "save_torch", interrupted)
    with pytest.raises(KeyboardInterrupt):
        qlora.main(args + ["--out", str(tmp / "cut")])
    monkeypatch.setattr(qlora, "save_torch", original)
    assert qlora.main(args + ["--out", str(tmp / "cut"), "--resume"]) == 0
    resumed = json.loads((tmp / "cut/history.json").read_text())
    assert resumed[-1]["validation_loss"] == pytest.approx(history[-1]["validation_loss"], rel=1e-4)
    with pytest.raises(ValueError, match="değişmiş"):
        qlora.main(args + ["--out", str(tmp / "cut"), "--resume", "--learning-rate", "0.5"])
    # Kaydedilen LoRA yeniden yüklenir; eğitimsiz modelle ayrı deney sayılır.
    out = tmp / "infer"
    code = infer(["--manifest", str(data / "validation.jsonl"), "--config", str(config),
                  "--adapter", str(tmp / "full/best"), "--out", str(out)])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["expected"] == 2 and code == (0 if summary["complete"] else 1)
    # Kesilen yanıt atılmaz: metni puanlanır, kimliği özette ve kaydında işaretlenir.
    records = [json.loads(p.read_text()) for p in (out / "records").glob("*.json")]
    assert sorted(r["id"] for r in records if r["truncated"]) == sorted(summary["truncated"])
    assert not any("kesildi" in f["detail"] for f in summary["failures"])
    with pytest.raises(ValueError, match="değişmiş"):
        infer(["--manifest", str(data / "validation.jsonl"), "--config", str(config), "--out", str(out), "--resume"])


def test_search_selects_by_validation_loss(setup):
    tmp, config, data, _ = setup
    assert qlora.main(["--data", str(data), "--config", str(config), "--out", str(tmp / "s"), "--search"]) == 0
    result = json.loads((tmp / "s/search.json").read_text())
    assert result["selected_learning_rate"] == 0.02 and len(result["runs"]) == 2 and result["train_samples"] == 4


def test_real_target_pattern_excludes_vision():
    import re
    pattern = load_config(ROOT / "configs/qlora.yaml")["lora"]["target_modules"]
    assert re.fullmatch(pattern, "model.language_model.layers.0.self_attn.q_proj")
    assert not re.fullmatch(pattern, "model.visual.blocks.0.attn.proj")
