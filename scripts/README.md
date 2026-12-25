# scripts/

Tek komutluk yardımcılar (girdi/çıktı örnekleri ana README'de):
- `python -m src.data.make_subsets --config configs/subsets.yaml` → alt kümeleri dondurur
- `python -m src.data.translate --config configs/translation.yaml` → EN→TR çeviri
- `python -m src.captioning.infer --model-info` → EVREN model kartı ve varsa video sınırları
- `python -m src.captioning.infer --image <yol> --dry-run` → anahtarsız medya kontrolü
- `python -m src.captioning.infer --video <yol> --out outputs/deneme/evidence.json` → video betimleme
- `python -m src.captioning.dataset --help` → dondurulmuş medyadan manifest
- `python -m src.captioning.batch --help` → toplu EVREN çıkarımı, kontrol ve devam
- `python -m src.captioning.translate_training --help` → yalnızca kaynak TRAIN çevirileri
- `python -m src.captioning.training_data --help` → TRAIN içinden eğitim/doğrulama ayırma
- `python -m src.captioning.train --help` → ResNet + Transformer eğitimi
- `python -m src.captioning.encoder_trial --help` → ResNet-18 / ResNet-50 karşılaştırması
- `python -m src.captioning.hyper_search --help` → ResNet + Transformer ayar araması
- `python -m src.captioning.infer_baseline --help` → checkpoint ile çıkarım
- `python -m src.eval.captions --help` → beş betimleme metriği
- `python -m src.eval.structured --help` → mAP, IDF1, MOTA, MAE
