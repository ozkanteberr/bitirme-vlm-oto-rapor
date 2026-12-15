# scripts/

Tek komutluk yardımcılar. Örnek (eklenecek):
- `python -m src.data.make_subsets --config configs/subsets.yaml` → alt kümeleri dondurur
- `python -m src.data.translate --config configs/translation.yaml` → EN→TR çeviri
- `python -m src.captioning.infer --model-info` → EVREN model kartı ve varsa video sınırları
- `python -m src.captioning.infer --image <yol> --dry-run` → anahtarsız medya kontrolü
- `python -m src.captioning.infer --video <yol> --out outputs/deneme/evidence.json` → video betimleme
