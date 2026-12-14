# Görüntü-Dil Modelleri ile Hava ve Uydu Görüntülerinden Otomatik Rapor Üretimi

KTÜ Bilgisayar Mühendisliği bitirme projesi (SAYZEK ATP, TÜBİTAK 2209-A).
Ekip: Özkan Teber, Çağatay Turunç, Eyüp Canbay · Danışman: Bahar Hatipoğlu Yılmaz

Girdi: uydu/hava görüntüsü veya kısa İHA videosu.
Çıktı: "ne, nerede, ne zaman, kaç" sorularını yanıtlayan yapılandırılmış Türkçe rapor.

```
görüntü / video
   │
   ▼  ALGI KATMANI
   ├─ src/captioning   betimleme (VLM ana model, ResNet18+Transformer karşılaştırma)
   ├─ src/events       olay sınıflandırma (CapERA, 25 sınıf)
   ├─ src/detection    nesne tespiti (YOLO / RT-DETR / CenterNet)
   └─ src/tracking     çoklu nesne takibi (SORT / ByteTrack)
   │
   ▼  src/evidence  →  evidence.json   (tüm modüllerin ortak çıktısı, şema: schemas/)
   │
   ▼  RAPOR KATMANI  src/report
   │    R1: şablonla doldurulan alanlar (sayı, konum, zaman)
   │    R2: VLM'in yalnızca kanıta dayanarak yazdığı açıklama, kanıtsız bilgi → "BELİRSİZ"
   ▼
report.json + Türkçe metin
```

## Klasör yapısı

| Klasör | İçerik | Sorumlu |
|---|---|---|
| `configs/` | Tüm ayarlar (yollar, model adları, alt kümeler). Kodda sabit yol/sayı yazılmaz. | Herkes |
| `schemas/` | `evidence.json` ve `report.json` şemaları — modüller arası sözleşme | Özkan |
| `src/common/` | Ortak araçlar: ayar okuma, gizli anahtar okuma, dosya yolları | Özkan |
| `src/data/` | Veri hazırlama, değerlendirme alt kümelerini dondurma, çeviri | Özkan |
| `src/evren/` | EVREN LLM/VLM API istemcisi | Çağatay |
| `src/captioning/` | Betimleme modelleri ve çıkarım | Çağatay |
| `src/events/` | Olay sınıflandırma | Eyüp |
| `src/detection/` | Tespit, VisDrone → YOLO dönüşümü | Eyüp |
| `src/tracking/` | Takip ve sayım | Eyüp |
| `src/evidence/` | Modül çıktılarını `evidence.json`'da birleştirme | Özkan |
| `src/report/` | Rapor üreteci (R1 + R2) | Özkan |
| `src/eval/` | Metrikler (BLEU, ROUGE-L, CIDEr, chrF, BERTScore, mAP, IDF1, MOTA, MAE) | Çağatay + Özkan |
| `data/subsets/` | Dondurulmuş değerlendirme alt kümelerinin ID listeleri (veri değil, yalnızca liste) | Özkan |
| `notebooks/` | Colab not defterleri — yalnızca `src/` içindeki kodu çağırır | Herkes |
| `scripts/` | Tek komutluk yardımcı betikler | Herkes |
| `tests/` | Basit testler | Herkes |
| `thesis/figures/` | LaTeX şekil kaynakları ve çıktıları | Eyüp |

Veri setleri, model ağırlıkları ve çıktılar **repoya girmez**; Google Drive'da durur (`.gitignore`).

## Hızlı başlangıç (Colab)

`notebooks/00_colab_kurulum.ipynb` dosyasını açıp hücreleri sırayla çalıştırın:
Drive bağlanır, repo klonlanır, paketler kurulur, anahtar Colab Secrets'tan okunur.

Yerelde:

```bash
pip install -r requirements.txt
cp .env.example .env        # içine kendi EVREN anahtarınızı yazın (.env repoya girmez)
python -m pytest -q
```

## Çalışma kuralları

1. **Kod `src/` içinde, not defteri yalnızca çağırır.** Böylece aynı kod Colab'da ve ileride EVREN'in not defteri ortamında değişmeden çalışır.
2. **Her ayar `configs/` içinde.** Komut: `python -m src.<modül>.<betik> --config configs/<dosya>.yaml`
3. **Anahtarlar asla repoya yazılmaz.** Yerelde `.env`, Colab'da Secrets (`EVREN_API_KEY`).
4. **Alt kümeler bir kez dondurulur** (`data/subsets/`, seed = 42) ve sonra değiştirilmez.
5. **Her modül çıktısını `schemas/evidence.schema.json`'a uygun yazar.**
6. `main` dalına doğrudan yazılmaz: her iş kendi dalında (`ozkan/ceviri`, `cagatay/evren-istemci`, `eyup/visdrone-yolo`), birleştirme Pull Request ile.
7. Deney çıktıları `outputs/<tarih>_<deney-adı>/` altına, kullanılan config dosyasının kopyasıyla birlikte kaydedilir.
