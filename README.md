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

## EVREN görüntü / video denemesi (Çağatay)

Ayarlar `configs/captioning.yaml` içinde, ortak bağlantı `src/evren/client.py` üzerinden.
Yerelde `.env` dosyasına kendi `EVREN_API_KEY` değerinizi ekleyin; Colab'da Secrets kullanın.
Kullanım şartları her hesap için EVREN arayüzünde ayrıca onaylanır. Anahtar sohbete veya Git'e yazılmaz.

```bash
# Önce anahtarsız yerel hazırlık kontrolü; API çağırmaz, veri/çıktı yazmaz.
python -m src.captioning.infer --image /content/ornek.png --dry-run
python -m src.captioning.infer --video /content/ornek.mp4 --dry-run

# Kendi anahtarınızla canlı model kartını oku; ek yetenek/sınır alanları korunur.
python -m src.captioning.infer --model-info --out outputs/evren_kontrol/model_info.json

# Tek görüntü veya video betimlemesi; şemaya uygun evidence.json üretir.
python -m src.captioning.infer --image /content/ornek.png --dataset vrsbench --out outputs/evren_goruntu/evidence.json
python -m src.captioning.infer --video /content/ornek.mp4 --dataset capera --out outputs/evren_video/evidence.json

# Ham video_url/base64 (varsayılan yöntem); 2026-12-15'te canlı doğrulandı.
python -m src.captioning.infer --video /content/ornek.mp4 --video-mode native --out outputs/evren_native/evidence.json

# Kare tabanlı karşılaştırma: yaklaşık zaman damgalı en fazla 8 görsel.
python -m src.captioning.infer --video /content/ornek.mp4 --video-mode frames --out outputs/evren_kareler/evidence.json
```

Varsayılan video yöntemi tek ham video gönderir. Model kartından 2026-12-15'te doğrulanan sınırlar:
**16 saniye, 15 MiB (15.728.640 bayt), kare başına 921.600 piksel, istek başına 1 video**.
Süre, boyut ve piksel sınırları gönderim öncesi kontrol edilir. Örneğin 1280×720 tam piksel sınırındadır.
Görüntü, örneklenmiş kareler ve ham MP4/base64 yolları küçük yapay örneklerle canlı test edildi;
bu bağlantı testi veri setindeki betimleme başarısının ölçümü değildir.

`--video-mode frames` tüm videoya yayılmış en fazla 8 kareyi yaklaşık zamanlarıyla görsel olarak gönderir.
Bu, ham video çıkarımı değildir; kullanılan kareler ve yöntem `evidence.run.json` içine kaydedilir.
Zamanlar `kare_indeksi/FPS` hesabıdır; değişken FPS videolarda kesin zaman damgası sayılmaz.
Yanıt boşsa veya token sınırında kesilmişse tamamlanmış sonuç olarak kaydedilmez.
Config kopyaları da çıktı yanında saklanır; mevcut dosyalar ezilmez.

`chat_image`, `chat_video` ve `chat_video_frames` yardımcıları aynı yeniden deneme/eşzamanlılık hattını kullanır.
Ham `video_url` biçimi [vLLM'nin resmî örneğine](https://docs.vllm.ai/en/latest/examples/generate/multimodal/)
dayanır ve EVREN'de canlı doğrulanmıştır. 400/403 gibi yanıtlar sessizce başka bir yönteme dönüştürülmez.
Sağlayıcı sınırları değişebilir; yeni deneylerden önce `--model-info` ile kartı yeniden kontrol edin.
Görüntü bayt sınırı ile karelerin JPEG/boyut ayarları projeye aittir; model kartındaki
`max_images_per_request: 8` kare modunda da geçerlidir.
HTTP 401 anahtarı, 403 hesap/şartlar onayını, bağlantı hatası ağ/DNS erişimini kontrol etmeyi gerektirir.
