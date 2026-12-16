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

## Toplu betimleme ve metrikler (Çağatay)

`notebooks/01_captioning_degerlendirme.ipynb` hazırlık, toplu çıkarım ve ölçümü çağırır.
Önce `00_colab_kurulum.ipynb` kurulumu yapılır. Bu PR birleşmediyse
`cagatay/evren-istemci` dalı kullanılmalıdır. Yerelde eğitim için ayrıca
`pip install -r requirements-baseline.txt` gerekir; Colab'da torch/torchvision hazırdır.

```bash
# Drive'daki ZIP'ten yalnızca dondurulmuş örnekleri yerel önbelleğe çıkar.
# İlk bağlantı denemesinde --limit 5; tam deneyde limit verilmez ve yeni --out kullanılır.
python -m src.captioning.dataset --subset vrs_eval_500 --out outputs/manifests/vrs_eval_500.jsonl
python -m src.captioning.dataset --subset capera_eval_200 --out outputs/manifests/capera_eval_200.jsonl
python -m src.captioning.dataset --subset rsicd_eval_300 --out outputs/manifests/rsicd_eval_300.jsonl

# ZIP önceden açılmışsa: --media-root /content/data/ilgili_medya
# Önce yerel ön kontrol, ardından canlı çıkarım. İstemlere referans betimlemeler eklenmez.
python -m src.captioning.batch --manifest outputs/manifests/vrs_eval_500.jsonl --out outputs/vrs_vlm --dry-run
python -m src.captioning.batch --manifest outputs/manifests/vrs_eval_500.jsonl --out outputs/vrs_vlm
python -m src.captioning.batch --manifest outputs/manifests/vrs_eval_500.jsonl --out outputs/vrs_vlm --resume

# Kare karşılaştırması ayrı deneydir; aynı çıktı dizininde yöntem değiştirilemez.
python -m src.captioning.batch --manifest outputs/manifests/capera_eval_200.jsonl --video-mode frames --out outputs/capera_frames

# Özkan'ın çeviri hattındaki örnek başına çoklu Türkçe referanslar kullanılır.
python -m src.eval.captions --predictions outputs/vrs_vlm/predictions.jsonl --references /content/drive/MyDrive/Bitirme_Projesi/outputs/translations/refs_tr/vrs_eval_500.jsonl --ids data/subsets/vrs_eval_500.txt --out outputs/vrs_vlm/metrics.json
```

Çıkarımda her örnek `records/<kimlik_sha256>.json` içinde şemaya uygun evidence,
medya SHA-256, yöntem ve süreyle saklanır. `experiment.json` manifesti ve ayarların
kopyasını içerir; `predictions.jsonl` doğrudan değerlendirmeye girer.
Her oturumun token/istek kullanımı `session_*.json` dosyasına yazılır.
`--resume` başarıyla bitmiş medyayı tekrar ücretlendirmez; farklı istem/model/medya
fark edildiğinde eski sonuç aynı deneyin tamamlanmış çıktısı sayılmaz.
İptal anında API'nin ücretlendirdiği fakat yerel kaydı tamamlanmamış istek yeniden gönderilebilir.
ZIP eşleştirmesi belirsizse durur; önbellek boyutu ve CRC kontrol edilir.
**CapERA'da train/test aynı dosya adlarını içerir:** `configs/paths.yaml` içindeki
`media_splits` bileşenleriyle bölüm dizini de eşleştirilir; dosya adından bölüm tahmin edilmez.
Arşiviniz farklı bölüm adları içeriyorsa bu ayar güncellenmelidir.
Özgün arşiv dizini HTTP aralık okumasıyla kontrol edildi: 2.864 video
`Videos/Tra` ve `Videos/Test` altında. Video adlarının `.mp4` öncesindeki boşluğu
CapERA JSON kimliğiyle eşleştirirken kaldırılır; özgün üye yolu provenance içinde korunur.

`configs/evaluation.yaml` BLEU-1..4, ROUGE-L, CIDEr, chrF ve BERTScore ayarlarını taşır.
Sonuçlar dondurulmuş kimliklerle eşleştirilir; eksik/boş Türkçe referans, tekrarlanan kimlik
ve eksik tahmin normalde hatadır. `--allow-partial` yalnızca açıkça kısmi ölçüm yapar;
kapsamı ve eksik kimlikleri sonuçta gösterir. Pilotun kısmi puanı tam deney puanı değildir.
BLEU/chrF 0–100, ROUGE-L 0–1, CIDEr kütüphanenin ham ölçeğindedir (100 ile çarpılmaz).
ROUGE-L ve CIDEr Türkçe Unicode karakterleri koruyan tokenizer kullanır; bu protokol
İngilizce COCO PTB tokenizer sonuçlarıyla bire bir aynı değildir. CIDEr IDF'si ölçülen
referans kümesinden hesaplanır; tek örnekli sonuç anlamlı değildir.
BERTScore Türkçe BERT modelini ilk kullanımda indirir; model, katman ve metrik imzası kaydedilir.
Çevirilerin `manual_check.csv` ile insan kontrolü metriklerden ayrı tamamlanmalıdır.

## ResNet18 + Transformer karşılaştırması

`configs/baseline.yaml`: ImageNet ResNet18 özellikleri, uzamsal/zamansal konumlar ve
nedensel Transformer çözücü. Görüntü tek kare, video eşit aralıklı en fazla 8 kare kullanır.
Bu, CapERA makalesinin modelini yeniden üretme iddiası taşımaz; projenin karşılaştırma sistemidir.
Sözlük yalnızca eğitimden kurulur. Doğrulama kaynak TRAIN'in içinden örnek kimliği bazında ayrılır;
VRSBench değerlendirmesi ve RSICD eğitime alınmaz. CapERA eğitim kimlikleri `train/<video_id>`
olarak adlandırılır; test bölümündeki aynı dosya adı farklı videodur.

```bash
# vrs_train_5000 çevirileri hazır: Özkan'ın translations.jsonl dosyasını aşağıdaki yola kopyalayın;
# --dry-run o zaman planned_new_requests: 0 göstermeli. --ids verilmezse 20 bin betimlemenin tamamı çevrilir.
# Önce yalnızca iş miktarı: anahtarsız, ücretli çağrı yapmaz.
python -m src.captioning.translate_training --dataset vrsbench --ids data/subsets/vrs_train_5000.txt --out outputs/train_translations/vrsbench.jsonl --dry-run

# Eğitim referansları eval çevirilerinden ayrıdır. Küçük pilot: --limit 20.
# Büyük çeviri işi hafta içi 09–18 fiyat uyarısıyla durur; açık tercih için --yes-peak.
python -m src.captioning.translate_training --dataset vrsbench --ids data/subsets/vrs_train_5000.txt --out outputs/train_translations/vrsbench.jsonl
python -m src.captioning.training_data --dataset vrsbench --ids data/subsets/vrs_train_5000.txt --translations outputs/train_translations/vrsbench.jsonl --out outputs/train_data/vrsbench

python -m src.captioning.train --train-manifest outputs/train_data/vrsbench/train.jsonl --val-manifest outputs/train_data/vrsbench/validation.jsonl --out outputs/baseline_vrs
# Kesinti sonrası aynı config ve verilerle devam:
python -m src.captioning.train --train-manifest outputs/train_data/vrsbench/train.jsonl --val-manifest outputs/train_data/vrsbench/validation.jsonl --out outputs/baseline_vrs --resume

# VLM ile AYNI değerlendirme manifesti, AYNI referans ve AYNI metrik ayarları.
python -m src.captioning.infer_baseline --manifest outputs/manifests/vrs_eval_500.jsonl --checkpoint outputs/baseline_vrs/best.pt --out outputs/vrs_baseline
python -m src.eval.captions --predictions outputs/vrs_baseline/predictions.jsonl --references /content/drive/MyDrive/Bitirme_Projesi/outputs/translations/refs_tr/vrs_eval_500.jsonl --ids data/subsets/vrs_eval_500.txt --out outputs/vrs_baseline/metrics.json
```

CapERA için aynı eğitim komutlarında veri seti/çıktı adları `capera` yapılır; medya
ZIP'ten yalnızca TRAIN bölümünden hazırlanır. Eğitim/doğrulama çakışması, eksik Türkçe çeviri
ve değişmiş medya/config ile devam engellenir. Son ve en iyi checkpoint, optimizer ve
kayıp geçmişi kaydedilir; en iyi model yalnızca iç doğrulama kaybıyla seçilir.
İlk eğitim ImageNet ağırlığını indirir; checkpoint yüklenirken tekrar indirilmez.
Videolardaki kare süreleri FPS hesabıyla yaklaşık kabul edilir.

Kod için küçük yapay örneklerle bir eğitim epoch'u, checkpoint yükleme/devam, nedensel
maske ve çıkarım sözleşmesi test edilmiştir. **Tam veri eğitimi ve tam alt küme başarım
ölçümü henüz yapılmamıştır.** Yapay test puanları proje başarımı olarak kullanılmaz.
2026-12-15'te ayrıca özgün ERA Test bölümünden `Baseball_004.mp4` ve `Baseball_005.mp4`
CRC kontrolüyle alındı: iki ham video API çağrısı, çoklu referans çevirisi ve beş betimleme
metriğinin tamamı (gerçek Türkçe BERT modeli dahil) çalıştı. `--resume` her iki kaydı yeniden
kullandı ve sıfır ek API isteği yaptı. Bu 2/200 (%1) kapsamlı pilot yalnızca hattı doğrular;
tez başarım sonucu değildir. Medya, çeviriler ve puanlar `outputs/` altında, Git dışındadır.

## Ortak tespit / takip / sayım değerlendirmesi

`src.eval.structured` Eyüp'ün modüllerinden gelen değerlendirmeye hazır çıktıları okur:

- `detection`: referans COCO JSON, tahmin `{image_id, category_id, bbox, score}` alanlı
  COCO sonuç listesi; bbox `[x, y, width, height]`. COCO mAP@.50:.95, AP50 ve AP75.
- `tracking`: her iki JSONL'de `{sequence, frame, objects: [{id, class, bbox}]}`;
  bbox `[x1,y1,x2,y2]`. Boş kareler de yazılır. Sınıf + IoU kapısıyla IDF1 ve MOTA;
  diziler genel sonucu resmi motmetrics birleştirmesiyle hesaplanır.
- `counting`: her iki JSONL'de `{id, counts: {car: 2, bus: 0}}`;
  eksik sınıf sıfırdır, eksik örnek hatadır. Sınıf başına ve genel MAE, toplam sayım MAE.

```bash
python -m src.eval.structured detection --references outputs/gt_coco.json --predictions outputs/detections_coco.json --out outputs/detection_metrics.json
python -m src.eval.structured tracking --references outputs/gt_tracks.jsonl --predictions outputs/tracks.jsonl --out outputs/tracking_metrics.json
python -m src.eval.structured counting --references outputs/gt_counts.jsonl --predictions outputs/counts.jsonl --out outputs/count_metrics.json
```

IoU/sınıflar `configs/structured_evaluation.yaml` içindedir. Bu araçlar ham VisDrone
ignore-region/sınıf/protokol dönüşümünü yapmaz; bu dönüşüm ve gerçek tespit/takip çıktıları
ilgili modüllerden gelmelidir. Bu genel skorlar doğrudan resmî VisDrone leaderboard skoru sayılmaz.

Uygulama kaynakları: [SacreBLEU](https://github.com/mjpost/sacrebleu),
[Google ROUGE](https://github.com/google-research/google-research/tree/master/rouge),
[pycocoevalcap CIDEr](https://github.com/salaniz/pycocoevalcap),
[Türkçe BERTScore](https://github.com/Tiiiger/bert_score),
[PyTorch ResNet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html),
[COCOeval](https://github.com/cocodataset/cocoapi), [motmetrics](https://github.com/cheind/py-motmetrics).
