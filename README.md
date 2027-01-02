# Görüntü-Dil Modelleri ile Hava ve Uydu Görüntülerinden Otomatik Rapor Üretimi

KTÜ Bilgisayar Mühendisliği bitirme projesi (SAYZEK ATP, TÜBİTAK 2209-A).
Ekip: Özkan Teber, Çağatay Turunç, Eyüp Canbay · Danışman: Bahar Hatipoğlu Yılmaz

Girdi: uydu/hava görüntüsü veya kısa İHA videosu.
Çıktı: "ne, nerede, ne zaman, kaç" sorularını yanıtlayan yapılandırılmış Türkçe rapor.

```
görüntü / video
   │
   ▼  ALGI KATMANI
   ├─ src/captioning   betimleme (VLM ana model, ResNet+Transformer karşılaştırma)
   ├─ src/events       olay sınıflandırma (CapERA, 25 sınıf)
   ├─ src/detection    nesne tespiti (YOLO / RT-DETR / CenterNet)
   └─ src/tracking     çoklu nesne takibi (ByteTrack; BoT-SORT ve SORT karşılaştırma için)
   │
   ▼  src/evidence  →  evidence.json   (tüm modüllerin ortak çıktısı, şema: schemas/)
   │
   ▼  RAPOR KATMANI  src/report
   │    R1: şablonla doldurulan alanlar (sayı, konum, zaman)
   │    R2: VLM'in yalnızca kanıta dayanarak yazdığı açıklama, kanıtsız bilgi → "BELİRSİZ"
   ▼
report.json + Türkçe metin
```

## Betimleme sonuçları: özet

Son güncelleme 2026-12-29. Her satırın ayarı, örnek sayısı ve uyarıları ilgili bölümdedir. Farklı veri setlerinin puanları
birbiriyle karşılaştırılmaz.

| Veri | Model | BLEU-4 | CIDEr | BERTScore-F1 | Ana nesne F1 |
|---|---|---:|---:|---:|---:|
| VRSBench, 500 görüntü | ResNet-18 + Transformer, donmuş | 7,75 | 0,196 | 0,662 | 0,618 |
| | ResNet-18 + Transformer, layer4 | 7,94 | 0,176 | 0,665 | 0,632 |
| | ResNet-50 + Transformer (yeni) | 7,62 | 0,192 | 0,670 | 0,632 |
| | ResNet-50 + hazır Türkçe GPT-2 | 6,99 | 0,161 | 0,660 | 0,532 |
| | Qwen3-VL-4B (eğitimsiz) | 0,98 | 0,028 | 0,559 | 0,643 |
| | **Qwen3-VL-4B (Türkçe ince ayarlı, üç tohum)** | **9,77** | **0,251** | **0,687** | **0,780** |
| | Qwen3-VL-30B (eğitimsiz) | 1,44 | 0,072 | 0,573 | 0,676 |
| RSICD, 300 görüntü | ResNet-18 + Transformer, donmuş | 0,79 | 0,002 | 0,481 | 0,265 |
| | ResNet-18 + Transformer, layer4 | 0,63 | 0,001 | 0,486 | 0,254 |
| | ResNet-50 + Transformer (yeni) | 0,92 | 0,004 | 0,489 | 0,280 |
| | Qwen3-VL-4B (eğitimsiz, üç cümle) | 0,53 | 0,000 | 0,502 | 0,593 |
| | Qwen3-VL-4B (Türkçe ince ayarlı, üç tohum) | 0,86 | 0,005 | 0,511 | 0,511 |
| | Qwen3-VL-30B (eğitimsiz, tek cümle) | 1,55 | 0,103 | 0,589 | 0,523 |
| CapERA, 200 video | ResNet-18 video modeli, sıfırdan (layer4) | 7,82 | 0,363 | 0,641 | 0,463 |
| | ResNet-18 video modeli, VRSBench ağırlıklı (layer4) | 7,89 | 0,357 | 0,639 | 0,433 |
| | ResNet-50 video modeli, sıfırdan (yeni) | 8,01 | 0,391 | 0,639 | 0,461 |
| | Qwen3-VL-30B (eğitimsiz) | 0,90 | 0,213 | 0,585 | 0,718 |

- **BLEU-4, CIDEr ve BERTScore üslubu da ödüllendirir.** Referansların kalıbını öğrenen ResNet, eğitildiği veri setinde bu
  yüzden öndedir. Görüntüde ne olduğuna bakan ana nesne F1'de Qwen3-VL-30B üç veri setinde de ResNet'lerden yüksektir ve
  farkların %95 güven aralıkları sıfırı içermez.
- **Türkçe ince ayar eğitildiği veri setinde kazandırır, başka veri setinde kaybettirir:** 4B'nin ana nesne F1'i VRSBench'te
  0,643'ten 0,780'e çıkar, hiç görmediği RSICD'de 0,593'ten 0,511'e iner. İki farkın da %95 güven aralığı sıfırı içermez.
  VRSBench'te bütün modellerden, üç tohumda da yüksektir.
- **ResNet-50 ve ayar araması ana nesne F1'i artırmadı:** Yeni model (24 ayarlı arama, 5 aday, üç tohumun ortalaması)
  eski ResNet-18'den (`layer4`) üç veri setinde de ayırt edilemiyor. Ayrıntı "Son test" bölümünde.
- **RSICD'de 4B ile 30B karşılaştırılmaz:** farklı uzunlukta metin isteyen istemlerle ölçüldüler.
- **Henüz yok:** insan değerlendirmesi, S1–S5 karşılaştırması.

## Klasör yapısı

| Klasör | İçerik | Sorumlu |
|---|---|---|
| `configs/` | Tüm ayarlar (yollar, model adları, alt kümeler). Kodda sabit yol/sayı yazılmaz. | Herkes |
| `schemas/` | `evidence.json` ve `report.json` şemaları — modüller arası sözleşme | Özkan |
| `src/common/` | Ortak araçlar: ayar okuma, gizli anahtar okuma, dosya yolları | Özkan |
| `src/data/` | Veri hazırlama, değerlendirme alt kümelerini dondurma, çeviri | Özkan |
| `src/evren/` | EVREN LLM/VLM API istemcisi | Çağatay |
| `src/captioning/` | Betimleme modelleri ve çıkarım | Çağatay |
| `src/events/` | Olay sınıflandırma | Çağatay |
| `src/detection/` | Tespit, VisDrone → YOLO dönüşümü | Özkan (uydu görüntüleri: Çağatay) |
| `src/tracking/` | Takip ve sayım | Özkan |
| `src/evidence/` | Modül çıktılarını `evidence.json`'da birleştirme | Özkan |
| `src/report/` | Rapor üreteci (R1 + R2) | Özkan |
| `src/eval/` | Metrikler (BLEU, ROUGE-L, CIDEr, chrF, BERTScore, mAP, IDF1, MOTA, MAE) | Çağatay + Özkan |
| `gorevler/` | Güncel görev listeleri: [Özkan](gorevler/OZKAN.md), [Çağatay](gorevler/CAGATAY.md). Uzun eğitimler üç bilgisayara bölündü; [Eyüp](gorevler/EYUP.md)'ün payı ayrı listede | Özkan |
| `data/subsets/` | Dondurulmuş değerlendirme alt kümelerinin ID listeleri (veri değil, yalnızca liste) | Özkan |
| `notebooks/` | Colab not defterleri — yalnızca `src/` içindeki kodu çağırır | Herkes |
| `scripts/` | Tek komutluk yardımcı betikler | Herkes |
| `tests/` | Basit testler | Herkes |
| `thesis/figures/` | LaTeX şekil kaynakları ve çıktıları | Çağatay |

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
6. `main` dalına doğrudan yazılmaz: her iş kendi dalında (`ozkan/ceviri`, `cagatay/evren-istemci`, `ozkan/yolo-surumleri`), birleştirme Pull Request ile.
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

### Tek komutla rapor

Betimleme, olay, takip ve rapor adımlarını sırayla çalıştırır (`src/pipeline.py`):

```bash
python -m src.pipeline --video v.mp4 --dataset capera --out outputs/ilk_rapor --events-model <classifier.joblib> --weights <best.pt>
```

- Çalışmayan adım raporu durdurmaz: o bilgi BELİRSİZ kalır, nedeni `adimlar.json` içine yazılır.
- Aynı komut yeniden verilince biten adımlar tekrarlanmaz. Kredi harcanmış betimlemenin üzerine yazılmaz.
- `--caption hazir.json` verilirse API çağrılmaz. `--weights` yolunda "centernet" geçiyorsa CenterNet, yoksa YOLO kullanılır.
- Uydu görüntüsünde (`--image ... --dataset vrsbench` ya da `rsicd`) `--weights` gerekmez: hazır DOTA modeli çalışır (E6).

### Tespit modeline göre güven sınırı

Modellerin puanları farklı dağılır; raporun bir nesneyi kesin bildirmesi için gereken puan her model ve sınıf için ayrı ölçülür:

```bash
python -m src.detection.centernet_compare --out <klasör> --models <ad>=<ağırlık>
python -m src.detection.reliability --gt <klasör>/gercek.json --pred <klasör>/tahmin_<ad>.json --model <detector_classes adı>
```

Çıktı `configs/report.yaml` > `detector_min_score` içine yazılır. Yeni bir ağırlık kullanılınca yeniden ölçülmelidir.
Uydu modelinin sınırları `src.detection.satellite_eval` ile ölçüldü (E6).

### Betimlemenin cümle cümle denetimi

Betimlemedeki her cümle raporda ayrı bir iddiadır. Sayısı tespitle çelişen cümle ("beş uçak", tespitte üç) ve ona bağlı
olan sonraki cümle ("Bunlardan biri beyaz") BELİRSİZ yazılır; öteki cümleler raporda kalır. Yalnızca **sayı** çelişkisi
yakalanır: betimlemenin uydurduğu bir nesne, sayısı yazmıyorsa fark edilmez.

**Modelin zayıf olduğu sınıflar (Özkan'ın kararı, 30 Aralık; S4 ve S5 raporlarından önce):** Güven sınırı `null` olan sınıfı model sık
kaçırdığı için onu bulamaması çelişki sayılmaz. "İki köprü" cümlesi raporda kalır, sayısı ayrıca "doğrulanamadı" diye bildirilir. "Araç"
gibi birkaç sınıfı kapsayan sözcüklerde, güvenilir sınıflarda bulunan sayı betimlemede denenden çoksa çelişki sürer. Bedeli:
betimleme bu sınıflarda yanlış bir sayı verirse cümle yine raporda kalır.

### Kamera hareketi

İHA hareket ederken duran nesne de görüntüde yer değiştirir. `src/tracking/camera.py` zemindeki noktalardan kameranın hareketini
ölçer; takip komutu bunu çıkarıp izlere `moved` ve `net_shift` yazar. Rapor yalnızca gerçekten yer değiştireni "geçti" diye
yazar, duranları "yerinde kaldı" diye ayrıca bildirir. Ölçüm güvenilir değilse alanlar yazılmaz ve rapor eski notu korur.
Sınırlar `configs/tracking.yaml` > `motion` içindedir; başlangıç değerleridir, etiketli veriyle ölçülmedi.

### Video ilerledikçe güncellenen rapor

Takibi bir kez çalıştırır, her birkaç saniyede o ana kadar görülen karelerden rapor üretir (`src/report/stream.py`):

```bash
python -m src.report.stream --video v.mp4 --weights <best.pt> --every 2 --out outputs/guncel --base <betimleme ve olay kanıtı>.json
```

`gunluk.md` her bölümde yalnızca yeni bilgiyi yazar; bir nesne bir kez "yeni" diye bildirilir, değişen bilgi "Düzeltme" olarak
geçer. Betimleme ve olay videonun tamamından çıktığı için yalnızca son rapora eklenir.

## Toplu betimleme ve metrikler (Çağatay)

`notebooks/01_captioning_degerlendirme.ipynb` hazırlık, toplu çıkarım ve ölçümü çağırır.
Önce `00_colab_kurulum.ipynb` kurulumu yapılır. Yerelde eğitim için ayrıca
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

## Betimleme sonuçlarını karşılaştırma ve inceleme (Çağatay)

`notebooks/04_simdi_c2_c3_c5.ipynb`: RSICD'de iki ResNet modeli, büyük modelle 5 örneklik deneme ve ilk rapor videosu.

```bash
# Ortak tablo. Aynı veri kümesinde referans, örnek veya metrik ayarı farklıysa durur.
python -m src.eval.compare_captions --run "ResNet donmuş@VRSBench=<...>/metrics.json" --run "Qwen3-VL-30B@VRSBench=<...>/metrics.json" --run "Qwen3-VL-30B@RSICD=<...>/metrics.json" --out <klasör>

# Eski düzeltme önerilerinden hangileri onaylı referans dosyasında hâlâ geçerli? Dosyayı değiştirmez.
python -m src.eval.reference_review --review <review_summary.json> --old <eski_refs.jsonl> --new <vrs_eval_500.jsonl> --out <oneriler.md>

# Uydurma bilgi: 50 görüntü + 25 video, iki ayrı boş tablo; sonra hata türü başına sayı, örnek, uyum ve kappa.
python -m src.eval.hallucination sample --run <vrs_vlm>:50 --run <capera_vlm>:25 --out <klasör>
python -m src.eval.hallucination summarize <klasör>/isaretleme_1.csv <klasör>/isaretleme_2.csv --out <klasör>/ozet

# S1/S2 kanıt dosyaları; S3-S5 üretildikten sonra betimlemenin değişmediği denetlenir.
python -m src.evidence.export_records export --run <görüntü koşusu> <video koşusu> --system S2 --ids data/subsets/gold_40.txt --out <kanit>/S2
python -m src.evidence.export_records check --reference <kanit>/S2 <kanit>/S3 <kanit>/S4 <kanit>/S5
```

Fiyat dilimi (hafta içi 09–18, x2) Colab UTC'de çalışsa da Türkiye saatine göre hesaplanır. 50'den fazla örnekli `batch` bu saatlerde `--yes-peak` verilmeden başlamaz.

## S1–S5 karşılaştırması (Özkan)

Her sürüm bir öncekinin dosyasına `--merge` ile eklenerek üretilir; betimleme S2'den S5'e kadar aynı kalır.

| Sürüm | Nasıl üretilir |
|---|---|
| S3 | S2 + `src.events.predict --merge` (yalnızca video) |
| S4 | Video: S3 + `src.detection.video --merge` (takipsiz). Görüntü: S2 + `src.detection.infer --merge` |
| S5 | S3 + `src.tracking.track --merge`. Görüntüde S4 ile aynıdır |

S4, S5'ten izler silinerek üretilmez: takip kütüphanesi ize bağlanamayan tespitleri sonuçtan çıkarır.

### Referans kümesindeki 5 VisDrone dizisi

Resmî doğrulama bölümünün 7 dizisinden seçildi (30 Aralık 2026). Seçimde yalnızca karelere ve VisDrone'un insan
etiketlerine bakıldı, hiçbir modelin sonucuna bakılmadı. Amaç farklı ışık, kalabalık ve çekim açılarını kapsamaktır.

| Dizi | Sahne | Kare | Süre (sn) | Kare başına nesne | Farklı nesne | Neden |
|---|---|---:|---:|---:|---:|---|
| `uav0000086_00000_v` | Gündüz, basketbol sahası | 464 | 15,5 | 50 | 82 | Trafik dışı tek sahne |
| `uav0000117_02622_v` | Gece, cadde | 349 | 11,6 | 50 | 145 | Tek gece çekimi |
| `uav0000137_00458_v` | Gündüz, büyük kavşak | 233 | 7,8 | 103 | 180 | En kalabalık dizi |
| `uav0000268_05773_v` | Gündüz, sakin yol | 978 | 32,6 | 14 | 52 | En sakin ve en uzun dizi |
| `uav0000305_00000_v` | Kavşak, tam tepeden | 184 | 6,1 | 35 | 69 | Tepeden tek çekim, otobüs olan tek dizi |

Seçilmeyen `uav0000182_00000_v` ve `uav0000339_00001_v`, `137` gibi gündüz ve eğik açılı kavşak çekimleridir. Süreler
saniyede 30 kare varsayımıyla hesaplandı; VisDrone kare hızını vermez.

```bash
python -m src.data.visdrone_videos incele --out <klasör>          # 7 dizinin ölçüleri ve örnek kareleri
python -m src.data.visdrone_videos cevir --ids <dizi> ... --out <Drive>/outputs/gold_visdrone
```

Çevirme kare atlamaz ve boyut küçültmez; her video baştan sona okunup özgün diziyle karşılaştırılır. `305`'in
yüksekliği tek sayı (1071) olduğu için videosunun altına 1 piksellik siyah satır eklenir.

Referans, iki kişinin birbirinden habersiz doldurduğu formlardan kurulur:

```bash
# 1. İki formu karşılaştır: uyum.md (ne kadar anlaşıldığı) ve uzlasma.json yazılır.
python -m src.eval.gold_merge karsilastir <kisi1>.json <kisi2>.json --out ../gold_40_form/uzlasma
# 2. uzlasma.json formda "Yedeği aç" ile açılır, boş kalan yerler birlikte doldurulur, "Yedek al" ile indirilir.
# 3. Bitmiş dosyayı referansa dönüştür, sonra bütün sürümleri aynı örneklerde ölç. Model çağrılmaz.
python -m src.eval.gold_merge tamamla gold_40_uzlaşma.json --out refs.jsonl
python -m src.eval.systems --system S1=<kanit>/S1 --system S2=<kanit>/S2 --system S3=<kanit>/S3 --system S4=<kanit>/S4 --system S5=<kanit>/S5 --gold refs.jsonl --out outputs/sistemler
```

Anlaşılmayan sayı, bölge, saniye ve olay kendiliğinden seçilmez, boş bırakılır. Uyum yalnızca görüşmeden önceki
formlardan hesaplanır.

**Hazır olanlar (29 Aralık 2026):** S1, 35 örnek (20 VRSBench görüntüsü, 15 CapERA videosu), Drive `outputs/kanit/S1/`. Model seçilen
ResNet-50 (tohum 44, 5 aday); 35 metnin hepsi "Son test"teki metinlerle birebir aynıdır. 
S2 de aynı 35 örnekle hazır: `outputs/kanit/S2/`. Görüntüler 500'lük koşudan (`caption_tr_kisa_e_v1`), videolar yeni koşudan
(`caption_tr_rapor_b_v1`, `outputs/s2_kosular/video/`; 15 istek, 39.720 giriş + 1.239 çıkış token) gelir. İki sürüm de
`src.eval.systems` girdi denetiminden geçti. S3–S5 bu betimlemeleri değiştirmeden kullanır; `export_records check` bunu denetler.
Beş VisDrone dizisi (yukarıda) 1 Ocak 2027'de `gold_40.txt` listesine eklendi; liste artık 40 örnektir. Formda G36–G40 olarak
görünürler, eski G01–G35 kodları değişmedi. Bu beş dizinin S1, S2 ve S3 dosyaları henüz üretilmedi.

**S3 (31 Aralık 2026, büyük CLIP'le):** 35 örnek hazır, Drive `outputs/kanit/S3/`. 15 CapERA videosuna olay sonucu eklendi, 20 görüntü
S2'den aynen kopyalandı; `export_records check` geçti, betimlemeler S2 ile birebir aynı. Olay 15 videonun 14'ünde dosya adındaki
sınıfla aynıdır (eski modelde 12). Farklı olan tek video Swimming_008 → olay yok (0,46); güveni 0,50'nin altında olduğu için raporda
BELİRSİZ kalır. 15 video azdır, bu sayı başarı ölçüsü değildir; ölçü 1.391 test videosudur (E12). Bu sonuçlara bakılarak hiçbir ayar
değiştirilmedi. Eski dosyalar `outputs/kanit/S3_eski_clip/` içinde duruyor. Listeyi `src.evidence.batch` işler; yarıda kalırsa biten
örnekleri atlar. S4 ve S5'te de kullanılabilir:

```bash
python -m src.evidence.batch --reference <kanit>/S2 --out <kanit>/S3 --media <ERA klasörü>/Videos/Test \
    --video-cmd "python -m src.events.predict --video {media} --model '<classifier.joblib>' --merge {in} --out {out}"
# S5: girdi S3 ise --input <kanit>/S3; görüntüler de işlenecekse --image-cmd "..."
```

`tablo.md` sonuçları ve sürümler arası farkları, `nesneler.csv` hangi örnekte ne olduğunu verir.
`raporlar/<sürüm>/` klasörleri `src.eval.human_eval hazirla` komutuna doğrudan verilebilir.

## SentencePiece + ResNet18/Transformer: donmuş ve ince ayarlı karşılaştırma

`notebooks/02_baseline_egitim.ipynb` aynı veri ve tokenizer ile iki aşamayı çalıştırır.
`requirements-baseline.txt` SentencePiece'i de kurar. Varsayılan VRSBench örneklemi
`data/subsets/vrs_train_5000.txt`; çeviriler Drive'da
`Bitirme_Projesi/outputs/train_translations/vrsbench.jsonl` içindedir.

İlk kontrol **planned_new_requests: 0** olmalıdır. Sıfır değilse süreç kod 2 ile
hiçbir eğitim veya yeni çeviri isteği başlatmadan durur. `run_baseline` bu kontrolü
her çalıştırmada tekrar yapar; çeviri dosyasına yazmaz.

```bash
python -m src.captioning.translate_training --dataset vrsbench --ids data/subsets/vrs_train_5000.txt --out /content/drive/MyDrive/Bitirme_Projesi/outputs/train_translations/vrsbench.jsonl --dry-run --require-complete

# Tek komut: sıfır istek kontrolü, tokenizer, medya, iki aşama, karşılaştırma.
python -m src.captioning.run_baseline --ids data/subsets/vrs_train_5000.txt --translations /content/drive/MyDrive/Bitirme_Projesi/outputs/train_translations/vrsbench.jsonl --out /content/drive/MyDrive/Bitirme_Projesi/outputs/baseline_vrs_sentencepiece_20261216
```

SentencePiece unigram modeli yalnızca eğitim için ayrılan **4.500 görüntünün 4.501
Türkçe açıklamasında** öğrenilir. Doğrulama için ayrılan 500 örnek ve dondurulmuş
test kümeleri tokenizer eğitimine girmez. PAD/BOS/EOS/UNK kimlikleri 0/1/2/3'tür;
model dosyası ve SHA-256 özeti checkpoint içinde de taşınır. Yeni eğitimde eski
tam kelime Vocabulary kullanılmaz; eski checkpoint'ler çıkarımda okunabilir.

2026-12-16'da doğrulanan Drive çeviri dosyasında 5.001 benzersiz İngilizce metnin
çevirisi hazırdı (`planned_new_requests=0`). 8.000 parçalık üst sınırla TRAIN'den öğrenilen **4.071 parçalı**
SentencePiece ile BOS/EOS dahil uzunluklar: ortanca 56, p95 92, p99 109, maksimum 156.
96 token 143/4.501 açıklamayı (%3,18) keser; **160 token eğitimde hiçbir açıklamayı
kesmez**. Sınır TRAIN metinlerinden seçildi. Doğrulama uzunlukları ayrıca raporlanır;
eğitim açıklamalarındaki kesilme payı izin verilen sınırı aşarsa eğitim başlamaz.

`configs/baseline.yaml` iki aşamayı tanımlar:

| Aşama | Açık encoder bloğu | Decoder LR | Encoder LR | Üst epoch sınırı |
|---|---|---|---|---|
| frozen | yok | 3e-4 | yok | 20 |
| finetune | yalnızca layer4 | 3e-5 | 3e-6 | 10 |

İlk aşamanın tamamlanmış **best.pt** modeli ikinci aşamayı başlatır. ResNet'in önceki
blokları ve BatchNorm istatistikleri sabit kalır. Aynı SentencePiece, model mimarisi,
veri bölünmesi ve 160 token sınırı korunur. Doğrulama kaybıyla erken durdurma yapılır.

Çıktı dizini:

```text
tokenizer/              SentencePiece modeli, kaynak kimlikleri/özetleri, lengths.json
data/                   train.jsonl, validation.jsonl, provenance.json
frozen/                 best.pt, last.pt, history.json, training_summary.json
layer4_finetune/         best.pt, last.pt, history.json, training_summary.json
comparison.csv/json     iki aşamanın doğrulama token kaybı ve perplexity değerleri
```

Kesinti sonrası aynı komut son checkpoint'ten devam eder. Yerel medya önbelleği
kaybolduysa yeniden hazırlanır; mevcut manifest aynıysa korunur. Değişmiş çeviri,
medya, config veya tokenizer ile mevcut deney sürdürülmez. İkinci aşama ilk aşamanın
dosyalarını değiştirmez. `--prepare-only` medyayı/tokenizer'ı hazırlar; `--dry-run`
yalnızca çeviri şartını kontrol eder.
SHA-256 özeti aynı olan ZIP, Colab yerel diski ile Drive arasında taşınabilir;
bu durumda mevcut manifest ve kaynak kayıtları yeniden yazılmaz.

Aşamaları ayrı çağırmak için:

```bash
python -m src.captioning.train --train-manifest <deney>/data/train.jsonl --val-manifest <deney>/data/validation.jsonl --tokenizer-dir <deney>/tokenizer --stage frozen --out <deney>/frozen
python -m src.captioning.train --train-manifest <deney>/data/train.jsonl --val-manifest <deney>/data/validation.jsonl --stage finetune --init-checkpoint <deney>/frozen/best.pt --out <deney>/layer4_finetune
python -m src.captioning.compare_baselines --frozen <deney>/frozen --finetune <deney>/layer4_finetune --out <deney>
```

2026-12-16 Tesla T4 koşusu (`736ba11`, PyTorch 2.14.1+cu130, SentencePiece 0.2.3):

| Aşama | Tamamlanan epoch | Seçilen epoch | Doğrulama token kaybı | Perplexity |
|---|---:|---:|---:|---:|
| frozen | 12 | 8 | 2,893153 | 18,050139 |
| finetune | 4 | 1 | 2,870861 | 17,652209 |

Her iki aşama erken durdurmayla tamamlandı. Checkpoint karşılaştırması yalnızca
layer4'te 15 encoder tensörünün değiştiğini; önceki bloklar ve BatchNorm çalışma
istatistiklerinin korunduğunu doğruladı. Her model, eğitim içi doğrulamadan aynı
üç görüntüde açıklama üretti (3/3 başarılı). Bu bir çıkarım kontrolüdür.
[Drive deney klasörü](https://drive.google.com/drive/folders/1Gek9mRCSRtS1-QkHkh6-fx-WkLT37eE_)
iki modeli, karşılaştırma CSV/JSON'unu, öğrenme eğrilerini ve `verification.json` kaydını içerir.

2026-12-16'da iki checkpoint, VRSBench'in resmi evaluation/val bölümünden dondurulan
**aynı 500 görüntüde** değerlendirildi (`vrs_eval_500`, her model 500/500 başarılı).
Bu görüntüler eğitim ve eğitim içi doğrulama örneklerinden ayrıdır. Checkpoint'ler
değerlendirme puanlarına göre değiştirilmedi; aynı greedy üretim ve 160 token sınırı
kullanıldı. Referanslar ve `configs/evaluation.yaml` iki model için aynıdır.

Puanlar 2026-12-24'te **son ortak referansla** yeniden hesaplandı; modeller yeniden çalıştırılmadı,
eldeki `predictions.jsonl` dosyaları kullanıldı. Referans:
`outputs/translations/refs_tr/vrs_eval_500.jsonl` (SHA-256 `f05b5632fe8e…`). Önceki sürümden (`1c06d8074504…`)
14/500 metin farklıdır; puanlar en çok 0,02 değişti. Çıktılar: Drive `outputs/vrs_eval_500_son_referans/`.

| Metrik | frozen | layer4_finetune |
|---|---:|---:|
| BLEU-4 (0–100) | 7,751483 | 7,942834 |
| ROUGE-L | 0,270053 | 0,268531 |
| CIDEr (ham) | 0,196020 | 0,176151 |
| chrF (0–100) | 38,129760 | 38,508505 |
| BERTScore-F1 | 0,662155 | 0,665428 |

İnce ayar BLEU-4, chrF ve BERTScore'u artırırken ROUGE-L ve CIDEr'ı düşürdü; her metrikte iyileşme elde edilmedi ve
farklar küçük. CIDEr pycocoevalcap ham ölçeğindedir (100 ile çarpılmadı). BERTScore Türkçe BERT'in 9.
katmanından, IDF ve baseline rescaling kapalı olarak hesaplanır.

Referanslar `gemma-4-31b` ile yapılan otomatik çevirinin düzeltilmiş sürümüdür: ön kontrolü yapay zekâ yaptı,
Özkan onayladı. İlk puanlamada kullanılan denetlenmemiş sürümden 144/500 metin farklıydı (sonraki 14 düzeltmeden önce). Aynı kod eski
referansla önceki puanları (BERTScore'da denenmedi) birebir yeniden üretti; değişim yalnızca referanstan gelir. Bu çeviriler eğitime eklenmedi.

Referansların 424'ünde "GoogleEarth" geçer ve bu, görüntüden bilinemez. Eğitim metinlerinde de bulunduğu için
iki ResNet modeli bu ifadeyi 500 çıktının 440 ve 441'inde üretir. Eğitilmemiş modellerden bu beklenmez;
karşılaştırmada bu fark belirtilmelidir.

İlk 100 örneğin Codex ile yapılan AI incelemesindeki 15 öneri ve 1 kaynak belirsizliği yeni dosyayla
karşılaştırıldı: 4'ü giderilmiş, 12'si hâlâ geçerliydi. Özkan bu 12'yi ve taramada çıkan 2 cümleyi son sürümde düzeltti.
[Kontrol tablosu](https://drive.google.com/file/d/1E2KtsdMVWof6H0ZqGmHhnYG5EZl42Tzk/view) ·
[inceleme kaydı](https://drive.google.com/file/d/1B4IRqg2im8cdtUh2RDGsfloVOxZ-0gan/view).

Aşağıdaki klasördeki puanlar **ilk (denetlenmemiş) referansla** hesaplanan sürümdür.
[500 görüntülük değerlendirme klasörü](https://drive.google.com/drive/folders/1wnSoduObJG0yfY84yMwzvtAUWBLKLM_d)
tahminleri, referansları, tüm BLEU-1..4/ROUGE-L/CIDEr/chrF/BERTScore-P/R/F1 puanlarını,
metrik imzalarını, kaynak özetlerini, `metrics_comparison.csv/json` ve PNG/SVG grafiğini içerir.
`comparison.csv` yalnızca eğitim içi doğrulama kaybıdır; değerlendirme metrikleri
`test_vrs_eval_500_20261216/metrics_comparison.csv` dosyasındadır.
VRSBench değerlendirme ve RSICD test görüntüleri eğitime alınmaz.
Medya, çeviriler, tokenizer ve ağırlıklar Git dışındaki çıktı dizininde kalır.

### ResNet-50 denemesi

Soru: Görüntüyü okuyan bölüm ResNet-18 yerine daha derin ResNet-50 olursa betimleme iyileşir mi?
ResNet-18 sonuçları silinmez, ResNet-50 yanına eklenir.

- **Tek fark:** `configs/baseline_resnet50.yaml`, `configs/baseline.yaml` ile kodlayıcı dışında aynıdır. İkisi de
  ImageNet V1 ağırlığıyla başlar. Eğitim ve doğrulama örnekleri ile parçalayıcı eski deneydekidir (4.500 / 500 görüntü).
- **Tekrar:** İki kodlayıcı da aynı koşullarda üçer tohumla (42, 43, 44) eğitilir, yalnızca ilk aşama (ResNet sabit).
- **Seçme kuralı (sonuçlardan önce yazıldı):** ResNet-50, ortalama doğrulama kaybı daha düşükse ve fark tohumlar
  arasındaki en büyük oynamadan fazlaysa seçilir. Aksi hâlde ResNet-18 kalır. Test kümelerine bakılmaz.
- **Sınır:** Öğrenme hızı ve diğer ayarlar ikisinde de aynıdır; ResNet-50'nin en iyi ayarı farklı olabilir. Ayar araması
  aşağıda, iki kodlayıcı için ayrı ayrı yapılır.

**Sonuç (25 Aralık 2026, Colab T4, 500 doğrulama görüntüsü, düşük olan iyi):**

| Kodlayıcı | Tohum 42 | Tohum 43 | Tohum 44 | Ortalama | Tohum oynaması |
|---|---:|---:|---:|---:|---:|
| ResNet-18 | 2,896 | 2,891 | 2,898 | 2,895 | 0,007 |
| ResNet-50 | 2,880 | 2,882 | 2,899 | 2,887 | 0,019 |

ResNet-50 ortalamada 0,008 daha iyi, ama fark kendi tohumları arasındaki oynamadan (0,019) küçük. **Kurala göre bu
ayarlarla ResNet-18 kalır.** Altı eğitimde de en iyi tur 8, sonra ezber başlıyor. ResNet-18'in tohum 42 sonucu eski
deneyle (2,893) tutarlı. Bu, ResNet-50'nin işe yaramadığını değil, bu ayarlarla üstünlüğünün gösterilemediğini söyler.
Kesin seçim aşağıdaki aramayla yapıldı: iki kodlayıcı kendi en iyi ayarıyla yarışınca **ResNet-50 seçildi**.

`notebooks/06_resnet50_deneme.ipynb` ya da:

```bash
python -m src.captioning.encoder_trial --data <eski deney>/data --tokenizer-dir <eski deney>/tokenizer --feature-cache /content/ozellik --out <yeni klasör>
```

`--feature-cache` sabit ResNet'in özelliklerini bir kez hesaplayıp yerel diskte saklar. Sonuç görüntüden eğitimle
aynıdır (testi var), ama ekran kartı gerekmez. İkinci aşamada (`layer4` açık) kullanılamaz.

### Ayar araması

`src/captioning/hyper_search.py`, yalnızca eğitim verisinden ayrılan 500 doğrulama görüntüsündeki kayba bakar.

| Ayar | Bugünkü | Denenen | Neden |
|---|---|---|---|
| Öğrenme hızı | 0,0003 | 0,0001 / 0,0003 / 0,001 | Literatürde 0,0001 [2, 3] ve 0,0003 [4]; 0,001 üst sınırı görmek için |
| Dropout | 0,1 | 0,1 / 0,3 / 0,5 | Modelimiz 8. turda ezbere geçiyor; [2] 0,5 kullanıyor |
| Katman sayısı | 3 | 2 / 3 / 4 | [4] 2, 3 ve 4 katmanı denemiş |
| Model genişliği | 256 | 256 / 512 | [2] 256; daha genişi 4.500 örnekte ezberleyebilir |
| Yığın boyutu | 16 | 16 / 64 | [2, 3] 64 |
| Etiket yumuşatma | 0 | 0 / 0,1 | Tek doğru sözcüğe aşırı güveni azaltır |
| Hız planı | sabit | sabit / ısınma + doğrusal azalma | [3] ilk %10'da ısınma kullanıyor |

1. **Tarama:** 432 olası birleşimden sabit tohumla seçilen 24 ayar, iki kodlayıcıda da denenir. İlki bugünkü ayardır.
2. **Doğrulama:** Her kodlayıcının en iyi üç ayarı ve bugünkü ayar, taramada kullanılmamış üç tohumla yeniden eğitilir.
   Taramada şansla öne çıkan ayar böyle elenir.
3. **Seçim:** Yeni tohumların ortalama doğrulama kaybı en düşük olan ayar. Kodlayıcı kararı yukarıdaki kuralladır.

Üst sınır 40 turdur (eskiden 20), erken durdurma aynıdır (4 tur). Test kümelerine bakılmaz.

**Sonuç (27 Aralık 2026, Colab T4, 72 eğitim, 500 doğrulama görüntüsü, düşük olan iyi): ResNet-50, ayar 9.**
Üç yeni tohumla doğrulanan ayarlar:

| Kodlayıcı | Ayar | Tohum 43 | Tohum 44 | Tohum 45 | Ortalama |
|---|---|---:|---:|---:|---:|
| ResNet-18 | **9 (seçilen)** | 2,791 | 2,798 | 2,789 | **2,793** |
| ResNet-18 | 23 | 2,812 | 2,817 | 2,814 | 2,814 |
| ResNet-18 | 4 | 2,830 | 2,829 | 2,827 | 2,829 |
| ResNet-18 | 0 (eski ayar) | 2,889 | 2,899 | 2,907 | 2,898 |
| ResNet-50 | **9 (seçilen)** | 2,773 | 2,768 | 2,772 | **2,771** |
| ResNet-50 | 6 | 2,801 | 2,793 | 2,793 | 2,796 |
| ResNet-50 | 23 | 2,808 | 2,816 | 2,804 | 2,809 |
| ResNet-50 | 0 (eski ayar) | 2,880 | 2,900 | 2,879 | 2,886 |

| Ayar no | Hız | Dropout | Katman | Genişlik | Yığın | Yumuşatma | Hız planı |
|---|---:|---:|---:|---:|---:|---:|---|
| 0 | 0,0003 | 0,1 | 3 | 256 | 16 | 0 | sabit |
| 4 | 0,0003 | 0,5 | 3 | 256 | 16 | 0,1 | ısınma + azalma |
| 6 | 0,0001 | 0,3 | 3 | 512 | 16 | 0,1 | sabit |
| **9** | 0,0003 | 0,3 | 3 | 512 | 16 | 0,1 | ısınma + azalma |
| 23 | 0,001 | 0,3 | 2 | 256 | 16 | 0,1 | sabit |

- **Kodlayıcı kararı:** İki model de ayar 9'dayken ResNet-50'nin kazancı 0,021, tohumlar arasındaki en büyük oynama 0,010.
  Kurala göre ResNet-50 seçildi. Taramadaki 24 ayarın 21'inde de ResNet-50 daha iyi.
- **Neden bu ayar:** Yeni tohumlarda ortalaması en düşük olduğu için. Eski ayara göre kayıp ResNet-18'de 0,106, ResNet-50'de
  0,115 düştü.
- **Taramadaki eğilim:** ResNet-50'de ortalama kayıp dropout 0,1 / 0,3 / 0,5 için 2,888 / 2,825 / 2,911; etiket yumuşatma
  0 / 0,1 için 2,885 / 2,847; yığın 16 / 64 için 2,855 / 2,919. Ezberi azaltan orta düzey dropout ve yumuşatma işe yarıyor
  görünüyor. Ayarlar birlikte değiştiği için bu, her ayarın tek başına etkisi değildir (öğrenemeyen ayar 2 ve 20 hariç).
- **Öğrenemeyenler:** Ayar 20 iki kodlayıcıda, ayar 2 yalnızca ResNet-50'de öğrenemedi. İkisinde de hız 0,001, 4 katman ve
  genişlik 256.
- **Sınırlar:** Bu değerler doğrulama kaybıdır, test puanı değildir. 432 birleşimin 24'ü denendi. Seçilen genişlik (512) ve
  yığın (16) denenen aralığın ucundadır. Dropout 0,5 kullanan bazı ayarlar 40 tur sınırında hâlâ iyileşiyordu.

Yukarıdaki test tablolarındaki ResNet-18 puanları eski ayarla alınmıştır; seçilen modelin test puanı "Son test" bölümündedir.

### Son ResNet bölümünü eğitme: `layer4`

İlk aşamada ResNet sabitti. `src/captioning/layer4_trial.py`, seçilen modelin (ResNet-50, ayar 9) son bölümünü de küçük
bir hızla eğitir. Eski üç eğitimde bu aşamanın en iyi turu hep ilk turdu, yani model hemen ezbere kaydı. Bu yüzden bugünkü
hızın yanında, her seferinde tek hızı değiştiren iki seçenek daha denenir:

| Ad | ResNet hızı | Metin bölümünün hızı | Neden |
|---|---:|---:|---|
| `bugunku` | 0,000003 | 0,00003 | Eski deneyin ayarı |
| `yavas_metin` | 0,000003 | 0,00001 | Metin bölümü daha yavaş ezberlesin |
| `hizli_resnet` | 0,00001 | 0,00003 | ResNet görüntülerimize daha çok uyum sağlasın |

- **Tekrar:** Her hız, aramanın üç tohumunun (43, 44, 45) ağırlığından başlar; toplam 9 eğitim, en çok 10 tur, 3 tur sabır.
- **Seçme kuralı (sonuçlardan önce yazıldı):** Ortalama doğrulama kaybı en düşük hız alınır. İlk aşamaya göre kazancı,
  ikisinin tohumlar arasındaki en büyük oynamasından fazlaysa `layer4` aşaması kullanılır. Değilse ResNet sabit kalır.
  Test kümelerine bakılmaz.

`notebooks/06_resnet50_deneme.ipynb` 4. bölüm (ekran kartı gerekir) ya da:

```bash
python -m src.captioning.layer4_trial --data <eski deney>/data --search <arama klasörü> --work /content/layer4 --out <yeni klasör>
```

**Sonuç (27 Aralık 2026, Colab T4, 9 eğitim, 51 dakika, 500 doğrulama görüntüsü, düşük olan iyi): `layer4` aşaması seçildi.**

| Aşama | Tohum 43 | Tohum 44 | Tohum 45 | Ortalama | En iyi turlar |
|---|---:|---:|---:|---:|---|
| İlk aşama (ResNet sabit) | 2,7731 | 2,7682 | 2,7725 | 2,7712 | – |
| **`bugunku` (seçilen)** | 2,7422 | 2,7387 | 2,7474 | **2,7428** | 2, 1, 1 |
| `yavas_metin` | 2,7424 | 2,7396 | 2,7469 | 2,7429 | 3, 2, 2 |
| `hizli_resnet` | 2,7434 | 2,7401 | 2,7475 | 2,7437 | 1, 1, 1 |

- **Karar:** Kazanç 0,0285, tohumlar arasındaki en büyük oynama 0,0087. Üç tohumda da iyileşme var.
- **Hızlar pratikte eşit:** Aralarındaki en büyük fark 0,0009. `bugunku` kural gereği seçildi, "en iyi hız" olduğu söylenemez.
- **Ezber yine erken:** En iyi sonuç ilk üç turda geliyor, sonra doğrulama kaybı yükseliyor.
- **Sınır:** Bu aşamada metin bölümü de eğitilmeye devam eder. Kazancın ne kadarının ResNet'ten geldiği bu tablodan
  anlaşılmaz; aşağıdaki karşılaştırma bunun için eklendi. Değerler doğrulama kaybıdır, test puanı değildir.

### ResNet'in ne kadarı eğitilsin?

`src/captioning/blocks_trial.py`, seçilen hızı ve aynı üç başlangıç ağırlığını kullanır; yalnızca açılan ResNet bölümü değişir.

| Ad | İkinci aşamada eğitilen | Neden |
|---|---|---|
| `sabit` | Yalnızca metin bölümü | `layer4` kazancının kaynağını ayırmak |
| `layer4` | Metin + `layer4` | Yukarıdaki sonuç, yeniden eğitilmez |
| `layer3_layer4` | Metin + `layer3` + `layer4` | Daha çok bölüm açmak yarar sağlıyor mu |

Kurallar sonuçlardan önce yazıldı; test kümelerine bakılmaz:

1. `layer3_layer4`, ortalama doğrulama kaybı `layer4`'ten düşükse ve fark ikisinin tohumlar arasındaki en büyük
   oynamasından fazlaysa seçilir. Değilse `layer4` kalır.
2. `sabit` yalnızca açıklama içindir, seçimi değiştirmez. `layer4` ona göre aynı ölçüyle daha iyiyse ResNet'i eğitmenin
   katkısı gösterilmiştir. Değilse katkı gösterilememiştir.

`notebooks/06_resnet50_deneme.ipynb` 5. bölüm (6 eğitim, ekran kartı gerekir) ya da:

```bash
python -m src.captioning.blocks_trial --data <eski deney>/data --search <arama klasörü> --layer4 <layer4 klasörü> --work /content/bolumler --out <yeni klasör>
```

**Sonuç (27 Aralık 2026, Colab T4, 6 eğitim, 35 dakika, 500 doğrulama görüntüsü, düşük olan iyi): ResNet'i eğitmenin
katkısı gösterilemedi.**

| İkinci aşamada eğitilen | Tohum 43 | Tohum 44 | Tohum 45 | Ortalama | En iyi turlar |
|---|---:|---:|---:|---:|---|
| İkinci aşama yok | 2,7731 | 2,7682 | 2,7725 | 2,7712 | – |
| Yalnızca metin bölümü (`sabit`) | 2,7384 | 2,7350 | 2,7441 | **2,7392** | 2, 1, 2 |
| Metin + `layer4` | 2,7422 | 2,7387 | 2,7474 | 2,7428 | 2, 1, 1 |
| Metin + `layer3` + `layer4` | 2,7419 | 2,7386 | 2,7472 | 2,7425 | 2, 1, 1 |

- **`layer3`'ü açmak bir şey katmadı:** Kazancı 0,0002, tohumlar arasındaki en büyük oynama 0,0087. Kurala göre `layer4` kaldı.
- **İkinci aşamanın kazancı metin bölümünden geliyor:** ResNet sabitken kayıp üç tohumda da `layer4`'ten 0,003–0,004 daha
  düşük. Ortalama fark (0,0036) oynamadan (0,0092) küçük olduğu için sabit ResNet'in kesin daha iyi olduğu söylenemez.
- **Olası neden ezber:** ResNet de eğitilince eğitim kaybı daha hızlı düşüyor, doğrulama kaybı ise daha yüksek kalıyor.
  4.500 görüntü bunun için az olabilir; bu ayrıca denenmedi.
- **Sınır:** Değerler doğrulama kaybıdır, test puanı değildir. Kayıp farkı küçük olduğu için iki model de sonraki adıma taşındı.

### Kaç aday cümle, hangi model?

Model şimdiye kadar her adımda en olası parçayı seçerek tek cümle yazdı. Aday aramasında birkaç cümle birlikte izlenir ve
sonunda en olası olan alınır. `src/captioning/decode_trial.py`, `sabit` ve `layer4` modellerine 500 doğrulama görüntüsünü 1, 3
ve 5 adayla anlattırır (iki model, üç tohum, 18 deneme, eğitim yok).

Ölçü ana nesne F1'dir: metin, referansta geçen nesne ve yer türlerini anıyor mu? Üç tohumun sayımları görüntü başına toplanır.
Farkın %95 güven aralığı, aynı görüntüler iki seçenek için birlikte yeniden örneklenerek bulunur. Kurallar sonuçlardan
önce yazıldı; test kümelerine bakılmaz:

1. **Aday sayısı, her model için ayrı:** 3 veya 5 aday, tek adaya göre farkının güven aralığı tümüyle sıfırın üstündeyse
   geçerlidir. Geçerliler içinde F1'i en yüksek olan alınır; geçerli yoksa tek aday kalır.
2. **Model, her biri kendi aday sayısıyla:** `layer4` − `sabit` farkının güven aralığı tümüyle sıfırın üstündeyse `layer4`
   seçilir. Değilse `sabit` seçilir; çünkü daha sadedir ve doğrulama kaybı üç tohumda da daha düşüktür. Bu, bir önceki
   adımın "değilse `layer4` kalır" kuralının yerini alır; `sabit` sonucu görüldükten sonra, cümleler üretilmeden önce yazıldı.
3. **Yarıda kesilen veya boş kalan yanıt** boş metin sayılır; o görüntüdeki nesneler atlanmış olur.

BLEU-4, CIDEr, chrF ve ROUGE-L yalnızca bilgi için verilir, seçimi değiştirmez. Ana nesne listesi kural tabanlıdır; renk, sayı
ve konum hatalarını ölçmez.

`notebooks/06_resnet50_deneme.ipynb` 6. bölüm (ekran kartı gerekir) ya da:

```bash
python -m src.captioning.decode_trial --data <eski deney>/data --layer4 <layer4 klasörü> --blocks <bölümler klasörü> --work /content/cumle --out <yeni klasör>
```

**Sonuç (27 Aralık 2026, Colab T4, 18 deneme, yaklaşık 40 dakika, 500 doğrulama görüntüsü, yüksek olan iyi): sabit
ResNet-50, 5 aday.** Değerler üç tohumun ortalamasıdır; yarıda kesilen yanıt yok.

| Model | Aday | Ana nesne F1 (tohum 43 / 44 / 45) | F1 ortalama | BLEU-4 | CIDEr | chrF | ROUGE-L | Sözcük | Farklı metin |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `sabit` | 1 | 0,642 / 0,635 / 0,653 | 0,643 | 7,50 | 0,175 | 37,27 | 0,270 | 27,4 | 490 |
| `sabit` | 3 | 0,646 / 0,651 / 0,663 | 0,653 | 7,21 | 0,165 | 36,56 | 0,272 | 25,4 | 474 |
| **`sabit`** | **5** | 0,660 / 0,666 / 0,660 | **0,662** | 7,13 | 0,159 | 36,25 | 0,270 | 25,0 | 459 |
| `layer4` | 1 | 0,636 / 0,642 / 0,668 | 0,648 | 7,52 | 0,169 | 37,30 | 0,268 | 27,6 | 490 |
| `layer4` | 3 | 0,654 / 0,656 / 0,667 | 0,659 | 7,27 | 0,169 | 36,63 | 0,270 | 25,7 | 472 |
| `layer4` | 5 | 0,656 / 0,672 / 0,676 | 0,668 | 7,24 | 0,159 | 36,44 | 0,270 | 25,3 | 463 |

| Karşılaştırma | Ana nesne F1 farkı | %95 güven aralığı |
|---|---:|---:|
| `sabit`: 3 aday − 1 aday | 0,010 | −0,004 / 0,025 |
| `sabit`: 5 aday − 1 aday | 0,019 | 0,002 / 0,036 |
| `layer4`: 3 aday − 1 aday | 0,010 | −0,004 / 0,025 |
| `layer4`: 5 aday − 1 aday | 0,019 | 0,004 / 0,035 |
| `layer4` (5 aday) − `sabit` (5 aday) | 0,006 | −0,005 / 0,016 |

- **5 adayla ana nesneler daha doğru anılıyor:** İki modelde de aralık sıfırın üstünde. Kazanç küçük, `sabit`te aralığın alt
  ucu sıfıra yakın. 3 adayın kazancı kesin değil.
- **Bedeli:** `sabit`te BLEU-4 7,50'den 7,13'e, CIDEr 0,175'ten 0,159'a indi; cümleler kısaldı ve birbirine biraz daha benzedi.
- **Model seçimi eşitlik kuralına bağlı:** `layer4` F1'de 0,006 önde, ama aralık sıfırı içeriyor; iki model ayırt edilemedi.
  2. kurala göre sade olan `sabit` seçildi. Önceki "değilse `layer4` kalır" kuralı kalsaydı `layer4` seçilirdi.
- **Sınır:** Değerler doğrulama görüntülerindendir, test puanı değildir; eski ResNet-18 test puanlarıyla karşılaştırılmaz.

### Literatürle karşılaştırma

Yayınlardaki puanlar İngilizce metinlerle, çoğu zaman bütün test kümesinde ölçülmüştür. Bizimkiler Türkçe çeviri
referanslarla ve dondurulmuş alt kümelerdedir. **Tablo büyüklük sırasını gösterir, sıralama yapmak için kullanılamaz.**
CIDEr 100 ile çarpılmış yazıldı; [1] ve [4] ölçeği belirtmiyor, değerler bu ölçekte görünüyor.

| Veri | Yöntem | Görüntü okuyan / metin yazan | BLEU-4 | CIDEr |
|---|---|---|---:|---:|
| VRSBench | LLaVA-1.5, ince ayarlı [1] | CLIP ViT-L / Vicuna-7B | 14,7 | 33,9 |
| VRSBench | GeoChat, ince ayarlı [1] | CLIP ViT-L / Vicuna-7B | 13,8 | 28,2 |
| VRSBench | GPT-4V, eğitimsiz [1] | – | 8,6 | 19,1 |
| VRSBench | GeoChat, eğitimsiz [1] | CLIP ViT-L / Vicuna-7B | 1,4 | 0,4 |
| VRSBench | **Bizim, ResNet-18 sabit** | ResNet-18 / sıfırdan Transformer | 7,8 | 19,6 |
| VRSBench | **Bizim, son bölümü eğitilen** | ResNet-18 / sıfırdan Transformer | 7,9 | 17,6 |
| VRSBench | **Bizim, yeni, 5 aday** | ResNet-50 / sıfırdan Transformer | 7,6 | 19,2 |
| CapERA | TimeSformer sabit, 8 kare [4] | TimeSformer / GPT benzeri | 22,9 | 60,4 |
| CapERA | MaxViT-S, 8 kare, zamansal [4] | MaxViT-S / GPT benzeri | 21,7 | 53,4 |
| CapERA | **Bizim, sıfırdan** | ResNet-18 / sıfırdan Transformer | 7,8 | 36,3 |
| CapERA | **Bizim, yeni, sıfırdan, 5 aday** | ResNet-50 / sıfırdan Transformer | 8,0 | 39,1 |
| RSICD | ResNet + GPT-2, 5 aday [3] | ResNet-152 / GPT-2 | 29,5 | 82,4 |
| RSICD | ConvNeXt + GPT-2, 5 aday [3] | ConvNeXt / GPT-2 | 31,7 | 85,1 |
| RSICD | MLAT ([5]'teki tablodan) | ResNet-50 | 43,0 | 265,6 |
| RSICD | **Bizim, RSICD'de hiç eğitilmeden** | ResNet-18 / sıfırdan Transformer | 0,8 | 0,2 |
| RSICD | **Bizim, yeni, RSICD'de hiç eğitilmeden, 5 aday** | ResNet-50 / sıfırdan Transformer | 0,9 | 0,4 |
| Türkçe MS COCO | CNN + LSTM [6] | – / LSTM | 3,5 | 52,8 |

RSICD satırlarımız yayınlarla aynı işi ölçmez: onlar RSICD ile eğitilmiş, bizimki yalnızca VRSBench ile. [3] ve [5]
aynı veri setinde çok farklı CIDEr veriyor; yayınların kendi arasında da ölçüm biçimi aynı değil.
[6] iki sütun veriyor; yüksek olanı yazıldı, sütunların farkı doğrulanmadı.

**Kodlayıcının etkisi yayınlarda küçük:** [5] kendi sisteminde ResNet-50'den ResNet-152'ye geçince CIDEr'ı 280,3'ten
283,1'e çıkarıyor. [4] sabit video kodlayıcının (60,4) ince ayarlıdan (54,4) iyi olduğunu buluyor.

**Eksiklerimiz**

| Eksik | Yayınlarda | Bizde | Ne yapıyoruz |
|---|---|---|---|
| Eğitim verisi az | VRSBench'te 20.264 görüntü [1] | 4.500 (%22) | Kalan görüntülerin çevirisi gerekir; ayrı karar |
| Metin yazan bölüm hazır değil | GPT-2 [3], Vicuna [1] | Sıfırdan | QLoRA (Ç6) ve Ç12 |
| Tek aday cümle | 5 aday [2, 3] | Eski test puanları 1 adayla | Giderildi: yeni model 5 adayla ölçüldü |
| Ayar araması yoktu | – | Eski test puanları tek ayar takımıyla | Giderildi: 24 ayar denendi; testte ana nesne F1 artmadı |
| Kodlayıcı küçük | ResNet-50/152, ConvNeXt, CLIP | Eski test puanları ResNet-18 ile | ResNet-50 denendi; testte ana nesne F1 artmadı. CLIP türü kodlayıcı denenmedi |
| Erken durdurma kısa ve kayba göre | 8–10 tur, ROUGE-L'ye göre [2, 3] | 4 tur, kayba göre | Seçilen ayarda doğrulama metin puanları da verilecek |
| Videoda zaman bilgisi zayıf | Video verisiyle eğitilmiş kodlayıcı [4] | Kare başına ResNet + konum | Sınırlılık olarak yazılacak |
| Puana göre son eğitim yok | CIDEr ile pekiştirmeli eğitim [5] | Yok | Sınırlılık olarak yazılacak |

Tek aday, ayar araması ve küçük kodlayıcı için yapılanlar testte ana nesne F1'i artırmadı ("Son test" bölümü).
Geriye kalan en büyük iki fark eğitim verisinin azlığı ve metin yazan bölümün sıfırdan başlamasıdır. Asıl nedenin bunlar
olduğu denenmedi; olası açıklamadır.

[1] Li vd., VRSBench, 2024, [arXiv 2406.12384](https://arxiv.org/abs/2406.12384) ·
[2] Das ve Sharma, MsEdF, 2025, [arXiv 2502.09282](https://arxiv.org/abs/2502.09282) ·
[3] Das vd., CNN'lerin Transformer tabanlı betimlemedeki rolü, 2025, [arXiv 2502.16095](https://arxiv.org/abs/2502.16095) ·
[4] Bashmal vd., CapERA, 2023, [Remote Sensing 15(8) 2139](https://www.mdpi.com/2072-4292/15/8/2139) ·
[5] Liu vd., SFDR, 2025, [arXiv 2503.23453](https://arxiv.org/abs/2503.23453) ·
[6] Yıldız vd., Türkçe MS COCO, 2020, [Gazi Üniv. Müh. Mim. Fak. Dergisi 35(4)](https://dergipark.org.tr/tr/download/article-file/1211769)

Küçük gerçek eğitim adımlarıyla SentencePiece checkpoint yükleme, iki aşama/devam,
önceki ResNet bloklarının değişmemesi ve layer4 gradyanları test edilir. 2026-12-15
canlı pilotunda iki özgün CapERA Test videosuyla EVREN ve beş betimleme metriği
ayrıca doğrulandı; 2/200 kapsamlı pilotun puanları tez başarımı değildir.

### Başka veri setinde: 300 RSICD görüntüsü

2026-12-23, `rsicd_eval_300`, iki model de 300/300 tamam. RSICD hiçbir eğitimde kullanılmadı. Referans:
`refs_tr/rsicd_eval_300.jsonl` (SHA-256 `da8e9092693f…`, görüntü başına 5 cümle). Ayarlar yukarıdakiyle aynıdır.

| Metrik | frozen · VRSBench | frozen · RSICD | layer4 · VRSBench | layer4 · RSICD |
|---|---:|---:|---:|---:|
| BLEU-4 (0–100) | 7,75 | 0,79 | 7,94 | 0,63 |
| ROUGE-L | 0,270 | 0,102 | 0,269 | 0,105 |
| CIDEr (ham) | 0,196 | 0,002 | 0,176 | 0,001 |
| chrF (0–100) | 38,13 | 24,79 | 38,51 | 24,96 |
| BERTScore-F1 | 0,662 | 0,481 | 0,665 | 0,486 |

Düşüşün bir kısmı uzunluk farkındandır: RSICD cümleleri ortalama 9, model çıktıları 28 kelimedir. Ama tek neden bu
değildir: modeller 300 çıktının 297 ve 298'inde yine "GoogleEarth" yazar ve bakılan örneklerde yanlış sahne üretir
(ör. çöl için "tek bir küçük taşıt", plaj için "rüzgâr türbini"). Çıktılar: Drive `outputs/rsicd_eval_300/`.

### Üç model RSICD'de yan yana

2026-12-23, `qwen3-vl-30b`, eğitimsiz, istem `caption_tr_cumle_a_v1` (`configs/captioning_cumle_a.yaml`), 300/300 tamam;
51.900 giriş + 4.422 çıkış token. Çıktılar: Drive `outputs/rsicd_vlm_300_20261223/`.

| Model | BLEU-4 | ROUGE-L | CIDEr | chrF | BERTScore-F1 | Ana nesne F1 |
|---|---:|---:|---:|---:|---:|---:|
| ResNet donmuş | 0,79 | 0,102 | 0,002 | 24,79 | 0,481 | 0,265 |
| ResNet layer4 | 0,63 | 0,105 | 0,001 | 24,96 | 0,486 | 0,254 |
| Qwen3-VL-30B (eğitimsiz) | **1,55** | **0,184** | **0,103** | 20,39 | **0,589** | **0,523** |

VRSBench'teki sıra burada tersine döner: Qwen chrF dışında bütün ölçülerde öndedir. ResNet'in ana nesne F1'i
VRSBench'teki 0,62–0,63'ten 0,25–0,27'ye düşer. Qwen'in ana nesne F1 farkı donmuş modele göre 0,257 (%95 güven aralığı
0,194–0,321), layer4'e göre 0,269'dur (0,206–0,332); aynı `caption_controls` komutuyla hesaplanır.

**Karşılaştırma tam eşit değildir:** Qwen'e tek kısa cümle istenmiştir; ResNet'in metin uzunluğu ayarlanamaz (ortalama
28 kelime, referans 9). Metin puanlarındaki farkın bir kısmı bundandır; uzun metin nesne kesinliğini de düşürebilir.

İstem yalnızca 20 CapERA TRAIN videosunda, önceden yazılmış uzunluk kuralıyla seçildi (`src/captioning/sentence_trial.py`);
RSICD'de istem denenmedi. Hedef 7,4 kelime; ortancalar: a = 6, b = 12, c = 13. Kurala yalnızca a uydu.

### Büyük modelin uydurduğu bilgiler (ön inceleme)

2026-12-23. Ç2 ve Ç4 çıktılarından tohum 42 ile 50 VRSBench görüntüsü ve 25 CapERA videosu seçildi.
**İşaretlemeyi tek başına bir yapay zekâ (Claude) yaptı; insan değerlendirmesi değildir ve tezde öyle yazılmamalıdır.**
Referans metinlere bakılmadı. Videolar 6 kareden incelendi. Yalnızca açık hatalar sayıldı; renk hataları ve belirsiz
ifadeler not sütununda. İkinci kişinin boş tablosu Drive `outputs/uydurma_inceleme_20261223/isaretleme_2.csv`.

| Hata türü | Hata sayısı | Görüntü (n=50) | Video (n=25) | Örnekler |
|---|---:|---:|---:|---|
| Olmayan nesne | 18 | 16 | 1 | tanker için "sarı bir otobüs"; bina gölgesi için "siyah bir yol" |
| Yanlış sayı | 8 | 8 | 0 | dört basketbol sahası için "iki"; tek iskele için "iki" |
| Yanlış konum | 7 | 7 | 0 | sağ alttaki soğutma kulesi için "ortasında"; ortadaki iskeleler için "sol üst" |
| Yanlış hareket | 3 | 0 | 3 | duran oyuncu için "topa koşuyor"; eski kayma için "meydana geliyor" |
| Görülemeyecek bilgi | 2 | 0 | 2 | su püskürtülürken "yağmurlu"; kaynağı görünmeyen su için "bir araç" |
| **En az bir hata** | 38 | 27 (%54) | 5 (%20) | %95 güven aralığı (Wilson): görüntü %40–67, video %9–39 |

Görüntü ve video sütunları hatalı betimleme sayısıdır. Videodaki düşük oran modelin videoda daha iyi olduğunu
göstermez: video metinleri tek kısa cümledir. Cümle başına hata görüntüde 0,17, videoda 0,24'tür.

**Raporlarda (S2–S5) `cumle_a` kullanılmaz.** `src.eval.systems` önemli nesnelerin raporda bulunma oranını da ölçer;
en çok 8 kelimelik metin S2'yi baştan geri düşürür. `cumle_a` yalnızca puanlama içindir; raporlar için ayrı,
ayrıntılı istem CapERA eğitim videolarıyla seçildi (Ç17: `rapor_b`). Bu incelemede `gold_40` örneklerinden üçü görüldü
(Basketball_026, Concert_035, Conflict_005); istem seçiminde bunlardan yararlanılmaz.

### Rapor videoları için ayrıntılı istem

S2–S5'te videoların betimlemesi bu istemle üretilecek (Ç17). Aday ayarlar `configs/captioning_rapor_{a,b,c}.yaml`; aralarında yalnızca
istem metni farklıdır.

| Aday | Ne ister |
|---|---|
| `rapor_a` | Beş–altı cümle: olay, nesneler, hareket, çevre (ilk rapordaki betimlemenin ayrıntı düzeyi) |
| `rapor_b` | Üç cümle, 30–40 kelime: görüntülerdeki `kisa_e`nin videoya uyarlanmış hâli |
| `rapor_c` | Dört–altı kısa cümle; her biri tek başına anlaşılır, öncekine "bunlardan biri" diye bağlanmaz |

**Kural (29 Aralık 2026, çıktılar görülmeden yazıldı):**

1. Üç denemede tamamlanamayan veya Markdown üreten istem elenir.
2. Ortancası 3 cümleden veya 20 kelimeden kısa istem ayrıntılı sayılmaz, elenir.
3. Kalanlardan 20 videodaki **toplam uydurma sayısı en az** olan seçilir. Hata türleri uydurma incelemesindekilerle aynıdır.
4. En aza en çok 2 hata uzaklıktaki istemler eşit sayılır: önceki cümleye bağlı cümlesi en az olan, yine eşitse hatası az olan alınır.

- **Veri:** 20 CapERA **eğitim** videosu (tohum 42), TRAIN klasöründen. `gold_40` ile aynı adı taşıyanlar baştan dışarıda bırakıldı.
  Test videolarına ve `gold_40` çıktılarına bakılmaz.
- **Metin puanı kullanılmaz:** CapERA referansları tek kısa cümledir, kısa metni ödüllendirir.
- **İşaretleme:** Metinler istem adı gizlenerek karışık sırada tabloya yazılır. Tabloyu kimin doldurduğu sonuca eklenir. Uzunluk ve
  biçim istemi ele verebileceği için körleme tam değildir.
- **Sınır:** Uzun metinde hata için daha çok yer vardır; kural bunu düzeltmez, cümle başına hata yalnızca bilgi olarak verilir.
- **Maliyet tahmini:** 60 istek, yaklaşık 159 bin token (200 videoda ölçülen, video başına 2.551 giriş tokenına göre).

**Sonuç (29 Aralık 2026): `caption_tr_rapor_b_v1` seçildi.** S2–S5'te videolar `configs/captioning_rapor_b.yaml` ile üretilir.

| Aday | Biten video | Ortanca kelime | Ortanca cümle | Uydurma sayısı | Hatalı metin | Cümle başına hata | Karar |
|---|---:|---:|---:|---:|---:|---:|---|
| `rapor_a` | 20/20 | 59 | 5 | 22 | 13/20 | 0,21 | |
| **`rapor_b`** | 20/20 | 37,5 | 3,5 | **15** | 11/20 | 0,19 | **Seçildi** |
| `rapor_c` | 16/20 | 61,5 | 10 | – | – | – | Elendi: dört yanıt üç denemede de tamamlanamadı |

- **Fark kesin değildir:** `rapor_a` 7 fazla hata yapar, ama video başına eşleştirilmiş bootstrap aralığı −1 ile 15'tir. Cümle başına
  hata neredeyse eşittir: `rapor_b` daha çok, daha az şey söylediği için az hata yapar.
- **Seçilen istem de yanılır:** 20 metnin 11'inde en az bir hata vardır. Raporda her cümlenin denetlenmesi bu yüzden gereklidir.
- **`rapor_c` ters etki yaptı:** 4–6 cümle istenirken ortanca 10 cümle yazdı ve 20 videonun 7'sinde ilk denemede yanıt sınırına takıldı.
- **İşaretlemeyi yapay zekâ (Claude) yaptı,** videodan sekiz kareye bakarak. Aynı metinde yinelenen hata bir
  kez sayıldı. Hareket hataları karelerden kesin görülemeyebilir.
- **Yazar kontrolü (30 Aralık 2026):** Çağatay, `rapor_a` ve `rapor_b`nin 40 metninden 10'unun (5 video) işaretlerini gözden geçirdi ve
  hepsine katıldı: 5 metinde 8 hata. Yapay zekânın işaretlerini görerek baktığı için bu bağımsız bir insan işaretlemesi değildir ve iki
  işaretleyicinin uyumu olarak yazılmaz. Bağımsız işaretleme Ç8'de.
- **Harcanan:** 74 istek, 198.202 giriş + 14.726 çıkış token (toplam 212.928). Onaylanan 159 binin üstüne, `rapor_c`nin tamamlanamayan
  yanıtlarının yeniden istenmesiyle çıkıldı.
- Çıktılar: Drive `outputs/rapor_istem_20261229/`.

```bash
python -m src.captioning.report_trial run --configs configs/captioning_rapor_{a,b,c}.yaml --out <klasör> --dry-run   # kredi harcamaz
python -m src.captioning.report_trial run --configs configs/captioning_rapor_{a,b,c}.yaml --out <klasör>
python -m src.captioning.report_trial choose --out <klasör> --annotator "<kim>"
```

### Büyük model: 200 CapERA videosu

2026-12-23, `qwen3-vl-30b`, eğitimsiz, ham video (`native`), istem `caption_tr_cumle_a_v1`, 200/200 tamam; sınırı aşan
video yok (süreler 5,2–5,8 sn). 510.176 giriş + 3.370 çıkış token. Referans: `refs_tr/capera_eval_200.jsonl`
(video başına 5 cümle). Çıktılar: Drive `outputs/capera_vlm_200_20261223/`.

| BLEU-4 | ROUGE-L | CIDEr | chrF | BERTScore-F1 | Ana nesne F1 |
|---:|---:|---:|---:|---:|---:|
| 0,90 | 0,210 | 0,213 | 25,91 | 0,585 | 0,718 |

Metinler yanlış videolarla eşleştirildiğinde CIDEr 0,024'e, ana nesne F1 0,097'ye düşer: puan gerçekten içerikten
gelir. Ana nesne listesi VRSBench türlerine göredir; olayları (yangın, sel, koşu…) kapsamaz. Yanıtların ortancası
6 kelimedir. ResNet video modeliyle karşılaştırma: "CapERA ile video betimleme modeli" bölümü.

### Büyük model: 500 VRSBench görüntüsü

2026-12-23, `qwen3-vl-30b`, eğitimsiz, istem `caption_tr_kisa_e_v1` (`configs/captioning_kisa_e.yaml`), sıcaklık 0.
500/500 tamam; 216.500 giriş + 48.476 çıkış token. Referans ve metrik ayarları ResNet modelleriyle aynıdır.
Çıktılar: Drive `outputs/vrs_vlm_500_20261223/`.

| Model | BLEU-4 | ROUGE-L | CIDEr | chrF | BERTScore-F1 | Ana nesne F1 |
|---|---:|---:|---:|---:|---:|---:|
| ResNet donmuş | 7,75 | 0,270 | 0,196 | 38,13 | 0,662 | 0,618 |
| ResNet layer4 | 7,94 | 0,269 | 0,176 | 38,51 | 0,665 | 0,632 |
| Qwen3-VL-30B (eğitimsiz) | 1,44 | 0,155 | 0,072 | 30,47 | 0,573 | **0,676** |

**Bu tablo tek başına "küçük model daha iyi betimliyor" demek değildir.** `src/eval/caption_controls.py` denetimi:

- ResNet metinleri **yanlış görüntülerle** eşleştirildiğinde bile BLEU-4 3,96, ROUGE-L 0,209, chrF 32,51 alıyor; bunlar
  Qwen'in doğru görüntülerdeki puanlarından yüksek. Metin benzerliği puanlarının önemli bir kısmı görüntüyü
  tanımaktan değil, referansların kalıbını ("GoogleEarth'ten alınan yüksek çözünürlüklü görüntü…") öğrenmekten gelir.
- Görüntüde ne olduğuna bakan ana nesne ölçüsünde sıra tersine döner: Qwen, layer4'ten 0,044 yüksek
  (%95 güven aralığı 0,009–0,078; donmuş modele göre 0,059, aralık 0,024–0,093). layer4 ile donmuş model arasındaki
  0,015'lik fark ise ayırt edilemez (−0,008–0,038). Ölçü kural tabanlıdır; insan incelemesinin (Ç8) yerini tutmaz.

```bash
# Karıştırma, ana nesne F1 ve farkların güven aralığı (eşleştirilmiş bootstrap, 10.000 çekiliş, tohum 42)
python -m src.eval.caption_controls --references <vrs_eval_500.jsonl> --out <klasör> --run "ResNet donmuş=<...>/predictions.jsonl" --run "ResNet layer4=<...>/predictions.jsonl" --run "Qwen3-VL-30B=<...>/predictions.jsonl"
```

**İstem seçimi** yalnızca kaynak TRAIN'den 30 görüntüyle ve önceden yazılmış kurala göre yapıldı
(`src/captioning/prompt_trial.py`): Markdown yok, kesilme yok, ortanca uzunluk referans ortancasının (40 kelime)
±%25'i içinde; uyanlardan BERTScore'u en yüksek olan. Üç turda altı istem denendi; kurala yalnızca `kisa_e` uydu.

| İstem | Ortanca kelime | İlk turda kesilen | Markdown | BERTScore-F1 |
|---|---:|---:|---:|---:|
| caption_tr_v1 (eski) | 127,5 | 2/30 | 1 | 0,549 |
| kisa_a | 24 | 0 | 0 | 0,535 |
| kisa_b | 28 | 0 | 0 | 0,559 |
| kisa_c | 56 | 0 | 0 | 0,577 |
| kisa_d | 64,5 | 0 | 0 | 0,579 |
| **kisa_e** | 47 | 0 | 0 | 0,575 |

## CapERA ile video betimleme modeli (Çağatay)

`notebooks/03_capera_video_egitim.ipynb` iki eğitimi karşılaştırır: sıfırdan ve VRSBench ağırlıklarından
başlayan. Eğitim listesi `data/subsets/capera_train_1473.txt` (CapERA TRAIN'in tamamı); kod bu kimlikleri
`train/` ön ekiyle, videoları `Videos/Tra` klasörüyle testten ayırır.

```bash
# planned_new_requests 0 olmalı; değilse eğitim başlamaz.
python -m src.captioning.run_baseline --dataset capera --ids data/subsets/capera_train_1473.txt --translations <capera.jsonl> --out <sifirdan> --dry-run
python -m src.captioning.run_baseline --dataset capera --ids data/subsets/capera_train_1473.txt --translations <capera.jsonl> --tokenizer-checkpoint <vrs>/layer4_finetune/best.pt --frame-cache /content/data/kareler --out <sifirdan>
python -m src.captioning.run_baseline --dataset capera --ids data/subsets/capera_train_1473.txt --translations <capera.jsonl> --warm-start <vrs>/layer4_finetune/best.pt --frame-cache /content/data/kareler --out <vrs_agirlikli>
python -m src.captioning.compare_transfer --scratch <sifirdan> --transfer <vrs_agirlikli> --out <karsilastirma>
```

- **Tokenizer iki koşuda da VRSBench'inkidir.** Ağırlıkların uyması için gereklidir; sıfırdan koşuda da
  aynısı kullanılır, çünkü doğrulama kayıpları ancak aynı parçalarla karşılaştırılabilir. Tanınmayan parça
  oranı `token_lengths.json` içindedir.
- **Kare konumları:** VRSBench tek kare olduğundan 2–8. karelerin konum vektörleri orada hiç eğitilmedi.
  Aktarımda ilk karenin öğrenilmiş konumları bütün karelere kopyalanır.
- `--frame-cache` yalnızca hız içindir; değerler önbelleksiz okumayla birebir aynıdır.
- Bazı ERA videolarının başlığı, çözülebilenden fazla kare bildirir. Son kare okunamazsa video baştan sona çözülür ve
  konumlar gerçek kare sayısına göre hesaplanır.

### Sonuç: 200 CapERA test videosu

2026-12-24, Colab T4, tohum 42, `configs/baseline.yaml`. 1.473 eğitim videosu (%10'u doğrulama), 7.365 Türkçe cümle.
Referans: `refs_tr/capera_eval_200.jsonl` (SHA-256 `eb766f95e902…`). Bütün modeller 200/200 tamam.

| Model | Doğrulama kaybı | BLEU-4 | ROUGE-L | CIDEr | chrF | BERTScore-F1 | Ana nesne F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sıfırdan, donmuş | 2,026 (5. tur) | 7,82 | 0,290 | 0,349 | 34,57 | 0,631 | 0,480 |
| **Sıfırdan, layer4** | 1,977 (1. tur) | 7,82 | 0,298 | 0,363 | 34,66 | 0,641 | 0,463 |
| VRSBench ağırlıkları, donmuş | 2,022 (3. tur) | 7,79 | 0,279 | 0,351 | 34,58 | 0,641 | 0,453 |
| **VRSBench ağırlıkları, layer4** | **1,963** (1. tur) | 7,89 | 0,292 | 0,357 | 35,00 | 0,639 | 0,433 |
| Qwen3-VL-30B (eğitimsiz) | – | 0,90 | 0,210 | 0,213 | 25,91 | 0,585 | **0,718** |

Raporlanacak aşama test puanına göre değil doğrulama kaybına göre seçildi: iki başlangıçta da layer4 (koyu).

- **VRSBench ağırlıklarından başlamanın belirgin bir faydası görülmedi.** Doğrulama kaybı biraz düşük (1,963 / 1,977) ve
  ilk aşama daha erken en iyiye ulaşıyor (3. / 5. tur); ama test puanlarında tutarlı bir üstünlük yok, ana nesne F1
  farkı −0,030 (%95 güven aralığı −0,109–0,047). Tek tohumla eğitildi.
- **Qwen metin benzerliğinde geride, içerikte öndedir.** Ana nesne F1'i sıfırdan layer4'ten 0,255 (0,157–0,352), VRSBench
  ağırlıklı layer4'ten 0,285 (0,195–0,379) yüksektir. Ana nesne listesi olayları kapsamaz.
- **ResNet ezbere yatkındır:** 200 çıktının 99'u (sıfırdan) ve 97'si (VRSBench ağırlıklı) bir eğitim cümlesiyle harfi
  harfine aynıdır (%49,5 ve %48,5); Qwen'de 0. CapERA cümleleri kısa ve kalıplı olduğu için test referanslarında da bu
  oran sıfır değildir: 1.000 referans cümlesinin 146'sı (%14,6), insanların yazdığı 200 ilk cümlenin 19'u (%9,5). Öteki 800
  cümle ilk cümleden otomatik türetilmiştir. ResNet'in oranı ikisinin de üç katından fazladır. Yanlış
  videolarla eşleştirildiğinde CIDEr %10'a iner, yani cümle seçimi görüntüye bağlıdır.
- Okunan 22 örnekte akıcı ama yanlış cümleler sıktır (ör. futbol sahnesi olmayan videoya "sahada futbol oynayan insanlar").

```bash
python -m src.eval.caption_controls --references <capera_eval_200.jsonl> --train-translations <capera.jsonl> --out <klasör> --run "Sıfırdan layer4=<...>/predictions.jsonl" --run "VRS layer4=<...>/predictions.jsonl" --run "Qwen=<...>/predictions.jsonl"
```

Çıktılar: Drive `outputs/capera_video_sifirdan/`, `capera_video_vrs_agirlikli/`, `capera_video_karsilastirma/`;
günlük `outputs/c7_c16_gunluk.txt`.

### Seçilen ResNet-50 ayarıyla video modeli

Yukarıdaki sonuç ResNet-18, eski ayar ve tek tohumla alındı. `src/captioning/capera_trial.py`, VRSBench'te seçilen modeli
(sabit ResNet-50, ayar 9) aynı 1.473 eğitim videosuna ve aynı doğrulama ayrımına uygular. İki başlangıç, üç tohum (43, 44,
45) ve iki aşama: 12 eğitim.

| Ad | Metin bölümünün başlangıcı |
|---|---|
| `sifirdan` | Rastgele |
| `goruntu` | Seçilen VRSBench modelinin aynı tohumlu ağırlığı |

İkisinde de ResNet ImageNet ağırlığıyla sabittir ve parçalayıcı VRSBench'inkidir. İkinci aşamada yalnızca metin bölümü
küçük hızla sürer; `layer4` VRSBench'te katkısı gösterilemediği için burada açılmaz. Kurallar sonuçlardan önce yazıldı, ölçü
doğrulama kaybıdır, test videolarına bakılmaz. "Daha iyi", ortalama kazancın iki tarafın tohumlar arasındaki en büyük
oynamasından fazla olmasıdır:

1. **Aşama, her başlangıç için ayrı:** ikinci aşama ilk aşamadan daha iyiyse alınır, değilse ilk aşama kalır.
2. **Başlangıç, her biri kendi aşamasıyla:** `goruntu` daha iyiyse seçilir, değilse daha sade olan `sifirdan` seçilir.

**Sınırlar:** Öğrenme hızı, dropout gibi ayarlar ve 5 aday cümle VRSBench'te seçildi, videoda yeniden aranmaz; videonun en iyi
ayarı farklı olabilir. Ağırlık aktarımı iki modelin aynı boyutta olmasını zaten gerektirir.

`notebooks/07_capera_resnet50.ipynb` (ekran kartı gerekir) ya da:

```bash
python -m src.captioning.capera_trial --data <capera_video_sifirdan>/data --search <arama klasörü> --blocks <bölümler klasörü> --decode <cümle klasörü> --feature-cache /content/ozellik --work /content/capera --out <yeni klasör>
```

**Sonuç (27 Aralık 2026, Colab T4, 12 eğitim, yaklaşık 2 saat, 1.326 eğitim ve 147 doğrulama videosu, düşük olan iyi):
`sifirdan`, ikinci aşama.**

| Başlangıç | Aşama | Tohum 43 | Tohum 44 | Tohum 45 | Ortalama | En iyi turlar |
|---|---|---:|---:|---:|---:|---|
| `sifirdan` | ilk | 1,9632 | 1,9597 | 1,9591 | 1,9607 | 13, 11, 11 |
| **`sifirdan`** | **ikinci** | 1,9467 | 1,9247 | 1,9324 | **1,9346** | 2, 1, 1 |
| `goruntu` | ilk | 1,9339 | 1,9212 | 1,8984 | 1,9178 | 11, 6, 9 |
| `goruntu` | ikinci | 1,8998 | 1,8303 | 1,8592 | 1,8631 | 2, 2, 2 |

| Kuraldaki karşılaştırma | Kazanç | En büyük tohum oynaması | Sonuç |
|---|---:|---:|---|
| `sifirdan`: ikinci aşama, ilk aşamaya göre | 0,0261 | 0,0219 | ikinci aşama alındı |
| `goruntu`: ikinci aşama, ilk aşamaya göre | 0,0547 | 0,0695 | gösterilemedi, ilk aşama kaldı |
| `goruntu` (ilk), `sifirdan`a (ikinci) göre | 0,0168 | 0,0355 | gösterilemedi, `sifirdan` seçildi |

- **En düşük kaybı seçilen model vermedi.** `goruntu`nun ikinci aşaması üç tohumda da en iyisidir. Kural onu eledi, çünkü
  üç tohumu birbirinden çok farklı çıktı (1,830–1,900) ve kendi ilk aşamasını bu oynamadan fazla geçemedi.
- **Kuralın zayıf yanı:** İki ikinci aşamayı doğrudan karşılaştırmıyor. Karşılaştırsaydı `goruntu`nun kazancı 0,0715,
  oynama 0,0695 olur ve kıl payı `goruntu` seçilirdi. Bu hesap sonuç görüldükten sonra yapıldı; kural değiştirilmedi.
  `goruntu`nun ikinci aşaması son teste ek karşılaştırma olarak girer, sonucu seçimi değiştirmez.
- **Eski ResNet-18'e göre kayıp daha düşük:** sıfırdan 1,977 → 1,935, VRSBench ağırlığından 1,963 → 1,863. Eskiler tek
  tohumla (42) alındı; model ve ayar birlikte değiştiği için farkın hangisinden geldiği ayrılmaz.
- Değerler doğrulama kaybıdır, test puanı değildir. Çıktılar: Drive `outputs/resnet_capera/`.

## Son test: eski ResNet-18, yeni ResNet-50 ve Qwen

Bütün seçimler doğrulama verisiyle bitti. `src/captioning/final_test.py`, seçilen modelleri üç test kümesinde **bir kez** ölçtü
(500 VRSBench, 300 RSICD, 200 CapERA). Aşağıdakiler test puanları görülmeden önce yazıldı.

| Küme | Yeni model (üç tohum, 5 aday) | Karşılaştırılan |
|---|---|---|
| VRSBench, RSICD | Sabit ResNet-50, ikinci aşama | Eski ResNet-18 (sabit ve `layer4`), Qwen3-VL-30B |
| CapERA | `sifirdan`, ikinci aşama (seçilen) | Eski ResNet-18 sıfırdan (`layer4`), Qwen3-VL-30B |
| CapERA | `goruntu`, ikinci aşama (ek karşılaştırma) | Eski ResNet-18 VRSBench ağırlıklı (`layer4`), `sifirdan` |

1. **Test puanı hiçbir seçimi değiştirmez.** `goruntu` daha iyi çıksa da seçilen CapERA modeli `sifirdan` kalır; fark açıkça yazılır.
2. **Aday sayısı** doğrulamada seçilen 5'tir ve bütün yeni modellerde aynıdır.
3. **Asıl ölçü ana nesne F1'dir.** Üç tohumun sayımları örnek başına toplanır, farkın %95 güven aralığı aynı örnekler
   birlikte yeniden örneklenerek bulunur. Aralık sıfırı içeriyorsa "ayırt edilemedi" yazılır. Öteki ölçüler bilgi içindir.
   Sayımlar toplandığı için fark, tablodaki F1 ortalamalarının farkından biraz sapabilir.
4. **Üç tohumun ortalaması ve her biri verilir;** en iyi tohum seçilip yazılmaz. Sistemde tek ağırlık gerekirse doğrulama
   kaybı en düşük olan kullanılır (VRSBench ve CapERA `sifirdan` için tohum 44).
5. **Yarıda kesilen veya boş kalan yanıt** boş metin sayılır.
6. **Eski modellerin metinleri yeniden üretilmez;** kayıtlı metinler aynı referans, ölçü ve kodla yeniden puanlanır.

**Sınırlar:** Eski ResNet-18 tek ayar takımı, tek tohum ve tek adayla ölçüldü. Fark; kodlayıcı, ayar ve aday sayısının
toplam etkisidir, "ResNet-50, ResNet-18'den şu kadar iyi" diye okunamaz. Güven aralığı test örneklerinin seçiminden gelen
belirsizliği gösterir; eğitimden eğitime oynama ayrıca tohum tohum verilir.

`notebooks/08_son_test.ipynb` (ekran kartı gerekir) ya da (`--check` yalnızca girdileri denetler, test metni üretmez):

```bash
python -m src.captioning.final_test --outputs <Drive outputs> --work /content/son_test --out <yeni klasör>
```

**Sonuç (27 Aralık 2026, Colab T4, 12 deneme, yaklaşık 40 dakika; boş veya kesilen metin yok): ana nesne F1'de eski
ResNet-18'e göre iyileşme hiçbir kümede gösterilemedi, Qwen üçünde de önde.** Yeni modellerin değerleri üç tohumun
ortalamasıdır. Eski modellerin yeniden hesaplanan puanları yukarıdaki bölümlerle aynıdır.

| Küme | Model | Ana nesne F1 | BLEU-4 | ROUGE-L | CIDEr | chrF | BERTScore-F1 | F1, tohum 43 / 44 / 45 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| VRSBench | ResNet-18 sabit (eski) | 0,618 | 7,75 | 0,270 | 0,196 | 38,13 | 0,662 | – |
| | ResNet-18 layer4 (eski) | 0,632 | 7,94 | 0,269 | 0,176 | 38,51 | 0,665 | – |
| | **ResNet-50 (yeni)** | 0,632 | 7,62 | 0,272 | 0,192 | 37,45 | 0,670 | 0,624 / 0,620 / 0,652 |
| | Qwen3-VL-30B (eğitimsiz) | 0,676 | 1,44 | 0,155 | 0,072 | 30,47 | 0,573 | – |
| RSICD | ResNet-18 sabit (eski) | 0,265 | 0,79 | 0,102 | 0,002 | 24,79 | 0,481 | – |
| | ResNet-18 layer4 (eski) | 0,254 | 0,63 | 0,105 | 0,001 | 24,96 | 0,486 | – |
| | **ResNet-50 (yeni)** | 0,280 | 0,92 | 0,109 | 0,004 | 25,65 | 0,489 | 0,295 / 0,281 / 0,265 |
| | Qwen3-VL-30B (eğitimsiz) | 0,523 | 1,55 | 0,184 | 0,103 | 20,39 | 0,589 | – |
| CapERA | ResNet-18 sıfırdan (eski) | 0,463 | 7,82 | 0,298 | 0,363 | 34,66 | 0,641 | – |
| | ResNet-18 VRSBench ağırlıklı (eski) | 0,433 | 7,89 | 0,292 | 0,357 | 35,00 | 0,639 | – |
| | **ResNet-50 sıfırdan (yeni, seçilen)** | 0,461 | 8,01 | 0,284 | 0,391 | 36,32 | 0,639 | 0,493 / 0,454 / 0,437 |
| | ResNet-50 VRSBench ağırlıklı (ek karşılaştırma) | 0,468 | 9,07 | 0,297 | 0,388 | 37,13 | 0,643 | 0,467 / 0,466 / 0,471 |
| | Qwen3-VL-30B (eğitimsiz) | 0,718 | 0,90 | 0,210 | 0,213 | 25,91 | 0,585 | – |

| Küme | Karşılaştırma | Ana nesne F1 farkı | %95 güven aralığı | Sonuç |
|---|---|---:|---:|---|
| VRSBench | ResNet-50 − ResNet-18 layer4 | 0,000 | −0,023 / 0,023 | ayırt edilemedi |
| | ResNet-50 − Qwen | −0,044 | −0,077 / −0,011 | daha düşük |
| RSICD | ResNet-50 − ResNet-18 layer4 | 0,026 | −0,019 / 0,072 | ayırt edilemedi |
| | ResNet-50 − Qwen | −0,243 | −0,297 / −0,189 | daha düşük |
| CapERA | ResNet-50 sıfırdan − ResNet-18 sıfırdan | −0,002 | −0,068 / 0,065 | ayırt edilemedi |
| | ResNet-50 sıfırdan − Qwen | −0,257 | −0,338 / −0,176 | daha düşük |
| | ResNet-50 − ResNet-18, ikisi de VRSBench ağırlıklı | 0,035 | −0,036 / 0,109 | ayırt edilemedi |
| | ResNet-50 VRSBench ağırlıklı (ek) − sıfırdan (seçilen) | 0,006 | −0,036 / 0,050 | ayırt edilemedi |

| Model | F1, yanlış örnekle | CIDEr, yanlış örnekle | Eğitim cümlesiyle aynı | Farklı metin | Sözcük |
|---|---:|---:|---:|---:|---:|
| VRSBench, ResNet-50 | 0,134 | 0,052 | %0,0 | 472 / 500 | 25,5 |
| RSICD, ResNet-50 | 0,071 | 0,002 | %0,0 | 271 / 300 | 24,5 |
| CapERA, ResNet-18 sıfırdan (eski) | 0,108 | 0,036 | %49,5 | 174 / 200 | 7,3 |
| CapERA, ResNet-50 sıfırdan (seçilen) | 0,114 | 0,053 | %70,0 | 146 / 200 | 7,8 |
| CapERA, ResNet-50 VRSBench ağırlıklı (ek) | 0,102 | 0,057 | %71,0 | 140 / 200 | 7,8 |

- **Doğrulama kaybındaki kazanç teste yansımadı.** Ayar araması ve ResNet-50 doğrulama kaybını düşürdü, ama model testte
  nesneleri daha doğru anmadı. "Ayırt edilemedi", iki model eşittir demek değildir; aralığın içindeki küçük bir fark kalabilir.
- **Metin benzerliği puanlarında küçük oynamalar var** (CapERA'da BLEU-4 ve CIDEr biraz yüksek, VRSBench'te BLEU-4 ve chrF
  biraz düşük). Bunlar için güven aralığı hesaplanmadı; iyileşme ya da kötüleşme diye yazılmaz.
- **CapERA'da ezber arttı:** Eğitim cümlesiyle harfi harfine aynı çıktı oranı %49,5'ten %70,0'e yükseldi, farklı metin
  sayısı azaldı. Bunun 5 adaydan mı, yeni model ve ayardan mı geldiği ayrılmadı.
- **CapERA'da seçim değişmedi:** Doğrulama kaybı daha düşük olan ek model testte seçilenden ayırt edilemedi.
- **RSICD'de zayıflık sürüyor:** Hiç görmediği veri setinde yeni model de Qwen'in çok gerisinde.

Çıktılar: Drive `outputs/resnet_son_test/` (`son_test.json`, `son_test.md`, 12 denemenin metinleri).

## ResNet-50 + hazır Türkçe GPT-2 (Ç12, Çağatay)

**Durum (30 Aralık 2026): bitti. Hazır dil modeli kazandırmadı;** VRSBench'te ana nesne F1, ResNet-50'nin altında kaldı. Aşağıdaki
kurallar sonuçlardan önce yazıldı.

**100 örneklik deneme:** İlk deneme geçerli sayılmadı. Isınma denemeye özel olarak 5 güncellemeye indirilmişti; doğrulama kaybı 7,0'dan
25,6'ya çıktı ve model hiçbir cümleyi bitiremedi. Asıl ayardaki 100 güncellemelik ısınmayla kayıp düzgün düştü (7,03 → 2,89) ve 8 metnin
sekizi de tamamlandı. Asıl eğitimin ayarları değişmedi; yalnızca küçük deneme düzeltildi ve bütün metinler boşsa hata verir. Bu denemeler
6 eğitimlik sınıra sayılmaz, seçime girmez.

**Soru:** Öneride ResNet'in özelliklerini kullanan "önceden eğitilmiş bir metin üretme bileşeni" sözü var; bizim metin bölümümüz sıfırdan
eğitildi. ResNet aynı kalıp metin bölümü hazır bir Türkçe dil modeli olunca sonuç değişiyor mu? Ana sonucumuz yine ince ayarlı Qwen3-VL-4B'dir.

| Ayar | Değer |
|---|---|
| Görüntü kodlayıcısı | ResNet-50, ImageNet V1, tamamen sabit |
| Dil modeli | `ytu-ce-cosmos/turkish-gpt2`, 124 milyon parametre, MIT |
| Bağlantı | 49 bölgenin 2.048'lik özelliği tek doğrusal katmanla 768'e çevrilir, cümlenin önüne konur |
| Veri | ResNet ve Qwen ile aynı 4.500 eğitim + 500 doğrulama örneği |
| Denenen hız | GPT-2 için 0,00001 / 0,00003 / 0,0001; doğrusal katman hepsinde 0,0003 |
| Eğitim | Yığın 16, en çok 20 tur, 100 güncelleme ısınma, ağırlık azaltma 0,01 |
| Tohum | Hız seçimi 42; asıl ölçüm 43, 44, 45. Toplam 6 eğitim, yenisi eklenmez |
| Aday cümle | 5, seçilen ResNet-50 ile aynı |

1. **Hız seçimi:** Doğrulama kaybı en düşük olan. Bu kayıp yalnızca üç hızın arasında karşılaştırılır; parçalayıcı farklı olduğu için eski
   ResNet modellerinin kaybıyla karşılaştırılamaz.
2. **Durdurma:** Kayıp iki tur üst üste en iyiyi geçemezse eğitim durur, en iyi tur saklanır.
3. **Test bir kez:** 500 VRSBench ve 300 RSICD görüntüsü. ResNet-50'nin kayıtlı metinleri yeniden üretilmez, aynı kodla yeniden puanlanır ve
   önceki puanını aynen vermezse program durur.
4. **"Hazır dil modeli kazandırdı"** ancak VRSBench'te yeni model − ResNet-50 ana nesne F1 farkının %95 güven aralığı tümüyle sıfırın
   üstündeyse yazılır. Değilse "gösterilemedi" yazılır.
5. Bitmeyen veya boş yanıt boş metin sayılır. Üç tohum da yazılır, en iyisi seçilmez. Test puanı hiçbir seçimi değiştirmez; S1 değişmez.
6. **Kazanç çıkarsa tek nedene bağlanmaz:** yeni metin bölümü hem hazır eğitilmiş hem daha büyüktür.

**Hız seçimi (tohum 42, 500 doğrulama örneği):** 0,00001 → 1,999; **0,00003 → 1,989 (seçilen)**; 0,0001 → 2,098. Asıl eğitimlerde (43, 44, 45)
kayıp 2,002 / 2,013 / 2,007; üçünde de en iyi tur 4.

**Test (iki model de 5 aday, tohum 43, 44, 45; değerler üç tohumun ortalaması):**

| Veri | Model | BLEU-4 | ROUGE-L | CIDEr | chrF | BERTScore | Ana nesne F1 | F1, tohum tohum |
|---|---|---:|---:|---:|---:|---:|---:|---|
| VRSBench 500 | ResNet-50 (seçilen) | 7,62 | 0,272 | 0,192 | 37,45 | 0,670 | **0,632** | 0,624 / 0,620 / 0,652 |
| VRSBench 500 | ResNet-50 + hazır Türkçe GPT-2 | 6,99 | 0,261 | 0,161 | 36,76 | 0,660 | 0,532 | 0,546 / 0,511 / 0,538 |
| RSICD 300 | ResNet-50 (seçilen) | 0,92 | 0,109 | 0,004 | 25,65 | 0,489 | **0,280** | 0,295 / 0,281 / 0,265 |
| RSICD 300 | ResNet-50 + hazır Türkçe GPT-2 | 0,69 | 0,107 | 0,002 | 24,64 | 0,486 | 0,254 | 0,263 / 0,241 / 0,257 |

| GPT-2'li model − ResNet-50, ana nesne F1 | Fark | %95 güven aralığı | Sonuç |
|---|---:|---:|---|
| VRSBench | −0,101 | −0,122 – −0,079 | daha düşük |
| RSICD | −0,026 | −0,054 – 0,003 | ayırt edilemedi |

- **Kurala göre "kazandırdı" yazılamaz.** VRSBench'te üç tohumun üçü de ResNet-50'nin en düşük tohumunun altında.
- **Model görüntüye bakıyor:** yanlış görüntüyle F1 0,532'den 0,115'e iniyor (ResNet-50'de 0,134). Boş yanıt ve eğitim cümlesi kopyası yok.
- **Daha tekdüze yazıyor:** 500 görüntüde ortalama 360 farklı metin (ResNet-50'de 472). "GoogleEarth" tohum 43'te 500 yanıtın 445'inde
  geçiyor (ResNet-50'de 447).
- **Neden düştüğü ölçülmedi.** Karşılaştırma tam eşit de değil: GPT-2 için 3 hız, ResNet-50 için 24 ayar denendi; bağlantı tek doğrusal
  katman. Sonuç "hazır dil modelleri yararsız" demek değildir, "bu bağlama biçimi 4.500 örnekle kazandırmadı" demektir. Sınır gereği yeni
  eğitim yapılmaz.
- **Tez için:** önerideki sözü karşılayan ana sonuç ince ayarlı Qwen3-VL-4B'dir (Ç6). S1'in modeli değişmedi.

Çıktılar Drive'da: `outputs/resnet50_gpt2/` (6 eğitimin ağırlığı ve özeti, `test/` metinleri, `son_test.json`).

`notebooks/18_resnet50_gpt2.ipynb` (T4) ya da:

```bash
G="--data <deney>/data --feature-cache /content/ozellik --work /content/gpt2 --out <Drive>/outputs/resnet50_gpt2"
python -m src.captioning.gpt2_trial dene $G                                  # 100 örnek; seçime girmez
python -m src.captioning.gpt2_trial ara  $G
python -m src.captioning.gpt2_trial egit $G
python -m src.captioning.gpt2_trial olc  $G --outputs <Drive>/outputs
```

## Olay sınıflandırıcısı ve olaylı ilk rapor (Çağatay)

**Sınıflandırıcı (E17, 30 Aralık 2026; 31 Aralık'ta yerine büyük CLIP geçti, aşağıda):** Asıl dosya ekip klasöründe: `outputs/events/2026-12-16_clip-vit-base-patch16_ayar/classifier.joblib`
(16 kare, ortalama, C=300, ağırlıksız). Yanında sonuç dosyası olmadığı için 1.391 test videosunun özellikleri yeniden çıkarılıp ölçüldü:
doğruluk 0,8167 (1.136 doğru), makro-F1 0,8275, ilk üçte 0,9432. Tezdeki değerlerle aynıdır; ayar araması yinelenmedi. En zayıf sınıflar
koşu (F1 0,483) ve trafik kazası (0,630). Kare başı özellikler `outputs/events/features/` içinde, E12'de yeniden kullanılabilir.
Dosya scikit-learn 1.10.0 ile yazıldı; Colab'da hazır gelen 1.6.1 ile açılınca hata verir, bu yüzden `requirements.txt` en az 1.10 ister.

**İlk rapor (E2):** `TrafficCollision_034`, hazır betimleme + olay + YOLO11m (tohum 42) + ByteTrack; bütün adımlar tamamlandı. Drive
`outputs/ilk_rapor/TrafficCollision_034/hat/`. Tek videodur, başarım ölçüsü değildir. Karşılaştırmayı yapay zekâ (Claude) altı kareye
bakarak yaptı:

| Bilgi | Raporda | Videoda | Sonuç |
|---|---|---|---|
| Olay | Polis kovalamacası (0,94) | Trafik kazası | **Yanlış ve güveni yüksek.** Trafik kazası üçüncü sırada (0,01) |
| Araç | 8 otomobil + 1 kamyon | 9 araç | Toplam doğru. Beyaz pikap kamyon, gri pikap otomobil sayıldı |
| Yaya | 3 | 3 kişi | Sayı doğru görünür, içeriği yanlıştır: biri trafik ışığı, siyah otomobilin yanındaki iki kişiden biri kaçırıldı |
| Kamyonet | "BELİRSİZ, nesne takibi yapılmadı" | Koyu renkli bir minivan | Takip yapıldı. Tek karede kamyonet denen araç, otomobil sayılan `t4` izidir; iki sınıfta birden geçer |
| Betimleme | Kavşak, araçlar, siyah otomobilin yanında birkaç kişi | – | Genel olarak doğru, kazadan söz etmez |

- **CenterNet'li ilk rapora göre:** Üç kişiden ikisi artık bulunuyor. Trafik ışığının yaya sanılması ve pikapların sınıfı düzelmedi.
- **Olay hatası güven sınırıyla elenemez:** yanlış sonucun skoru 0,94. Rapor olayı kesin bilgi gibi yazıyor.

### Daha büyük CLIP (E12, 31 Aralık 2026)

**Sonuç: büyük model belirgin olarak daha iyi; sistemde artık o kullanılıyor (Özkan'ın kararı, 31 Aralık).** Dosyası:
`outputs/events/buyuk_clip/classifier_clip-vit-large-patch14.joblib`. Eğitim videolarındaki çapraz doğrulamada da öndeydi (0,9526 ve 0,9266).
S3 dosyaları 31 Aralık'ta bu modelle yeniden üretildi; S4 ve S5 onlardan başlar.
Kurallar sonuçlardan önce yazıldı: ayarlar yalnızca eğitim videolarında (1.473) 5 katlı çapraz doğrulamayla seçildi, 1.391 test videosu
bir kez ölçüldü. Deneme sayısı iki modelde aynı (312 ayar). Büyük model `openai/clip-vit-large-patch14`.

| Model | Çapraz doğrulama makro-F1 | Test doğruluğu | Test makro-F1 | İlk üçte | Koşu F1 | Trafik kazası F1 | CLIP süresi (16 kare, T4) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Önceki (ViT-B/16) | – | 0,8167 | 0,8275 | 0,9432 | 0,483 | 0,630 | 0,12 sn |
| ViT-B/16, yeniden aranan | 0,9266 | 0,8174 | 0,8284 | 0,9432 | 0,467 | 0,645 | 0,12 sn |
| **ViT-L/14** | **0,9526** | **0,8555** | **0,8625** | **0,9662** | **0,553** | **0,703** | 0,22 sn |

- **Fark (ViT-L/14 − önceki, aynı videolar):** makro-F1 +0,035 (%95 aralık 0,017–0,053), doğruluk +0,039 (0,022–0,056). Büyük
  model 97 videoda tek başına doğru, eski model 43 videoda.
- **Hareket özelliği işe yaramadı:** Art arda gelen kareler arasındaki fark (`mean_diff`) iki modelde de düz ortalamayı geçmedi
  (0,9238 ve 0,9266; 0,9495 ve 0,9526). İkisinde de seçilen: 16 kare, ortalama, C=300, ağırlıksız.
- **25 sınıfın 22'sinde F1 arttı.** Gerileyenler: araba yarışı (0,810 → 0,757), parti, deprem sonrası hasar.
- **Koşu hâlâ en zayıf sınıf:** 86 koşu videosunun 34'ü doğru; 19'u geçit töreni, 15'i "olay yok" sanılıyor.
- **Güvenli hatalar bitmedi:** Yanlış sayısı 255'ten 201'e indi, ama güveni 0,90 ve üstü olan yanlışlar 43'ten 52'ye çıktı. Olay hatası
  bu modelde de yalnızca güven sınırıyla elenemez.
- **Süre:** Video başına asıl zaman kareleri okumaktır (yaklaşık 1,4 sn), büyük modelin eklediği 0,1 sn'dir.

```bash
for m in openai/clip-vit-base-patch16 openai/clip-vit-large-patch14; do for s in train test; do
  python -m src.events.features --per-frame --clip-model $m --split $s; done; done
python -m src.events.compare_clip --current <mevcut classifier.joblib> --out <Drive>/outputs/events/buyuk_clip
```

Çıktılar Drive `outputs/events/buyuk_clip/`: `sonuc.json`, arama tabloları, test olasılıkları, `classifier_clip-vit-large-patch14.joblib`
(`src.events.predict --model` ile doğrudan çalışır).

### Tez ve demo örnekleri (Ç14, 31 Aralık 2026)

`gold_40` dışından altı örnek: iyi 10483_0000, 09577_0000 (VRSBench), Fire_003 (CapERA); hatalı 06891_0000 (VRSBench), desert_55 (RSICD),
TrafficCollision_034 (CapERA). Aday listesi sabit tohumla ve ana nesne F1'iyle çıkarıldı, son seçimi ve değerlendirmeyi görüntülere bakarak
yapay zekâ (Claude) yaptı; başarı oranını temsil etmezler. Çağatay 1 Ocak'ta
görüntülere baktı; ayırt edilmesi zor iki örnek (P0019_0004, park_66) değiştirildi, son altısını onayladı. Şekil ve demo raporları Drive `outputs/tez_ornekler/`.

- **Ölçünün sınırı:** 09577_0000'da model soğutma kulesini doğru gördü, referans "baca" dediği için ana nesne F1 sıfır.
- **Raporda kalan hatalar:** Uydu modeli aynı soğutma kulesini "depolama tankı" saydı (0,55) ve rapor kesin yazdı. 06891_0000'da betimleme
  üç yapının her birinde "birer tekne" diyor, tespit 6 gemi buluyor; çelişki kuralı "birer" ifadesini yakalamadı.

## Uydu görüntülerinde nesne tespiti (E6, Çağatay)

**Karar (30 Aralık 2026): kullanıyoruz.** Uydu görüntülerinde Ultralytics'in DOTA v1 ile eğitilmiş hazır `yolo11m-obb.pt` modeli
(15 sınıf, AGPL-3.0, biz eğitmedik), İHA videolarında bizim YOLO11m çalışır. Kanıt dosyasında `yolo11m-dota` yazar. Model eğik kutu
üretir, kanıta onu çevreleyen düz kutu yazılır. Rapor yalnızca **uçak, gemi, depolama tankı, beyzbol sahası ve tenis kortu**
sayısını kesin bildirir; öteki on sınıf bulunur ama sayısı BELİRSİZ kalır.

```bash
python -m src.detection.infer --config configs/detection_uydu.yaml --source g.png --dataset vrsbench --out kanit.json
# S4, uydu görüntüleri (src.evidence.batch içinde):
#   --image-cmd "python -m src.detection.infer --config configs/detection_uydu.yaml --source {media} --merge {in} --out {out}"
python -m src.detection.satellite_eval --annotations Annotations_val.zip --images Images_val.zip --out outputs/uydu_tespit --visdrone <best.pt>
```

**Nasıl ölçüldü?** VRSBench'in kendi etiketleriyle; `vrs_eval_500` (ve içindeki `gold_40` görüntüleri) hiç kullanılmadı. Kutular
eksik olduğu için doğru sayı "How many ... are visible?" sorularının cevabından alındı: 3.990 görüntü, 4.103 soru. Görüntüler ikiye
bölündü, aynı büyük görüntünün parçaları aynı yarıda kaldı. Boyut (512 / 768 / 1024) ve sayım eşiği, ayar yarısında modelin
görmediği görüntülerle seçildi (839 soru): **512 piksel, 0,55**. Adaylar birbirine yakındı (ilk altısı 0,464–0,474).

Ölçüm yarısı. "En sık sayı": görüntüye bakmadan her sınıf için hep aynı sayıyı söylemek.

| Görüntüler | Soru | Tam sayı | En çok 1 fark | En sık sayı | Varsa bulma | Kutuların bulunanı |
|---|---:|---:|---:|---:|---:|---:|
| DIOR (model görmedi) | 651 | %56 | %81 | %44 | %79 | %76 |
| DOTA v2'de eklenenler (görmedi) | 118 | %4 | %28 | %28 | %19 | %37 |
| DOTA v1, `P0000`–`P2805` (görmüş olabilir) | 1.155 | %42 | %76 | %37 | %70 | %77 |

| Sınıf (modelin görmediği görüntüler) | Soru | Tam sayı | En sık sayı | Varsa bulma | Raporda kesin yazılan | Bunların doğrusu |
|---|---:|---:|---:|---:|---:|---:|
| Uçak | 47 | %83 | %51 | %96 | 45 | %87 |
| Depolama tankı | 49 | %78 | %41 | %96 | 47 | %81 |
| Beyzbol sahası | 41 | %76 | %56 | %88 | 36 | %86 |
| Tenis kortu | 121 | %58 | %46 | %98 | 114 | %60 |
| Gemi | 85 | %44 | %42 | %79 | 67 | %55 |
| Taşıt (büyük + küçük) | 224 | %50 | %33 | %67 | – | – |
| – aynı sorularda bizim İHA modeli | 224 | %19 | %33 | %45 | – | – |
| Basketbol sahası | 35 | %69 | %60 | %74 | – | – |
| Köprü | 53 | %15 | %55 | %27 | – | – |
| Küçük taşıt | 84 | %1 | %27 | %18 | – | – |

- **Veri karışması:** Modelin görmüş olabileceği DOTA v1 görüntülerinde sonuç, hiç görmediği DIOR'dan iyi değil. Ezber belirtisi yok;
  gruplardaki sınıflar farklı olduğu için bu kesin bir kanıt da değildir.
- **Asıl zayıflık küçük nesneler:** küçük taşıt sorularında model taşıtların çoğunu kaçırır; DOTA v2 grubunun düşük sonucu da büyük ölçüde bundan görünüyor.
- **Tam sayı oranı bazı sınıflarda olduğundan düşük görünür.** Sayısı tutmayan 8 tenis kortu örneğinin 7'sinde kenarda yarım kalan ya da
  cevapta sayılmayan kortlar da var ve model onları buluyor. Bu yüzden VRSBench'in cevabı da tam doğru kabul edilmemeli.
- **Gözle bakış (24 görüntü, bakan yapay zekâ: Claude; insan değerlendirmesi değildir):** 9'unda sayı cevapla aynı, 1'inde model daha
  doğru, 1'inde soru sorunlu (iki otomobile "large vehicle" denmiş), 13'ünde model eksik. Kaçırılanlar: büyük savaş
  gemisi, uzun köprü, basketbol sahaları, küçük taşıtlar.
- **Ölçülemeyen:** Olmayan nesneyi "var" deme oranı. "Hiç yok" cevaplı uygun soru yalnızca birkaç tane.
- **İlk sonuçtan sonra eklenen iki kural** (boyutu ve sayım eşiğini değiştirmedi): kutu eşleşmesinde merkez koşulu ve kesin yazmak için
  "ayar yarısındaki en az 20 sayının yarısı doğru" koşulu. Kesin yazılanların doğruluğu bu yüzden tamamen tarafsız bir ölçüm değildir.
- **Rapora etkisi:** Model köprüyü ve küçük taşıtı sık kaçırdığı için bu sınıflarda bulamaması, betimlemeyle çelişki sayılmaz
  ("Betimlemenin cümle cümle denetimi" bölümü).

Çıktılar Drive `outputs/uydu_tespit/`: `sonuc.json`, her boyutun tahminleri, bakılan görüntüler (`goz_*.jpg`) ve örnek kanıt
(`ornek_08262/kanit.json`: iki uçak, rapor "Uçak: 2 adet").

## YOLO sürümleri: YOLO11, YOLO12 ve YOLO26

**Durum (1 Ocak 2027):** Sürüm karşılaştırması, ayar araması, doğrulama ve görüntü boyutu denemeleri bitti. Seçilen model
YOLO26m, bugünkü ayar, 960 piksel. 20 turluk tam eğitimler sürüyor.
Sistemde hâlâ eski YOLO11m var; değişiklik kararı 20 turluk tam eğitimden sonra verilir.

Bu bölümdeki kurallar sonuçlar görülmeden yazıldı. 8'li yığınla YOLO12m T4'ün
belleğine sığmadı; 1. kural gereği üç sürüm de 4'lü yığınla eğitildi (4 ile en yüksek bellek YOLO12m'de 8,8 GB, YOLO26m'de 6,1 GB).

**Neden:** Tespitte yalnızca YOLO11m denendi ve ayar araması yapılmadı. Danışmanımız öteki sürümlerin de denenmesini istedi.
ResNet için izlenen sıra burada da izlenir: önce sürüm karşılaştırması, sonra ayar araması, tohumla doğrulama ve en sonda
bir kez test.

| Sürüm | COCO mAP50-95 (640 piksel) | Parametre | Karar |
|---|---:|---:|---|
| [YOLO11m](https://docs.ultralytics.com/models/yolo11/) | 51,5 | 20,1 M | Bugünkü model, karşılaştırmanın temeli |
| [YOLO12m](https://docs.ultralytics.com/models/yolo12/) | 52,5 | 20,2 M | Denendi, elendi; Ultralytics sayfası eğitimin kararsız olabileceği ve çok bellek isteyebileceği konusunda uyarıyor |
| [YOLO26m](https://docs.ultralytics.com/models/yolo26/) | 53,1 | 20,4 M | Denendi, ayar aramasına geçti; ağırlığı yayımlanmış en yeni sürüm |
| [YOLO13](https://arxiv.org/abs/2506.17733) | – | – | Şimdilik yok: orta boyu yayımlanmadı, ayrı bir kod deposu ister |
| [YOLO27](https://docs.ultralytics.com/models/yolo27/) | 56,4 (ön sonuç) | 24,6 M | Denenemez: duyuruldu, ağırlıkları yayımlanmadı (Aralık 2026) |

### Yayımlanmış sonuçlar ve eksiklerimiz

Aşağıdaki sayılar VisDrone'un **görüntü** bölümündendir (DET). Biz video bölümünü (MOT) kullanıyoruz; veri, ölçüm kareleri,
görüntü boyutu ve eğitim süresi farklı olduğu için bizim sayılarla doğrudan karşılaştırılmaz.

| Kaynak | Ayar | Model | mAP50 | mAP50-95 |
|---|---|---|---:|---:|
| [Model kartı](https://huggingface.co/dronefreak/visdrone-yolov11m) | 1280 piksel, test bölümü | YOLO26m | 49,1 | 29,2 |
| | | YOLO11m | 48,0 | 28,6 |
| [PT-DETR makalesi](https://arxiv.org/pdf/2510.26630) | 640 piksel, 300 tur | YOLO11m | 36,4 | 25,9 |
| | | YOLO12m | 35,3 | 25,5 |
| Bizim (MOT, ayrılan 6 dizi) | 960 piksel, 8 tur | YOLO11m | 41,6 | 25,4 |
| | 960 piksel, 20 tur (kullanılan) | YOLO11m | 42,1 | 24,6 |

- **Sürüm farkları küçük:** Yayımlanmış iki karşılaştırmada fark 0,4 ve 0,7 puan. Bizim iki YOLO11m eğitimimiz de
  birbirinden 0,8 puan ayrı. Tek eğitimle sürüm seçilemez; her sürüm üç tohumla eğitilir.
- **Ayar araması yok:** Öğrenme hızı ve veri çoğaltma ayarları kütüphanenin varsayılanında kaldı.
- **Küçük nesneler zayıf:** Seçilen modelde yaya 0,179, bisiklet 0,037; otomobil 0,591. 1280 piksel o sırada denenmemişti; sonucu aşağıda.
- **Doğrulama verisi az:** 6 dizi, 152 kare. Tenteli üç tekerlekli araç bu karelerde hiç yok, puanı hesaplanamaz.

### Sürüm karşılaştırmasının sonucu

9 eğitim, 10 tur, 960 piksel, aynı ayarlar, Colab T4. Ölçüm ayrılan 6 dizide (152 kare); **test sonucu değildir.**

| Sürüm | Tohum 42 | Tohum 43 | Tohum 44 | mAP50-95 ort. | mAP50 ort. | En iyi turlar | Kare başına ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO26m | 0,2614 | 0,2635 | 0,2483 | **0,2578** | 0,4318 | 10, 5, 5 | 27,0 |
| YOLO11m | 0,2423 | 0,2308 | 0,2395 | 0,2375 | 0,3947 | 5, 8, 9 | 26,2 |
| YOLO12m | 0,2345 | 0,2356 | 0,2375 | 0,2358 | 0,3950 | 5, 5, 6 | 34,1 |

| Sınıf (mAP50-95 ort.) | YOLO26m | YOLO11m | YOLO12m |
|---|---:|---:|---:|
| Yaya | 0,202 | 0,163 | 0,163 |
| İnsan (people) | 0,140 | 0,092 | 0,092 |
| Bisiklet | 0,067 | 0,068 | 0,043 |
| Otomobil | 0,589 | 0,599 | 0,559 |
| Minibüs (van) | 0,149 | 0,109 | 0,146 |
| Kamyon | 0,154 | 0,109 | 0,140 |
| Üç tekerlekli | 0,291 | 0,296 | 0,298 |
| Otobüs | 0,496 | 0,464 | 0,478 |
| Motosiklet | 0,230 | 0,237 | 0,203 |

- **YOLO26m, YOLO11m'den daha iyi:** Ortalama kazanç 0,0202, tohumlar arasındaki en büyük oynama 0,0152. Üç tohumda da
  önde (+0,0192, +0,0327, +0,0089). Kazancın çoğu yaya, insan, minibüs, kamyon ve otobüsten geliyor; otomobil,
  bisiklet, üç tekerlekli ve motosiklette ilerleme yok. Kare başına süre neredeyse aynı.
- **YOLO12m elendi:** YOLO11m'e göre fark −0,0017, daha iyi olduğu gösterilemedi; üstelik daha yavaş ve daha çok bellek istiyor.
- **Sınırı:** Sonuç bu ayarlar, 10 tur ve 6 dizi için geçerlidir. İki sürüm kendi en iyi ayarıyla henüz yarışmadı.

### Ayar aramasının sonucu

10 eğitim, tohum 42, 10 tur, 960 piksel. mAP50-95, ayrılan 6 dizi (152 kare); **test sonucu değildir.**

| Deneme | Değişen | YOLO26m | YOLO11m |
|---|---|---:|---:|
| Bugünkü ayar | – | 0,2614 | 0,2423 |
| Düşük hız | AdamW 0,00024 | 0,2603 | **0,2593** |
| Yüksek hız | AdamW 0,0021 | 0,2324 | 0,2349 |
| MuSGD | hız 0,01 | **0,2683** | 0,2441 |
| Ölçek | 0,5 yerine 0,9 | 0,2583 | 0,2310 |
| Mixup | 0,1 | 0,2563 | 0,2170 |

- **Doğrulamaya geçen:** YOLO26m'de MuSGD (+0,0069), YOLO11m'de düşük hız (+0,0170).
- **Henüz karar değil:** Tek tohumun sonucu. Bugünkü ayarda tohumlar arasındaki oynama YOLO26m'de 0,0152, YOLO11m'de 0,0115;
  YOLO26m'deki kazanç bunun altında. Kararı tohum 43 ve 44 verir.
- **İki sürümde de işe yaramayanlar:** Yüksek hız, ölçek 0,9 ve mixup puanı düşürdü.

### Doğrulama ve sürüm kararı (31 Aralık)

**Seçilen: YOLO26m, bugünkü ayar** (AdamW, hız 0,000714). 1280 piksel, P2 ve 20 turluk eğitim bununla yapılır.
mAP50-95, ayrılan 6 dizi, 10 tur, 960 piksel; test sonucu değildir.

| Sürüm | Ayar | Tohum 43 | Tohum 44 | Ortalama |
|---|---|---:|---:|---:|
| YOLO26m | **Bugünkü** | 0,2635 | 0,2483 | 0,2559 |
| YOLO26m | MuSGD, hız 0,01 | 0,2611 | 0,2623 | 0,2617 |
| YOLO11m | Bugünkü | 0,2308 | 0,2395 | 0,2352 |
| YOLO11m | Düşük hız, 0,00024 | 0,2640 | 0,2404 | 0,2522 |

- **Yeni ayarlar kuralı geçmedi:** YOLO26m'de kazanç 0,0058, tohum oynaması 0,0152. YOLO11m'de kazanç 0,0170, oynama 0,0236.
  İki sürümde de bugünkü ayar kaldı.
- **Sürüm kuralı geçti:** YOLO26m, YOLO11m'den 0,0208 yüksek; tohum oynaması 0,0152.
- **Sınırı:** YOLO11m'in düşük hızı üç tohumun üçünde de bugünkü ayardan yüksekti ve YOLO26m ile arasındaki fark yalnızca 0,0037.
  Kazanç tohumdan tohuma çok değiştiği için kural gereği alınmadı. Bu yüzden "YOLO26m, YOLO11m'in her ayarından belirgin iyidir"
  denemez; karşılaştırma iki sürümün bugünkü ayarı içindir. Kural sonuçlardan önce yazıldı, değiştirilmedi.
- YOLO26m MuSGD, tohum 44'ün eğitimi 5. turdan sonra bağlantı kopunca yeni oturumda kaldığı turdan sürdürüldü.

### Görüntü boyutu ve küçük nesne katmanı kararı (1 Ocak)

**Seçilen: YOLO26m, 960 piksel.** 1280 piksel ve P2 "daha iyi" kuralını geçmedi. 20 turluk eğitim 960 pikselle yapılır.
Ölçü mAP50-95, ayrılan 6 dizi, 10 tur; test sonucu değildir.

| YOLO26m | Tohum 42 | Tohum 43 | Tohum 44 | Ortalama | mAP50 ort. | Kare başına ms (T4) |
|---|---:|---:|---:|---:|---:|---:|
| **960 piksel** | 0,2614 | 0,2635 | 0,2483 | 0,2578 | 0,4318 | 27,0 |
| 1280 piksel | 0,2663 | 0,2699 | 0,2599 | 0,2654 | 0,4407 | 46,3 |
| P2, 960 piksel | 0,2358 | 0,2387 | 0,2326 | 0,2357 | 0,4198 | 34,7 |

Sınıflara göre mAP50-95, üç tohumun ortalaması:

| Sınıf | 960 | 1280 | P2 |
|---|---:|---:|---:|
| Yaya | 0,202 | 0,190 | 0,171 |
| İnsan (people) | 0,140 | 0,164 | 0,129 |
| Bisiklet | 0,067 | 0,058 | 0,072 |
| Otomobil | 0,589 | 0,569 | 0,580 |
| Minibüs (van) | 0,149 | 0,196 | 0,143 |
| Kamyon | 0,154 | 0,147 | 0,158 |
| Üç tekerlekli | 0,291 | 0,346 | 0,279 |
| Otobüs | 0,496 | 0,488 | 0,362 |
| Motosiklet | 0,230 | 0,231 | 0,226 |

- **1280 pikselin kazancı gösterilemedi:** Üç tohumda da 960'tan yüksek, ama ortalama kazanç 0,0076 ve tohum oynaması 0,0152.
  Bu, "1280 işe yaramaz" demek değildir; üç tohumla kanıtlanamadı. Kare başına süresi de 1,7 kat.
- **Artış küçük nesnelerin hepsinde değil:** Minibüs, üç tekerlekli ve insan sınıfları yükseldi; yaya ve bisiklet düştü.
- **P2 üç tohumda da düşük:** Ortalama fark −0,0221. Ağırlığının yalnızca bir bölümü hazır geldiği için sonuç 10 turluk eğitimle
  sınırlıdır; uzun eğitimde ne olacağını göstermez.
- P2, tohum 42'nin eğitimi 2. turdan sonra bağlantı kopunca yeni oturumda 3. turdan sürdürüldü.
- **En iyi turlar (tohum 42, 43, 44):** 1280 pikselde 7, 8, 1; P2'de 7, 8, 9. Tohum 44'ün 1280 eğitiminde sonraki dokuz tur ilk turu
  geçemedi; o satırdaki ağırlık tek turluktur ve 1280'in sınıf puanlarını da etkiler. Kayıtlar Drive `outputs/yolo_tam/` içinde.

### Seçim kuralları

**Ortak kurallar:** Ölçü, ayrılan 6 dizide bütün sınıfların mAP50-95 ortalamasıdır; CenterNet ile aynı kodla hesaplanır.
Eğitimin kendi içinde en iyi tur da bu karelerle seçildiği için puanlar biraz iyimserdir; bu bütün adaylarda aynıdır.
"Daha iyi" denmesi için ortalama kazancın, iki tarafın tohumlar arasındaki en büyük oynamasından fazla olması gerekir.

1. **Sürüm karşılaştırması (9 eğitim):** YOLO11m, 12m ve 26m; tohum 42, 43, 44; 10 tur, 960 piksel, aynı ayarlar
   (`configs/yolo_surum.yaml`). Ortalaması en yüksek iki sürüm sonraki adıma geçer. Biri belleğe sığmazsa üçü de daha küçük
   aynı yığınla eğitilir. Eğitimi sayısal hata yüzünden tamamlanamayan sürüm elenir ve bu yazılır.
2. **Ayar araması (iki sürümde ayrı ayrı):** Bugünkü ayardan başlanır, her denemede tek şey değişir (tohum 42):
   AdamW hızı 0,00024 ve 0,0021; MuSGD, hız 0,01; ölçek oynatma 0,5 yerine 0,9; görüntü karıştırma (mixup) 0,1.
   En iyi deneme, tohum 43 ve 44 ile bugünkü ayara karşı doğrulanır. Kazanç gösterilemezse bugünkü ayar kalır.
   İki sürüm arasında, seçilen ayarlarıyla tohum 43 ve 44 ortalaması yüksek olan seçilir; YOLO11m bu iki sürümden biriyse
   yerine öteki ancak "daha iyi" kuralını geçerse konur.
3. **Küçük nesneler:** Seçilen sürüm ve ayarla 1280 piksel, üç tohum. YOLO26 seçilirse küçük nesneler için ek çıktı katmanı
   (P2) da denenir; kütüphanede hazır tanımı var ama eğitilmiş ağırlığı yok. 1280 kazansa bile kare başına süresi yazılır.
   Ayrıntılar (30 Aralık, bu aşamanın hiçbir eğitimi başlamadan yazıldı): P2 960 pikselde denenir, 1280 ile birleştirilmez.
   İkisi de seçilen ayarın 960 pikseldeki üç tohumuyla karşılaştırılır; "daha iyi" kuralını geçenlerden ortalaması yüksek
   olan alınır, geçen yoksa 960 kalır. T4'e 4'lü yığınla sığmayan aday denenmez ve bu yazılır. P2'de COCO ağırlığının
   yalnızca bir bölümü aktarılabilir (m boyda 21,1 milyon parametrenin 12,6 milyonu), kalanı baştan öğrenilir. 10 turda
   geçememesi, P2'nin uzun eğitimde de işe yaramayacağını göstermez.
4. **Tam eğitim:** Seçilen model ve bugünkü ayarlı YOLO11m, 20 turla ve üçer tohumla eğitilir. Kazanç gösterilemezse YOLO11m
   kalır. Sistemde doğrulama puanı en yüksek tohum kullanılır. Mozaik, 10 turdaki gibi son yarıda kapalıdır. Seçilen model
   bugünkü ayarlı YOLO11m'in kendisi çıkarsa yeniden eğitilmez.
5. **Takip ve sayım:** Takip ayarı ve raporun güven sınırı seçilen modelle yeniden bulunur.
   Kuralları "Takip ayarı" bölümünde.
6. **Son test:** Resmî doğrulama bölümünün hiç kullanılmamış 7 dizisinde bir kez; eski YOLO11m, yeni model ve CenterNet
   yan yana. Üç tohumun ortalaması ve her biri verilir. Test puanı hiçbir seçimi değiştirmez.

### Eğitimleri üç bilgisayara bölme

Uzun eğitimler aynı anda üç Colab hesabında çalışır. Bir aşama, önceki aşamanın kararı verilmeden başlamaz.
Tek istisna bugünkü ayarlı YOLO11m'in 20 turluk eğitimidir (tablodaki "ara iş"): hiçbir karara bağlı değildir, ayar
aramasındaki payı biten hemen ona geçer.

| Aşama | Özkan | Çağatay | Eyüp |
|---|---|---|---|
| 1. Şimdi | Sürüm karşılaştırmasının son eğitimleri | ResNet-50 + Türkçe GPT-2, 6 eğitim (Ç12) | CenterNet, 20 tur (E8) |
| 2. Ayar araması, YOLO26m ve YOLO11m, tohum 42 (10 eğitim) | Ölçek 0,9 ve mixup 0,1; iki sürümde (4) | MuSGD 0,01; iki sürümde (2) | AdamW 0,00024 ve 0,0021; iki sürümde (4) |
| Ara iş: bugünkü ayarlı YOLO11m, 20 tur (3 eğitim) | Tohum 42 | Tohum 44 | Tohum 43 |
| 3. Doğrulama, tohum 43 ve 44 (4 eğitim) | YOLO26m (2), YOLO11m (2; 31 Aralık'ta Eyüp'ten geçti) | – | – |
| 4. 1280 piksel ve P2 (6 eğitim) | Tohum 42 (2), tohum 43 (2; 31 Aralık'ta Eyüp'ten geçti) | Tohum 44 (2) | – |
| 5. Seçilen model, 20 tur (3 eğitim) | Tohum 42 | Tohum 44 | Tohum 43 |

Sonuçların karşılaştırılabilir kalması için:

- **Bir eğitimi tek kişi çalıştırır.** İki bilgisayar aynı eğitimi başlatırsa Drive'daki yarım kayıtlar birbirini bozar.
- Bütün YOLO eğitimleri Colab T4'te, 4'lü yığınla ve `configs/yolo_surum.yaml` içindeki kütüphane sürümüyle yapılır.
  Başka ekran kartı kullanılacaksa önce Özkan'a sorulur.
- Paylar `configs/yolo_ayar.yaml` içinde yazılı; `16_yolo_ayar_arama.ipynb` yalnızca `KISI` değerindeki kişinin payını
  çalıştırır. Drive'daki kaydı son 40 dakikada yazılmış bir eğitim başka oturumda başlatılırsa program durur.
- Kod her aşamanın başında `main`'den alınır, aşama bitene kadar değiştirilmez.
- Resmî doğrulama zip'i eğitim yapılan oturuma indirilmez; veri "50 / 6" dizi vermeli.
- Çıktılar ekip klasörüne yazılır. Karar, aşamadaki bütün eğitimler bitince tek tabloyla verilir; ara puana bakıp
  deneme eklenmez veya çıkarılmaz.
- 15 numaralı defter (`version_trial`) payları ayırmaz; onu yalnızca Özkan çalıştırır.

### Çalıştırma

`notebooks/15_yolo_surumleri.ipynb` (ekran kartı gerekir) ya da:

```bash
python -m src.detection.visdrone_to_yolo --config configs/detection.yaml   # yalnızca visdrone_train inmiş olmalı
python -m src.detection.version_trial --probe --work /content/yolo_deneme --out <Drive>/yolo_surum   # bellek ve süre
python -m src.detection.version_trial --work /content/yolo_surum --out <Drive>/yolo_surum
```

Ayar araması ve doğrulama `notebooks/16_yolo_ayar_arama.ipynb` ile (`D="--out <Drive>/yolo_ayar --base-out <Drive>/yolo_surum"`):

```bash
python -m src.detection.hyper_trial ara     --kisi eyup --work /content/yolo_ayar $D   # kişinin payı
python -m src.detection.hyper_trial tablo   $D                                         # 10 eğitim bitince
python -m src.detection.hyper_trial dogrula --kisi eyup --work /content/yolo_ayar $D   # tohum 43 ve 44
python -m src.detection.hyper_trial karar   $D                                         # 4 eğitim bitince
```

20 turluk eğitimler, 1280 piksel ve P2 `notebooks/17_yolo_boyut_tam.ipynb` ile (`D="--out <Drive>/yolo_tam --search-out <Drive>/yolo_ayar --base-out <Drive>/yolo_surum"`):

```bash
python -m src.detection.final_trial bellek      --work /content/yolo_bellek $D            # adaylar T4'e sığıyor mu
python -m src.detection.final_trial temel       --kisi eyup --work /content/yolo_tam $D   # YOLO11m, 20 tur; karar beklemez
python -m src.detection.final_trial boyut       --kisi eyup --work /content/yolo_tam $D   # 1280 piksel ve P2
python -m src.detection.final_trial boyut-karar $D
python -m src.detection.final_trial secilen     --kisi eyup --work /content/yolo_tam $D   # seçilen model, 20 tur
python -m src.detection.final_trial karar       $D                                        # sistemde kalacak ağırlık
```

Dizi ayrımı 50 / 6 değilse, kütüphane sürümü farklıysa veya kütüphane bellek yetmediği için yığını kendiliğinden küçültürse
komut durur. Oturum kapanırsa aynı komut son turdan sürer. Çıktılar: `surumler.json`, `surumler.md`, dokuz ağırlık.

## Takip ayarı: ByteTrack, BoT-SORT ve SORT (E3, E7)

**Durum (30 Aralık 2026): kod hazır, arama başlamadı.** YOLO modeli seçilince çalıştırılır. Aşağıdaki kurallar yeni modelin
hiçbir takip sonucu görülmeden yazıldı. Eski modelle bu 6 dizide alınan sonuçlar biliniyordu.

**Neden yeniden?** Bugünkü ayar eski YOLO11m'in kutularıyla seçildi. O modelle hiç ayarlanmamış BoT-SORT bile ayarlı ByteTrack'e
çok yakın çıktı (6 dizide IDF1 0,696 ve 0,690). Öneride söz verilen SORT ise hiç ölçülmedi.

1. **Aynı koşullar:** Üç takipçi de aynı modelin aynı kutularıyla, aynı 3 ayar ve 3 test dizisinde ölçülür. Bu 6 diziyi model
   eğitimde görmedi, ama modelin kendi ayarı bu dizilerle seçildi; puanlar biraz iyimserdir.
2. **Arama yalnızca ayar dizilerinde yapılır.** Ölçü IDF1, eşitlikte MOTA; sayım süzgeçlerinde sayım hatası. ByteTrack ve BoT-SORT
   aynı ızgarayla (127'şer deneme), daha az ayarı olan SORT kendi ızgarasıyla (61 deneme) aranır: `configs/tracking.yaml` > `tune`.
   Izgaranın ucunda kalan değer yazılır, sonuca bakıp ızgara genişletilmez.
3. **Kullanılacak takipçi de ayar dizilerinde seçilir.** ByteTrack'in yerine öteki ancak IDF1'i hem toplamda hem de 3 dizinin en az
   2'sinde daha yüksekse geçer. Geçen birden çoksa IDF1'i en yüksek olan alınır, geçen yoksa ByteTrack kalır.
4. **Test dizileri en sonda ölçülür** ve hiçbir seçimi değiştirmez. Her takipçinin varsayılan ve seçilen ayarı birlikte yazılır.
5. **Sınırı:** 3 ayar dizisi azdır, küçük farklar "daha iyi" diye yazılmaz. Tarafsız sonuç, resmî 7 dizideki son testtir (E9).

**Takipçiler:**
- **BoT-SORT** (Ultralytics) kameranın hareketini karelerden hesaplayıp izleri ona göre kaydırır. Bu hesap kutulara bağlı olmadığı
  için dizi başına bir kez yapılıp saklanır. Görünüm modeli kapalıdır (kütüphanenin varsayılanı); açmak ayrı bir model ister.
- **SORT** makaledeki tarife göre yazıldı (`src/tracking/sort.py`). Yazarların GPL-3.0 lisanslı kodu alınmadı; yalnızca makalede
  verilmeyen gürültü değerleri ve varsayılan ayarlar (1 / 3 / 0,3) oradandır.

`notebooks/11_takip_sayim.ipynb` ya da:

```bash
python -m src.tracking.tune --weights <best.pt> --imgsz <modelin boyutu> --trackers bytetrack botsort sort --tag secilen
```

Çıktı: `outputs/tracking/<tarih>_ayar_secilen/` (`ozet.csv`, `metrics.json`, her takipçinin arama tablosu ve ayar dosyası). Seçilen ayar
dosyası `configs/trackers/` altına, öteki değerler `configs/tracking.yaml` içine elle yazılır. `--trackers` verilmezse eskisi gibi
yalnızca ByteTrack aranır.

## Ortak tespit / takip / sayım değerlendirmesi

`src.eval.structured` tespit ve takip modüllerinden gelen değerlendirmeye hazır çıktıları okur:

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

## Küçük görüntü-dil modelinin Türkçe ince ayarı: QLoRA (Çağatay)

`notebooks/05_qlora_ince_ayar.ipynb` · ayarlar `configs/qlora.yaml` · kod `src/captioning/qlora.py`, `infer_vlm.py`, `vlm.py`.
Model: **Qwen3-VL-4B-Instruct** (Apache-2.0). Yedek Qwen2.5-VL-3B-Instruct "Qwen Research" lisanslı olduğundan ikinci sıradadır.

```bash
python -m src.captioning.infer_vlm --manifest <vrs_eval_500.jsonl> --out <deney>/egitimsiz/vrs_eval_500
python -m src.captioning.qlora --data <baseline>/data --out <deney>/deneme_100 --limit-train 100 --limit-val 20 --epochs 1
python -m src.captioning.qlora --data <baseline>/data --out <deney>/arama --search
python -m src.captioning.qlora --data <baseline>/data --out <deney>/egitim --learning-rate <seçilen>
python -m src.captioning.infer_vlm --manifest <vrs_eval_500.jsonl> --adapter <deney>/egitim/best --out <deney>/ince_ayarli/vrs_eval_500
```

- Eğitim ve doğrulama, ResNet modeliyle aynı 4.500 + 500 örnektir. Eğitimsiz ve ince ayarlı ölçümler aynı 4-bit
  niceleme ve istemle yapılır; istem büyük modelin VRSBench istemiyle aynıdır
  (`configs/captioning_kisa_e.yaml`).
- Yalnızca dil katmanlarının LoRA ağırlıkları eğitilir. Kayıp yalnızca betimleme metninde hesaplanır.
- Öğrenme hızı 1.000 örneklik kısa eğitimlerle ve yalnızca doğrulama kaybına göre seçilir.
- `--resume`, son kayıttan (en fazla 50 güncelleme geriden) sürdürür.
- **Sonucu okurken:** Eğitim metinlerinde de "GoogleEarth" gibi görüntüden bilinemeyecek ifadeler var. Eğitilen modeller
  bu kalıbı öğrenip puan kazanabilir; bu kazanç daha iyi betimleme demek değildir. Uydurma bilgi incelemesiyle birlikte okunmalı.
- Token sınırında (400) kesilen yanıt atılmaz; modelin gerçek çıktısı olarak puanlanır ve özette `truncated` altında
  sayılır. Atılsaydı model olduğundan iyi görünürdü. Aynı kural ince ayarlı modele de uygulanır.
- **30B ve ResNet'te kural farklıdır:** `batch` ve `infer_baseline` kesilen yanıtı kaydetmez; 30B'de o örnek yeniden
  istenir. 4B ile 30B karşılaştırılırken 4B'nin 17/500 kesilen yanıtının puana girdiği belirtilmelidir. Kesilme yalnızca
  `records/` kaydında ve özette yazar, kanıt dosyasında (`evidence`) işaretlenmez.

### Eğitimsiz ölçüm

2026-12-24, Colab T4, 4-bit, `caption_tr_kisa_e_v1`, açgözlü kod çözme. 500/500 ve 300/300 yanıt; 17 ve 6'sı token
sınırında kesildi (tekrar döngüsü). 14 ve 6 yanıtta yabancı alfabeden karakter var. Referans: `vrs_eval_500.jsonl`
(`f05b5632fe8e…`), `rsicd_eval_300.jsonl` (`da8e9092693f…`). Çıktılar: Drive `outputs/qlora_qwen3vl4b/egitimsiz/`.

| Veri | BLEU-4 | ROUGE-L | CIDEr | chrF | BERTScore-F1 | Ana nesne F1 |
|---|---:|---:|---:|---:|---:|---:|
| VRSBench 500 | 0,98 | 0,130 | 0,028 | 31,99 | 0,559 | 0,643 |
| RSICD 300 | 0,53 | 0,093 | 0,000 | 22,64 | 0,502 | 0,593 |

- VRSBench'te ana nesne F1 farkı: Qwen3-VL-30B'ye göre −0,034 (%95 güven aralığı −0,060 – −0,008); donmuş ResNet'e göre
  0,025 (−0,014–0,063) ve layer4'e göre 0,010 (−0,027–0,046), yani ResNet'lerden ayırt edilemez.
- RSICD'de donmuş ResNet'ten 0,328 (0,267–0,387) yüksektir. **30B ile RSICD karşılaştırması yapılmaz:** 4B üç cümlelik
  istemle (ortanca 58 kelime), 30B tek cümlelik istemle ölçüldü; uzun metinde daha çok nesne geçer.

### 100 örneklik deneme

100 eğitim, 20 doğrulama örneği, 1 tur, öğrenme hızı 0,0001. Doğrulama kaybı **2,615'ten 1,793'e** düştü; model kaydedilip
yeniden yüklendi. Ancak 10 doğrulama görüntüsünden **5'inde yanıt tekrar döngüsüne girip kesildi.** Kaybın düşmesi metnin
kullanılabilir olduğunu göstermez; bu yüzden öğrenme hızı aramasının çıktıları da okundu (aşağıda).

### Öğrenme hızı araması

2026-12-24, Colab T4, 82 dakika. İki hız, 1.000 eğitim örneği ve 1 tur; seçim yalnızca 500 doğrulama örneğinin kaybına
göre. Metinler tohum 7 ile seçilen aynı 20 doğrulama görüntüsünde üretildi; test görüntülerine bakılmadı.

| Model | Doğrulama kaybı | Kesilen yanıt | Yabancı alfabe | "GoogleEarth" geçen | Ortanca kelime |
|---|---:|---:|---:|---:|---:|
| Eğitimsiz | 2,608 | 1/20 | 1/20 | 0/20 | 62,5 |
| Öğrenme hızı 0,0001 | 1,321 | 0/20 | 0/20 | 20/20 | 28 |
| Öğrenme hızı 0,0002 | 1,265 | 0/20 | 0/20 | 20/20 | 25,5 |
| **Öğrenme hızı 0,0004 (seçilen, 2026-12-26)** | **1,228** | 0/20 | 0/20 | 20/20 | 27 |

- 100 örnekle görülen tekrar döngüsü 1.000 örnekte hiç görülmedi; o aşamada model yarım öğrenmişti.
- **İnce ayarlı modelin bütün yanıtları "GoogleEarth" ile başlar.** Bu bilgi görüntüden bilinemez, eğitim metinlerinden
  öğrenilmiştir. Asıl eğitimin metin puanları yükselirse bir kısmı bu kalıptan gelir; ana nesne F1 ve karıştırma denetimiyle
  birlikte okunmalıdır.
- **Sıra:** Önce 0,0001 ve 0,0002 karşılaştırıldı, 0,0002 ile asıl eğitim yapılıp testte ölçüldü; 0,0004 bundan sonra denendi.
  Kural 0,0004'ün sonucu görülmeden yazıldı: kaybı 1,265'ten düşükse asıl eğitim onunla yinelenir ve iki asıl eğitimden
  **doğrulama kaybı düşük olan** seçilir, test puanına bakılmaz, iki sonuç da yazılır.
- Seçilen hız yine denenen aralığın üst ucudur. Asıl eğitimde kazanç küçük olduğundan (1,037 → 1,020) daha yükseği denenmedi.

### Asıl eğitim ve son ölçüm

2026-12-24/26, Colab T4, 4.500 eğitim + 500 doğrulama örneği, 2 tur, tek tohum. 0,0004 eğitimi 650. adımda kesildi ve aynı
ayarla son kayıttan sürdürüldü. Referanslar, istem ve puanlama eğitimsiz ölçümle aynıdır. Günlük: `outputs/c6_gunluk.txt`.

| Öğrenme hızı | Doğrulama kaybı: önce | 1. tur | 2. tur | Çıktılar (`outputs/qlora_qwen3vl4b/`) |
|---|---:|---:|---:|---|
| 0,0002 | 2,608 | 1,079 | 1,037 | `egitim/`, `ince_ayarli/` |
| **0,0004 (seçilen)** | 2,608 | 1,075 | **1,020** | `egitim_0004/`, `ince_ayarli_0004/` |

| Veri | Model | BLEU-4 | ROUGE-L | CIDEr | chrF | BERTScore-F1 | Ana nesne F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| VRSBench 500 | Eğitimsiz | 0,98 | 0,130 | 0,028 | 31,99 | 0,559 | 0,643 |
| | İnce ayarlı, 0,0002 | 10,01 | 0,295 | 0,271 | 41,55 | 0,688 | 0,777 |
| | **İnce ayarlı, 0,0004 (seçilen)** | 9,58 | 0,289 | 0,244 | 41,27 | 0,686 | **0,770** |
| RSICD 300 | Eğitimsiz | 0,53 | 0,093 | 0,000 | 22,64 | 0,502 | 0,593 |
| | İnce ayarlı, 0,0002 | 0,96 | 0,125 | 0,007 | 27,36 | 0,510 | 0,489 |
| | **İnce ayarlı, 0,0004 (seçilen)** | 0,87 | 0,122 | 0,005 | 27,41 | 0,510 | **0,514** |

Seçilen modelin ana nesne F1 farkları (eşleştirilmiş bootstrap, %95 güven aralığı):

| Karşılaştırma | VRSBench | RSICD |
|---|---:|---:|
| − eğitimsiz 4B | 0,127 (0,096–0,160) | −0,079 (−0,128 – −0,032) |
| − Qwen3-VL-30B (eğitimsiz) | 0,094 (0,064–0,123) | karşılaştırılmaz |
| − ResNet-18 donmuş | 0,152 (0,121–0,184) | 0,248 (0,201–0,295) |
| − ResNet-18 layer4 | 0,138 (0,106–0,169) | 0,260 (0,211–0,310) |
| − 0,0002 ile ince ayarlı 4B | −0,007 (−0,023 – 0,009) | 0,025 (−0,002 – 0,053) |

- **İki hız testte ayırt edilemez:** ana nesne F1 farklarının güven aralıkları sıfırı içerir. VRSBench metin puanları 0,0002'de biraz
  yüksektir; seçim önceden yazılan kurala göre yapıldığı için değiştirilmedi.
- **VRSBench'te kazanç yalnızca kalıptan gelmez.** Metin puanlarının bir kısmı öğrenilen kalıptır: yanlış görüntülerle
  eşleştirilince BLEU-4 3,38'de kalır, ResNet'inkine (3,85–3,96) yakındır. Ama doğru görüntüde 9,58'dir ve cümle kalıbına
  dayanmayan ana nesne ölçüsünde hem kesinlik (0,723 → 0,813) hem duyarlılık (0,578 → 0,732) artar.
- **RSICD'de içerik kötüleşir.** Duyarlılık düşmez (0,612 → 0,633), kesinlik 0,575'ten 0,432'ye iner: model orada
  olmayan VRSBench nesnelerini yazar (ör. meydan için "stadyum", sanayi alanı için "küçük bir köprü"). Metin puanlarının
  hafif artışı bunu gizler. Tek veri setiyle ince ayarın bedeli budur.
- **Metin bozuklukları düzelir:** kesilen yanıt 17/500 ve 6/300'den sıfıra iner; yabancı alfabe kalmaz. VRSBench'te eğitim
  cümlesiyle birebir aynı çıktı yoktur (0/500).
- **Kaynak bilgisi uydurulur:** çıktıların 431/500'ü ve 291/300'ü "GoogleEarth" içerir. RSICD referanslarında böyle bir bilgi
  yoktur. Raporda kullanılacaksa bu ifade ayıklanmalıdır.
- Bu bölümdeki sayılar tek tohumdur (42). Üç tohumun sonucu aşağıdadır; rapor ve tezde o kullanılır.
- 30B'ye ince ayar yapılmadığı için "4B 30B'den iyidir" değil, "ince ayarlı 4B, eğitimsiz 30B'yi VRSBench'te geçti" denebilir.

### Üç tohumla sonuç

Seçilen ayar (0,0004, 4.500 örnek, 2 tur) 43 ve 44 numaralı tohumlarla yeniden eğitilir; sonuç eğitimden eğitime ne kadar
oynuyor, görülsün. Kurallar sonuçlardan önce, 27 Aralık 2026'da yazıldı:

1. Hiçbir ayar değişmez, yalnızca tohum değişir. Yeni sonuçlar öğrenme hızı seçimini değiştirmez.
2. Üç tohumun (42, 43, 44) test puanları tek tek ve ortalama olarak verilir; en iyi tohum seçilip yazılmaz.
3. Tek ağırlık gerekirse doğrulama kaybı en düşük tohum kullanılır, test puanına bakılmaz.
4. Biri yarıda kalırsa kaç tohumla ölçüldüğü yazılır.

**Sonuç (28 Aralık 2026, Colab T4, iki eğitim yaklaşık 4,2'şer saat; bütün görüntüler yanıtlandı): kazanç üç tohumda da var.**

| Tohum | Doğrulama kaybı | VRSBench ana nesne F1 | BLEU-4 | CIDEr | BERTScore-F1 | RSICD ana nesne F1 | BLEU-4 | CIDEr | BERTScore-F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 1,0195 | 0,770 | 9,58 | 0,244 | 0,686 | 0,514 | 0,87 | 0,005 | 0,510 |
| 43 | **1,0179** | 0,795 | 9,77 | 0,242 | 0,688 | 0,505 | 0,89 | 0,005 | 0,512 |
| 44 | 1,0186 | 0,774 | 9,97 | 0,265 | 0,689 | 0,516 | 0,82 | 0,006 | 0,512 |
| **Ortalama** | 1,0187 | **0,780** | 9,77 | 0,251 | 0,687 | **0,511** | 0,86 | 0,005 | 0,511 |

ROUGE-L ve chrF ortalamaları VRSBench'te 0,293 ve 41,46; RSICD'de 0,126 ve 27,77.

Ana nesne F1 farkları; üç tohumun sayımları görüntü başına toplanır, aralık eşleştirilmiş bootstrap ile bulunur ("Son test"
bölümündeki yöntemin aynısı):

| İnce ayarlı 4B (üç tohum) − | VRSBench | RSICD |
|---|---:|---:|
| Eğitimsiz 4B | 0,137 (0,108–0,168) | −0,082 (−0,130 – −0,035) |
| Qwen3-VL-30B (eğitimsiz) | 0,103 (0,077–0,131) | karşılaştırılmaz |
| ResNet-18 layer4 | 0,147 (0,117–0,178) | 0,258 (0,209–0,307) |
| ResNet-50 (üç tohum, 5 aday) | 0,147 (0,121–0,175) | 0,232 (0,192–0,269) |

- **Sonuç şans eseri değil:** VRSBench'te en düşük tohum bile (0,770) öteki bütün modellerin üstünde. Tohumlar arası oynama
  0,025; en yakın modele (30B, 0,676) fark bundan büyük.
- **RSICD'deki kayıp da üç tohumda var** (0,505–0,516; eğitimsiz 0,593). Nedeni yine kesinlik: 0,575 → ortalama 0,432.
- **Karıştırma denetimi:** Yanlış görüntülerle ana nesne F1 VRSBench'te 0,128–0,137'ye, RSICD'de 0,041–0,058'e iner. Eğitim
  cümlesiyle birebir aynı VRSBench çıktısı yoktur.
- **"GoogleEarth" kalıbı sürüyor:** VRSBench'te 429–431/500, RSICD'de 276–291/300 yanıtta. Kesilen yanıt yalnızca bir tane
  (tohum 44, RSICD).
- **Tek ağırlık gerekirse** kural gereği tohum 43: `egitim_0004_tohum43/best`.
- **Sınır:** ResNet-50 metin bölümü sıfırdan eğitildi, 4B ise hazır bir görüntü-dil modelidir; fark tek bir nedene bağlanamaz.
  Kelime listesine dayanan ana nesne F1 renk, sayı ve konum hatalarını ölçmez.

Çıktılar: Drive `outputs/qlora_qwen3vl4b/egitim_0004_tohum43/`, `ince_ayarli_0004_tohum43/` ve aynı adla 44.
