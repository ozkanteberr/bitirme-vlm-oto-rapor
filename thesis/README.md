# thesis/

Tez metni Word'de yazılır (KTÜ şablonu, repoda değil). Burada yalnızca şekiller üretilir:

- `figures/src/`  : şekil kaynakları. Veri grafikleri `sekiller.py` (matplotlib); akış/mimari çizimleri TikZ / tikz-uml (`.tex`)
- `figures/data/` : grafiklerin veri dosyaları (`.csv`, `.json`)
- `figures/out/`  : Word'e eklenecek çıktılar (600 dpi PNG ve SVG)

Ortak biçim: Times New Roman, 15,5 cm metin genişliği, ondalık ayırıcı virgül. TikZ ayarları `figures/src/preamble.tex` içinde.

## Veri grafiklerini üretmek

    python thesis/figures/src/sekiller.py              # hepsi
    python thesis/figures/src/sekiller.py olay_f1      # yalnızca biri

## Şekiller ve önerilen alt yazılar

| Dosya (`figures/out/`) | Önerilen alt yazı | Veri |
|---|---|---|
| `olay_karisiklik` | CapERA test kümesinde (1391 video) ayarlı CLIP + lojistik regresyon sınıflandırıcısının karışıklık matrisi (satıra göre normalize, %; %5'in altındaki hücreler yazılmamıştır). | `olay_ayar_karisiklik_clip_linear.csv` |
| `olay_sinif_f1` | Olay sınıfı başına test F1 değerleri: ayarlı CLIP + lojistik regresyon ve ayarlı CLIP sıfır-atış. | `olay_ayar_metrikler.json` |
| `olay_varsayilan_ayarli` | Olay sınıflandırmada varsayılan ayarlar ile train üzerinde aramayla seçilen ayarların test doğruluğu ve makro-F1 karşılaştırması. | `olay_ayar_ozet.csv` |
| `olay_c_aramasi` | CLIP + lojistik regresyon için 5 katlı çapraz doğrulama makro-F1: (a) düzenlileştirme parametresi C'nin etkisi, (b) video başına kare sayısı ve havuzlama yönteminin etkisi. | `olay_ayar_arama_linear.csv` |
| `takip_varsayilan_ayarli` | ByteTrack'in ultralytics varsayılanı ile aramayla seçilen ayarının, aramada kullanılmayan 3 VisDrone dizisindeki (TEST) MOTA, IDF1, kimlik değişimi ve sayım hatası. | `takip_ayar_ozet.csv` |
| `tespit_egitim_egrisi` | YOLO11m'in VisDrone doğrulama mAP50-95 değerinin epoch'a göre değişimi: patience 5 ile 8. epoch'ta erken duran ilk eğitim ve patience 20 ile 20 epoch süren eğitim; halkalar en iyi epoch'u gösterir. | `tespit_egitim_egrisi.csv` |
| `tespit_sinif_map` | İki eğitimin en iyi ağırlıklarının sınıf başına doğrulama mAP50-95 değeri. | `tespit_sinif_map.csv` |
| `takip_model_karsilastirma` | Aynı (aramayla seçilmiş) ByteTrack ayarıyla iki tespit modelinin ayrılmış 6 dizideki MOTA, IDF1, kimlik değişimi ve sayım hatası. | `takip_model_karsilastirma.csv` |

Tespit (sınıf başına mAP, eğitim eğrileri) ve takip ile sayım karşılaştırma şekilleri `patience 20` eğitimi tamamlanınca eklenecek.
