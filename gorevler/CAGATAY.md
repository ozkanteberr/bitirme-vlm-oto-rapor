# Çağatay: betimleme görevleri

İşler önem sırasındadır, yukarıdan aşağıya ilerle. Tarih yok, sıra var. Bir iş başkasını bekliyorsa altında yazıyor; o sırada bir sonrakine geç.

## Karar: S2–S5'te hangi betimleme?

Özkan karar verdi:

| Örnek | Kullanılacak betimleme |
|---|---|
| Görüntüler | Senin önerin kabul: `caption_tr_kisa_e_v1` çıktıları olduğu gibi |
| Videolar | **Ayrıntılı betimleme** (Ç17'de seçilecek istem). `caption_tr_cumle_a_v1` yalnızca CapERA ve RSICD puanlaması için kalır |

Neden: En çok 8 kelimeyle büyük model tek başına çok az şey söyleyebilir. O zaman tam sistem (S5) olduğundan iyi görünür ve karşılaştırma adil olmaz. "Bir hata bütün betimlemeyi belirsiz yapar" uyarın doğruydu; Özkan rapor tarafında çözdü: betimleme artık cümle cümle denetleniyor, yalnızca sayısı tespitle çelişen cümle ve ona bağlı olan cümle ("Bunlardan biri beyaz") BELİRSİZ oluyor. Kod hazır, `main`'e henüz girmedi.

README'deki karar bölümünü düzeltmişsin, tamam.

## Şu an neredeyiz

**Dalın incelendi:** `cagatay/capera-rsicd-olcum` (a203468) güncel `main`'i içeriyor. Özkan'ın bekleyen rapor değişikliğiyle birlikte denendi: 285 test geçti, 1 test atlandı. Kodda birleştirmeyi engelleyen bir sorun görülmedi. Drive'daki çıktı dosyalarından puanlar yeniden hesaplanmadı. Dal **henüz `main`'de değil**, PR'ı da yok.

**Biten işler**

| No | İş | Sonuç |
|---|---|---|
| Ç1 | 500 görüntünün puanlarını düzeltilmiş çeviriyle hesaplama | Tamam |
| Ç2 | Büyük modeli 500 VRSBench görüntüsünde çalıştırma | Tamam, `main`'de |
| Ç3 | İlk rapor için bir videonun betimlemesi | Tamam. Drive: `outputs/ilk_rapor/TrafficCollision_034/1_betimleme.json` |
| Ç5 | Üç modeli de 300 RSICD görüntüsünde ölçme | Tamam, `main`'de |
| – | CapERA ve RSICD için tek cümlelik istem seçimi | Tamam. `configs/captioning_cumle_a.yaml`, 20 CapERA eğitim videosuyla seçildi |
| – | QLoRA'nın büyük modelle aynı istemi kullanması | Tamam |
| Ç4 | Büyük modeli 200 CapERA videosunda çalıştırma | Tamam, 200/200. Dalda bekliyor |
| Ç7 | CapERA ile video betimleme modelini eğitme | Tamam: iki başlangıç, ikişer aşama, 200/200 video. Dalda bekliyor |
| Ç15 | Güven aralığı kodu | Tamam, testi var, RSICD için de veriyor. Dalda bekliyor |
| Ç16 | VRSBench puanlarını son referansla yenileme | Tamam, referans özeti doğru (`f05b5632fe8e…`). Dalda bekliyor |
| Ç8 (ön inceleme) | Uydurma bilgilerin sayılması | 50 görüntünün 27'sinde, 25 videonun 5'inde en az bir hata. İşaretlemeyi yapay zekâ yaptı; insan işaretlemesi bekleniyor |

**Ölçülen sonuçlar**

| Model | Veri | BLEU-4 | CIDEr | BERTScore | Ana nesne F1 |
|---|---|---:|---:|---:|---:|
| ResNet-18 (sabit) | VRSBench 500 | 7,75 | 0,196 | 0,662 | 0,618 |
| ResNet-18 (son katmanı eğitilen) | VRSBench 500 | 7,94 | 0,176 | 0,665 | 0,632 |
| Qwen3-VL-30B (eğitimsiz) | VRSBench 500 | 1,44 | 0,072 | 0,573 | 0,676 |
| ResNet-18 (sabit) | RSICD 300 | 0,79 | 0,002 | 0,481 | 0,265 |
| ResNet-18 (son katmanı eğitilen) | RSICD 300 | 0,63 | 0,001 | 0,486 | 0,254 |
| Qwen3-VL-30B (eğitimsiz) | RSICD 300 | 1,55 | 0,103 | 0,589 | 0,523 |
| ResNet-18 video modeli, sıfırdan (layer4) | CapERA 200 video | 7,82 | 0,363 | 0,641 | 0,463 |
| ResNet-18 video modeli, VRSBench ağırlıklı (layer4) | CapERA 200 video | 7,89 | 0,357 | 0,639 | 0,433 |
| Qwen3-VL-30B (eğitimsiz) | CapERA 200 video | 0,90 | 0,213 | 0,585 | 0,718 |

**Ne anlama geliyor?** ResNet metin benzerliğinde yalnızca eğitildiği veri setinde önde; hiç görmediği RSICD'de büyük model chrF dışında bütün ölçülerde önde. Ana nesneleri bulmada büyük model üç sette de önde. VRSBench ağırlıklarından başlamanın belirgin bir faydası görülmedi (tek tohum). CapERA'da metinler yanlış videolarla eşleştirilince CIDEr 0,213'ten 0,024'e düşüyor, yani puan gerçekten içerikten geliyor. Farklı veri setlerinin puanları birbiriyle doğrudan karşılaştırılmaz.

**Henüz sonucu olmayan:** Küçük modelin ince ayarı (QLoRA).

## Görev listesi

| No | İş | Neyi bekliyor |
|---|---|---|
| **Şimdi** | | |
| Ç17 | Rapor videoları için ayrıntılı betimleme istemini seç | – |
| Ç18 | README'ye ezber oranının karşılaştırma değerini ekle | – (Ç17 ile aynı PR'da olabilir) |
| **Sonra** | | |
| Ç6 | Küçük görüntü-dil modelini Türkçe veriyle ince ayarla (QLoRA) | – |
| Ç8 | Uydurma incelemesini insan işaretlemesiyle tamamla | İşaretleyecek kişi |
| Ç9 | S1 ve S2 sürümlerinin kanıt dosyalarını hazırla | Ç17 |
| **Daha sonra** | | |
| Ç11 | Videoyu bütün göndermekle 8 kare göndermeyi karşılaştır | – |
| Ç12 | Metin üreten bölüm için hazır eğitilmiş model kararı | Ç6 |
| Ç13 | İnsan değerlendirmesine katıl | Beş sürümün çıktıları |
| **En son (tez)** | | |
| Ç10 | Tezde kendi bölümlerini gözden geçir | – |
| Ç14 | Tezin sonuç bölümünü ve demo metinlerini tamamla | Ç6 |

Ç6 Colab ekran kartında çalışırken Ç17 ve Ç18'i yapabilirsin; ikisi de ekran kartı istemez.

---

## Şimdi

### Ç17. Rapor videoları için ayrıntılı betimleme istemini seç

**Neden:** S2–S5 karşılaştırmasında videolar bu betimlemeyle girecek (yukarıdaki karar). S2 kanıt dosyaları bunu bekliyor.

**Nasıl:**
1. Birkaç istem adayı hazırla. İlk rapordaki `TrafficCollision_034` betimlemesi (`caption_tr_v1`, altı cümle) ayrıntı düzeyi için iyi bir örnek; `kisa_e` gibi üç cümlelik bir aday da ekle.
2. Seçme kuralını sonuçlara bakmadan yaz. CapERA referansları kısa olduğu için puanla seçme. Yarım kalan ve Markdown içeren yanıtları ele, kalanlarda uydurma bilgi sayısına bak.
3. Seçimi 20 CapERA **eğitim** videosunda yap. `gold_40` ve 200 değerlendirme videosuna bakma. Uydurma incelemesinde gördüğün üç `gold_40` videosundan (Basketball_026, Concert_035, Conflict_005) istem seçerken yararlanma. Dikkat: ERA'da Train ve Test klasörlerindeki dosya adları aynıdır ama videolar farklıdır; videoyu Train klasöründen aldığını yoluna bakarak doğrula.
4. Kısa ve tek başına anlaşılan cümleler isteyen bir aday da ekle. Rapor her cümleyi ayrı denetliyor; "Bunlardan biri…" gibi önceki cümleye yaslanan cümleler, önceki belirsizse birlikte düşüyor.
5. İstemi ayrı bir ayar dosyasına koy.

**Bitti sayılması için:** Ayar dosyası `main`'de, seçme kuralı ve sonucu README'de.

### Ç18. README'ye ezber oranının karşılaştırma değerini ekle

**Neden:** README'de ResNet çıktılarının 99 ve 97'sinin (200'de) bir eğitim cümlesiyle birebir aynı olduğu yazıyor. Okuyan "normali kaç?" diye sorar. CapERA cümleleri kısa ve kalıplı olduğu için insanların yazdığı test cümleleri de bazen eğitimde geçiyor. Çevrilmiş dosyalardan sayıldı: 1.000 test cümlesinin 146'sı (**%15**). ResNet'te oran yaklaşık **%49**, yani ezber sonucu geçerli, ama yanında bu değer olmalı.

**Nasıl:** `caption_controls` içindeki `--train-translations` denetimi, modellerin yanında referans cümleleri için de aynı sayıyı versin. README'deki maddeye ekle.

**Bitti sayılması için:** İki oran README'de yan yana ve aynı komuttan çıkıyor.

---

## Sonra

### Ç6. Küçük görüntü-dil modelini Türkçe veriyle ince ayarla (QLoRA)

**Neden:** İkinci araştırma sorusu: Türkçe veriyle ince ayar ne kazandırıyor? Tezde bunu yapacağımızı yazdık.

**Şu anki durum:** Kod 22 numaralı PR ile `main`'de (Qwen3-VL-4B). Drive'da `outputs/qlora_qwen3vl4b/` içinde `deneme_100` ve `egitimsiz` klasörleri görünüyor; içleri incelenmedi. Aşağıdaki 2. ve 3. adımların hangisi bitti, Özkan'a yaz.

**Nasıl:**
1. **Modeli seç.** Önerim önce Qwen3-VL-4B, olmazsa Qwen2.5-VL-3B. Seçmeden önce model sayfasından lisansını ve gereken belleği kontrol et.
2. **Eğitimden önce ölç.** Seçtiğin modeli hiç eğitmeden 500 görüntüde çalıştır. Bu ölçüm yoksa ince ayarın katkısı gösterilemez.
3. **Küçük deneme yap.** 100 örnekle kısa bir eğitim çalıştır. Kayıp düşüyor mu, model kaydedilip yeniden yüklenebiliyor mu bak.
4. **Asıl eğitim.** ResNet modelinde kullandığın aynı 4.500 eğitim ve 500 doğrulama örneğini kullan (`<deney>/data/train.jsonl` ve `validation.jsonl`).
5. **Ayar seçimi** yalnızca doğrulama örnekleriyle yapılır. En az iki öğrenme hızı dene ve neden seçtiğini yaz.
6. **Son ölçüm:** 500 VRSBench ve 300 RSICD görüntüsü, aynı puanlama ayarları.

Kod `src/captioning/` içinde, ayarlar `configs/` içinde ayrı bir dosyada olsun. Not defteri yalnızca kodu çağırsın.

**Bitti sayılması için:** Şu tablo dolu: ResNet-18 + Transformer, küçük model (eğitimsiz), küçük model (ince ayarlı), büyük model (eğitimsiz).

### Ç8. Uydurma incelemesini insan işaretlemesiyle tamamla

**Neden:** Ön incelemeyi yapay zekâ yaptı. Tezde insan değerlendirmesi olarak yazılamaz, tek başına da yeterli değil.

**Nasıl:** Ekipten biri boş tabloyu (`outputs/uydurma_inceleme_20261223/isaretleme_2.csv`) yapay zekânın işaretlerini görmeden doldurur. Sen kendin doldurma; ön incelemeyi gördün. Sonra iki tablonun uyumunu hesapla, farkları birlikte konuşun.

**Bitti sayılması için:** İki işaretlemenin uyumu ve üzerinde anlaşılan hata tablosu README'de. Yapay zekânın payı açıkça yazıyor.

### Ç9. S1 ve S2 sürümlerinin kanıt dosyalarını hazırla

**Neden:** Tezin ana deneyi beş sistem sürümünü karşılaştırıyor. S1 yalnızca ResNet modeli, S2 yalnızca büyük model. S3, S4 ve S5, S2'nin betimlemesinin üstüne kuruluyor.

**Nasıl:** `batch` ve `infer_baseline` her örnek için kanıtı zaten `records/` altına yazıyor. İçlerindeki `evidence` bölümünü örnek başına ayrı dosya olarak çıkar. Kimlikler Eyüp'ün dosyalarıyla aynı olmalı.

**Dikkat:** S2 için görüntülerde `kisa_e`, videolarda Ç17'de seçilen istemi kullan. Betimleme S2'den S5'e kadar **birebir aynı** kalmalı. Yeniden üretilirse, farkın olay ve tespit bilgisinden geldiğini söyleyemeyiz.

**Bitti sayılması için:** Üzerinde anlaşılan örneklerin S1 ve S2 dosyaları denetimden geçiyor ve Drive'da.

---

## Daha sonra

### Ç11. Videoyu bütün göndermekle 8 kare göndermeyi karşılaştır
Aynı 200 CapERA videosunu `--video-mode frames` ile, **ayrı bir klasöre** çalıştır. Hareket içeren olaylarda fark var mı bak. Kredi harcar, önce ekibe sor.
**Bitti sayılması için:** İki yöntemin puanı ve harcadığı token yan yana.

### Ç12. Metin üreten bölüm için hazır eğitilmiş model kararı
Öneride "önceden eğitilmiş bir metin üretme bileşeni" yazıyor. Bizim Transformer sıfırdan eğitildi. Ç6 bunu karşılıyor olabilir, çünkü orada hazır bir dil modeli ince ayarlanıyor. Özkan ve danışmanla konuşup karar verelim: Bu yeterli mi, yoksa ResNet-18'e hazır bir Türkçe dil modeli mi bağlanmalı?
**Bitti sayılması için:** Karar ve gerekçesi yazıldı.

### Ç13. İnsan değerlendirmesine katıl
Sistem adlarını görmeden raporları doğruluk, kapsam ve anlaşılırlık açısından puanlayacağız. Kendi modelinin çıktısını tanıyorsan bunu belirt.
**Bitti sayılması için:** Sana verilen örneklerin tamamı puanlandı.

---

## En son (tez)

### Ç10. Tezde kendi bölümlerini gözden geçir

**Bölümler:** 1.2.1, 1.2.2, 1.2.3 (literatür), 1.4.1, 1.4.2 (yöntemler), 2.4.2 (deneyler). Güncel dosya `TEZ_TASLAK_v07`.

**Bak:** Model ayarları doğru yazılmış mı? Kaynaklar iddiayı destekliyor mu? Eksik önemli çalışma var mı? Düzeltmeleri dosyada değil, bölüm numarasıyla mesaj olarak gönder; tezi Özkan birleştiriyor.

**Bitti sayılması için:** Altı bölümün her biri için "tamam" ya da düzeltme listesi gönderildi.

### Ç14. Tezin sonuç bölümünü ve demo metinlerini tamamla
Birinci, ikinci ve beşinci araştırma sorusunun yanıtını kısaca yaz. İyi ve kötü sonuç veren üçer örnek seç. Demoda gösterilecek görüntü ve videoların betimlemelerini hazırla.
**Bitti sayılması için:** Üç sorunun yanıtı sayılarla yazıldı, altı örnek seçildi.

---

## Uyulacak kurallar

- Görev listesi artık bu dosyadır (`gorevler/CAGATAY.md`). Çalışmaya başlamadan `main`'i güncelle ve buradan oku.
- Bir işi bitirince aynı PR'da görev listesindeki satırına "bitti" yaz ve sonucu ekle. Görev numaralarını değiştirme.
- `main` dalına doğrudan yazma. Her iş için `cagatay/<iş adı>` dalı aç, PR gönder.
- EVREN anahtarını koda, not defterine veya sohbete yazma. Colab'da Secrets, bilgisayarda `.env` kullan.
- Görüntü, video, çeviri ve model ağırlıklarını repoya koyma. Bunlar Drive'da durur.
- `data/subsets/` içindeki listeleri değiştirme.
- Kredi harcayan toplu işlerden önce ekibe sor.
- Sonuçla birlikte şunları da yaz: kaç örnek, hangi ayarlar, ayar neye göre seçildi, hangi referans dosyası.

## Başkalarından beklediklerin

Şu an yok. Düzeltilmiş `vrs_eval_500.jsonl` (`outputs/translations/refs_tr/`) ve `capera.jsonl` (`outputs/train_translations/`) Drive'da.
