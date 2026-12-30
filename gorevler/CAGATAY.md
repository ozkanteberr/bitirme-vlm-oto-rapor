# Çağatay: betimleme görevleri

İşler önem sırasındadır, yukarıdan aşağıya ilerle. Tarih yok, sıra var. Bir iş başkasını bekliyorsa altında yazıyor; o sırada bir sonrakine geç.

## Karar: S2–S5'te hangi betimleme?

Özkan karar verdi:

| Örnek | Kullanılacak betimleme |
|---|---|
| Görüntüler | Senin önerin kabul: `caption_tr_kisa_e_v1` çıktıları olduğu gibi |
| Videolar | **Ayrıntılı betimleme:** Ç17'de seçilen `caption_tr_rapor_b_v1`. `caption_tr_cumle_a_v1` yalnızca CapERA ve RSICD puanlaması için kalır |

Neden: En çok 8 kelimeyle büyük model tek başına çok az şey söyleyebilir. O zaman tam sistem (S5) olduğundan iyi görünür ve karşılaştırma adil olmaz. "Bir hata bütün betimlemeyi belirsiz yapar" uyarın doğruydu; Özkan rapor tarafında çözdü: betimleme artık cümle cümle denetleniyor, yalnızca sayısı tespitle çelişen cümle ve ona bağlı olan cümle ("Bunlardan biri beyaz") BELİRSİZ oluyor. Kod `main`'de.

README'deki karar bölümünü düzeltmişsin, tamam.

## Şu an neredeyiz

**Son birleşenler (28–29 Aralık):** Ç6 (PR 50), Ç9'un S1 dosyaları (PR 51), Ç17 (PR 52 ve 53). S2 dosyaları da hazır (`cagatay/s2-kanit`). Yeni işe güncel `main`'den dal aç. Bu PR'lardaki puanlar yeniden hesaplanmadı.

**Biten işler**

| No | İş | Sonuç |
|---|---|---|
| Ç1 | 500 görüntünün puanlarını düzeltilmiş çeviriyle hesaplama | Tamam |
| Ç2 | Büyük modeli 500 VRSBench görüntüsünde çalıştırma | Tamam, `main`'de |
| Ç3 | İlk rapor için bir videonun betimlemesi | Tamam. Drive: `outputs/ilk_rapor/TrafficCollision_034/1_betimleme.json` |
| Ç5 | Üç modeli de 300 RSICD görüntüsünde ölçme | Tamam, `main`'de |
| – | CapERA ve RSICD için tek cümlelik istem seçimi | Tamam. `configs/captioning_cumle_a.yaml`, 20 CapERA eğitim videosuyla seçildi |
| – | QLoRA'nın büyük modelle aynı istemi kullanması | Tamam |
| Ç4 | Büyük modeli 200 CapERA videosunda çalıştırma | Tamam, 200/200. `main`'de |
| Ç7 | CapERA ile video betimleme modelini eğitme | Tamam: iki başlangıç, ikişer aşama, 200/200 video. `main`'de |
| Ç15 | Güven aralığı kodu | Tamam, testi var, RSICD için de veriyor. `main`'de |
| Ç16 | VRSBench puanlarını son referansla yenileme | Tamam, referans özeti doğru (`f05b5632fe8e…`). `main`'de |
| Ç18 | Ezber oranının karşılaştırma değeri | Tamam. Test referanslarında 146/1.000 (%14,6); insanların yazdığı ilk cümlelerde 19/200 (%9,5) |
| Ç19 | ResNet için en iyi ayarları arama, yeniden eğitme ve ölçme | Bitti, Özkan yaptı. Ana nesne F1 artmadı (aşağıda). `main`'de |
| Ç6 (asıl eğitim) | Küçük modelin eğitimsiz ölçümü, öğrenme hızı araması, asıl eğitimi ve son ölçümü | Bitti: 0,0004 seçildi, üç tohumla ölçüldü. Ana nesne F1 VRSBench'te 0,643 → 0,780, RSICD'de 0,593 → 0,511 |
| Ç9 (35 örnek) | S1 ve S2 kanıt dosyaları | Bitti: `gold_40`taki 35 örnek (20 görüntü, 15 video). Drive: `outputs/kanit/S1/` ve `outputs/kanit/S2/`. Kalan: 5 VisDrone dizisi |
| Ç17 | Rapor videoları için betimleme istemi | Bitti: `configs/captioning_rapor_b.yaml` (`caption_tr_rapor_b_v1`). İşaretlemenin insan kontrolü Ç8'de |
| Ç8 (ön inceleme) | Uydurma bilgilerin sayılması | 50 görüntünün 27'sinde, 25 videonun 5'inde en az bir hata. İşaretlemeyi yapay zekâ yaptı; insan işaretlemesi bekleniyor |

**Ölçülen sonuçlar**

| Model | Veri | BLEU-4 | CIDEr | BERTScore | Ana nesne F1 |
|---|---|---:|---:|---:|---:|
| ResNet-18 (sabit) | VRSBench 500 | 7,75 | 0,196 | 0,662 | 0,618 |
| ResNet-18 (son katmanı eğitilen) | VRSBench 500 | 7,94 | 0,176 | 0,665 | 0,632 |
| ResNet-50 (yeni, seçilen) | VRSBench 500 | 7,62 | 0,192 | 0,670 | 0,632 |
| Qwen3-VL-4B (eğitimsiz) | VRSBench 500 | 0,98 | 0,028 | 0,559 | 0,643 |
| Qwen3-VL-4B (Türkçe ince ayarlı) | VRSBench 500 | 9,77 | 0,251 | 0,687 | 0,780 |
| Qwen3-VL-30B (eğitimsiz) | VRSBench 500 | 1,44 | 0,072 | 0,573 | 0,676 |
| ResNet-18 (sabit) | RSICD 300 | 0,79 | 0,002 | 0,481 | 0,265 |
| ResNet-18 (son katmanı eğitilen) | RSICD 300 | 0,63 | 0,001 | 0,486 | 0,254 |
| ResNet-50 (yeni, seçilen) | RSICD 300 | 0,92 | 0,004 | 0,489 | 0,280 |
| Qwen3-VL-4B (eğitimsiz) | RSICD 300 | 0,53 | 0,000 | 0,502 | 0,593 |
| Qwen3-VL-4B (Türkçe ince ayarlı) | RSICD 300 | 0,86 | 0,005 | 0,511 | 0,511 |
| Qwen3-VL-30B (eğitimsiz) | RSICD 300 | 1,55 | 0,103 | 0,589 | 0,523 |
| ResNet-18 video modeli, sıfırdan (layer4) | CapERA 200 video | 7,82 | 0,363 | 0,641 | 0,463 |
| ResNet-18 video modeli, VRSBench ağırlıklı (layer4) | CapERA 200 video | 7,89 | 0,357 | 0,639 | 0,433 |
| ResNet-50 video modeli, sıfırdan (yeni, seçilen) | CapERA 200 video | 8,01 | 0,391 | 0,639 | 0,461 |
| Qwen3-VL-30B (eğitimsiz) | CapERA 200 video | 0,90 | 0,213 | 0,585 | 0,718 |

ResNet-50 satırları üç tohumun ortalaması ve 5 aday cümleyle, ince ayarlı 4B üç tohumun ortalaması ve tek adayla, ResNet-18 satırları tek tohum ve tek adayladır.

**Ne anlama geliyor?** ResNet metin benzerliğinde yalnızca eğitildiği veri setinde önde; hiç görmediği RSICD'de büyük model chrF dışında bütün ölçülerde önde. Ana nesneleri bulmada büyük model üç sette de ResNet'lerden önde. Türkçe ince ayarlı 4B, VRSBench'te hepsinden iyi; RSICD'de ise kendi eğitimsiz hâlinden kötü. ResNet-50 ve ayar araması ana nesne F1'i artırmadı: eski ResNet-18'den üç sette de ayırt edilemiyor. VRSBench ağırlıklarından başlamanın belirgin bir faydası testte görülmedi. CapERA'da metinler yanlış videolarla eşleştirilince CIDEr 0,213'ten 0,024'e düşüyor, yani puan gerçekten içerikten geliyor. Farklı veri setlerinin puanları birbiriyle doğrudan karşılaştırılmaz.

## Görev listesi

| No | İş | Neyi bekliyor |
|---|---|---|
| **Şimdi** | | |
| Ç12 | Metin üreten bölüm için hazır eğitilmiş model kararı: öneri metnini yaz | – (Ç6 bitti) |
| Ç14 | Tezin sonuç bölümünü ve demo metinlerini tamamla | – (Ç6 bitti) |
| **Bekleyen** | | |
| Ç9 | S1 ve S2 dosyalarına 5 VisDrone dizisini ekle | Dizilerin seçilmesi ve videoya çevrilmesi (E5) |
| Ç8 | Uydurma incelemesini ve `rapor_b` işaretlemesini insan kontrolüyle tamamla | İşaretleyecek kişi |
| **Daha sonra** | | |
| Ç11 | Videoyu bütün göndermekle 8 kare göndermeyi karşılaştır | Kredi harcar, önce ekibe sor |
| Ç13 | İnsan değerlendirmesine katıl | Beş sürümün çıktıları |
| **En son (tez)** | | |
| Ç10 | Tezde kendi bölümlerini gözden geçir | – |

---

## Şimdi

### Ç12. Metin üreten bölüm için hazır eğitilmiş model kararı

**Neden:** Öneride "önceden eğitilmiş bir metin üretme bileşeni" yazıyor. Bizim Transformer sıfırdan eğitildi.

**Elimizdeki bilgi:**
- Ç6'da hazır bir dil modeli Türkçe veriyle ince ayarlandı ve üç tohumla ölçüldü: ana nesne F1 VRSBench'te 0,643 → 0,780, hiç görmediği RSICD'de 0,593 → 0,511.
- Ayar araması ve ResNet-50, sıfırdan eğitilen modelin ana nesne F1'ini artırmadı. Metin bölümünün sıfırdan başlaması olası nedenlerden biri, ama denenmedi.

**Nasıl:** İki seçeneği yarım sayfada yaz: Ç6 bu sözü karşılıyor mu, yoksa ResNet'e hazır bir Türkçe dil modeli mi bağlanmalı? Kendi önerini ve gerekçeni ekle. Son kararı Özkan ve danışmanla birlikte vereceğiz.

**Bitti sayılması için:** Karar ve gerekçesi yazıldı.

### Ç14. Tezin sonuç bölümünü ve demo metinlerini tamamla

Birinci (büyük model ile ResNet), ikinci (Türkçe ince ayar) ve beşinci (RSICD'ye aktarım) araştırma sorusunun yanıtını kısaca ve sayılarla yaz; üçünün de ölçümleri README'de. RSICD'deki düşüşü ve "GoogleEarth" kalıbını da yaz, yalnızca iyi sonucu verme. İyi ve kötü sonuç veren üçer örnek seç. Demoda gösterilecek görüntü ve videoların betimlemelerini hazırla. Örnekleri `gold_40` dışından seç.

**Bitti sayılması için:** Üç sorunun yanıtı sayılarla yazıldı, altı örnek seçildi.

---

## Bekleyen

### Ç8. Uydurma incelemesini insan işaretlemesiyle tamamla

**Neden:** Ön incelemeyi yapay zekâ yaptı. Tezde insan değerlendirmesi olarak yazılamaz, tek başına da yeterli değil.

**Nasıl:** Ekipten biri boş tabloyu (`outputs/uydurma_inceleme_20261223/isaretleme_2.csv`) yapay zekânın işaretlerini görmeden doldurur. Sen kendin doldurma; ön incelemeyi gördün. Sonra iki tablonun uyumunu hesapla, farkları birlikte konuşun.

Ç17'deki `rapor_b` işaretlemesini de yapay zekâ yaptı. Aynı kişi 20 metnin bir bölümünü videolara bakarak işaretlesin; istem seçimi bu kontrolle değişmez, yalnızca işaretlemenin ne kadar güvenilir olduğu yazılır.

**Bitti sayılması için:** İki işaretlemenin uyumu ve üzerinde anlaşılan hata tablosu README'de. Yapay zekânın payı açıkça yazıyor.

### Ç9. S1 ve S2 dosyalarına 5 VisDrone dizisini ekle

**Neden:** Tezin ana deneyi beş sistem sürümünü karşılaştırıyor. S1 yalnızca ResNet modeli, S2 yalnızca büyük model. S3, S4 ve S5, S2'nin betimlemesinin üstüne kuruluyor.

**Durum (29 Aralık 2026): S1 ve S2, hazır 35 örnek için bitti.**
- S2: görüntüler `kisa_e`, videolar `rapor_b`; `outputs/kanit/S2/`. S3–S5 bu dosyaların betimlemesini aynen kullanır.
- `gold_40` listesindeki 35 örneğin S1 dosyaları `outputs/kanit/S1/` klasöründe ve denetimden geçti. Koşular `outputs/s1_kosular/`, günlük `outputs/c9_gunluk.txt`.
- Aynı ağırlık ve 5 adayla üretilen 35 metnin 35'i de son testteki metinlerle aynı.
- `export` artık birden çok koşuyu tek klasöre yazıyor ve `gold_40` kimliklerini doğrudan kabul ediyor (aşağıdaki 4. adımın eksiği giderildi).
- **Kalan:** Eyüp'ün seçeceği 5 VisDrone dizisi (E5) listeye girince S1 ve S2'ye eklenmesi. `export` var olan klasöre yazmaz, o zaman 40 örnek birlikte yeni klasöre çıkarılır.

**S1 için ağırlıklar** (Drive `outputs/` altında, her ikisi de `--beams 5` ile):

| Örnek | Ağırlık |
|---|---|
| Görüntüler | `resnet_bolumler/sabit_agirliklar/resnet50_sabit_tohum44/best.pt` |
| Videolar | `resnet_capera/egitimler/resnet50_sifirdan_ikinci_tohum44/best.pt` |

Üç tohumdan 44 seçildi, çünkü doğrulama kaybı en düşük olan o. Bu kural test puanları görülmeden yazıldı; başka tohuma veya `goruntu` modeline geçme.

**Nasıl (E5 bitince):**
1. VisDrone dizileri kare klasörü hâlinde gelir; betimleme kodu ise yalnızca video dosyası okuyor. Eyüp'ün koyacağı mp4 dosyalarını kullan, kendin ayrıca çevirme: S1, S2 ve olay adımı aynı videoyu görmeli.
2. S1'i yukarıdaki video ağırlığıyla, S2'yi `rapor_b` ile üret. Modeller CapERA videolarıyla eğitildi veya seçildi; VisDrone'da zayıf kalabilir. Bu yüzden ayar değiştirme, gördüğünü yaz.
3. 40 örneği birlikte yeni klasöre çıkar (`src.evidence.export_records export`) ve `src.eval.systems` girdi denetiminden geçir. Kimlikler Eyüp'ün dosyalarıyla aynı olmalı.
4. Hazır 35 örneğin betimlemesini yeniden üretme.

**Dikkat:** Betimleme S2'den S5'e kadar **birebir aynı** kalmalı. Yeniden üretilirse, farkın olay ve tespit bilgisinden geldiğini söyleyemeyiz. `gold_40` çıktılarına bakarak hiçbir ayarı değiştirme.

**Bitti sayılması için:** 40 örneğin S1 ve S2 dosyaları denetimden geçiyor ve Drive'da.

---

## Daha sonra

### Ç11. Videoyu bütün göndermekle 8 kare göndermeyi karşılaştır
Aynı 200 CapERA videosunu `--video-mode frames` ile, **ayrı bir klasöre** çalıştır. Hareket içeren olaylarda fark var mı bak. Kredi harcar, önce ekibe sor.
**Bitti sayılması için:** İki yöntemin puanı ve harcadığı token yan yana.

### Ç13. İnsan değerlendirmesine katıl
Sistem adlarını görmeden raporları doğruluk, kapsam ve anlaşılırlık açısından puanlayacağız. Kendi modelinin çıktısını tanıyorsan bunu belirt.
**Bitti sayılması için:** Sana verilen örneklerin tamamı puanlandı.

---

## En son (tez)

### Ç10. Tezde kendi bölümlerini gözden geçir

**Bölümler:** 1.2.1, 1.2.2, 1.2.3 (literatür), 1.4.1, 1.4.2 (yöntemler), 2.4.2 (deneyler). Güncel dosya `TEZ_TASLAK_v08`.

**Bak:** Model ayarları doğru yazılmış mı? Kaynaklar iddiayı destekliyor mu? Eksik önemli çalışma var mı? Düzeltmeleri dosyada değil, bölüm numarasıyla mesaj olarak gönder; tezi Özkan birleştiriyor.

**Bitti sayılması için:** Altı bölümün her biri için "tamam" ya da düzeltme listesi gönderildi.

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

Eyüp'ten 5 VisDrone dizisi ve videoları (E5, Ç9 için). Uydurma işaretlemesi için ekipten bir kişi (Ç8). Düzeltilmiş `vrs_eval_500.jsonl` (`outputs/translations/refs_tr/`) ve `capera.jsonl` (`outputs/train_translations/`) Drive'da.
