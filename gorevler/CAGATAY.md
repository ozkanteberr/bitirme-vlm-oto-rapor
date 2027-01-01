# Çağatay: betimleme, olay ve uydu görüntüsünde tespit görevleri

İşler önem sırasındadır, yukarıdan aşağıya ilerle. Tarih yok, sıra var. Bir iş başkasını bekliyorsa altında yazıyor; o sırada bir sonrakine geç.

**30 Aralık değişikliği:** Eyüp'ün görevleri Özkan ve sana dağıtıldı. Sana gelenler: E17 (olay dosyası), E2, E10 (S3), E6, E12, E16 ve tezde 2.4.4. Görev numaraları aynı kaldı. Ötekiler [Özkan'ın listesinde](OZKAN.md). Uzun eğitimler üç bilgisayarda aynı anda çalışacak (README, "Eğitimleri üç bilgisayara bölme"). Senin payın önce Ç12, sonra E1'den birkaç YOLO eğitimi.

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
| Ç17 | Rapor videoları için betimleme istemi | Bitti: `configs/captioning_rapor_b.yaml` (`caption_tr_rapor_b_v1`). 10 metnin işaretlerini Çağatay gözden geçirdi ve katıldı; bağımsız insan işaretlemesi Ç8'de |
| Ç8 (ön inceleme) | Uydurma bilgilerin sayılması | 50 görüntünün 27'sinde, 25 videonun 5'inde en az bir hata. İşaretlemeyi yapay zekâ yaptı; insan işaretlemesi bekleniyor |
| E17 | Olay sınıflandırıcı dosyası | Bitti: asıl dosya ekip klasöründe (`outputs/events/2026-12-16_clip-vit-base-patch16_ayar/`), 1.391 test videosunda 0,817 ve 0,827 aynen çıktı |
| E2 | Olay adımı da olan ilk rapor | Bitti: `outputs/ilk_rapor/TrafficCollision_034/hat/`. Olay yanlış ve güvenli: kazaya "polis kovalamacası" (0,94). Hata listesi README'de |
| E10 (S3, 35 örnek) | S3 kanıt dosyaları | Bitti: `outputs/kanit/S3/`, betimlemeler S2 ile aynı. 31 Aralık'ta büyük CLIP'le yeniden üretildi: olay 15 videonun 14'ünde doğru (eskisi 12). Betik: `src/evidence/batch.py`. Kalan: 5 VisDrone dizisi (Ç9'dan sonra) |
| Ç12 | ResNet-50 + hazır Türkçe GPT-2 | Bitti: kazandırmadı. VRSBench ana nesne F1 0,532, ResNet-50'de 0,632 (fark −0,101; −0,122 – −0,079). RSICD'de ayırt edilemedi. 6 eğitim Drive'da: `outputs/resnet50_gpt2/` |
| E6 | Uydu görüntüleri için tespit modeli | Bitti: hazır DOTA modeli (`configs/detection_uydu.yaml`) kullanılacak. Görmediği DIOR görüntülerinde sayı %56 tam doğru. Uçak, gemi, depolama tankı, beyzbol sahası ve tenis kortu kesin yazılır; küçük taşıt ve köprüde zayıf. Drive: `outputs/uydu_tespit/` |
| E12 | Olay için daha büyük CLIP modeli | Bitti: ViT-L/14 daha iyi. 1.391 test videosunda makro-F1 0,828 → 0,863 (fark 0,035; 0,017–0,053), doğruluk 0,817 → 0,855. Kareler arası fark özelliği kazandırmadı. **Karar (31 Aralık): büyük modele geçildi** |

**Ölçülen sonuçlar**

| Model | Veri | BLEU-4 | CIDEr | BERTScore | Ana nesne F1 |
|---|---|---:|---:|---:|---:|
| ResNet-18 (sabit) | VRSBench 500 | 7,75 | 0,196 | 0,662 | 0,618 |
| ResNet-18 (son katmanı eğitilen) | VRSBench 500 | 7,94 | 0,176 | 0,665 | 0,632 |
| ResNet-50 (yeni, seçilen) | VRSBench 500 | 7,62 | 0,192 | 0,670 | 0,632 |
| ResNet-50 + hazır Türkçe GPT-2 | VRSBench 500 | 6,99 | 0,161 | 0,660 | 0,532 |
| Qwen3-VL-4B (eğitimsiz) | VRSBench 500 | 0,98 | 0,028 | 0,559 | 0,643 |
| Qwen3-VL-4B (Türkçe ince ayarlı) | VRSBench 500 | 9,77 | 0,251 | 0,687 | 0,780 |
| Qwen3-VL-30B (eğitimsiz) | VRSBench 500 | 1,44 | 0,072 | 0,573 | 0,676 |
| ResNet-18 (sabit) | RSICD 300 | 0,79 | 0,002 | 0,481 | 0,265 |
| ResNet-18 (son katmanı eğitilen) | RSICD 300 | 0,63 | 0,001 | 0,486 | 0,254 |
| ResNet-50 (yeni, seçilen) | RSICD 300 | 0,92 | 0,004 | 0,489 | 0,280 |
| ResNet-50 + hazır Türkçe GPT-2 | RSICD 300 | 0,69 | 0,002 | 0,486 | 0,254 |
| Qwen3-VL-4B (eğitimsiz) | RSICD 300 | 0,53 | 0,000 | 0,502 | 0,593 |
| Qwen3-VL-4B (Türkçe ince ayarlı) | RSICD 300 | 0,86 | 0,005 | 0,511 | 0,511 |
| Qwen3-VL-30B (eğitimsiz) | RSICD 300 | 1,55 | 0,103 | 0,589 | 0,523 |
| ResNet-18 video modeli, sıfırdan (layer4) | CapERA 200 video | 7,82 | 0,363 | 0,641 | 0,463 |
| ResNet-18 video modeli, VRSBench ağırlıklı (layer4) | CapERA 200 video | 7,89 | 0,357 | 0,639 | 0,433 |
| ResNet-50 video modeli, sıfırdan (yeni, seçilen) | CapERA 200 video | 8,01 | 0,391 | 0,639 | 0,461 |
| Qwen3-VL-30B (eğitimsiz) | CapERA 200 video | 0,90 | 0,213 | 0,585 | 0,718 |

ResNet-50 satırları (GPT-2'li olan da) üç tohumun ortalaması ve 5 aday cümleyle, ince ayarlı 4B üç tohumun ortalaması ve tek adayla, ResNet-18 satırları tek tohum ve tek adayladır.

**Ne anlama geliyor?** ResNet metin benzerliğinde yalnızca eğitildiği veri setinde önde; hiç görmediği RSICD'de büyük model chrF dışında bütün ölçülerde önde. Ana nesneleri bulmada büyük model üç sette de ResNet'lerden önde. Türkçe ince ayarlı 4B, VRSBench'te hepsinden iyi; RSICD'de ise kendi eğitimsiz hâlinden kötü. ResNet-50 ve ayar araması ana nesne F1'i artırmadı: eski ResNet-18'den üç sette de ayırt edilemiyor. VRSBench ağırlıklarından başlamanın belirgin bir faydası testte görülmedi. CapERA'da metinler yanlış videolarla eşleştirilince CIDEr 0,213'ten 0,024'e düşüyor, yani puan gerçekten içerikten geliyor. Farklı veri setlerinin puanları birbiriyle doğrudan karşılaştırılmaz.

## Görev listesi

| No | İş | Neyi bekliyor |
|---|---|---|
| **Şimdi** | | |
| E1 (payın, son) | Seçilen model (YOLO26m, 960 piksel), 20 tur, tohum 44 (1 eğitim, yaklaşık 2 saat) | – (boyut kararı verildi, 1 Ocak) |
| Ç14 | Tezin sonuç bölümünü ve demo metinlerini tamamla | **Bitti (1 Ocak):** AS1, AS2, AS5 yanıtları, altı örnek ve demo. Şekil, demo raporları: Drive `outputs/tez_ornekler/`. Çağatay altı örneği görüntülere bakarak onayladı (1 Ocak). Kalan: Özkan'ın teze eklemesi |
| E1 (payın) | 1280 piksel ve P2, tohum 44 (2 eğitim) | **Bitti** (1 Ocak): 1280 piksel 0,2599, P2 0,2326; aynı tohumun 960 piksel puanı 0,2483. Boyut kararı: 960 piksel kalıyor |
| **Bekleyen** | | |
| Ç9 | S1 ve S2 dosyalarına 5 VisDrone dizisini ekle | 5 dizinin `gold_40.txt` listesine eklenmesi (Özkan); videolar hazır |
| E10 (S3, kalan) | 5 VisDrone dizisinin S3 dosyaları | Ç9 |
| Ç8 | Uydurma incelemesini ve `rapor_b` işaretlemesini insan kontrolüyle tamamla | Özkan'ın işaretlemesi |
| **Daha sonra** | | |
| Ç11 | Videoyu bütün göndermekle 8 kare göndermeyi karşılaştır | Kredi harcar, önce ekibe sor |
| E16 | Hata örneklerini ve şekilleri hazırla | E9 ve E10 (Özkan) |
| Ç13 | İnsan değerlendirmesine katıl | Beş sürümün çıktıları |
| **En son (tez)** | | |
| Ç10 | Tezde kendi bölümlerini gözden geçir (olay bölümü 2.4.4 de sende) | – |

S3 yeniden üretildi, 1280 ve P2 eğitimleri bitti. Ç14 bitti. Boyut kararı verildi (960 piksel): sıradaki iş son YOLO eğitimi, 20 tur, tohum 44.

---

## Şimdi

### E1 (payın). YOLO eğitimleri

`notebooks/16_yolo_ayar_arama.ipynb` defterini aç, T4 seç, ilk hücreye `KISI = 'cagatay'` yaz ve "Ayar araması" bölümünün sonuna kadar çalıştır; yalnızca senin 2 eğitimini yapar. Ç12'nin kodu hazır olana kadar ekran kartın boşsa hemen başlat: herkesin payı bitmeden arama tablosu çıkmaz. 15 numaralı defteri çalıştırma, Özkan'ın süren eğitimiyle çakışır. Oturum kapanırsa `KISI` değerini yeniden yazıp baştan çalıştır.

- Ayar araması: MuSGD, hız 0,01; YOLO26m ve YOLO11m, tohum 42 (2 eğitim, 10'ar tur).
- Aramadaki 2 eğitimin bitince beklemeden: bugünkü ayarlı YOLO11m, 20 tur, tohum 44 (1 eğitim, yaklaşık 2 saat). `notebooks/17_yolo_boyut_tam.ipynb`, `KISI = 'cagatay'`, 2. bölümün sonuna kadar.
- 17 numaralı defterin 3. bölümü (**bitti**): 1280 piksel ve P2, tohum 44 (2 eğitim).
- 17 numaralı defterin 4. bölümü (**şimdi**): seçilen model, 20 tur, tohum 44 (1 eğitim).

**Durum (30 Aralık):** İlk 3 eğitim bitti, kayıtlar ve ağırlıklar Drive'da (`yolo_ayar/`, `yolo_tam/`). Doğrulama mAP50-95: MuSGD, tohum 42:
YOLO26m 0,2683, YOLO11m 0,2441; bugünkü ayarlı YOLO11m, 20 tur, tohum 44: 0,2519. Bunlar ara puandır, tek başına karar verdirmez.

**Karar (31 Aralık): YOLO26m, bugünkü ayar.** 1280 piksel ve P2, tohum 44 de bitti.

**Boyut kararı (1 Ocak): 960 piksel kalıyor.** Şimdi: 17 numaralı defterde `KISI = 'cagatay'`; kurulum ve veri hücreleri, 2. ve 3. bölümü atla,
4. bölümdeki `egit('secilen')` hücresi (tohum 44, yaklaşık 2 saat). YOLO'daki son eğitimin bu. Eğitim boyunca bilgisayar uyumasın.

**Bitti sayılması için:** Payındaki eğitimlerin kayıtları ve ağırlıkları Drive'da, Özkan'a haber verildi.

### Ç14. Tezin sonuç bölümünü ve demo metinlerini tamamla

Birinci (büyük model ile ResNet), ikinci (Türkçe ince ayar) ve beşinci (RSICD'ye aktarım) araştırma sorusunun yanıtını kısaca ve sayılarla yaz; üçünün de ölçümleri README'de. RSICD'deki düşüşü ve "GoogleEarth" kalıbını da yaz, yalnızca iyi sonucu verme. İyi ve kötü sonuç veren üçer örnek seç. Demoda gösterilecek görüntü ve videoların betimlemelerini hazırla. Örnekleri `gold_40` dışından seç.

**Bitti sayılması için:** Üç sorunun yanıtı sayılarla yazıldı, altı örnek seçildi.

### E6. Uydu görüntüleri için ayrı tespit modeli dene

**Bitti (30 Aralık).** Karar, sayılar ve sınırlar README'de ("Uydu görüntülerinde nesne tespiti").

**Neden:** Modelimiz yalnızca VisDrone sınıflarını biliyor. VRSBench görüntülerindeki uçak, gemi, saha ve depolama tankını bulamıyor. Nesne sayısı geçen 142 VRSBench referansının 123'ünde modelin tanımadığı bir nesne var. S4 sürümünün uydu görüntülerinde anlamlı olması buna bağlı.

**Nasıl:**
1. Önce hazır modeli dene: Ultralytics'in DOTA ile eğitilmiş `yolo11m-obb.pt` modeli. Eğitim gerektirmez, 15 sınıfı var. Sınıfların Türkçe adları `configs/classes_tr.yaml` içinde hazır.
2. Bu model eğik kutu üretir. Kod `r.boxes` okuyor; bu modelde sonuç `r.obb` içinde. Düz kutuya çevirmek için `r.obb.xyxy` kullanılabilir.
3. 20–30 VRSBench görüntüsünde sonuçlara gözle bak.
4. **Veri karışmasını kontrol et.** VRSBench görüntülerinin bir bölümü DOTA'dan geliyor. Hazır model bu görüntüleri eğitimde görmüş olabilir. DOTA kaynaklı olanlar (`P` ile başlayan kimlikler) ile DIOR kaynaklı olanların sonucunu ayrı ver.
5. Uydu görüntüsünde bu model, İHA videosunda YOLO11m kullanılsın. Kanıt dosyasında hangisinin çalıştığı yazsın.

**Bitti sayılması için:** Uçak, gemi veya saha içeren bir VRSBench görüntüsünden geçerli kanıt dosyası çıkıyor. Kullanıp kullanmama kararı nedeniyle birlikte yazıldı.

---

## Bekleyen

### Ç8. Uydurma incelemesini insan işaretlemesiyle tamamla

**Neden:** Ön incelemeyi yapay zekâ yaptı. Tezde insan değerlendirmesi olarak yazılamaz, tek başına da yeterli değil.

**Nasıl:** Özkan boş tabloyu (`outputs/uydurma_inceleme_20261223/isaretleme_2.csv`) yapay zekânın işaretlerini görmeden doldurur. Sen kendin doldurma; ön incelemeyi gördün. Sonra iki tablonun uyumunu hesapla, farkları birlikte konuşun.

Ç17'deki `rapor_b` işaretlemesini de yapay zekâ yaptı. Çağatay 10 metnin işaretlerini görerek gözden geçirdi (30 Aralık), bu bağımsız işaretleme sayılmaz. Aynı kişi 20 metnin bir bölümünü videolara bakarak işaretlesin; istem seçimi bu kontrolle değişmez, yalnızca işaretlemenin ne kadar güvenilir olduğu yazılır.

**Bitti sayılması için:** İki işaretlemenin uyumu ve üzerinde anlaşılan hata tablosu README'de. Yapay zekânın payı açıkça yazıyor.

### Ç9. S1 ve S2 dosyalarına 5 VisDrone dizisini ekle

**Neden:** Tezin ana deneyi beş sistem sürümünü karşılaştırıyor. S1 yalnızca ResNet modeli, S2 yalnızca büyük model. S3, S4 ve S5, S2'nin betimlemesinin üstüne kuruluyor.

**Durum (29 Aralık 2026): S1 ve S2, hazır 35 örnek için bitti.**
- S2: görüntüler `kisa_e`, videolar `rapor_b`; `outputs/kanit/S2/`. S3–S5 bu dosyaların betimlemesini aynen kullanır.
- `gold_40` listesindeki 35 örneğin S1 dosyaları `outputs/kanit/S1/` klasöründe ve denetimden geçti. Koşular `outputs/s1_kosular/`, günlük `outputs/c9_gunluk.txt`.
- Aynı ağırlık ve 5 adayla üretilen 35 metnin 35'i de son testteki metinlerle aynı.
- `export` artık birden çok koşuyu tek klasöre yazıyor ve `gold_40` kimliklerini doğrudan kabul ediyor (aşağıdaki 4. adımın eksiği giderildi).
- **Kalan:** 5 VisDrone dizisi (E5) `gold_40.txt` listesine girince S1 ve S2'ye eklenmesi. `export` var olan klasöre yazmaz, o zaman 40 örnek birlikte yeni klasöre çıkarılır.

**S1 için ağırlıklar** (Drive `outputs/` altında, her ikisi de `--beams 5` ile):

| Örnek | Ağırlık |
|---|---|
| Görüntüler | `resnet_bolumler/sabit_agirliklar/resnet50_sabit_tohum44/best.pt` |
| Videolar | `resnet_capera/egitimler/resnet50_sifirdan_ikinci_tohum44/best.pt` |

Üç tohumdan 44 seçildi, çünkü doğrulama kaybı en düşük olan o. Bu kural test puanları görülmeden yazıldı; başka tohuma veya `goruntu` modeline geçme.

**Nasıl:**
1. Videolar hazır: `outputs/gold_visdrone/` içindeki 5 mp4 (seçim ve nedenleri README'de). Bunları kullan, kendin ayrıca çevirme: S1, S2 ve olay adımı aynı videoyu görmeli.
2. S1'i yukarıdaki video ağırlığıyla, S2'yi `rapor_b` ile ve **`--video-mode frames`** seçeneğiyle üret (8 kare). Büyük model videoyu bütün hâlde en çok 16 saniye, 15 MB ve 1280×720 kabul ediyor; bu beş videonun hepsi en az bir sınırı aşıyor. Beşinde de aynı yöntemi kullan. 15 CapERA videosu bütün hâlde gönderilmişti; bu farkı sonuçla birlikte yaz. Modeller CapERA videolarıyla eğitildi veya seçildi; VisDrone'da zayıf kalabilir. Bu yüzden ayar değiştirme, gördüğünü yaz.
3. 40 örneği birlikte yeni klasöre çıkar (`src.evidence.export_records export`) ve `src.eval.systems` girdi denetiminden geçir. Kimlikler S3, S4 ve S5 dosyalarıyla aynı olmalı.
4. Hazır 35 örneğin betimlemesini yeniden üretme.

**Dikkat:** Betimleme S2'den S5'e kadar **birebir aynı** kalmalı. Yeniden üretilirse, farkın olay ve tespit bilgisinden geldiğini söyleyemeyiz. `gold_40` çıktılarına bakarak hiçbir ayarı değiştirme.

**Bitti sayılması için:** 40 örneğin S1 ve S2 dosyaları denetimden geçiyor ve Drive'da.

---

## Daha sonra

### Ç11. Videoyu bütün göndermekle 8 kare göndermeyi karşılaştır
Aynı 200 CapERA videosunu `--video-mode frames` ile, **ayrı bir klasöre** çalıştır. Hareket içeren olaylarda fark var mı bak. Kredi harcar, önce ekibe sor.
**Bitti sayılması için:** İki yöntemin puanı ve harcadığı token yan yana.

### E12. Olay sınıflandırmada daha büyük CLIP modelini dene

**Bitti (31 Aralık).** Sonuç README'de ("Daha büyük CLIP"). Özkan 31 Aralık'ta büyük modele geçmeyi onayladı; `configs/events.yaml` güncellendi.

**S3 yeniden üretildi (31 Aralık).** Betimlemeler değişmedi, denetim geçti. İzlenen adımlar:
1. Drive'da `outputs/kanit/S3/` klasörünün adını `S3_eski_clip` yap; silme.
2. README'deki S3 komutunu ("S3" bölümü) boş `S3` klasörüne çalıştır; `<classifier.joblib>` yerine `outputs/events/buyuk_clip/classifier_clip-vit-large-patch14.joblib` yaz.
3. `src.evidence.export_records check` ile betimlemelerin S2'yle aynı kaldığını denetle.
4. Olayın 15 videonun kaçında doğru olduğunu README'ye yaz (eskisi 12). Bu sayıya bakıp ayar veya model değiştirme.

**Bitti sayılması için:** 35 yeni dosya `outputs/kanit/S3/` içinde, denetim geçti, README güncel, Özkan'a haber verildi.

Denemenin ilk tarifi:

`configs/events.yaml` içinde `openai/clip-vit-large-patch14` seçeneği yazılı ama denenmedi. Seçimi yine yalnızca eğitim videolarıyla yap, testte bir kez ölç. Özellikle zayıf sınıflara bak: koşu (F1 0,48) ve trafik kazası (0,63). Karelerin ortalaması hareketi kaybediyor olabilir; art arda gelen kareler arasındaki farkı da özellik olarak dene. Büyük model daha iyi çıkarsa S3 dosyalarını değiştirmeden önce Özkan'a yaz.
**Bitti sayılması için:** İki CLIP modelinin doğruluk ve makro-F1 değerleri, süreleriyle birlikte tabloda.

### E16. Hata örneklerini ve şekilleri hazırla
Kaçırılan küçük nesne, kimlik karışması ve yanlış olay için ikişer örnek seç. Üzerinde kutular olan kareler ve sonuç grafiklerini tez biçiminde hazırla. Demoda gösterilecek kutulu videoyu da çıkar. Tespit ve takip çıktılarını Özkan'ın S4 ve S5 dosyalarından al.
**Bitti sayılması için:** Altı hata örneği ve şekiller tamam.

### Ç13. İnsan değerlendirmesine katıl
Sistem adlarını görmeden raporları doğruluk, kapsam ve anlaşılırlık açısından puanlayacağız. Kendi modelinin çıktısını tanıyorsan bunu belirt.
**Bitti sayılması için:** Sana verilen örneklerin tamamı puanlandı.

---

## En son (tez)

### Ç10. Tezde kendi bölümlerini gözden geçir

**Bölümler:** 1.2.1, 1.2.2, 1.2.3 (literatür), 1.4.1, 1.4.2 (yöntemler), 2.4.2 ve 2.4.4 (deneyler). Güncel dosya `TEZ_TASLAK_v08`.

**Bak:** Model ayarları doğru yazılmış mı? Kaynaklar iddiayı destekliyor mu? Eksik önemli çalışma var mı? Düzeltmeleri dosyada değil, bölüm numarasıyla mesaj olarak gönder; tezi Özkan birleştiriyor.

**Bitti sayılması için:** Yedi bölümün her biri için "tamam" ya da düzeltme listesi gönderildi.

---

## Uyulacak kurallar

- Görev listesi artık bu dosyadır (`gorevler/CAGATAY.md`). Çalışmaya başlamadan `main`'i güncelle ve buradan oku.
- Bir işi bitirince aynı PR'da görev listesindeki satırına "bitti" yaz ve sonucu ekle. Görev numaralarını değiştirme.
- `main` dalına doğrudan yazma. Her iş için `cagatay/<iş adı>` dalı aç, PR gönder.
- EVREN anahtarını koda, not defterine veya sohbete yazma. Colab'da Secrets, bilgisayarda `.env` kullan.
- Görüntü, video, çeviri ve model ağırlıklarını repoya koyma. Bunlar Drive'da durur.
- `data/subsets/` içindeki listeleri değiştirme.
- Kredi harcayan toplu işlerden önce ekibe sor.
- Karşılaştırdığın yöntemler aynı veriyi, aynı sınıfları ve aynı puanlama kodunu kullansın. Ayarları test verisine bakarak seçme.
- Sonuçla birlikte şunları da yaz: kaç örnek, hangi ayarlar, ayar neye göre seçildi, hangi referans dosyası.

## Başkalarından beklediklerin

Özkan'dan 5 VisDrone dizisinin `gold_40.txt` listesine eklenmesi (Ç9 için; videolar hazır), uydurma işaretlemesi (Ç8). Düzeltilmiş `vrs_eval_500.jsonl` (`outputs/translations/refs_tr/`) ve `capera.jsonl` (`outputs/train_translations/`) Drive'da.
