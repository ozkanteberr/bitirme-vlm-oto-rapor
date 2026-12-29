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

**Son birleşen:** `cagatay/qlora-olcum`, küçük düzeltmelerle birlikte `ozkan/qlora-duzeltme` dalı üzerinden. Yeni işe güncel `main`'den dal aç. Kod incelendi, testler geçti; Drive'daki çıktı dosyalarından puanlar yeniden hesaplanmadı.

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
| Ç17 | Rapor videoları için betimleme istemi | **Bitti:** `configs/captioning_rapor_b.yaml` (`caption_tr_rapor_b_v1`). İşaretlemenin bir kısmını insan kontrol edecek |
| **Sonra** | | |
| Ç6 | Küçük görüntü-dil modelini Türkçe veriyle ince ayarla (QLoRA) | **Bitti** |
| Ç8 | Uydurma incelemesini insan işaretlemesiyle tamamla | İşaretleyecek kişi |
| Ç9 | S1 ve S2 dosyalarına 5 VisDrone dizisini ekle | Eyüp'ün diziyi seçmesini (E5) bekliyor. Hazır 35 örnek Drive'da |
| **Daha sonra** | | |
| Ç11 | Videoyu bütün göndermekle 8 kare göndermeyi karşılaştır | – |
| Ç12 | Metin üreten bölüm için hazır eğitilmiş model kararı | Ç6 |
| Ç13 | İnsan değerlendirmesine katıl | Beş sürümün çıktıları |
| **En son (tez)** | | |
| Ç10 | Tezde kendi bölümlerini gözden geçir | – |
| Ç14 | Tezin sonuç bölümünü ve demo metinlerini tamamla | Ç6 |

Ç6 Colab ekran kartında çalışırken Ç17'yi yapabilirsin; ekran kartı istemez.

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

---

## Sonra

### Ç19. ResNet modeli için en iyi ayarları ara, yeniden eğit ve ölç (bitti)

Bu işi Özkan tamamladı, senin yapacağın bir şey kalmadı. Ayrıntılar README'de: "Ayar araması", "Kaç aday cümle, hangi model?", "Seçilen ResNet-50 ayarıyla video modeli" ve "Son test".

- **Seçilen:** ResNet-50, ImageNet ağırlığıyla sabit; metin bölümü iki aşamada eğitildi; 5 aday cümle. Seçimler yalnızca doğrulama verisiyle yapıldı.
- **Sonuç:** Ana nesne F1'de eski ResNet-18 (`layer4`) ile fark üç veri setinde de ayırt edilemiyor. Qwen3-VL-30B üçünde de önde; farkı VRSBench'te 0,044 (%95 güven aralığı 0,011–0,077), RSICD'de 0,243 (0,189–0,297), CapERA'da 0,257 (0,176–0,338).
- **Ezber:** CapERA'da eğitim cümlesiyle birebir aynı çıktı oranı %49,5'ten %70,0'e yükseldi.

### Ç6. Küçük görüntü-dil modelini Türkçe veriyle ince ayarla (QLoRA)

**Neden:** İkinci araştırma sorusu: Türkçe veriyle ince ayar ne kazandırıyor? Tezde bunu yapacağımızı yazdık.

**Durum: bitti.** 0,0004'ün 1.000 örnekteki kaybı 1,228 (0,0002'de 1,265). Asıl eğitim ikisiyle de yapıldı: 1,037 ve 1,020; kurala göre 0,0004 seçildi ve 43, 44 tohumlarıyla yinelendi. Bu listedeki "önce 0,0004" notu gelmeden 0,0002 eğitimi başlamıştı; sıra README'de açık yazılı. Bütün sonuçlar, ana nesne F1 ve karıştırma denetimiyle birlikte README'de.

**Nasıl:**
1. **Modeli seç.** Önerim önce Qwen3-VL-4B, olmazsa Qwen2.5-VL-3B. Seçmeden önce model sayfasından lisansını ve gereken belleği kontrol et.
2. **Eğitimden önce ölç.** Seçtiğin modeli hiç eğitmeden 500 görüntüde çalıştır. Bu ölçüm yoksa ince ayarın katkısı gösterilemez.
3. **Küçük deneme yap.** 100 örnekle kısa bir eğitim çalıştır. Kayıp düşüyor mu, model kaydedilip yeniden yüklenebiliyor mu bak.
4. **Asıl eğitim.** ResNet modelinde kullandığın aynı 4.500 eğitim ve 500 doğrulama örneğini kullan (`<deney>/data/train.jsonl` ve `validation.jsonl`).
5. **Ayar seçimi** yalnızca doğrulama örnekleriyle yapılır. En az iki öğrenme hızı dene ve neden seçtiğini yaz.
6. **Son ölçüm:** 500 VRSBench ve 300 RSICD görüntüsü, aynı puanlama ayarları.

Kod `src/captioning/` içinde, ayarlar `configs/` içinde ayrı bir dosyada olsun. Not defteri yalnızca kodu çağırsın.

**Bitti sayılması için:** Şu tablo dolu: ResNet-18 + Transformer, ResNet-50 + Transformer, küçük model (eğitimsiz), küçük model (ince ayarlı), büyük model (eğitimsiz).

### Ç8. Uydurma incelemesini insan işaretlemesiyle tamamla

**Neden:** Ön incelemeyi yapay zekâ yaptı. Tezde insan değerlendirmesi olarak yazılamaz, tek başına da yeterli değil.

**Nasıl:** Ekipten biri boş tabloyu (`outputs/uydurma_inceleme_20261223/isaretleme_2.csv`) yapay zekânın işaretlerini görmeden doldurur. Sen kendin doldurma; ön incelemeyi gördün. Sonra iki tablonun uyumunu hesapla, farkları birlikte konuşun.

**Bitti sayılması için:** İki işaretlemenin uyumu ve üzerinde anlaşılan hata tablosu README'de. Yapay zekânın payı açıkça yazıyor.

### Ç9. S1 ve S2 sürümlerinin kanıt dosyalarını hazırla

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

**Nasıl:**
1. Medya listelerini hazırla: `python -m src.captioning.dataset --subset vrs_eval_500 --out <görüntü listesi>.jsonl`, videolar için `capera_eval_200`. Komut yalnızca bu hazır kümeleri tanır; çıkan listelerde yalnızca üzerinde anlaşılan örneklerin satırlarını bırak. `gold_40` kimliklerinin başında veri seti adı var (`vrsbench/…`, `capera/…`), medya listelerinde yok; eşleştirirken bu eki çıkar.
2. S1'i üret. Örnek sayısı az olduğu için ekran kartı şart değil:

   ```bash
   python -m src.captioning.infer_baseline --manifest <görüntü veya video listesi>.jsonl --checkpoint <yukarıdaki ağırlık> --beams 5 --out <koşu>
   ```
3. Metinleri son testte üretilenlerle karşılaştır; ağırlık ve aday sayısı aynı olduğu için aynı çıkması beklenir. Dosyalar (`texts` bölümü): `outputs/resnet_son_test/denemeler/vrs_eval_500_goruntu_modeli_tohum44.json` ve `capera_eval_200_sifirdan_tohum44.json`. Farklı çıkan örnek varsa Özkan'a yaz.
4. Kanıt dosyalarını `src.evidence.export_records export` ile çıkar. **Eksik:** Komut tek koşu alıyor ve var olan klasöre yazmıyor; `src.eval.systems` ise bir sürümün bütün dosyalarını tek klasörde bekliyor. Görüntüler ve videolar ayrı koşulardan geldiği için `--run` seçeneğini birden çok koşu alacak hâle getir ve test ekle. Aynısı S2 için de gerekli.

Kimlikler Eyüp'ün dosyalarıyla aynı olmalı.

**Dikkat:** S1'i S2'yi beklemeden hazırlayabilirsin. S2 için görüntülerde `kisa_e`, videolarda Ç17'de seçilen istemi kullan. Betimleme S2'den S5'e kadar **birebir aynı** kalmalı. Yeniden üretilirse, farkın olay ve tespit bilgisinden geldiğini söyleyemeyiz. `gold_40` çıktılarına bakarak hiçbir ayarı değiştirme.

**Bitti sayılması için:** Üzerinde anlaşılan örneklerin S1 ve S2 dosyaları denetimden geçiyor ve Drive'da.

---

## Daha sonra

### Ç11. Videoyu bütün göndermekle 8 kare göndermeyi karşılaştır
Aynı 200 CapERA videosunu `--video-mode frames` ile, **ayrı bir klasöre** çalıştır. Hareket içeren olaylarda fark var mı bak. Kredi harcar, önce ekibe sor.
**Bitti sayılması için:** İki yöntemin puanı ve harcadığı token yan yana.

### Ç12. Metin üreten bölüm için hazır eğitilmiş model kararı
Öneride "önceden eğitilmiş bir metin üretme bileşeni" yazıyor. Bizim Transformer sıfırdan eğitildi. Ç6 bunu karşılıyor olabilir, çünkü orada hazır bir dil modeli ince ayarlanıyor. Özkan ve danışmanla konuşup karar verelim: Bu yeterli mi, yoksa ResNet'e hazır bir Türkçe dil modeli mi bağlanmalı? Yeni bilgi: ayar araması ve ResNet-50 ana nesne F1'i artırmadı. Metin bölümünün sıfırdan başlaması olası nedenlerden biri, ama denenmedi.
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
