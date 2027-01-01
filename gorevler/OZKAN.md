# Özkan: tespit, takip ve birleştirme görevleri

İşler önem sırasındadır. Tarih yok, sıra var. Bir iş başkasını bekliyorsa altında yazıyor; o sırada bir sonrakine geçilir.

**30 Aralık değişikliği:** Eyüp'ün görevleri Özkan ve Çağatay'a dağıtıldı, görev numaraları aynı kaldı. Tespit ve takip burada. Uzun eğitimler üç bilgisayara bölündü (README, "Eğitimleri üç bilgisayara bölme"); bir bölümü [Eyüp](EYUP.md)'te. Olay ve uydu görüntüsü işleri [Çağatay'ın listesinde](CAGATAY.md).

## Şu an neredeyiz

- YOLO11m iki kez eğitildi, 20 turluk model seçildi (mAP@0,5:0,95 0,246). ByteTrack eski tespit modeliyle ayarlandı.
- YOLO11m, 12m ve 26m karşılaştırması bitti: YOLO26m, YOLO11m'den daha iyi (0,2578 ve 0,2375); YOLO12m elendi. Ayar araması bitti: YOLO26m'de MuSGD, YOLO11m'de düşük hız öne çıktı ama doğrulamada kuralı geçmedi, bugünkü ayar kaldı. 1280 piksel ve P2 de geçmedi: seçilen model YOLO26m, 960 piksel. 20 turluk eğitimler sürüyor.
- CenterNet'in ilk 20 turluk eğitimi bitti (0,158, farklı araçla ölçüldü). Öğrenme hızı araması yarım.
- İlk gerçek rapor üretildi, olay adımı eksik. S1 ve S2 dosyaları 35 örnek için hazır.

**Eksikler:** YOLO sürüm seçimi ve ayar araması, yeni modelle takip ayarı, SORT, beş sınıflık sonuç, tarafsız son ölçüm.

## Görev listesi

| No | İş | Neyi bekliyor |
|---|---|---|
| **Hemen** | | |
| E5 | Referans kümesi için 5 VisDrone dizisi seç, videoya çevir | **Bitti** (30 Aralık) |
| E17 | İki model dosyasını Eyüp'ten iste | – |
| **Şimdi** | | |
| E1 | YOLO sürümleri, ayar araması ve görüntü boyutu | – (eğitim sürüyor) |
| E3 | Takip ayarlarını yeni modelle yeniden ara, BoT-SORT'u da ekle | Kod hazır (30 Aralık); arama E1'i bekler |
| E8 | CenterNet'i YOLO ile karşılaştır, takip ayarını yenile | 20 turluk eğitim (Eyüp) |
| Ç8 (işaretleme) | Uydurma tablosunu yapay zekânın işaretlerini görmeden doldur | – |
| – | Referans formu (`gold_40`): 40 örnek | – (5 VisDrone videosu listeye eklendi, G36–G40) |
| **Sonra** | | |
| E4 | Beş nesne sınıfının sonucunu ayrıca ver | E1 |
| E7 | SORT ile karşılaştır | Kod hazır, E3 ile aynı komutta; E1 |
| E14 | Güven sınırlarını ve sayım hatası tanımını birleştir | E1 |
| E10 (S4, S5) | S4 ve S5 sürümlerinin kanıt dosyalarını üret | E1, E3, E14; Çağatay'dan S3 ve E6 |
| E9 | Resmî doğrulama dizilerinde son ölçümü yap, bir kez | E1, E3, E7, E8, E14 |
| **Daha sonra** | | |
| E13 | Takibin tekrar bildirimi ne kadar azalttığını ölç | E10 |
| E15 | Güncellenen raporu gerçek videoda dene | E2 (Çağatay) |
| – | İnsan değerlendirmesinde raporları sistem adlarını görmeden puanla | E10 |
| **En son (tez)** | | |
| E11 | Tespit ve takip bölümlerini gözden geçir, tezi birleştir | – |

---

## Hemen

### E5. Referans kümesi için 5 VisDrone dizisi seç, videoya çevir

**Bitti (30 Aralık).** Seçilenler: `uav0000086_00000_v`, `uav0000117_02622_v`, `uav0000137_00458_v`, `uav0000268_05773_v`, `uav0000305_00000_v`. Nedenleri README'de ("Referans kümesindeki 5 VisDrone dizisi"). Videolar ekip klasöründe `outputs/gold_visdrone/`; kare sayıları özgün dizilerle aynı. Betik: `src/data/visdrone_videos.py`.

**Listeye eklendi (1 Ocak 2027, Özkan'ın onayıyla):** `data/subsets/gold_40.txt` artık 40 satır. Formdaki eski G01–G35 kodları değişmedi, yeniler G36–G40.

**Formu dolduran herkes için:** `gold_form form` komutuyla `form.html` yeniden üretilir; 5 video ekip klasöründeki `outputs/gold_visdrone/` içinden formun `medya` klasörüne kendi koduyla (`G36.mp4` … `G40.mp4`) kopyalanır. Hangi videonun hangi koda gittiğini `gold_form medya` komutu yazar. Formda doldurulanlar silinmez, yine de önce yedek al.

### E17. İki model dosyasını Eyüp'ten iste

**Neden:** İki dosya da ekip klasöründe yok. Bir kez kopyalanmaları yeterli:

| Dosya | Ekip klasöründeki yeri |
|---|---|
| Olay sınıflandırıcısı: adı `_ayar` ile biten klasördeki `classifier.joblib` | `outputs/events/<klasörün adı>/classifier.joblib` |
| Seçilen YOLO modeli: `yolo11m_visdrone_p20/weights/best.pt` | `outputs/detection/yolo11m_visdrone_p20/weights/best.pt` |

**Gelmezse iş durmaz:**
- Olay sınıflandırıcısını Çağatay repodaki kodla yeniden üretir (kendi listesindeki E17).
- Eski YOLO dosyası yalnızca son testte (E9) "eski YOLO11m" satırı için gerekli. Gelmezse o satırda, README'deki 4. adımda zaten eğitilecek olan bugünkü ayarlı 20 turluk YOLO11m kullanılır. Bu değişiklik son testten **önce** README'ye yazılır.

**Bitti sayılması için:** İki dosya ekip klasöründe ya da yedek yolun kullanılacağı yazıldı.

---

## Şimdi

### E1. YOLO sürümleri, ayar araması ve görüntü boyutu

Kurallar ve sıra README'de, "YOLO sürümleri" bölümünde: sürüm karşılaştırması (9 eğitim), en iyi iki sürümde ayar araması, 1280 piksel, 20 turluk tam eğitim. Resmî doğrulama bölümünün 7 dizisi hiçbir denemede kullanılmaz.

**Eğitimler üç bilgisayara bölündü.** Sıra:
1. ~~Sürüm karşılaştırmasını bitir, iki sürümü kurala göre seç, tabloyu README'ye yaz.~~ Bitti: YOLO26m ve YOLO11m.
2. Sürüm karşılaştırması bitince kendi arama payını çalıştır (`notebooks/16_yolo_ayar_arama.ipynb`, `KISI = 'ozkan'`): ölçek 0,9 ve mixup 0,1, iki sürümde, 4 eğitim. [Eyüp](EYUP.md) ve [Çağatay](CAGATAY.md) aynı defteri kendi adıyla çalıştırır.
3. ~~10 eğitim bitince `tablo` hücresini çalıştır.~~ Bitti. ~~Tohum 43 ve 44 ile doğrulama ve `karar`.~~ Bitti (31 Aralık): **YOLO26m, bugünkü ayar**.
4. `notebooks/17_yolo_boyut_tam.ipynb`, `KISI = 'ozkan'`, tohum 42. 2. bölüm (YOLO11m, 20 tur) ve bellek denemesi bitti. ~~1280 piksel ve P2, `boyut-karar`.~~ Bitti (1 Ocak): **960 piksel kalıyor**. Seçilen model (YOLO26m, 960), 20 tur, tohum 42 sürüyor; üç tohum ve Eyüp'ün YOLO11m'i bitince `karar`. Her karardan sonra Eyüp ve Çağatay'a haber ver.

**Bitti sayılması için:** Seçilen model, ayarı ve bütün denemelerin tablosu README'de; ağırlık Drive'da.

### E3. Takip ayarlarını yeni modelle yeniden ara, BoT-SORT'u da ekle

**Neden:** Ayarlar eski modelin kutularına göre seçildi. Seçilen modelin 3 test dizisindeki sonucu da hiç ölçülmedi; bu yüzden CenterNet ile takip karşılaştırması yapılamıyor. Ayrıca eski modelle, ayarı hiç değiştirilmemiş BoT-SORT bizim ayarlı ByteTrack'e çok yakın çıktı:

| Takipçi (6 dizi, eski model) | IDF1 | Sayım hatası | Kimlik değişimi |
|---|---:|---:|---:|
| ByteTrack, seçilen ayar | 0,690 | 6,84 | 51 |
| BoT-SORT, varsayılan ayar | 0,696 | 6,59 | 276 |

BoT-SORT da ayarlanmadan ByteTrack'in daha iyi olduğunu söyleyemeyiz.

**Nasıl:**
1. YOLO modeli seçilince `notebooks/11_takip_sayim.ipynb` defterini çalıştır. ByteTrack, BoT-SORT ve SORT aynı kutularla, aynı 3 ayar dizisinde aranır; kullanılacak takipçi de orada seçilir. Kurallar README'de, "Takip ayarı" bölümünde.
2. Test dizileri aynı çalıştırmanın sonunda bir kez ölçülür. Sonuca bakıp yeniden arama yapma.
3. Seçilen ayar dosyasını `configs/trackers/` altına koy, `configs/tracking.yaml` değerlerini güncelle, tabloyu README'ye yaz.

**CenterNet'in aynı 3 test dizisindeki sonucu** (ayarlı ByteTrack): MOTA 0,359, IDF1 0,594, kimlik değişimi 180, sayım hatası 7,32. CenterNet ayarı değişirse yenilenecek.

**Bitti sayılması için:** Tablo hazır: üç takipçi, varsayılan ve seçilen ayar, aynı test dizileri. Seçim `configs/tracking.yaml` içinde.

### E8. CenterNet'i karşılaştır, takip ayarını yenile

**Durum:** Kod `main`'de. İlk 20 turluk eğitim bitti (hız 0,00025, en iyi tur 9). Aramada 0,0005 seçildi: 6. turda 0,153, ötekiler 10 turda 0,141 ve 0,144. Seçim en iyi tura göre olduğu için kalan 4 tur kararı değiştirmez. Fark küçük ve tek tohumla ölçüldü, bunu yaz. 20 turluk yeni eğitim Eyüp'te.

**Nasıl:** Eyüp'ün eğitimi bitince iki CenterNet modelini ve YOLO11m'i aynı karelerde, aynı kodla puanla; ilk eğitim daha iyiyse onu tut. Takip ayarını seçilen modelle yenile. Aramanın kalan 4 turu yalnızca tabloyu tamamlar, boş ekran kartı olursa yapılır.

**Bitti sayılması için:** İki modelin aynı araçla ölçülmüş puanları README'de.

### Ç8 (işaretleme). Uydurma tablosunu doldur

`outputs/uydurma_inceleme_20261223/isaretleme_2.csv` dosyasını, yapay zekânın işaretlerine bakmadan doldur. Ç17'deki 20 `rapor_b` metninin bir bölümünü de videolara bakarak işaretle. Uyum hesabını Çağatay yapar (Ç8).

**Bitti sayılması için:** İki tablo Çağatay'da.

---

## Sonra

### E4. Beş nesne sınıfının sonucunu ayrıca ver

**Neden:** Öneride beş sınıf için söz verdik. Modelimiz on sınıflı, bu yüzden ortalama aynı şeyi anlatmıyor. Kabul ettiğimiz beş sınıf: yaya, otomobil, kamyonet, kamyon, otobüs.

**Nasıl:** Yeniden eğitim gerekmez. Var olan sınıf sonuçlarından ayrı tablo çıkar. Eldeki sayılarla beş sınıfın ortalama mAP@0,5:0,95 değeri ilk modelde 0,311, seçilen modelde 0,315. CenterNet'in ilk modelinde bu ortalama 0,211 (farklı araçla ölçüldü).

Öneride IoU da var. Takip çıktısındaki `motp`, eşleşen kutular arasındaki ortalama uzaklıktır; ortalama IoU = 1 − `motp`. Sayım hatasını da bu beş sınıf için hesapla (`counts.csv`).

**Bitti sayılması için:** Beş sınıfın her biri için mAP ve sayım hatası, ayrıca genel ortalama IoU tabloda.

### E7. SORT ile karşılaştır

**Neden:** Öneride söz verdiğimiz takip yöntemi SORT. ByteTrack'i ek olarak kullanıyoruz, ama SORT'un sonucu da tezde olmalı.

**Nasıl:** Kod hazır: `src/tracking/sort.py`. Makaledeki tarife göre yazıldı, GPL-3.0 lisanslı özgün kod alınmadı. E3'ün defteri SORT'u da arar (kaç kare bekletileceği, kaç karede görülmesi gerektiği, örtüşme ve güven sınırı) ve aynı test dizilerinde ölçer.

**Bitti sayılması için:** SORT, ByteTrack ve BoT-SORT aynı tabloda: MOTA, IDF1, kimlik değişimi, sayım hatası.

### E14. Güven sınırlarını ve sayım hatası tanımını birleştir
İki küçük uyuşmazlık var:
- Takip 0,40 üstü izleri sayıyor, rapor YOLO için 0,50 altını düşük güvenli kabul ediyor. Aradaki izler sayıyı gereksiz yere BELİRSİZ yapabilir. CenterNet'in sınırları ölçülerek kondu (`configs/report.yaml` > `detector_min_score`); YOLO'nunki, seçilen modelle aynı yöntemle (`src.detection.reliability`) ölçülecek.
- Sayım hatası `src/tracking/evaluate.py` ve `src/eval/structured.py` içinde farklı hesaplanıyor.

Tek sınır ve tek tanım seç.
**Bitti sayılması için:** İki dosya aynı örnekte aynı sayıyı veriyor, sınırların nedeni yazıldı.

### E10 (S4, S5). S4 ve S5 sürümlerinin kanıt dosyalarını üret

**Neden:** Tezin ana deneyi, her modülün rapora ne kattığını gösterecek.

| Sürüm | İçinde ne var | Kim |
|---|---|---|
| S3 | Betimleme + olay | Çağatay |
| S4 | Betimleme + olay + tespit | Özkan |
| S5 | Betimleme + olay + tespit + takip | Özkan |

**Nasıl:**
1. Çağatay'ın S3 dosyalarını başlangıç al ve betimlemeyi değiştirme. Denetim: `python -m src.evidence.export_records check --reference <S3 klasörü> <S4 klasörü>`. Liste işleyen betiği Çağatay S3 için yazıyor, onu kullan.
2. Videoda S4'ü `python -m src.detection.video --source <video> --merge <S3 dosyası> --out <S4 dosyası>` ile üret. S5'i yine S3 dosyasından `src.tracking.track --merge` ile üret. S4'ü S5'ten izleri silerek yapma: takip kütüphanesi ize bağlanamayan tespitleri attığı için karşılaştırma yanlış olur.
3. `uav0000305_00000_v` videosu 1072, özgün kareleri 1071 piksel yüksekliğinde. S3 dosyasındaki yükseklik videodan gelir; S4 ve S5'i karelerle üretmeden önce iki yüksekliği eşitle, yoksa bölge sınırındaki bir kutu denetimde hata verebilir.
4. Uydu görüntülerinde olay ve takip yoktur, yalnızca tespit eklenir (E6 bitti: `configs/detection_uydu.yaml`, komut README'de "Uydu görüntülerinde nesne tespiti"). Aynı bölümdeki "S4 için dikkat" notuna bak: güven sınırı `null` olan sınıflarda çelişki kuralı.
5. `gold_40` sonuçlarına bakarak hiçbir ayarı değiştirme.

**Bitti sayılması için:** Bütün örneklerin iki sürümü denetimden geçiyor ve Drive'da.

### E9. Resmî doğrulama dizilerinde son ölçümü yap

**Neden:** Bütün seçimleri aynı 6 diziye bakarak yapıyoruz. Bu yüzden sonuçlar olduğundan iyi görünebilir. Resmî doğrulama bölümündeki 7 dizi hiçbir seçimde kullanılmadı, tarafsız ölçüm için en uygun veri.

**Nasıl:**
1. Bütün model ve ayar seçimleri **bittikten sonra** yap.
2. Resmî doğrulama zip'ini ekip klasöründen al (`datasets/VisDrone-MOT/`), modeli yeniden eğitme.
3. `python -m src.tracking.evaluate --config configs/tracking.yaml --tag son_olcum` çalıştır. Zip varsa kod bu 7 diziyi kendiliğinden kullanır.
4. Tespit puanını da bu 7 dizide hesapla.
5. Sonuca bakıp ayar değiştirme. Değiştirirsen ölçüm tarafsız olmaz.

**Bitti sayılması için:** Seçilen sistemin ve karşılaştırılan yöntemlerin 7 dizideki sonuçları tezin ana tablosunda.

---

## Daha sonra

### E13. Takibin tekrar bildirimi ne kadar azalttığını ölç
Dördüncü araştırma sorusu bu. VisDrone dizilerinde gerçek nesne sayısını, takipsiz sayımı ve takipli sayımı karşılaştır. Takipsiz sayımın nasıl yapılacağını (ör. belirli aralıklı karelerdeki kutuların toplamı) ölçümden önce yaz.
**Bitti sayılması için:** Aynı nesnenin fazladan kaç kez bildirildiği iki sistem için de biliniyor.

### E15. Video ilerledikçe güncellenen raporu gerçek videoda dene
Kod `main`'de (`src/report/stream.py`), nesne kimlikleri ara raporlarda korunuyor. Bir CapERA videosunda ve uzun bir VisDrone dizisinde çalıştır. Aynı nesne iki kez "yeni" diye bildiriliyor mu, "Düzeltme" satırları gereksiz yere çoğalıyor mu bak.
**Bitti sayılması için:** İki videonun günlüğü ve gördüğün sorunların listesi yazıldı.

---

## En son (tez)

### E11. Tespit ve takip bölümlerini gözden geçir, tezi birleştir

**Bölümler:** 1.2.4 (literatür), 1.4.3, 1.4.4 (yöntemler), 2.4.3 (deneyler). Güncel dosya `TEZ_TASLAK_v08`. Olay bölümüne (2.4.4) Çağatay bakar.

**Bak:** Eğitim ayarları doğru mu? Kaynaklar iddiayı destekliyor mu? 2.4.3'teki iki eğitimin karşılaştırmasında (Tablo 2.10) sayılar doğru mu? Çağatay'ın düzeltmelerini de işle.

**Bitti sayılması için:** Dört bölüm denetlendi, bütün düzeltmeler tezde.

---

## Uyulacak kurallar

- Bir iş bitince aynı PR'da görev listesindeki satırına "bitti" yazılır ve sonuç eklenir. Görev numaraları değişmez.
- `main` dalına doğrudan yazılmaz. Her iş için `ozkan/<iş adı>` dalı açılır, PR gönderilir.
- Karşılaştırılan yöntemler aynı dizileri, aynı sınıfları ve aynı puanlama kodunu kullanır.
- Ayarlar test verisine bakarak seçilmez.
- Görüntü, video ve model ağırlıkları repoya girmez, Drive'da durur. `data/subsets/` içindeki listeler değişmez.

## Kim kimden ne bekliyor?

| Bekleyen | Kimden | Ne |
|---|---|---|
| Özkan | Çağatay | Büyük CLIP'le yeniden üretilen S3 dosyaları (E10): **hazır (31 Aralık)**, `outputs/kanit/S3/`; S4 ve S5 onlardan başlar. Liste işleyen betik ve uydu tespit modeli (E6) hazır |
| Çağatay | Özkan | 5 VisDrone dizisi ve videoları (E5), uydurma işaretlemesi (Ç8), S4 ve S5 dosyaları (E16) |
