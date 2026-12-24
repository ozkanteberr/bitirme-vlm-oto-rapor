# Eyüp: tespit, takip ve olay görevleri

İşler önem sırasındadır, yukarıdan aşağıya ilerle. Tarih yok, sıra var. Bir iş başkasını bekliyorsa altında yazıyor; o sırada bir sonrakine geç.

## Şu an neredeyiz

**Biten işler**

- YOLO11m iki kez eğitildi, 20 turluk model seçildi.
- ByteTrack ayarlandı (eski tespit modeliyle).
- Olay sınıflandırma 1.391 test videosunda %81,7 doğruluk verdi.
- Öğrenme hızı ve görüntü boyutu aramasının kodu `main`'de. **Sonucu henüz yok.**

**Senden sonra değişenler**

- **CenterNet'i Özkan eğitti.** Aynı 50 eğitim ve 6 doğrulama dizisiyle ilk sonuç: mAP@0,5:0,95 **0,158** (YOLO11m 0,246). İki sayı farklı araçla ölçüldü; aynı kodla puanlamak için senin YOLO dosyan gerekiyor.
- **İlk gerçek rapor üretildi, olay adımı eksik.** Özkan `TrafficCollision_034` videosunu CenterNet ve ByteTrack ile rapora dönüştürdü: gözle sayılan 9 araç = bulunan 9 iz. Olay adımı, sınıflandırıcı dosyası ekip klasöründe olmadığı için atlandı.
- **Tek komutluk rapor hattı, S4 komutu ve CenterNet kodu `main`'de** (27 ve 28 numaralı PR). Sonradan video ilerledikçe güncellenen rapor (30), modele ve sınıfa özel güven sınırı (32) ve kamera hareketinin nesne hareketinden ayrılması (33) da eklendi. Çalışmaya başlamadan `main`'i güncelle.

**Eksikler:** arama sonucu, yeni modelle takip ayarı, SORT, beş sınıflık sonuç, uydu görüntüleri için tespit, tarafsız son ölçüm.

## Görev listesi

| No | İş | Neyi bekliyor |
|---|---|---|
| **Hemen** | | |
| E17 | Model dosyalarını ekip klasörüne koy | – |
| E2 | Olay adımı da olan ilk raporu üret | – (video ve betimleme Drive'da) |
| **Şimdi** | | |
| E1 | Öğrenme hızı ve görüntü boyutu aramasını çalıştır | – |
| E3 | Takip ayarlarını yeni modelle yeniden ara, BoT-SORT'u da ekle | E1 |
| E4 | Beş nesne sınıfının sonucunu ayrıca ver | E1 |
| E5 | Referans kümesi için 5 VisDrone dizisi seç | – |
| **Sonra** | | |
| E6 | Uydu görüntüleri için ayrı tespit modeli dene | – |
| E7 | SORT ile karşılaştır | E3 |
| E9 | Resmî doğrulama dizilerinde son ölçümü yap | E1, E3, E7, E8 |
| E10 | S3, S4 ve S5 sürümlerinin kanıt dosyalarını üret | E3, Çağatay'ın S2 dosyaları |
| **Daha sonra** | | |
| E12 | Olay sınıflandırmada daha büyük CLIP modelini dene | – |
| E13 | Takibin tekrar bildirimi ne kadar azalttığını ölç | E10 |
| E14 | Güven sınırlarını ve sayım hatası tanımını birleştir | E2 |
| E15 | Güncellenen raporu gerçek videoda dene | E2 |
| E16 | Hata örneklerini ve şekilleri hazırla, insan değerlendirmesine katıl | E9, E10 |
| **En son (tez)** | | |
| E11 | Tezde kendi bölümlerini gözden geçir | – |
| **Özkan'da** | | |
| E8 | CenterNet eğitimi ve YOLO11m ile karşılaştırma | E17 |

E5, bilgisayar beklerken yapılabilecek kısa bir iş; E1 çalışırken yapabilirsin.

---

## Hemen

### E17. Model dosyalarını ekip klasörüne koy

**Neden:** Bu iki dosya senin kendi Drive'ında, ekipten kimse erişemiyor. İlk rapor ve CenterNet karşılaştırması bunları bekliyor. Küçük bir iş ama iki işin önünü açıyor.

**Nasıl:** Şu iki dosyayı `Bitirme_Projesi/outputs/` altında aynı yola kopyala:

| Dosya | Ekip klasöründeki yeri |
|---|---|
| Olay sınıflandırıcısı: `tune.py` çıktısı olan, adı `_ayar` ile biten klasördeki `classifier.joblib` | `outputs/events/<klasörün adı>/classifier.joblib` |
| Seçilen YOLO modeli: `yolo11m_visdrone_p20/weights/best.pt` | `outputs/detection/yolo11m_visdrone_p20/weights/best.pt` |

Ekip klasörü "Benimle paylaşılanlar" altındaki `Bitirme_Projesi`dir. Kendi Drive'ında aynı adlı başka bir klasör varsa karıştırma.

**Bitti sayılması için:** Özkan iki dosyayı da kendi hesabından görebiliyor.

### E2. Olay adımı da olan ilk raporu üret

**Neden:** Betimleme, tespit ve takip birlikte denendi, olay adımı hiç denenmedi. Raporu YOLO11m ile de görmemiz gerekiyor; ilk raporda CenterNet kullanıldı. Mevcut modelle yap, E1'i bekleme.

**İlk raporda görülen eksikler:** Trafik ışığı yaya sanılıyor, iki kişi kaçırılıyor, pikaplar otomobil sayılıyor, betimleme kazadan söz etmiyor. YOLO ile bunların hangisi düzeliyor, özellikle bak.

**Hazır olanlar:** Ekip klasöründe `outputs/ilk_rapor/TrafficCollision_034/` içinde video ve `1_betimleme.json` var. Video test bölümünden ve `capera_eval_200` ile `gold_40` listelerinde yok.

**Nasıl:** Önce `main`'i güncelle, sonra repo klasöründe tek komut yeterli. `K` ilk rapor klasörünün, `M` olay klasörünün, `W` YOLO dosyasının tam yolu:

```bash
K="<...>/Bitirme_Projesi/outputs/ilk_rapor/TrafficCollision_034"
M="<...>/outputs/events/<_ayar ile biten klasör>"
W="<...>/outputs/detection/yolo11m_visdrone_p20/weights/best.pt"

python -m src.pipeline --video "$K/TrafficCollision_034.mp4" --dataset capera --caption "$K/1_betimleme.json" --events-model "$M/classifier.joblib" --weights "$W" --out "$K/hat"
```

Colab'da hücrenin ilk satırına `%%bash` ekle. Komut her adımın sonucunu yazar; bir adım çalışmazsa durmaz, o bilgi raporda BELİRSİZ kalır ve nedeni `hat/adimlar.json` içinde görünür. Rapor `hat/rapor/` klasöründe.

Sonra raporu videoyla birlikte izle. Yanlış sayılan, kaçırılan ve gereksiz yere BELİRSİZ kalan bilgileri yaz. Bu bir trafik kazası videosu; olay sınıflandırıcının zayıf olduğu sınıflardan biri (F1 0,63), o yüzden olay sonucuna özellikle bak.

**Bitti sayılması için:** Rapor çıktı, bütün adımlar “tamam”, `hat/` klasörü Drive'da, hataların listesi Özkan'da.

---

## Şimdi

### E1. Öğrenme hızı ve görüntü boyutu aramasını çalıştır

**Neden:** Kod hazır ama sonuç repoda yok. Sonraki bütün takip ölçümleri burada seçilecek modele bağlı.

**Nasıl:** `notebooks/13_tespit_ayar_arama.ipynb` dosyasını çalıştır.

**Çalıştırmadan önce mutlaka yap:** Veri indirme hücresinden `visdrone_val` sözcüğünü çıkar, yalnızca `visdrone_train` kalsın.

Nedeni şu: Resmî doğrulama dosyası bu kez inerse kod, eğitimde 50 yerine 56 dizinin tamamını kullanır ve başka dizilerde ölçer. O zaman yeni adaylar, 50 diziyle eğitilmiş mevcut modelle karşılaştırılamaz. Mevcut model de ayrılan 6 diziyi görmemiş olur, yeniler görmüş olur.

Ekip klasörünü Drive'dan bağlayarak çalışıyorsan dikkat: Zip orada durduğu için kod onu kendiliğinden bulur. Arama sırasında `DATA_ROOT` yalnızca indirdiğin klasörü göstermeli.

Dönüştürme bitince `stats.json` çıktısında **50 eğitim ve 6 doğrulama dizisi** yazdığını kontrol et.

**Seçerken:** Yalnızca mAP'ye bakma, takip ve sayım sonucunu da değerlendir. 6 dizide çok küçük farklar rastlantı olabilir. Fark belirgin değilse mevcut modelde kal.

**Bitti sayılması için:** `tespit_ayar_arama.csv` ve takip karşılaştırması `thesis/figures/data/` içinde. Seçilen model ve nedeni `configs/detection.yaml` içinde. 1280 piksel seçildiyse `configs/tracking.yaml` içindeki `imgsz` de değişti.

### E3. Takip ayarlarını yeni modelle yeniden ara, BoT-SORT'u da ekle

**Neden:** Ayarlar eski modelin kutularına göre seçildi. Seçilen modelin 3 test dizisindeki sonucu da hiç ölçülmedi; bu yüzden CenterNet ile takip karşılaştırması yapılamıyor. Ayrıca eski modelle, ayarı hiç değiştirilmemiş BoT-SORT bizim ayarlı ByteTrack'e çok yakın çıktı:

| Takipçi (6 dizi, eski model) | IDF1 | Sayım hatası | Kimlik değişimi |
|---|---:|---:|---:|
| ByteTrack, seçilen ayar | 0,690 | 6,84 | 51 |
| BoT-SORT, varsayılan ayar | 0,696 | 6,59 | 276 |

BoT-SORT da ayarlanmadan ByteTrack'in daha iyi olduğunu söyleyemeyiz.

**Nasıl:**
1. ByteTrack aramasını yeni modelle çalıştır: `python -m src.tracking.tune --config configs/tracking.yaml`
2. `src/tracking/tune.py` şu an yalnızca ByteTrack kuruyor (`make_tracker`). BoT-SORT'u ekle. BoT-SORT kamera hareketini hesaplamak için karenin kendisine de ihtiyaç duyar; yalnızca kayıtlı kutular yetmez.
3. İki takipçide de aynı 3 ayar dizisini ve aynı 3 test dizisini kullan.
4. Test dizilerine yalnızca en sonda, bir kez bak.

**Çakışmaya dikkat:** `src/tracking/tune.py` ve `src/tracking/track.py` değişti: CenterNet desteği ve `--tag` seçeneği `main`'de. BoT-SORT'u güncel `main` üzerine ekle.

**CenterNet'in aynı 3 test dizisindeki sonucu** (ayarlı ByteTrack): MOTA 0,359, IDF1 0,594, kimlik değişimi 180, sayım hatası 7,32. CenterNet ayarı değişirse yenilenecek.

**Bitti sayılması için:** Dört satırlık tablo hazır: iki takipçi, varsayılan ve seçilen ayar, aynı test dizileri. Seçim `configs/tracking.yaml` içinde.

### E4. Beş nesne sınıfının sonucunu ayrıca ver

**Neden:** Öneride beş sınıf için söz verdik. Modelimiz on sınıflı, bu yüzden ortalama aynı şeyi anlatmıyor. Kabul ettiğimiz beş sınıf: yaya, otomobil, kamyonet, kamyon, otobüs.

**Nasıl:** Yeniden eğitim gerekmez. Var olan sınıf sonuçlarından ayrı tablo çıkar. Eldeki sayılarla beş sınıfın ortalama mAP@0,5:0,95 değeri ilk modelde 0,311, seçilen modelde 0,315. CenterNet'in ilk modelinde bu ortalama 0,211 (farklı araçla ölçüldü).

Öneride IoU da var. Takip çıktısındaki `motp`, eşleşen kutular arasındaki ortalama uzaklıktır; ortalama IoU = 1 − `motp`. Sayım hatasını da bu beş sınıf için hesapla (`counts.csv`).

**Bitti sayılması için:** Beş sınıfın her biri için mAP ve sayım hatası, ayrıca genel ortalama IoU tabloda.

### E5. Referans kümesi için 5 VisDrone dizisi seç

**Neden:** İnsanların yazacağı 40 referans rapordan 5'i VisDrone videosu olacak. Şu an 35 örnek var.

**Nasıl:** Resmî doğrulama bölümündeki 7 diziden 5'ini seç. Gündüz ve gece, kalabalık ve sakin, alçak ve yüksek çekim gibi farklı durumlar bulunsun. Bu diziler hiçbir eğitimde veya ayar aramasında kullanılmayacak. Liste dosyasını değiştirme; dizi adlarını ve seçme nedenini Özkan'a gönder.

Zip artık ekip klasöründe de var: `datasets/VisDrone-MOT/VisDrone2019-MOT-val.zip`.

**Bitti sayılması için:** 5 dizi adı ve her birinin kısa açıklaması Özkan'da.

---

## Sonra

### E6. Uydu görüntüleri için ayrı tespit modeli dene

**Neden:** Modelimiz yalnızca VisDrone sınıflarını biliyor. VRSBench görüntülerindeki uçak, gemi, saha ve depolama tankını bulamıyor. Nesne sayısı geçen 142 VRSBench referansının 123'ünde modelin tanımadığı bir nesne var. S4 sürümünün uydu görüntülerinde anlamlı olması buna bağlı.

**Nasıl:**
1. Önce hazır modeli dene: Ultralytics'in DOTA ile eğitilmiş `yolo11m-obb.pt` modeli. Eğitim gerektirmez, 15 sınıfı var. Sınıfların Türkçe adları `configs/classes_tr.yaml` içinde hazır.
2. Bu model eğik kutu üretir. Kod `r.boxes` okuyor; bu modelde sonuç `r.obb` içinde. Düz kutuya çevirmek için `r.obb.xyxy` kullanılabilir.
3. 20–30 VRSBench görüntüsünde sonuçlara gözle bak.
4. **Veri karışmasını kontrol et.** VRSBench görüntülerinin bir bölümü DOTA'dan geliyor. Hazır model bu görüntüleri eğitimde görmüş olabilir. DOTA kaynaklı olanlar (`P` ile başlayan kimlikler) ile DIOR kaynaklı olanların sonucunu ayrı ver.
5. Uydu görüntüsünde bu model, İHA videosunda YOLO11m kullanılsın. Kanıt dosyasında hangisinin çalıştığı yazsın.

**Bitti sayılması için:** Uçak, gemi veya saha içeren bir VRSBench görüntüsünden geçerli kanıt dosyası çıkıyor. Kullanıp kullanmama kararı nedeniyle birlikte yazıldı.

### E7. SORT ile karşılaştır

**Neden:** Öneride söz verdiğimiz takip yöntemi SORT. ByteTrack'i ek olarak kullanıyoruz, ama SORT'un sonucu da tezde olmalı.

**Nasıl:** SORT'u aynı tespit kutularıyla çalıştır. Ayarlarını (izin kaç kare bekletileceği, en az kaç karede görülmesi gerektiği, örtüşme sınırı) aynı ayar dizilerinde seç. Aynı test dizilerinde ölç. Kullandığın kodun lisansını kontrol et.

**Bitti sayılması için:** SORT, ByteTrack ve BoT-SORT aynı tabloda: MOTA, IDF1, kimlik değişimi, sayım hatası.

### E8. CenterNet eğitimi ve YOLO11m ile karşılaştırma (Özkan yapıyor)

**Durum:** Kod `main`'de. İlk 20 turluk eğitim bitti, en iyi tur 9. Öğrenme hızı araması sürüyor; üç değerden 0,0005 şimdilik önde (0,153), ama fark küçük ve son deneme yarım.

**Senden gereken:** Yalnızca E17'deki YOLO dosyası. Özkan iki modeli aynı karelerde ve aynı kodla puanlayacak.

### E9. Resmî doğrulama dizilerinde son ölçümü yap

**Neden:** Bütün seçimleri aynı 6 diziye bakarak yapıyoruz. Bu yüzden sonuçlar olduğundan iyi görünebilir. Resmî doğrulama bölümündeki 7 dizi hiçbir seçimde kullanılmadı, tarafsız ölçüm için en uygun veri.

**Nasıl:**
1. Bütün model ve ayar seçimleri **bittikten sonra** yap.
2. Resmî doğrulama zip'ini ekip klasöründen al (`datasets/VisDrone-MOT/`), modeli yeniden eğitme.
3. `python -m src.tracking.evaluate --config configs/tracking.yaml --tag son_olcum` çalıştır. Zip varsa kod bu 7 diziyi kendiliğinden kullanır.
4. Tespit puanını da bu 7 dizide hesapla.
5. Sonuca bakıp ayar değiştirme. Değiştirirsen ölçüm tarafsız olmaz.

**Bitti sayılması için:** Seçilen sistemin ve karşılaştırılan yöntemlerin 7 dizideki sonuçları tezin ana tablosunda.

### E10. S3, S4 ve S5 sürümlerinin kanıt dosyalarını üret

**Neden:** Tezin ana deneyi, her modülün rapora ne kattığını gösterecek.

| Sürüm | İçinde ne var |
|---|---|
| S3 | Betimleme + olay |
| S4 | Betimleme + olay + tespit |
| S5 | Betimleme + olay + tespit + takip |

**Nasıl:**
1. Çağatay'ın S2 dosyalarını başlangıç al ve betimlemeyi değiştirme.
2. Komutlar şu an tek video için. Bir listeyi baştan sona işleyen, yarıda kalırsa devam eden küçük bir betik yaz.
3. **S4 artık belli:** Videoda S4'ü `python -m src.detection.video --source <video> --merge <S3 dosyası> --out <S4 dosyası>` ile üret (`main`'de). S5'i yine S3 dosyasından `src.tracking.track --merge` ile üret. S4'ü S5'ten izleri silerek yapma: takip kütüphanesi ize bağlanamayan tespitleri attığı için karşılaştırma yanlış olur.
4. Uydu görüntülerinde olay ve takip yoktur, yalnızca tespit eklenir.

**Bitti sayılması için:** Üzerinde anlaşılan bütün örneklerin üç sürümü denetimden geçiyor ve Drive'da.

---

## Daha sonra

### E12. Olay sınıflandırmada daha büyük CLIP modelini dene
`configs/events.yaml` içinde `openai/clip-vit-large-patch14` seçeneği yazılı ama denenmedi. Seçimi yine yalnızca eğitim videolarıyla yap, testte bir kez ölç. Özellikle zayıf sınıflara bak: koşu (F1 0,48) ve trafik kazası (0,63). Karelerin ortalaması hareketi kaybediyor olabilir; art arda gelen kareler arasındaki farkı da özellik olarak dene.
**Bitti sayılması için:** İki CLIP modelinin doğruluk ve makro-F1 değerleri, süreleriyle birlikte tabloda.

### E13. Takibin tekrar bildirimi ne kadar azalttığını ölç
Dördüncü araştırma sorusu bu. VisDrone dizilerinde gerçek nesne sayısını, takipsiz sayımı ve takipli sayımı karşılaştır. Takipsiz sayımın nasıl yapılacağını (ör. belirli aralıklı karelerdeki kutuların toplamı) ölçümden önce yaz.
**Bitti sayılması için:** Aynı nesnenin fazladan kaç kez bildirildiği iki sistem için de biliniyor.

### E14. Güven sınırlarını ve sayım hatası tanımını birleştir
İki küçük uyuşmazlık var:
- Takip 0,40 üstü izleri sayıyor, rapor YOLO için 0,50 altını düşük güvenli kabul ediyor. Aradaki izler sayıyı gereksiz yere BELİRSİZ yapabilir. CenterNet'in sınırları ölçülerek kondu (`configs/report.yaml` > `detector_min_score`); YOLO'nunki, `best.pt` gelince Özkan tarafından aynı yöntemle (`src.detection.reliability`) ölçülecek.
- Sayım hatası `src/tracking/evaluate.py` ve `src/eval/structured.py` içinde farklı hesaplanıyor.

Özkan ile tek sınır ve tek tanım seçin.
**Bitti sayılması için:** İki dosya aynı örnekte aynı sayıyı veriyor, sınırların nedeni yazıldı.

### E15. Video ilerledikçe güncellenen raporu gerçek videoda dene
Kodu Özkan yazdı (`src/report/stream.py`, `main`'de), nesne kimlikleri ara raporlarda korunuyor. Bir CapERA videosunda ve uzun bir VisDrone dizisinde çalıştır. Aynı nesne iki kez "yeni" diye bildiriliyor mu, "Düzeltme" satırları gereksiz yere çoğalıyor mu bak.
**Bitti sayılması için:** İki videonun günlüğü ve gördüğün sorunların listesi Özkan'da.

### E16. Hata örneklerini ve şekilleri hazırla, insan değerlendirmesine katıl
Kaçırılan küçük nesne, kimlik karışması ve yanlış olay için ikişer örnek seç. Üzerinde kutular olan kareler ve sonuç grafiklerini tez biçiminde hazırla. Demoda gösterilecek kutulu videoyu da çıkar. İnsan değerlendirmesinde raporları sistem adlarını görmeden puanla.
**Bitti sayılması için:** Altı hata örneği, şekiller ve sana verilen puanlamalar tamam.

---

## En son (tez)

### E11. Tezde kendi bölümlerini gözden geçir

**Bölümler:** 1.2.4 (literatür), 1.4.3, 1.4.4 (yöntemler), 2.4.3, 2.4.4 (deneyler). Güncel dosya `TEZ_TASLAK_v07`.

**Bak:** Eğitim ayarları doğru mu? Kaynaklar iddiayı destekliyor mu? 2.4.3'e iki eğitimin karşılaştırması eklendi (Tablo 2.10), sayıları sen doğrula. Düzeltmeleri dosyada değil, bölüm numarasıyla mesaj olarak gönder.

**Bitti sayılması için:** Beş bölümün her biri için "tamam" ya da düzeltme listesi gönderildi.

---

## Uyulacak kurallar

- Görev listesi artık bu dosyadır (`gorevler/EYUP.md`). Çalışmaya başlamadan `main`'i güncelle ve buradan oku.
- Bir işi bitirince aynı PR'da görev listesindeki satırına "bitti" yaz ve sonucu ekle. Görev numaralarını değiştirme.
- `main` dalına doğrudan yazma. Her iş için `eyup/<iş adı>` dalı aç, PR gönder.
- Karşılaştırdığın yöntemler aynı dizileri, aynı sınıfları ve aynı puanlama kodunu kullansın.
- Ayarları test verisine bakarak seçme.
- Görüntü, video ve model ağırlıklarını repoya koyma. Bunlar Drive'da durur; repoya yalnızca küçük sonuç tabloları ve şekiller girer.
- `data/subsets/` içindeki listeleri değiştirme.
- Sonuçla birlikte şunları da yaz: kaç dizi veya video, hangi ayarlar, ayar neye göre seçildi.

## Başkalarından beklediklerin

| Kimden | Ne |
|---|---|
| Çağatay | Bütün örneklerin S2 kanıt dosyaları (E10) |
| Özkan | Güven sınırları ve sayım tanımı kararları (E10, E14) |

## Senden beklenenler

| Kim bekliyor | Ne |
|---|---|
| Özkan | `classifier.joblib` ve YOLO `best.pt` (E17) |
| Özkan | 5 VisDrone dizisinin adı (E5) |
