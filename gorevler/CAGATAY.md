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
| **Hemen** | | |
| E17 | Olay sınıflandırıcı dosyasını hazırla | – |
| E2 | Olay adımı da olan ilk raporu üret | E17 |
| E10 (S3) | Hazır 35 örneğin S3 dosyalarını üret | E17 |
| **Şimdi** | | |
| Ç12 | ResNet-50'ye hazır bir Türkçe dil modeli bağla ve ölç (küçük deneme) | – |
| Ç14 | Tezin sonuç bölümünü ve demo metinlerini tamamla | – (Ç6 bitti) |
| E6 | Uydu görüntüleri için ayrı tespit modeli dene | – (Özkan'ın S4 ve S5 dosyaları bunu bekliyor) |
| **Bekleyen** | | |
| Ç9 | S1 ve S2 dosyalarına 5 VisDrone dizisini ekle | 5 dizinin `gold_40.txt` listesine eklenmesi (Özkan); videolar hazır |
| E1 (payın) | YOLO eğitimlerinden sana düşenler (5 veya 6 eğitim) | İlk 2 eğitim hazır; ekran kartın boşken başlat |
| Ç8 | Uydurma incelemesini ve `rapor_b` işaretlemesini insan kontrolüyle tamamla | Özkan'ın işaretlemesi |
| **Daha sonra** | | |
| Ç11 | Videoyu bütün göndermekle 8 kare göndermeyi karşılaştır | Kredi harcar, önce ekibe sor |
| E12 | Olay sınıflandırmada daha büyük CLIP modelini dene | – |
| E16 | Hata örneklerini ve şekilleri hazırla | E9 ve E10 (Özkan) |
| Ç13 | İnsan değerlendirmesine katıl | Beş sürümün çıktıları |
| **En son (tez)** | | |
| Ç10 | Tezde kendi bölümlerini gözden geçir (olay bölümü 2.4.4 de sende) | – |

E17 küçük bir iş ve iki işin önünü açıyor, önce onu bitir. Ç12 eğitimi sürerken Ç14'ü veya E6'yı yapabilirsin.

---

## Hemen

### E17. Olay sınıflandırıcı dosyasını hazırla

**Neden:** Olaylı ilk rapor (E2) ve S3 dosyaları `classifier.joblib` dosyasını bekliyor. Dosya ekip klasöründe yok. Özkan dosyayı Eyüp'ten isteyecek; gelirse yeniden üretmene gerek kalmaz. Gelmesini bekleme, dosya repodaki kodla yeniden üretilebilir.

**Nasıl:** `notebooks/12_olay_capera.ipynb` defterinde Drive, kurulum ve veri hücrelerini çalıştır. "Tüm özellikler" bölümünden sonrasının yerine şunu kullan; defterin kendi hücreleri ayarsız modeli üretir:

```bash
python -m src.events.features --config configs/events.yaml --split train --per-frame
python -m src.events.features --config configs/events.yaml --split test --per-frame
python -m src.events.tune --config configs/events.yaml
```

Dosya `outputs/events/<tarih>_clip-vit-base-patch16_ayar/classifier.joblib` olarak yazılır.

**Denetim:** Aynı ayar seçilmeli: 16 kare, ortalama, C=300, ağırlıksız. Test doğruluğu 0,817 ve makro-F1 0,827 olmalı. Farklı çıkarsa ayarla oynama, Özkan'a yaz.

**Bitti sayılması için:** Dosya ekip klasöründe, sonuçlar yukarıdakilerle aynı.

### E2. Olay adımı da olan ilk raporu üret

**Neden:** Betimleme, tespit ve takip birlikte denendi, olay adımı hiç denenmedi. Raporu YOLO11m ile de görmemiz gerekiyor; ilk raporda CenterNet kullanıldı. Eldeki modelle yap, YOLO sürüm karşılaştırmasını (E1) bekleme.

**İlk raporda görülen eksikler:** Trafik ışığı yaya sanılıyor, iki kişi kaçırılıyor, pikaplar otomobil sayılıyor, betimleme kazadan söz etmiyor. YOLO ile bunların hangisi düzeliyor, özellikle bak.

**Hazır olanlar:** Ekip klasöründe `outputs/ilk_rapor/TrafficCollision_034/` içinde video ve `1_betimleme.json` var. Video test bölümünden ve `capera_eval_200` ile `gold_40` listelerinde yok.

**Nasıl:** Önce `main`'i güncelle, sonra repo klasöründe tek komut yeterli. `K` ilk rapor klasörünün, `M` olay klasörünün (E17), `W` YOLO dosyasının tam yolu. Eski YOLO dosyası ekip klasöründe yok; sürüm karşılaştırmasında eğitilen YOLO11m'i kullan. Tohum 42, puanına bakılarak değil ilk tohum olduğu için seçildi:

```bash
K="<...>/Bitirme_Projesi/outputs/ilk_rapor/TrafficCollision_034"
M="<...>/outputs/events/<_ayar ile biten klasör>"
W="<...>/outputs/yolo_surum/agirliklar/yolo11m_tohum42/best.pt"

python -m src.pipeline --video "$K/TrafficCollision_034.mp4" --dataset capera --caption "$K/1_betimleme.json" --events-model "$M/classifier.joblib" --weights "$W" --out "$K/hat"
```

Colab'da hücrenin ilk satırına `%%bash` ekle. Komut her adımın sonucunu yazar; bir adım çalışmazsa durmaz, o bilgi raporda BELİRSİZ kalır ve nedeni `hat/adimlar.json` içinde görünür. Rapor `hat/rapor/` klasöründe.

Sonra raporu videoyla birlikte izle. Yanlış sayılan, kaçırılan ve gereksiz yere BELİRSİZ kalan bilgileri yaz. Bu bir trafik kazası videosu; olay sınıflandırıcının zayıf olduğu sınıflardan biri (F1 0,63), o yüzden olay sonucuna özellikle bak.

**Bitti sayılması için:** Rapor çıktı, bütün adımlar “tamam”, `hat/` klasörü Drive'da, hataların listesi Özkan'da.

### E10 (S3). Hazır 35 örneğin S3 dosyalarını üret

**Neden:** Tezin ana deneyi, her modülün rapora ne kattığını gösterecek. S3 = betimleme + olay. S4 ve S5'i Özkan bu dosyaların üstüne kuracak.

**Nasıl:**
1. S2'nin 35 dosyası `outputs/kanit/S2/` klasöründe. 15 CapERA videosuna olay sonucunu ekle; 20 uydu görüntüsünde olay yoktur, S3 dosyası S2 ile aynı kalır.
2. Betimlemeyi değiştirme. Denetim: `python -m src.evidence.export_records check --reference <S2 klasörü> <S3 klasörü>`.
3. Komut şu an tek video için: `python -m src.events.predict --video <video> --model <classifier.joblib> --merge <S2 dosyası> --out <S3 dosyası>`. Bir listeyi baştan sona işleyen, yarıda kalırsa devam eden küçük bir betik yaz; Özkan S4 ve S5'te de kullanacak.
4. 5 VisDrone dizisi Ç9'da eklenince onların S3 dosyalarını da üret.
5. `gold_40` sonuçlarına bakarak hiçbir ayarı değiştirme.

**Bitti sayılması için:** 35 örneğin S3 dosyaları denetimden geçiyor ve Drive'da, betik `main`'de.

---

## Şimdi

### Ç12. ResNet-50'ye hazır bir Türkçe dil modeli bağla ve ölç

**Karar (Özkan, 30 Aralık):** Ç6 tek başına yeterli değil, bu küçük deneme eklenecek. Ana sonucumuz yine Qwen3-VL-4B.

**Neden:**
- Öneride "önceden eğitilmiş bir metin üretme bileşeni" sözü, ResNet'in çıkardığı özellikleri kullanan bölüm için verildi. Qwen görüntüyü kendi kodlayıcısıyla okuyor; bizim ResNet modelinde ise metin bölümü sıfırdan eğitildi.
- 4B ile ResNet-50 arasındaki farkın (ana nesne F1 0,780 ve 0,632) nedeni belli değil: görüntü kodlayıcısı, boyut ve ön eğitim birlikte değişiyor. Bu denemede ResNet aynı kalır, yalnızca metin bölümü değişir.

**Sınırlar (aşma):** Tek dil modeli, tek bağlama yöntemi, üç öğrenme hızı, üç tohum: toplam 6 eğitim. Sonuç kötü çıkarsa yeni model veya ayar ekleme, olduğu gibi yaz.

**Ne sabit kalıyor?**

| Ayar | Değer |
|---|---|
| Görüntü kodlayıcısı | ResNet-50, ImageNet ağırlığı, tamamen sabit (`configs/baseline_resnet50.yaml` ile aynı) |
| Dil modeli | [`ytu-ce-cosmos/turkish-gpt2`](https://huggingface.co/ytu-ce-cosmos/turkish-gpt2): 124 milyon parametre, MIT lisansı |
| Veri | Aynı 4.500 eğitim ve 500 doğrulama örneği (`<deney>/data`) |
| Aday cümle | 5 (seçilen ResNet-50 ile aynı, yeniden aranmaz) |
| Tohum | Hız seçimi 42; asıl ölçüm 43, 44, 45 (ResNet-50'nin test tohumları) |

**Nasıl:**
1. **Önce kuralı yaz.** Aşağıdaki kuralları ve denenecek hızları eğitime başlamadan README'ye koy.
2. **Bağla.** ResNet görüntü başına 49 bölge için 2.048'lik özellik verir. Bunları öğrenilen tek bir doğrusal katmanla GPT-2'nin 768'lik girişine çevir ve cümlenin önüne koy. Özellikleri `src/captioning/feature_cache.py` ile bir kez hesapla. GPT-2'nin kendi kelime parçalayıcısını kullan.
3. **Dikkat:** Bu GPT-2'de başlangıç, bitiş ve dolgu işareti aynı kimlik (0). Dolguyu kayıptan çıkarırken gerçek bitiş işaretini de çıkarma; yoksa model cümleyi bitirmeyi öğrenemez.
4. **Küçük deneme:** 100 örnekle kısa bir eğitim yap. Kayıp düşüyor mu, model kaydedilip aynı metni verecek biçimde yeniden yükleniyor mu bak.
5. **Hız seçimi (3 eğitim, tohum 42):** GPT-2 için 0,00001, 0,00003 ve 0,0001; bağlama katmanı hepsinde 0,0003. Doğrulama kaybı en düşük olan seçilir. Doğrulama kaybı artınca eğitimi durdur, en iyi turu sakla.
6. **Asıl eğitim (3 eğitim):** Seçilen hızla tohum 43, 44 ve 45.
7. **Son ölçüm, bir kez:** 500 VRSBench ve 300 RSICD görüntüsü. Ana nesne F1, metin puanları ve yanlış görüntüyle eşleştirme denetimi (`src/eval/caption_controls.py`). Fark ve %95 güven aralığı için `src/captioning/final_test.py` içindeki yöntemi kullan: üç tohumun sayımları görüntü başına toplanır.

**Kurallar:**
- Doğrulama kaybını yalnızca kendi üç hızın arasında karşılaştır. Kelime parçalayıcısı farklı olduğu için eski ResNet modellerinin kaybıyla karşılaştırılamaz; modeller arası ölçü ana nesne F1'dir.
- "Hazır dil modeli kazandırdı" demek için VRSBench'te yeni model − ResNet-50 farkının güven aralığı tümüyle sıfırın üstünde olmalı. Değilse "gösterilemedi" yazılır.
- Test puanına bakıp hız, tohum veya aday sayısı değiştirilmez. Üç tohum da yazılır, en iyisi seçilmez.
- S1 dosyaları değişmez. Yeni model sonuç tablosuna ek satır olarak girer.
- Kazanç çıkarsa tek nedene bağlama: yeni metin bölümü hem hazır eğitilmiş hem daha büyük. Bunu ayırmak için aynı GPT-2'yi rastgele ağırlıkla da eğitmek gerekir; başlamadan önce Özkan'a yaz.

Kod `src/captioning/` içinde, ayarlar `configs/` içinde ayrı dosyada olsun, test ekle. Model ağırlıkları Drive'da durur, repoya girmez. EVREN kredisi harcamaz, yalnızca Colab ekran kartı ister. Eğitim sürerken Ç14'ü yapabilirsin.

**Bitti sayılması için:** Kural ve sonuç README'de; "Ölçülen sonuçlar" tablosunda VRSBench ve RSICD için "ResNet-50 + hazır Türkçe GPT-2" satırları var; 6 eğitimin çıktıları Drive'da.

### E1 (payın). YOLO eğitimleri

`notebooks/16_yolo_ayar_arama.ipynb` defterini aç, T4 seç, ilk hücreye `KISI = 'cagatay'` yaz ve "Ayar araması" bölümünün sonuna kadar çalıştır; yalnızca senin 2 eğitimini yapar. Ç12'nin kodu hazır olana kadar ekran kartın boşsa hemen başlat: herkesin payı bitmeden arama tablosu çıkmaz. 15 numaralı defteri çalıştırma, Özkan'ın süren eğitimiyle çakışır. Oturum kapanırsa `KISI` değerini yeniden yazıp baştan çalıştır.

- Ayar araması: MuSGD, hız 0,01; YOLO26m ve YOLO11m, tohum 42 (2 eğitim, 10'ar tur).
- Aramadaki 2 eğitimin bitince beklemeden: bugünkü ayarlı YOLO11m, 20 tur, tohum 44 (1 eğitim, yaklaşık 2 saat). `notebooks/17_yolo_boyut_tam.ipynb`, `KISI = 'cagatay'`, 2. bölümün sonuna kadar.
- 17 numaralı defterin 3. bölümü, ayar kararından sonra: 1280 piksel, tohum 44 (1 eğitim; YOLO26 seçilirse P2 için 1 daha).
- 17 numaralı defterin 4. bölümü, boyut kararından sonra: seçilen model, 20 tur, tohum 44 (1 eğitim).

**Bitti sayılması için:** Payındaki eğitimlerin kayıtları ve ağırlıkları Drive'da, Özkan'a haber verildi.

### Ç14. Tezin sonuç bölümünü ve demo metinlerini tamamla

Birinci (büyük model ile ResNet), ikinci (Türkçe ince ayar) ve beşinci (RSICD'ye aktarım) araştırma sorusunun yanıtını kısaca ve sayılarla yaz; üçünün de ölçümleri README'de. RSICD'deki düşüşü ve "GoogleEarth" kalıbını da yaz, yalnızca iyi sonucu verme. İyi ve kötü sonuç veren üçer örnek seç. Demoda gösterilecek görüntü ve videoların betimlemelerini hazırla. Örnekleri `gold_40` dışından seç.

**Bitti sayılması için:** Üç sorunun yanıtı sayılarla yazıldı, altı örnek seçildi.

### E6. Uydu görüntüleri için ayrı tespit modeli dene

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
