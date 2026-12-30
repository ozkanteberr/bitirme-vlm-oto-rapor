# Eyüp: uzun eğitimler

Uzun eğitimler üç bilgisayarda aynı anda çalışacak. Bu listede yalnızca senin payın var; bütün bölüşüm ve ortak kurallar README'de, "Eğitimleri üç bilgisayara bölme" bölümünde. Tarih yok, sıra var.

## Görev listesi

| No | İş | Eğitim sayısı | Neyi bekliyor |
|---|---|---:|---|
| **Hemen** | | | |
| E8 | CenterNet'i seçilen hızla eğit | 1 | – |
| **Sonra** | | | |
| E1-a | YOLO ayar araması: iki öğrenme hızı, iki sürümde | 4 | E8 (aynı hesapta tek ekran kartı) |
| E1-ara | Bugünkü ayarlı YOLO11m, 20 tur, tohum 43 | 1 | Hiçbir karar; E1-a bitince hemen |
| E1-b | YOLO11m'in en iyi ayarını tohum 43 ve 44 ile doğrula | 2 | Bütün ayar araması |
| E1-c | 1280 piksel, tohum 43 | 1 (P2 denenirse 2) | E1-b ve sürüm seçimi |
| E1-d | Seçilen model, 20 tur, tohum 43 | 1 | E1-c ve boyut kararı (Özkan) |

## Başlamadan önce

1. Ekip klasörü `Bitirme_Projesi`nin kısayolunu kendi Drive'ında "Drive'ım" altına ekle. Kod çıktıları oraya yazar; kısayol yoksa sonuçlar oturumla birlikte silinir.
2. Colab'da çalışma zamanını T4 yap. Ücretli birim satın alma.
3. Yalnızca `visdrone_train` indir. Defter "50 / 6" yazmıyorsa eğitime başlama.
4. Oturum kapanırsa defteri baştan çalıştır; eğitim son kayıtlı turdan sürer.

## Hemen

### E8. CenterNet'i seçilen hızla eğit

**Neden:** Projede iki tespit yöntemini karşılaştırıyoruz. İlk CenterNet eğitiminde öğrenme hızı aranmamıştı. Aramada 0,0005 öne geçti: 10 turda 0,0001 → 0,141 ve 0,00025 → 0,144 iken 0,0005 daha 6. turda 0,153'e ulaştı. Seçim en iyi tura göre yapıldığı için kalan 4 tur bu kararı değiştiremez; onları beklemeden başla.

**Nasıl:** `notebooks/14_centernet_egitim.ipynb` defterini aç. Drive'ı bağla, 1–3. bölümleri çalıştır, sonra 4. bölümde asıl eğitimi başlat. Defter doğru hızla hazır, bir şey değiştirme:

```bash
python -u -m src.detection.centernet_train --lr 0.0005 --name centernet_r18_visdrone_lr0.0005
```

- 20 tur, T4'te yaklaşık 2 saat. İzleme hücresi eğitim boyunca açık kalsın.
- Her tur Drive'da `outputs/detection/centernet_r18_visdrone_lr0.0005/` altına kopyalanır. İlk turdan sonra klasörün oluştuğuna bak.
- Defterin 5. ve 6. bölümlerini (karşılaştırma, takip) çalıştırma; onları Özkan yapacak.

**Bitti sayılması için:** 20 tur tamam; `best.pt` ve `results.csv` Drive'da; en iyi turun mAP50-95 ve mAP50 değerleri Özkan'a yazıldı.

## Sonra: YOLO eğitimleri (E1)

CenterNet biter bitmez başlayabilirsin. `notebooks/16_yolo_ayar_arama.ipynb` defterini aç, T4 seç, ilk hücreye `KISI = 'eyup'` yaz ve hücreleri "Ayar araması" bölümünün sonuna kadar çalıştır. Defter yalnızca senin 4 eğitimini yapar ve sonuçları `outputs/yolo_ayar/` altına yazar.

**Durum (30 Aralık):** 4 denemeden ilki bitti (YOLO26m, düşük hız: doğrulama mAP50-95 0,2603). Kalan 3 deneme: YOLO11m düşük hız, iki sürümde yüksek hız.

**Kaldığın yerden sürdürmek için:** Eski oturumda Drive, yeni yazılan klasörleri göstermedi; program ilk denemeden sonra durdu ve onu baştan başlattı. Düzeltme `main`'de.
1. "Çalışma zamanı > Bağlantıyı kes ve çalışma zamanını sil" de. Yalnızca hücreyi yeniden çalıştırmak yetmez, Drive'ın yeniden bağlanması gerekir.
2. Defteri GitHub'dan yeniden aç, `KISI = 'eyup'` yaz, baştan çalıştır. Biten deneme atlanmalı, eğitim `yolo11m_hiz_dusuk_tohum42` ile başlamalı. `yolo26m_hiz_dusuk_tohum42` yeniden başlarsa durdur ve Özkan'a yaz.
3. `yolo_ayar/suren/` içindeki aynı adlı klasörleri şimdilik silme.

- Oturum kapanırsa defteri yeniden aç, `KISI` değerini yine yaz, baştan çalıştır. "Başka bir oturumda sürüyor olabilir" derse eski oturumun kapandığından emin ol, sonra `DEVRAL = True` yap.
- **15 numaralı defteri çalıştırma:** payları ayırmaz, Özkan'ın süren eğitimiyle çakışır.
- E1-b için "Doğrulama" bölümünü, Özkan arama tablosunun hazır olduğunu yazınca çalıştır.

- **E1-a:** AdamW, hız 0,00024 ve 0,0021; YOLO26m ve YOLO11m; tohum 42, 10 tur. Başka hiçbir ayar değişmez.
- **E1-ara:** `notebooks/17_yolo_boyut_tam.ipynb` defterini aç, T4 seç, `KISI = 'eyup'` yaz, 2. bölümün sonuna kadar çalıştır. Yaklaşık 2 saat. E1-b hazır olduğunda bu eğitim sürüyorsa önce bunu bitir.
- **E1-b:** YOLO11m'in aramada en iyi çıkan ayarı; tohum 43 ve 44, 10 tur.
- **E1-c:** 17 numaralı defterin 3. bölümü. Seçilen sürüm ve ayar, 1280 piksel, tohum 43. Seçilen YOLO26 ise küçük nesne katmanı (P2) da aynı tohumla.
- **E1-d:** 17 numaralı defterin 4. bölümü. Seçilen model, 20 tur, tohum 43.

Ara puana bakıp deneme ekleme, çıkarma veya ayar değiştirme. Bir eğitim yarım kalırsa haber ver; başkası aynı eğitimi senden habersiz başlatmasın.

**Bitti sayılması için:** Payındaki eğitimlerin kayıtları ve ağırlıkları Drive'da, Özkan'a haber verildi.

## Ekip klasörüne kopyalanması istenen iki dosya (E17)

`classifier.joblib` ve `yolo11m_visdrone_p20/weights/best.pt`. Yerleri [Özkan'ın listesinde](OZKAN.md), E17.

## Artık başkasında olan görevler

| No | İş | Kimde |
|---|---|---|
| E1 | YOLO sürüm karşılaştırması, kod ve kararlar | [Özkan](OZKAN.md) |
| E2 | Olay adımı da olan ilk rapor | [Çağatay](CAGATAY.md) |
| E3, E4, E5, E7, E9, E13, E14, E15 | Takip, beş sınıf sonucu, VisDrone dizileri, SORT, son ölçüm, tekrar bildirim, güven sınırları, gerçek videoda deneme | Özkan |
| E6, E12, E16 | Uydu görüntüsünde tespit, büyük CLIP modeli, hata örnekleri ve şekiller | Çağatay |
| E8 (kalanı) | CenterNet'in karşılaştırması ve takip ayarı | Özkan |
| E10 | Kanıt dosyaları | S3 Çağatay; S4 ve S5 Özkan |
| E11 | Tez bölümleri | 1.2.4, 1.4.3, 1.4.4, 2.4.3 Özkan; 2.4.4 Çağatay |
| E17 | Olay dosyasını yeniden üretme | Çağatay |
