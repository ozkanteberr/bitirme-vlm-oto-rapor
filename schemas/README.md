# Şemalar — modüller arası sözleşme

`evidence.schema.json` (sürüm 0.1, taslak): bir görüntü veya video için tüm algı modüllerinin ortak çıktısı.
Rapor üreteci **yalnızca** bu dosyadaki bilgiyi kullanır; burada olmayan bilgi raporda "BELİRSİZ" yazılır.

| Alan | Ne | Kim doldurur | Rapordaki soru |
|---|---|---|---|
| `source` | Hangi görüntü/video, boyut, fps, süre | Hattı çalıştıran | — |
| `modules` | Hangi modül/model/sürüm kullanıldı (S1–S5'i ayırt eder) | Her modül kendini ekler | — |
| `caption` | Türkçe (ve isteğe bağlı İngilizce) betimleme | Çağatay | Ne? |
| `event` | Olay sınıfı + güven skoru (yalnızca video) | Çağatay | Ne oluyor? |
| `detections` | Nesne kutuları, sınıf, skor, 3×3 bölge, kare/saniye | Özkan | Nerede? Ne zaman? |
| `tracks` | İzler: aynı nesnenin ilk/son görüldüğü kare ve bölge (yalnızca video). İsteğe bağlı `moved`: kamera hareketi çıkarılınca yer değiştirdi mi | Özkan | Ne zaman? Nereden nereye? |
| `counts` | Sınıf başına sayı + yöntemi (tracking / detection / vlm) | Özkan | Kaç? |
| `warnings` | Modüllerin belirsizlik notları | Herkes | — |

Bölge adları: `sol-üst, üst, sağ-üst, sol, merkez, sağ, sol-alt, alt, sağ-alt`
(kutu merkezinin 3×3 ızgarada düştüğü hücre; `src.evidence.schema.bbox_to_region` ile hesaplanır).

Örnekler: `examples/evidence_image.json`, `examples/evidence_video.json` (değerler uydurmadır, yalnızca biçimi gösterir).

Doğrulama:

```bash
python -m src.evidence.schema cikti/*.json
```

Şemanın ifade edemediği kurallar da kontrol edilir: kutu görüntü içinde mi, bölge kutuyla tutarlı mı,
`tracking` yöntemli sayım iz sayısıyla eşleşiyor mu, kare numarası video uzunluğunu aşıyor mu vb.

Şema ekipçe onaylandıktan sonra değişiklik yalnızca Pull Request ile yapılır ve `schema_version` artırılır.

## Rapor: `report.schema.json` (sürüm 0.1, taslak)

Rapor üretecinin çıktısı. Rapor tek tek denetlenebilen **iddialardan** oluşur. TÜBİTAK önerisi Ek 1'deki alanları karşılar:

| Ek 1'de istenen | Rapordaki yeri |
|---|---|
| Kaynak kimliği, model sürümü | `source`, `system.modules` |
| Sahne özeti | `claims` → `kind: scene` |
| Nesne ve olay bilgisi | `kind: count`, `kind: event` |
| Kutu veya metinsel konum | `kind: location`, `refs.boxes` |
| Kare/pencere, doğrulanmışsa zaman | `kind: time` (saniye, kare/fps ile tutmuyorsa BELİRSİZ) |
| Karedeki sayı ve farklı takip sayısı | `count` iddialarında `max_in_frame` ve `count` ayrı ayrı |
| Eksik veya belirsiz alanlar | `status: BELİRSİZ` + `reason` |
| Ayrı dayanak türleri | `basis`: `metinsel_aciklama`, `model_tespiti`, `kaynak_bilgisi` |

`BELİRLİ`, iddianın hiçbir belirsizlik kuralına takılmadığını söyler; doğruluğunun garantisi değildir.

Rapor üretme (model çağırmaz, anahtar gerekmez):

```bash
python -m src.report.r1 schemas/examples/*.json --out outputs/rapor_deneme
python -m src.report.r2 schemas/examples/evidence_*.json --out outputs/rapor_r2 --dry-run   # R2: istemi gösterir, kredi harcamaz
```

**BELİRSİZ kuralları** (eşikler `configs/report.yaml`):

- Olay skoru düşük ya da ilk iki aday birbirine çok yakın.
- Nesnenin tespit veya izlerinin önemli kısmı düşük güvenli.
- Sayı yalnızca VLM tahmini ya da videoda takip yapılmadan bulunmuş.
- Betimlemedeki kesin sayı ("üç uçak") tespitle uyuşmuyor. Sayı belirtmeyen ifadeler ("uçaklar var") henüz denetlenmez.
- İlgili modül hiç çalıştırılmamış. (Tespit çalışmış ve bir şey bulmamışsa bu belirsizlik değildir, ayrıca yazılır.)

`examples/evidence_belirsiz.json` bu durumları, `examples/ornek_rapor_belirsiz.md` üretilen raporu gösterir.

**Modül yazanlara:** `detections` içine eşik altı kutular da konabilir; sayıma yalnızca `score_threshold` üstündekiler girer.
Görüntüde `count`, eşik üstü tespit sayısına eşit olmalıdır; değilse sayı BELİRSİZ yazılır.
Yeni sınıf adları `configs/classes_tr.yaml`, olay adları `configs/events.yaml` dosyasına eklenir.
