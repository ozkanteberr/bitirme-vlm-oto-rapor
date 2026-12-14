# Şemalar — modüller arası sözleşme

`evidence.schema.json` (sürüm 0.1, taslak): bir görüntü veya video için tüm algı modüllerinin ortak çıktısı.
Rapor üreteci **yalnızca** bu dosyadaki bilgiyi kullanır; burada olmayan bilgi raporda "BELİRSİZ" yazılır.

| Alan | Ne | Kim doldurur | Rapordaki soru |
|---|---|---|---|
| `source` | Hangi görüntü/video, boyut, fps, süre | Hattı çalıştıran | — |
| `modules` | Hangi modül/model/sürüm kullanıldı (S1–S5'i ayırt eder) | Her modül kendini ekler | — |
| `caption` | Türkçe (ve isteğe bağlı İngilizce) betimleme | Çağatay | Ne? |
| `event` | Olay sınıfı + güven skoru (yalnızca video) | Eyüp | Ne oluyor? |
| `detections` | Nesne kutuları, sınıf, skor, 3×3 bölge, kare/saniye | Eyüp | Nerede? Ne zaman? |
| `tracks` | İzler: aynı nesnenin ilk/son görüldüğü kare ve bölge (yalnızca video) | Eyüp | Ne zaman? Nereden nereye? |
| `counts` | Sınıf başına sayı + yöntemi (tracking / detection / vlm) | Eyüp | Kaç? |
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
Sonraki adım: `report.schema.json` (rapor üretecinin çıktısı).
