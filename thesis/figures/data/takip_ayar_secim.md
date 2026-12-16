# Takip parametre araması (src/tracking/tune.py, 2026-12-16, Colab T4)

Diziler: tespit eğitiminde train'den ayrılan 6 VisDrone-MOT dizisi (detektör görmedi).
- AYAR (seçim): uav0000013_01073_v, uav0000307_00000_v, uav0000326_01035_v
- TEST (yalnızca son ölçüm): uav0000072_06432_v, uav0000140_01590_v, uav0000145_00000_v

Ölçüt: AYAR dizilerinde IDF1 (eşitlikte MOTA); sayım filtreleri için sayım MAE.
Kademeli ızgara: (1) high × low × new eşikleri, 100 aday; (2) track_buffer × match_thresh × fuse_score, 24 aday;
(3) NMS IoU, 3 aday; (4) min_track_frames × count_score_threshold, 35 aday.

| Parametre | ultralytics / eski | Seçilen | Not |
|---|---|---|---|
| track_high_thresh | 0.25 | 0.4 | 0.1–0.4 arası IDF1 farkı ≤ 0.001 (düz bölge) |
| track_low_thresh | 0.1 | 0.05 | |
| new_track_thresh | 0.25 | 0.65 | en etkili parametre: 0.4 → 0.65 ID değişimini ~8 kat azaltır (112 → 14); 0.85'te IDF1 0.56'ya çöker |
| track_buffer | 30 | 60 | 60 ve 90 aynı |
| match_thresh | 0.8 | 0.8 | |
| fuse_score | true | true | false ID değişimini ~3 kat artırır |
| conf (ön eşik) | 0.25 | 0.05 | eski 0.25, ByteTrack'in ikinci eşleştirmesini devre dışı bırakıyordu |
| NMS IoU | 0.6 | 0.5 | 0.5 ve 0.6 aynı IDF1 |
| min_track_frames | 15 | 10 | |
| count_score_threshold | 0.5 | 0.4 | |

İkinci koşuda track_high_thresh ve NMS IoU için "ızgara ucu" uyarısı çıktı; iki parametrede de komşu değerler
arasındaki fark ölçüm gürültüsü düzeyinde olduğundan ızgara daha fazla genişletilmedi.

TEST dizileri AYAR dizilerinden belirgin biçimde zor (AYAR'da ayarlı MOTA 0.55, TEST'te 0.37); TEST'te yaya yoğun
uav0000072 dizisi var. Ayarlı ayar ID değişimini 159'dan 37'ye indirir, MOTA +0.014, sayım MAE −0.75; IDF1 −0.013.
