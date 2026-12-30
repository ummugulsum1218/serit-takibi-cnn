# Şerit Takibi ve Yön Sınıflandırma (CNN & Transfer Learning)

Bu projede, yol görüntülerinden sürüş yönünü (**düz**, **sağa viraj**, **sola viraj**) sınıflandıran derin öğrenme modelleri geliştirilmiştir.

## Veri Seti ve Ön İşleme
- Videolardan çıkarılan kareler 3 sınıfa ayrılmış ve sınıf dengesizliğini gidermek için her sınıf **230'ar görsel** olacak şekilde dengelenmiştir.
- Arka plan ve renk gürültüsünü azaltmak amacıyla **Grayscale (gri tonlama)** ön işleme uygulanmıştır.

## Modeller ve Sonuçlar
Projede üç farklı yaklaşım denenmiş ve performansları karşılaştırılmıştır:
- **Standart CNN:** `egitim.py` → `serit_model.keras` (`egitim_grafigi.png`)
- **Grayscale 3 Katmanlı CNN:** `egitim_gri.py` → `serit_model_gri.keras` (`egitim_grafigi_gri.png`) — Doğrulama doğruluğu: **%59.52**
- **Transfer Learning (MobileNetV2):** `egitim_mobilenet.py` → `serit_model_mobilenet.keras` (`egitim_grafigi_mobilenet.png`) — Doğrulama doğruluğu: **%64.29**

## Örnek Test Sonuçları (`tahmin_gri.py`)
| Test Görseli | Gerçek Sınıf | Model Tahmini | Durum |
| :--- | :--- | :--- | :--- |
| `test_duz.jpg` | `duz` | `DUZ` (%47.16) | Doğru |
| `test_sag.jpg` | `saga_viraj` | `SAGA_VIRAJ` (%39.75) | Doğru |
| `test_sol.jpg` | `sola_viraj` | `DUZ` (%55.15, `sola_viraj`: %34.57) | Yanlış |

> **Not:** `sola_viraj` sınıfında üç farklı yol fotoğrafı (sade, keskin virajlı ve yüksek kontrastlı siyah-beyaz) denenmesine rağmen model kararsızlık yaşamıştır. Bu durum, küçük veri seti ve şerit açılarının birbirine yakınlığı nedeniyle modelin genelleme sınırını göstermektedir.

## Çalıştırma
```bash
copy test_duz.jpg test_resim.jpg
python tahmin_gri.py
