# Şerit Takibi (Lane Direction Detection) - CNN Projesi

Bu proje, bir yol videosundan elde edilen görüntüler kullanılarak yolun **düz**, **sağa viraj** veya **sola viraj** olduğunu sınıflandıran uçtan uca bir bilgisayarlı görü (Computer Vision) uygulamasıdır.

## Kullanılan Teknolojiler
- **Dil:** Python
- **Kütüphaneler:** OpenCV, TensorFlow / Keras, NumPy, Matplotlib

## Proje Akışı ve Dosyalar
1. **`kare_cikar.py`:** `yol.mp4` videosundan otomatik olarak 1000 adet kare çıkarır (`ham_resimler/`).
2. **`veri_ayir.py`:** OpenCV (Canny & HoughLinesP) ile şerit çizgilerinin açısını hesaplayarak resimleri otomatik etiketler ve **%80 Eğitim (800) / %10 Doğrulama (100) / %10 Test (100)** olarak `dataset/` klasörüne ayırır.
3. **`egitim.py`:** 3 konvolüsyon katmanlı bir **CNN** modelini eğitir (`ReLU` ve çıkış katmanında `Softmax` aktivasyon fonksiyonları), modeli `serit_model.keras` olarak kaydeder ve eğitim grafiğini (`egitim_grafigi.png`) oluşturur.
4. **`tahmin.py`:** Eğitimde kullanılmayan dışarıdan yeni bir yol fotoğrafını (`test_resim.jpg`) yükleyerek sınıf tahmini ve güven olasılıklarını ekranda gösterir.

## Model Sonuçları (15 Epoch)
- **Eğitim Doğruluğu (Train Accuracy):** ~%82.25
- **Doğrulama Doğruluğu (Validation Accuracy):** ~%62.00
- **Test Doğruluğu (Test Accuracy):** %61.00

![Eğitim Grafiği](egitim_grafigi.png)

> **Analiz:** Grafik incelendiğinde 6. epoch sonrasında eğitim kaybı düşmeye devam ederken doğrulama kaybının yükseldiği (overfitting) gözlemlenmiştir. Bu durum, verinin tek bir videodan alınması ve sınıf dengesizliğiyle ilişkilidir.

## Nasıl Çalıştırılır?
```bash
pip install opencv-python tensorflow matplotlib numpy
python kare_cikar.py
python veri_ayir.py
python egitim.py
python tahmin.py
