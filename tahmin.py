import cv2
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

# 1. Eğitilmiş modeli yükle
model = tf.keras.models.load_model("serit_model.keras")

# Sınıf isimleri (train klasöründeki alfabetik sıraya göre)
sinif_isimleri = ["duz", "saga_viraj", "sola_viraj"]

# 2. Denemek istediğin yeni resmin adını buraya yaz
resim_yolu = "test_resim.jpg"

# Resmi oku ve modele uygun boyuta (128x128) getir
img = tf.keras.utils.load_img(resim_yolu, target_size=(128, 128))
img_array = tf.keras.utils.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)  # Tek resim için batch boyutu ekle

# 3. Tahmin yap
tahminler = model.predict(img_array)
en_yuksek_indeks = np.argmax(tahminler[0])
tahmin_sinif = sinif_isimleri[en_yuksek_indeks]
guven_orani = np.max(tahminler[0]) * 100

print(f"\nTahmin: {tahmin_sinif.upper()} (%{guven_orani:.2f} emin)")
print("Tüm olasılıklar:")
for sinif, olasilik in zip(sinif_isimleri, tahminler[0]):
    print(f" - {sinif}: %{olasilik * 100:.2f}")

# 4. Resmi ve sonucu ekranda göster
orijinal = cv2.imread(resim_yolu)
orijinal_rgb = cv2.cvtColor(orijinal, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(8, 5))
plt.imshow(orijinal_rgb)
plt.title(f"Tahmin: {tahmin_sinif} (%{guven_orani:.1f})")
plt.axis("off")
plt.show()