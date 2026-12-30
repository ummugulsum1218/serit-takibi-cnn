import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

class_names = ["duz", "saga_viraj", "sola_viraj"]
model = tf.keras.models.load_model("serit_model_gri.keras")

img_path = "test_resim.jpg"

# 1. Model için siyah-beyaz (grayscale) olarak yükle
img_gray = tf.keras.utils.load_img(
    img_path, target_size=(128, 128), color_mode="grayscale"
)
img_array = tf.keras.utils.img_to_array(img_gray)
img_array = np.expand_dims(img_array, axis=0)

# 2. Ekranda güzel görünmesi için ORİJİNAL RENKLİ resmi yükle
img_renkli = tf.keras.utils.load_img(img_path)

predictions = model.predict(img_array)
score = predictions[0]
tahmin_sinif = class_names[np.argmax(score)]
guven = 100 * np.max(score)

print(f"\nTahmin: {tahmin_sinif.upper()} (%{guven:.2f} emin)")
print("Tüm olasılıklar:")
for i, sinif in enumerate(class_names):
  print(f" - {sinif}: %{100 * score[i]:.2f}")

# Ekrana renkli resmi çizdir (cmap="gray" yok!)
plt.imshow(img_renkli)
plt.title(f"Tahmin: {tahmin_sinif} (%{guven:.1f})")
plt.axis("off")
plt.show()