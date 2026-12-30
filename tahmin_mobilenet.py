import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

class_names = ["duz", "saga_viraj", "sola_viraj"]
model = tf.keras.models.load_model("serit_model_mobilenet.keras")

img_path = "test_resim.jpg"

# Model için 160x160 renkli görüntü
img_model = tf.keras.utils.load_img(img_path, target_size=(160, 160))
img_array = tf.keras.utils.img_to_array(img_model)
img_array = np.expand_dims(img_array, axis=0)

# Ekranda yüksek kaliteli görünmesi için orijinal renkli görüntü
img_orijinal = tf.keras.utils.load_img(img_path)

predictions = model.predict(img_array)
score = predictions[0]
tahmin_sinif = class_names[np.argmax(score)]
guven = 100 * np.max(score)

print(f"\nTahmin: {tahmin_sinif.upper()} (%{guven:.2f} emin)")
print("Tüm olasılıklar:")
for i, sinif in enumerate(class_names):
  print(f" - {sinif}: %{100 * score[i]:.2f}")

plt.imshow(img_orijinal)
plt.title(f"Tahmin: {tahmin_sinif} (%{guven:.1f})")
plt.axis("off")
plt.show()