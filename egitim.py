import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models

# --- 1. VERİ SETİNİ YÜKLEME (Train, Validation, Test) ---
img_boyut = (128, 128)
batch_size = 16

train_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/train", image_size=img_boyut, batch_size=batch_size
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/validation", image_size=img_boyut, batch_size=batch_size
)
test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/test", image_size=img_boyut, batch_size=batch_size
)

sinif_isimleri = train_ds.class_names
print("Sınıflar:", sinif_isimleri)

# --- 2. CNN MODELİ VE AKTİVASYON FONKSİYONLARI ---
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    layers.Rescaling(1.0 / 255),  # Normalizasyon (0-1 arası)
    # 1. Konvolüsyon Katmanı + ReLU Aktivasyon Fonksiyonu
    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    # 2. Konvolüsyon Katmanı + ReLU Aktivasyon Fonksiyonu
    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    # 3. Konvolüsyon Katmanı + ReLU Aktivasyon Fonksiyonu
    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D((2, 2)),
    # Düzleştirme ve Tam Bağlantılı Katman
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.3),  # Aşırı öğrenmeyi (overfitting) azaltmak için
    # Çıkış Katmanı + Softmax Aktivasyon Fonksiyonu
    layers.Dense(len(sinif_isimleri), activation="softmax"),
])

# --- 3. MODELİ DERLEME ---
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# Model özetini terminalde göster
model.summary()

# --- 4. EĞİTİM (EPOCH) ---
epoch_sayisi = 15
history = model.fit(train_ds, validation_data=val_ds, epochs=epoch_sayisi)

# --- 5. TEST SONUCU ---
test_loss, test_acc = model.evaluate(test_ds)
print(f"\nTest Kaybı (Loss): {test_loss:.4f}")
print(f"Test Doğruluğu (Accuracy): %{test_acc * 100:.2f}")

# Modeli kaydet (istersen sonra videoda canlı test için kullanabiliriz)
model.save("serit_model.keras")
print("Model 'serit_model.keras' olarak kaydedildi.")

# --- 6. DOĞRULUK VE KAYIP GRAFİKLERİ ---
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Eğitim Doğruluğu (Train)")
plt.plot(history.history["val_accuracy"], label="Doğrulama (Validation)")
plt.title("Epoch Bazlı Doğruluk (Accuracy)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Eğitim Kaybı (Train Loss)")
plt.plot(history.history["val_loss"], label="Doğrulama Kaybı (Val Loss)")
plt.title("Epoch Bazlı Kayıp (Loss)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("egitim_grafigi.png")
plt.show()