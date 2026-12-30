import os
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models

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

# --- OTOMATİK SINIF DENGELEME (Class Weight) ---
sinif_sayilari = []
for sinif in sinif_isimleri:
    klasor = os.path.join("dataset/train", sinif)
    adet = len(
        [f for f in os.listdir(klasor) if os.path.isfile(os.path.join(klasor, f))]
    )
    sinif_sayilari.append(adet)

toplam_resim = sum(sinif_sayilari)
class_weight = {
    i: toplam_resim / (len(sinif_isimleri) * max(adet, 1))
    for i, adet in enumerate(sinif_sayilari)
}
print("Eğitim seti dağılımı:", dict(zip(sinif_isimleri, sinif_sayilari)))
print("Sınıf ağırlıkları:", class_weight)

# --- VERİ ARTIRMA (Data Augmentation - Sadece eğitimde aktif) ---
# Not: Yatay çevirme (flip) yapmıyoruz çünkü sağ/sol etiketleri tersine döner.
data_augmentation = models.Sequential([
    layers.RandomZoom(0.1),
    layers.RandomBrightness(0.15),
    layers.RandomContrast(0.15),
])

# --- 2. CNN MODELİ VE AKTİVASYON FONKSİYONLARI ---
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),
    # ROI: Üstteki 40 pikseli kırp (dağ/tabela gitsin, viraj ufku kalsın)
    layers.Cropping2D(cropping=((40, 0), (0, 0))),
    data_augmentation,
    layers.Rescaling(1.0 / 255),  # Normalizasyon (0-1 arası)
    # 1. Konvolüsyon Katmanı + ReLU
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    # 2. Konvolüsyon Katmanı + ReLU
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    # 3. Konvolüsyon Katmanı + ReLU
    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    # Düzleştirme ve Tam Bağlantılı Katman
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.5),  # Overfitting'i azaltmak için
    # Çıkış Katmanı + Softmax
    layers.Dense(len(sinif_isimleri), activation="softmax"),
])

# --- 3. MODELİ DERLEME ---
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# --- 4. EĞİTİM (EPOCH + EarlyStopping) ---
early_stop = callbacks.EarlyStopping(
    monitor="val_loss", patience=8, restore_best_weights=True
)

epoch_sayisi = 20
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epoch_sayisi,
    class_weight=class_weight,
    callbacks=[early_stop],
)

# --- 5. TEST SONUCU ---
test_loss, test_acc = model.evaluate(test_ds)
print(f"\nTest Kaybı (Loss): {test_loss:.4f}")
print(f"Test Doğruluğu (Accuracy): %{test_acc * 100:.2f}")

# Modeli kaydet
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
