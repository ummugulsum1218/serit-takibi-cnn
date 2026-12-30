import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models

# Ayarlar
img_height, img_width = 128, 128
batch_size = 16
epochs = 25

# Veri setlerini GRAYSCALE (tek kanal) olarak yükle
train_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    image_size=(img_height, img_width),
    batch_size=batch_size,
    color_mode="grayscale",
    shuffle=True,
    seed=42,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/validation",
    image_size=(img_height, img_width),
    batch_size=batch_size,
    color_mode="grayscale",
    shuffle=False,
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(img_height, img_width),
    batch_size=batch_size,
    color_mode="grayscale",
    shuffle=False,
)

class_names = train_ds.class_names
print("Sınıflar:", class_names)

# Performans optimizasyonu
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# Veri artırma (sadece ışık/kontrast ve çok hafif kaydırma — yönü bozacak yatay çevirme YOK)
data_augmentation = tf.keras.Sequential([
    layers.RandomBrightness(0.15),
    layers.RandomContrast(0.15),
    layers.RandomTranslation(0.05, 0.05),
])

# CNN Mimarisi (Giriş: 128x128x1)
model = models.Sequential([
    layers.Input(shape=(img_height, img_width, 1)),
    data_augmentation,
    layers.Rescaling(1.0 / 255),
    # Gökyüzü ve uzak arka planı atıp yola odaklan
    layers.Cropping2D(cropping=((40, 0), (0, 0))),
    layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(len(class_names), activation="softmax"),
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

early_stop = callbacks.EarlyStopping(
    monitor="val_loss", patience=8, restore_best_weights=True
)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    callbacks=[early_stop],
)

# Test değerlendirmesi
test_loss, test_acc = model.evaluate(test_ds)
print(f"\nTest Kaybı (Loss): {test_loss:.4f}")
print(f"Test Doğruluğu (Accuracy): %{test_acc * 100:.2f}")

model.save("serit_model_gri.keras")
print("Model 'serit_model_gri.keras' olarak kaydedildi.")

# Grafik çizimi
acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]
loss = history.history["loss"]
val_loss = history.history["val_loss"]

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(acc, label="Eğitim Doğruluğu (Train)")
plt.plot(val_acc, label="Doğrulama (Validation)")
plt.title("Epoch Bazlı Doğruluk (Grayscale)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss, label="Eğitim Kaybı (Train Loss)")
plt.plot(val_loss, label="Doğrulama Kaybı (Val Loss)")
plt.title("Epoch Bazlı Kayıp (Grayscale)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("egitim_grafigi_gri.png")
plt.show()