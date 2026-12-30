import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import callbacks, layers, models

# Ayarlar
img_height, img_width = 160, 160
batch_size = 16
epochs = 20

# Veri setlerini RENKLİ (RGB) olarak yükle
train_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/train",
    image_size=(img_height, img_width),
    batch_size=batch_size,
    shuffle=True,
    seed=42,
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/validation",
    image_size=(img_height, img_width),
    batch_size=batch_size,
    shuffle=False,
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/test",
    image_size=(img_height, img_width),
    batch_size=batch_size,
    shuffle=False,
)

class_names = train_ds.class_names
print("Sınıflar:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# Veri artırma (yönü bozacak yatay çevirme YOK)
data_augmentation = tf.keras.Sequential([
    layers.RandomBrightness(0.15),
    layers.RandomContrast(0.15),
    layers.RandomTranslation(0.05, 0.05),
])

# Önceden eğitilmiş MobileNetV2 omurgası
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(img_height, img_width, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False  # İlk aşamada ağırlıkları dondur

# Model mimarisi
inputs = layers.Input(shape=(img_height, img_width, 3))
x = data_augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation="relu")(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

early_stop = callbacks.EarlyStopping(
    monitor="val_loss", patience=6, restore_best_weights=True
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

model.save("serit_model_mobilenet.keras")
print("Model 'serit_model_mobilenet.keras' olarak kaydedildi.")

# Grafik çizimi
acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]
loss = history.history["loss"]
val_loss = history.history["val_loss"]

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(acc, label="Eğitim Doğruluğu (Train)")
plt.plot(val_acc, label="Doğrulama (Validation)")
plt.title("Epoch Bazlı Doğruluk (MobileNetV2)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(loss, label="Eğitim Kaybı (Train Loss)")
plt.plot(val_loss, label="Doğrulama Kaybı (Val Loss)")
plt.title("Epoch Bazlı Kayıp (MobileNetV2)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.savefig("egitim_grafigi_mobilenet.png")
plt.show()