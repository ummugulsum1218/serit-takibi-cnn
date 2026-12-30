import os
import random
import shutil
import cv2
import numpy as np

kaynak_klasor = "ham_resimler"
hedef_klasor = "dataset"
oranlar = {"train": 0.8, "validation": 0.1, "test": 0.1}  # 800 / 100 / 100

random.seed(42)

# Tüm ham resimleri al ve karıştır
resimler = [
    f for f in os.listdir(kaynak_klasor)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
]
random.shuffle(resimler)

def serit_yonu_tahmin_et(resim_yolu):
    """
    OpenCV ile yolun alt kısmındaki şerit çizgilerinin açısına bakarak
    resmi otomatik olarak 'duz', 'sola_viraj' veya 'saga_viraj' olarak etiketler.
    """
    img = cv2.imread(resim_yolu)
    if img is None:
        return "duz"

    h, w, _ = img.shape
    # Sadece yolun alt yarısına odaklan
    alt_kisim = img[int(h * 0.55):h, :]
    gri = cv2.cvtColor(alt_kisim, cv2.COLOR_BGR2GRAY)
    bulanik = cv2.GaussianBlur(gri, (5, 5), 0)
    kenarlar = cv2.Canny(bulanik, 50, 150)

    cizgiler = cv2.HoughLinesP(
        kenarlar, 1, np.pi / 180, threshold=50,
        minLineLength=40, maxLineGap=50
    )

    if cizgiler is None:
        return "duz"

    egimler = []
    for cizgi in cizgiler:
        x1, y1, x2, y2 = cizgi.reshape(-1)[:4]
        if x2 - x1 == 0:
            continue
        egim = (y2 - y1) / (x2 - x1)
        # Yatay gürültüleri ele
        if abs(egim) > 0.35:
            egimler.append(egim)

    if not egimler:
        return "duz"

    ort_egim = np.mean(egimler)
    if ort_egim < -0.15:
        return "sola_viraj"
    elif ort_egim > 0.15:
        return "saga_viraj"
    else:
        return "duz"

# Bölüm sınırlarını belirle (1000 resim için: 800 train, 100 val, 100 test)
toplam = len(resimler)
train_son = int(toplam * oranlar["train"])
val_son = train_son + int(toplam * oranlar["validation"])

bolumler = {
    "train": resimler[:train_son],
    "validation": resimler[train_son:val_son],
    "test": resimler[val_son:]
}

print("Resimler otomatik etiketleniyor ve klasörlere ayrılıyor...")

for bolum, dosya_listesi in bolumler.items():
    sayac = {"duz": 0, "sola_viraj": 0, "saga_viraj": 0}
    for dosya in dosya_listesi:
        kaynak_yol = os.path.join(kaynak_klasor, dosya)
        sinif = serit_yonu_tahmin_et(kaynak_yol)

        hedef_alt = os.path.join(hedef_klasor, bolum, sinif)
        os.makedirs(hedef_alt, exist_ok=True)
        shutil.copy2(kaynak_yol, os.path.join(hedef_alt, dosya))
        sayac[sinif] += 1

    print(f"{bolum.upper()} ({len(dosya_listesi)} resim) -> {sayac}")

print("\nTamamlandı! 'dataset' klasörü %80 Train / %10 Validation / %10 Test olarak hazır.")