import os
import random
import cv2

# Her video için belirlediğimiz temiz (sınıf, başlangıç_sn, bitiş_sn) aralıkları
video_araliklari = {
    "yol3.mp4": [
        ("saga_viraj", 0, 8),
        ("duz", 10, 16),
        ("sola_viraj", 18, 28),
        ("duz", 30, 40),
        ("saga_viraj", 42, 50),
        ("sola_viraj", 52, 58),
    ],
    "yol4.mp4": [
        ("sola_viraj", 0, 8),
        ("sola_viraj", 16, 20),
        ("duz", 22, 27),
    ],
    "yol5.mp4": [
        ("duz", 0, 10),
    ],
}

# Her aralıkta saniyede kaç kare alınacak (ör. 3 -> saniyede 3 kare)
saniyede_kare = 3
# Kaydedilecek boyut (egitim.py ile aynı)
hedef_boyut = (128, 128)
# Train / Validation / Test oranları
train_oran = 0.70
val_oran = 0.15

# Klasörlerin var olduğundan emin ol
for bolum in ["train", "validation", "test"]:
    for sinif in ["duz", "saga_viraj", "sola_viraj"]:
        os.makedirs(os.path.join("dataset", bolum, sinif), exist_ok=True)

toplam_eklenen = {"duz": 0, "saga_viraj": 0, "sola_viraj": 0}
bolum_sayac = {"train": 0, "validation": 0, "test": 0}

random.seed(42)

for video_adi, araliklar in video_araliklari.items():
    if not os.path.exists(video_adi):
        print(f"UYARI: '{video_adi}' bulunamadı, atlanıyor. (Dosya adını kontrol et)")
        continue

    cap = cv2.VideoCapture(video_adi)
    if not cap.isOpened():
        print(f"HATA: '{video_adi}' açılamadı!")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    adim = max(int(round(fps / saniyede_kare)), 1)
    kisa_ad = os.path.splitext(video_adi)[0]

    print(f"\nİşleniyor: {video_adi} (FPS: {fps:.1f}, her {adim} karede 1 kayıt)")

    for idx, (sinif, bas_sn, bit_sn) in enumerate(araliklar):
        bas_kare = int(bas_sn * fps)
        bit_kare = int(bit_sn * fps)

        toplanan_kareler = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, bas_kare)

        kare_no = bas_kare
        while kare_no <= bit_kare:
            ret, frame = cap.read()
            if not ret:
                break
            if (kare_no - bas_kare) % adim == 0:
                frame_resized = cv2.resize(frame, hedef_boyut)
                toplanan_kareler.append(frame_resized)
            kare_no += 1

        # Train/Val/Test ayrımı için karıştır
        random.shuffle(toplanan_kareler)
        n = len(toplanan_kareler)
        n_train = int(n * train_oran)
        n_val = int(n * val_oran)

        for i, img in enumerate(toplanan_kareler):
            if i < n_train:
                bolum = "train"
            elif i < n_train + n_val:
                bolum = "validation"
            else:
                bolum = "test"

            dosya_adi = f"{kisa_ad}_{sinif}_{idx}_{i}.jpg"
            kayit_yolu = os.path.join("dataset", bolum, sinif, dosya_adi)
            cv2.imwrite(kayit_yolu, img)
            toplam_eklenen[sinif] += 1
            bolum_sayac[bolum] += 1

        print(f"  -> {sinif} ({bas_sn}-{bit_sn} sn): {n} kare eklendi.")

    cap.release()

print("\n--- TAMAMLANDI ---")
print("Sınıflara göre eklenen:", toplam_eklenen)
print("Bölümlere göre eklenen:", bolum_sayac)