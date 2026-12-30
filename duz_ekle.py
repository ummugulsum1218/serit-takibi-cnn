import os
import cv2

video_yolu = "yol2.mp4"
hedef_klasor = "dataset/train/duz"
os.makedirs(hedef_klasor, exist_ok=True)

cap = cv2.VideoCapture(video_yolu)
if not cap.isOpened():
    print("HATA: yol2.mp4 açılamadı! Dosya adını kontrol et.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS) or 60
toplam_kare = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video açıldı! FPS: {fps:.1f}, Toplam kare: {toplam_kare}")

baslangic_kare = int(10 * fps)  # İlk 10 saniyeyi atla
hedef_adet = 250
kalan_kare = max(1, toplam_kare - baslangic_kare)
adim = max(1, kalan_kare // hedef_adet)

kaydedilen = 0
kare_no = 0

while cap.isOpened() and kaydedilen < hedef_adet:
    ret, frame = cap.read()
    if not ret:
        break

    if kare_no >= baslangic_kare and (kare_no - baslangic_kare) % adim == 0:
        dosya_adi = os.path.join(hedef_klasor, f"duz_yol2_{kaydedilen:03d}.jpg")
        cv2.imwrite(dosya_adi, frame)
        kaydedilen += 1

    kare_no += 1

cap.release()
print(f"Tamamlandı! {kaydedilen} adet temiz düz yol karesi '{hedef_klasor}' klasörüne eklendi.")
