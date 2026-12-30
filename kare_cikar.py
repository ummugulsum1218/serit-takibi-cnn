import os
import cv2

video_yolu = "yol.mp4"
cikti_klasoru = "ham_resimler"
os.makedirs(cikti_klasoru, exist_ok=True)

cap = cv2.VideoCapture(video_yolu)
toplam_hedef = 1000  # Hocanın örnek verdiği sayı
kare_sayisi = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Videonun tamamına eşit dağılmış 1000 kare almak için adım boyutu
adim = max(1, kare_sayisi // toplam_hedef)

sayac = 0
kaydedilen = 0

while cap.isOpened() and kaydedilen < toplam_hedef:
    ret, frame = cap.read()
    if not ret:
        break

    if sayac % adim == 0:
        dosya_adi = os.path.join(cikti_klasoru, f"kare_{kaydedilen:04d}.jpg")
        cv2.imwrite(dosya_adi, frame)
        kaydedilen += 1

    sayac += 1

cap.release()
print(f"Tamamlandı! '{cikti_klasoru}' klasörüne {kaydedilen} resim kaydedildi.")