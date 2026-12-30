import os
import random

random.seed(42)
siniflar = ["duz", "saga_viraj", "sola_viraj"]

for bolum in ["train", "validation", "test"]:
  sayilar = {
      s: len(os.listdir(os.path.join("dataset", bolum, s))) for s in siniflar
  }
  hedef = min(sayilar.values())
  print(f"{bolum} önce: {sayilar} -> hedef: {hedef}")

  for s in siniflar:
    klasor = os.path.join("dataset", bolum, s)
    dosyalar = [
        f
        for f in os.listdir(klasor)
        if os.path.isfile(os.path.join(klasor, f))
    ]
    if len(dosyalar) > hedef:
      silinecekler = random.sample(dosyalar, len(dosyalar) - hedef)
      for f in silinecekler:
        os.remove(os.path.join(klasor, f))

  yeni_sayilar = {
      s: len(os.listdir(os.path.join("dataset", bolum, s))) for s in siniflar
  }
  print(f"{bolum} sonra: {yeni_sayilar}\n")