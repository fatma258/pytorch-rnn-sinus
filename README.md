ren READ.md README.md
ren Figure_1.png sinus_dalgasi.png
ren Figure_2.png tahmin.png

@'
# RNN ile Sinüs Dalgası Tahmini (PyTorch)

Geçmiş 50 sinüs değerinden bir sonraki değeri tahmin eden RNN modeli.

## Kurulum
pip install torch matplotlib numpy

## Çalıştırma
python rnn.py

## Sinüs dalgası
![Sinüs dalgası](sinus_dalgasi.png)

## Test dizileri ve tahminler
![Tahmin](tahmin.png)
'@ | Set-Content README.md -Encoding utf8