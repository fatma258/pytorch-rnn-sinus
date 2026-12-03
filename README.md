# RNN ile Sinüs Dalgası Tahmini (PyTorch)
 
Bu projede bir Tekrarlayan Sinir Ağı (RNN), sinüs dalgasının **geçmiş 50 değerine bakarak bir sonraki değeri** tahmin etmeyi öğrenir. Zaman serisi tahmininin basit bir örneğidir.
 
## Dosyalar
| Dosya | Ne işe yarar |
|---|---|
| `rnn.py` | Veriyi üretir, modeli eğitir, tahmin yapar ve grafikleri çizer |
| `sinus_dalgasi.png` | Üretilen veri setinin grafiği |
| `tahmin.png` | Test dizileri ve model tahminlerinin grafiği |
 
## Veri Seti
0-100 aralığında 1000 nokta üretilir ve sinüsleri alınır. Veri kayan pencerelere bölünür:
 
- **Girdi:** art arda 50 değer
- **Hedef:** bu 50 değerden hemen sonra gelen değer
 
Bu şekilde 950 örnek oluşur.
 
## Model
```
50 sinüs değeri -> RNN (16 gizli birim) -> Linear katman -> 1 tahmin
```
- **RNN:** değerleri sırayla okur ve önceki adımlardan bilgi taşır.
- **Linear katman:** RNN'in son adımdaki çıktısını tek bir sayıya çevirir.
 
## Eğitim
| Ayar | Değer | Anlamı |
|---|---|---|
| epochs | 20 | Verinin üzerinden kaç kez geçildiği |
| batch_size | 32 | Her adımda kullanılan örnek sayısı |
| learning_rate | 0.001 | Ağırlıkların güncellenme adımı |
| Kayıp | MSELoss | Tahmin ile gerçek arasındaki ortalama kare hata |
| Optimizasyon | Adam | Ağırlıkları güncelleyen yöntem |
 
Örnek bir çalıştırmada loss 1. epoch'ta 0.2765 iken 20. epoch'ta 0.0002 oldu. Bu değerler her epoch'un son batch'ine aittir ve her çalıştırmada değişebilir.
 
## Kurulum ve Çalıştırma
```bash
pip install torch matplotlib numpy
python rnn.py
```
 
## Sonuçlar
 
### Sinüs dalgası
Modelin eğitildiği veri. Yatay eksen zamanı, dikey eksen genliği gösterir.
 
![Sinüs dalgası](sinus_dalgasi.png)
 
### Test dizileri ve tahminler
- **Mavi:** eğitim hedefleri
- **Turuncu ve yeşil çizgiler:** modele verilen iki test dizisi
- **Kırmızı ve yeşil tekil noktalar:** modelin tahmin ettiği sonraki değerler
 
![Tahmin](tahmin.png)
 
## Sınırlamalar
- Grafikte tahminler gerçek değerlerle karşılaştırılmamıştır.
- Test dizilerinin adım aralığı (yaklaşık 0.2), eğitimdekinden (yaklaşık 0.1) farklıdır.
- Mavi veri zamana, test dizileri sıra numarasına göre çizildiği için üst üste görünür.
