"""
Amaç:
    -Bu çalışmada, sinüs dalgası verisi üzerinde Tekrarlayan Sinir Ağları( RNN) yapısını uygulayalım.
    -Zaman serisi verilerinde geçmiş gözlemlerden geleceği tahmin etmek için RNN yapısını kullanalım.
Veri Seti:
    -Yapay olarak oluşturulmuş sinüs dalgası verisini(0-100 arası değerlerden oluştur.)
    -giriş dizileri ve bu dizilerden sonra gelen değer hedef değerini oluşturacak.
    -bu yapı zaman serisi tahmin modellerini simüle eder.

Plan/Program:
    1.sinüs dalgası veri seti üretilmesi ve görselleştirilmesi 
    2.Pytorch tabanlı RNN modelinin tanımlanması 
    3.Modelin eğitilmesi 
    4.kayıp yani loss değerinin yazdırılması 
    5.test verileri üzerinden tahmin forecast yapılması 
    6.gerçek ve tahmin değerlerinin görselleştirilmesi 
    

Kurulumlar:
pip install torch torchvision matplotlib 

"""
import torch
import torch.nn as nn
import numpy as np 
import matplotlib.pyplot as plt 

def generate_data(seq_length = 50 , num_samples = 1000):
    """
        example:
        seq_length = 3
        sequence:[2,3,4] #giriş değerleri 
        targets:[5] hedef değerimiz

    """
    X = np.linspace(0, 100, num_samples) #0 ile 100 arası num_samples kadar eşit aralıklarla sayılar üretir.
    y = np.sin(X)
    
    sequence = [] #giriş dizileri
    targets = [] #hedef değerleri 
    
    for i in range(len(X) - seq_length): 
        sequence.append(y[i:i+seq_length]) #İNPUT
        targets.append(y[i+seq_length]) #İNPUT DAN SONRA GELEN DEĞERİMİZ

    #VERİ GÖRSELLEŞTİRME
    plt.figure(figsize=(8,4))
    plt.plot(X, y, label= "sin(t)" , color = "b" , linewidth = 2)
    plt.title("Sinüs dalga grafiği ")
    plt.xlabel("Zaman")
    plt.ylabel("Genlik")
    plt.legend()
    plt.grid(True)
    plt.show()

    return np.array(sequence), np.array(targets) #giriş dizileri ve hedef değerleri döndürür.
        
sequence, targets = generate_data()





#2.Pytorch tabanlı RNN modelinin tanımlanması
class RNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size , num_layers = 1):
    
        super(RNN, self).__init__()

        self.rnn = nn.RNN(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_size, output_size)


    def forward(self, x):
  
        out, _ = self.rnn(x)#rnn e girdiye ver çıktıyı al 
        out = self.fc(out[:, -1, :])#son gizli durumu kullan
        return out


#model = RNN(input_size=1, hidden_size=16, output_size=1, num_layers=1)

seq_length = 50 #input dizisinin boyutu 
input_size =1
hidden_size = 16 #rnn gizli katmandaki düğüm sayısı  
output_size = 1 #output sayısı ya da tahmin edilen değer
num_layers = 1 #rnn katman sayısı
epochs = 20  #modelin kaç kez tüm veri seti üzerinde eğitileceği
batch_size =32 #her bir eğitim adımında kaç örnek kullanılacağı
learning_rate = 0.001 #optimizasyon algoritması için öğrenme oranı 


#veriyi hazırla 
X, y = generate_data(seq_length)
X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1) #boyutları (num_samples, seq_length, 1) olacak şekilde yeniden şekillendir
y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1) #boyutları (num_samples, 1) olacak şekilde yeniden şekillendir

dataset = torch.utils.data.TensorDataset(X, y) #pytoerch data set oluştur
dataLoader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True) #veri yükleyici oluştur


#Modeli tanımla

model = RNN(input_size, hidden_size, output_size, num_layers)
criterion = nn.MSELoss() #loss function: mean squared error - ortalama kare hata
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate) #optimizasyon algoritması: Adam

for epoch in range(epochs):
    for batch_x, batch_y in dataLoader:
        optimizer.zero_grad() #gradyanları sıfırla
        y_pred = model(batch_x) #tahmin
        loss =criterion(y_pred, batch_y) #model tahmini ile gerçekte olanı karşılaştırma
        loss.backward() #gradyanları hesapla
        optimizer.step() #ağırlıkları güncelle

    print(f"Epoch: {epoch+1}/{epochs}, Loss: {loss.item():.4f}") #her epoch sonunda kayıp değerini yazdır


#5.  ve 6. test
# test için veri seti oluştur.
X_test = np.linspace(100,110 , seq_length).reshape(1, -1) #100ile 110 arası 50 eşit aralıkla sayılar üretir.
y_test = np.sin(X_test) #test için hedef değerleri hesapla

X_test2 = np.linspace(120,130 , seq_length).reshape(1, -1) #110 ile 120 arası 50 eşit aralıkla sayılar üretir.
y_test2 = np.sin(X_test2) #test için hedef değerleri hesapla

#from numpy to tensör
X_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(-1) #boyutları (1, seq_length, 1) olacak şekilde yeniden şekillendir
X_test2 = torch.tensor(y_test2, dtype=torch.float32).unsqueeze(-1) #boyutları (1, seq_length, 1) olacak şekilde yeniden şekillendir

#modeli kullanarak prediction yapalım
model.eval()
prediction1 =  model(X_test).detach().numpy()
prediction2 =  model(X_test2).detach().numpy()

#sonuçları görselleştir 
#gerçek değerler: test penceresinden sonraki nokta

plt.figure()
plt.plot(np.linspace(0, 100, len(y)), y , marker = 'o', label="Training Data")
plt.plot(X_test.numpy().flatten(),marker = 'o', label="Test Data 1")
plt.plot(X_test2.numpy().flatten(),marker = 'o', label="Test Data 2")

plt.plot(np.arange(seq_length,seq_length +1), prediction1.flatten(), "ro", label="Prediction 1")
plt.plot(np.arange(seq_length,seq_length +1), prediction2.flatten(), "go", label="Prediction 2")

plt.legend()
plt.show()