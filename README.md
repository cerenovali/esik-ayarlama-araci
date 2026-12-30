# Eşik (Threshold) Ayarlama Aracı

Bulut Bilişim ve Yapay Zekâ dersi, bireysel dönem projesi
Hazırlayan: Zeynep Ceren Ovalı, OSTİM Teknik Üniversitesi, Bilgisayar Programcılığı

## Problem

Sınıflandırma modelleri doğrudan "hasta" ya da "spam" demez, bir olasılık verir. Bu olasılığın kaçtan sonra "evet" sayılacağını **eşik** belirler. Varsayılan eşik 0.5'tir ama her iş için doğru seçim değildir.

Bu araç eşiği 0.1-0.9 arasında değiştirir, her eşik için precision ve recall hesaplar ve iki senaryo için uygun eşiği seçer.

- **Precision:** Model "evet" dediğinde ne kadar haklı? `TP / (TP + FP)`
- **Recall:** Gerçek "evet"lerin ne kadarını yakaladı? `TP / (TP + FN)`

## Çalıştırma

Python 3.10 veya üstü gerekir. Kurulumdan sonra internet gerekmez.

```bash
pip install -r requirements.txt
python esik_araci.py
```

Program önce tabloları ve grafikleri `outputs/` klasörüne yazar, sonra kullanıcıdan eşik ister:

```
Senaryo (1 = hastalık, 2 = spam, q = çık): 1
Eşik (0.1 - 0.9): 0,35
Eşik 0.35 -> precision 0.893, recall 0.943 | yanlış alarm (FP): 6, kaçırılan (FN): 3
```

## Veri kaynakları

| Senaryo | Veri | Kaynak | Erişim |
|---|---|---|---|
| Hastalık taraması | Breast Cancer Wisconsin (Diagnostic): 569 kayıt, 212'si kötü huylu. Lisans CC BY 4.0. İlk 10 özellik kullanıldı. | [UCI](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html) | 27.12.2026 |
| Spam filtresi | **Sentetik** veri: 3000 kayıt, 12 özellik, yaklaşık %40 spam. Gerçek e-posta içermez. | [make_classification](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_classification.html) | 27.12.2026 |

## Yöntem

1. Veri %75 eğitim, %25 test olarak bölünür.
2. Model: `StandardScaler` + `LogisticRegression`.
3. Eğitim verisinde 5 katlı çapraz doğrulama ile `predict_proba` olasılıkları alınır.
4. Eşik bu olasılıklara bakılarak seçilir. Kural: hedef metriği en az 0.95 olan eşikler arasından diğer metriği en yüksek olan.
5. Seçilen eşik, seçimde hiç kullanılmamış test verisinde denenir.

Akış şeması:

![Akış şeması](docs/akis_semasi.png)

## Sonuçlar

### Hastalık taraması

| Eşik | Precision | Recall | FP | FN |
|---|---|---|---|---|
| 0.1 | 0.764 | 0.975 | 48 | 4 |
| **0.2** | **0.822** | **0.956** | **33** | **7** |
| 0.3 | 0.867 | 0.943 | 23 | 9 |
| 0.4 | 0.911 | 0.906 | 14 | 15 |
| 0.5 | 0.928 | 0.887 | 11 | 18 |
| 0.6 | 0.952 | 0.874 | 7 | 20 |
| 0.7 | 0.993 | 0.843 | 1 | 25 |
| 0.8 | 1.000 | 0.811 | 0 | 30 |
| 0.9 | 1.000 | 0.767 | 0 | 37 |

![Hastalık taraması grafiği](outputs/grafik_hastalik.png)

### Spam filtresi

| Eşik | Precision | Recall | FP | FN |
|---|---|---|---|---|
| 0.1 | 0.767 | 0.983 | 270 | 15 |
| 0.2 | 0.827 | 0.977 | 185 | 21 |
| 0.3 | 0.865 | 0.960 | 135 | 36 |
| 0.4 | 0.894 | 0.948 | 102 | 47 |
| 0.5 | 0.917 | 0.930 | 76 | 63 |
| 0.6 | 0.926 | 0.896 | 65 | 94 |
| 0.7 | 0.935 | 0.844 | 53 | 141 |
| **0.8** | **0.952** | **0.788** | **36** | **192** |
| 0.9 | 0.975 | 0.657 | 15 | 310 |

![Spam filtresi grafiği](outputs/grafik_spam.png)

### Senaryo kararı (test verisi)

| Senaryo | Hedef | Seçilen eşik | Precision | Recall | FP (0.5'te) | FN (0.5'te) | Neden? |
|---|---|---|---|---|---|---|---|
| Hastalık taraması | recall ≥ 0.95 | **0.2** | 0.836 | 0.962 | 10 (5) | 2 (4) | Hastayı kaçırmak, fazladan tetkikten daha ağır bir hatadır. |
| Spam filtresi | precision ≥ 0.95 | **0.8** | 0.946 | 0.821 | 14 (28) | 54 (16) | Önemli e-postanın kaybolması, spam'in sızmasından daha kötüdür. |

Hastalık taramasında eşiği 0.5'ten 0.2'ye indirmek kaçırılan hasta sayısını 4'ten 2'ye düşürdü, karşılığında yanlış alarm 5'ten 10'a çıktı. Spam filtresinde eşiği 0.8'e çıkarmak yanlış engellenen e-postayı 28'den 14'e indirdi, karşılığında kaçan spam 16'dan 54'e çıktı.

## Sınırlılıklar

1. Spam verisi sentetiktir. 0.8 eşiği gerçek bir e-posta kutusu için geçerli kabul edilemez.
2. Hastalık test verisi küçüktür (143 kayıt, 53 hasta). Tek bir hastanın sonucu recall değerini yaklaşık 0.02 değiştirir.
3. Spam senaryosunda precision hedefi eğitim verisinde tuttu (0.952) ama test verisinde az farkla altında kaldı (0.946). Seçilen eşik yeni veride hedefi garanti etmez.
4. 0.95 hedefi benim seçimimdir. Gerçek bir uygulamada bu sınırı alanın uzmanı belirlemelidir.
5. Eşikler 0.1 aralıklarla denendi, aradaki daha iyi bir eşik atlanmış olabilir.
6. Bu bir ders projesidir, tıbbi karar için kullanılamaz.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `esik_araci.py` | Programın tamamı |
| `outputs/esik_tablosu_*.csv` | Her eşik için precision, recall ve hata sayıları |
| `outputs/grafik_*.png` | Precision-recall eğrisi ve eşik grafiği |
| `outputs/senaryo_karari.csv` | Seçilen eşikler ve gerekçeleri |
| `outputs/kullanici_denemeleri.csv` | Komut satırında denenen eşikler |
| `docs/akis_semasi.png` | Akış şeması |
| `NOTLAR.md` | Ne denedim, ne yanlış gitti, nasıl düzelttim |

Bu projede yapay zekâ aracından (Claude) yardım alındı.
