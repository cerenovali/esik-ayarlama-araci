"""Eşik (Threshold) Ayarlama Aracı

Bir sınıflandırma modelinin eşiğini 0.1-0.9 arasında değiştirir, her eşik için
precision ve recall hesaplar, iki senaryo için uygun eşiği seçer.

Çalıştırma:  python esik_araci.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_curve
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------- Ayarlar
CIKTI = Path(__file__).parent / "outputs"
ESIKLER = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SABIT = 42  # rastgelelik sabiti: her çalıştırmada aynı sonuç çıksın

# hedef: hangi metrik en az "sinir" kadar olmalı
SENARYOLAR = {
    "hastalik": {
        "baslik": "Hastalık taraması",
        "hedef": "recall",
        "sinir": 0.95,
        "gerekce": "Hastayı kaçırmak (FN), sağlam kişiye ek tetkik yapmaktan (FP) daha ağır bir hatadır.",
    },
    "spam": {
        "baslik": "Spam filtresi",
        "hedef": "precision",
        "sinir": 0.95,
        "gerekce": "Önemli bir e-postanın spam'e düşmesi (FP), bir spam'in gelen kutusuna sızmasından (FN) daha kötüdür.",
    },
}


# ---------------------------------------------------------------- Fonksiyonlar
def veri_yukle(senaryo):
    """Özellikleri (X) ve etiketi (y) döndürür. 1 = aranan durum (hasta / spam)."""
    if senaryo == "hastalik":
        veri = load_breast_cancer()
        X = veri.data[:, :10]  # ilk 10 sütun: ortalama ölçümler
        y = 1 - veri.target    # orijinalde 0 = kötü huylu; ters çevirip 1 yapıyoruz
    else:
        # Sentetik veri: gerçek e-posta değildir, spam oranı yaklaşık %40
        X, y = make_classification(
            n_samples=3000, n_features=12, n_informative=6, n_redundant=2,
            weights=[0.6, 0.4], class_sep=1.3, flip_y=0.02, random_state=SABIT,
        )
    return X, y


def olasilik_hesapla(X, y):
    """Modeli eğitir; eğitim ve test verisi için 1 sınıfının olasılıklarını verir."""
    X_egitim, X_test, y_egitim, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SABIT
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    # Eşik seçimi için: her satırı, o satırı görmemiş bir model tahmin eder
    p_egitim = cross_val_predict(
        model, X_egitim, y_egitim, cv=5, method="predict_proba"
    )[:, 1]

    # Son kontrol için: model tüm eğitim verisiyle eğitilir, test verisi denenir
    model.fit(X_egitim, y_egitim)
    p_test = model.predict_proba(X_test)[:, 1]
    return y_egitim, p_egitim, y_test, p_test


def metrik_hesapla(y, olasilik, esik):
    """Tek bir eşik için hata sayılarını, precision ve recall değerlerini hesaplar."""
    tahmin = (olasilik >= esik).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, tahmin, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    return {
        "esik": esik,
        "precision": round(float(precision), 3),
        "recall": round(float(recall), 3),
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def esik_tablosu(y, olasilik):
    """Bütün eşikleri dener, her eşik için bir satırlık tablo döndürür."""
    return pd.DataFrame([metrik_hesapla(y, olasilik, e) for e in ESIKLER])


def esik_sec(tablo, hedef, sinir):
    """Hedef metriği sınırın altına düşürmeyen eşiklerden, diğer metriği en yüksek olanı seçer."""
    diger = "precision" if hedef == "recall" else "recall"
    uygun = tablo[tablo[hedef] >= sinir]
    if uygun.empty:  # hiçbir eşik sınırı tutturmuyorsa hedefe en çok yaklaşanı al
        return float(tablo.loc[tablo[hedef].idxmax(), "esik"])
    return float(uygun.loc[uygun[diger].idxmax(), "esik"])


def grafik_ciz(y, olasilik, tablo, secilen, senaryo):
    """Solda precision-recall eğrisi, sağda eşiğe göre iki metriğin değişimi."""
    bilgi = SENARYOLAR[senaryo]
    satir = tablo[tablo["esik"] == secilen].iloc[0]
    fig, (sol, sag) = plt.subplots(1, 2, figsize=(12, 5))

    p, r, _ = precision_recall_curve(y, olasilik)
    sol.plot(r[:-1], p[:-1], color="#257de0", linewidth=2)
    sol.scatter(tablo["recall"], tablo["precision"], color="#257de0", s=45, zorder=3)
    sol.scatter(satir["recall"], satir["precision"], color="#191919", s=110, zorder=4)
    for _, s in tablo.iterrows():
        sol.annotate(f"{s['esik']:.1f}", (s["recall"], s["precision"]),
                     xytext=(-8, -14), textcoords="offset points", ha="right", fontsize=9)
    sol.set(xlabel="Recall", ylabel="Precision", xlim=(0.4, 1.02), ylim=(0.6, 1.02),
            title="Precision-recall eğrisi (sayılar = eşik)")

    sag.plot(tablo["esik"], tablo["precision"], "o-", color="#257de0", linewidth=2, label="Precision")
    sag.plot(tablo["esik"], tablo["recall"], "s-", color="#f47230", linewidth=2, label="Recall")
    sag.axhline(bilgi["sinir"], color="#999999", linewidth=1, linestyle=":",
                label=f"Hedef: {bilgi['hedef']} ≥ {bilgi['sinir']}")
    sag.axvline(secilen, color="#191919", linewidth=1.5, linestyle="--",
                label=f"Seçilen eşik: {secilen}")
    sag.set(xlabel="Eşik", ylabel="Değer", xticks=ESIKLER, ylim=(0.6, 1.02),
            title="Eşik değişince ne oluyor?")
    sag.legend(loc="lower center")

    for eksen in (sol, sag):
        eksen.grid(color="#e6e6e6")
        eksen.set_axisbelow(True)
        eksen.spines[["top", "right"]].set_visible(False)
    fig.suptitle(bilgi["baslik"], fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CIKTI / f"grafik_{senaryo}.png", dpi=150)
    plt.close(fig)


def senaryo_calistir(senaryo):
    """Bir senaryoyu baştan sona çalıştırır, dosyalarını yazar, karar satırını döndürür."""
    bilgi = SENARYOLAR[senaryo]
    X, y = veri_yukle(senaryo)
    y_egitim, p_egitim, y_test, p_test = olasilik_hesapla(X, y)

    tablo = esik_tablosu(y_egitim, p_egitim)
    secilen = esik_sec(tablo, bilgi["hedef"], bilgi["sinir"])
    tablo.to_csv(CIKTI / f"esik_tablosu_{senaryo}.csv", index=False)
    grafik_ciz(y_egitim, p_egitim, tablo, secilen, senaryo)

    print(f"\n=== {bilgi['baslik']} ===")
    print(tablo.to_string(index=False))
    print(f"Seçilen eşik: {secilen}")

    test = metrik_hesapla(y_test, p_test, secilen)
    varsayilan = metrik_hesapla(y_test, p_test, 0.5)
    karar = {
        "senaryo": bilgi["baslik"],
        "hedef": f"{bilgi['hedef']} >= {bilgi['sinir']}",
        "secilen_esik": secilen,
        "test_precision": test["precision"],
        "test_recall": test["recall"],
        "test_FP": test["FP"],
        "test_FN": test["FN"],
        "esik_0.5_FP": varsayilan["FP"],
        "esik_0.5_FN": varsayilan["FN"],
        "gerekce": bilgi["gerekce"],
    }
    return karar, y_test, p_test


def komut_satiri(test_verileri):
    """Kullanıcıdan senaryo ve eşik alır, sonucu yazdırır ve dosyaya ekler."""
    kayitlar = []
    print("\n--- Kendi eşiğini dene (çıkmak için q) ---")
    while True:
        secim = input("Senaryo (1 = hastalık, 2 = spam, q = çık): ").strip().lower()
        if secim == "q":
            break
        if secim not in ("1", "2"):
            print("Lütfen 1, 2 veya q yaz.")
            continue
        senaryo = "hastalik" if secim == "1" else "spam"

        try:
            esik = float(input("Eşik (0.1 - 0.9): ").replace(",", "."))
        except ValueError:
            print("Bu bir sayı değil, tekrar dene.")
            continue
        if not 0.1 <= esik <= 0.9:
            print("Eşik 0.1 ile 0.9 arasında olmalı.")
            continue

        y_test, p_test = test_verileri[senaryo]
        s = metrik_hesapla(y_test, p_test, esik)
        print(f"Eşik {esik} -> precision {s['precision']}, recall {s['recall']} | "
              f"yanlış alarm (FP): {s['FP']}, kaçırılan (FN): {s['FN']}\n")
        kayitlar.append({"senaryo": senaryo, **s})
        pd.DataFrame(kayitlar).to_csv(CIKTI / "kullanici_denemeleri.csv", index=False)


def main():
    CIKTI.mkdir(exist_ok=True)
    kararlar = []
    test_verileri = {}
    for senaryo in SENARYOLAR:
        karar, y_test, p_test = senaryo_calistir(senaryo)
        kararlar.append(karar)
        test_verileri[senaryo] = (y_test, p_test)

    karar_tablosu = pd.DataFrame(kararlar)
    karar_tablosu.to_csv(CIKTI / "senaryo_karari.csv", index=False, encoding="utf-8-sig")
    print("\n=== Senaryo kararı (test verisi) ===")
    print(karar_tablosu.drop(columns="gerekce").T.to_string(header=False))
    print(f"\nDosyalar kaydedildi: {CIKTI}")

    komut_satiri(test_verileri)


if __name__ == "__main__":
    main()
