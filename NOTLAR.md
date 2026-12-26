# Ne denedim, ne yanlış gitti, nasıl düzelttim

## Ne denedim

Kodda `y = 1 - veri.target` satırındaki `1 -` kısmını silip programı tekrar çalıştırdım.
Amacım bu satırın sonucu nasıl etkilediğini görmekti.

## Ne yanlış gitti

Hastalık taramasında seçilen eşik 0.2 iken 0.5 oldu.
Bunun sebebi, veri setinde 0'ın kötü huylu, 1'in iyi huylu olması. `1 -` silinince model hastaları değil sağlamları aramaya başladı.
Program hata vermedi, bu yüzden sonuca bakmasam yanlışı fark etmeyebilirdim.

GitHub'a yüklerken de 403 hatası aldım, çünkü bilgisayarda başka bir GitHub hesabı açıktı.
İkinci denememde de bağlantı hatası çıktı.

## Nasıl düzelttim

Kodu ve çıktıları `git restore` komutu ile eski haline getirdim.
Yükleme için repo adresine kendi kullanıcı adımı ekledim, tarayıcıdan kendi hesabımla giriş yapıp tekrar denedim ve yüklendi.
Bu denemeden, programın hata vermeden çalışmasının sonucun doğru olduğu anlamına gelmediğini öğrendim.
