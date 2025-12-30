

# **İçsel Ödüllerden Klinik Anlayışa: Intuitor Paradigmasından Esinlenen Kendi Kendine Öğrenen Cilt Kanseri Tespiti için bir Çerçeve**

---

#### **Yönetici Özeti**

Dermatolojik tanı için yapay zeka (YZ) geliştirilmesi, iki temel engelle karşı karşıyadır: uzmanlar tarafından etiketlenmiş büyük veri setlerinin kıtlığı 1 ve birçok modelin "kara kutu" doğası, bu da klinik ortamlarda bir güven açığı yaratmaktadır.3 Bu rapor, UC Berkeley'nin sunblaze-ucb grubu tarafından geliştirilen Intuitor paradigmasından esinlenen özgün bir sistem önererek bu zorlukları ele almaktadır.

Bu çalışma, modellerin harici ödüller olmadan, bunun yerine "öz-kesinlik" (self-certainty) olarak adlandırılan içsel bir sinyale dayanarak öğrenmesini sağlayan çığır açıcı bir yöntem olan Intuitor'u tanıtmaktadır.5 İçsel Geri Bildirimden Pekiştirmeli Öğrenme (Reinforcement Learning from Internal Feedback \- RLIF) olarak adlandırılan bu kavram, daha otonom ve ölçeklenebilir YZ sistemlerine giden bir yol sunmaktadır.

Bu rapor, Intuitor'un temel felsefesini tıbbi görüntü sınıflandırma alanına uyarlayan çok aşamalı bir çerçeveyi detaylandırmaktadır. Önerilen sistem, güçlü bir temel model oluşturmak için en son teknoloji kendi kendine denetimli öğrenme (self-supervised learning \- SSL) yöntemlerinden yararlanacak ve ardından, etiketlenmemiş büyük miktardaki veriyi kullanarak sürekli olarak kendini geliştirmek için vizyon-uyarlamalı bir öz-kesinlik ölçütü tarafından yönlendirilen yeni bir kendi kendine eğitim döngüsü kullanacaktır.

Bu çalışmanın temel tezi, içsel ödül ilkesini dilden görsele taşıyarak, sadece yüksek doğrulukta değil, aynı zamanda daha veri-verimli, sınıf dengesizliğine karşı daha dayanıklı ve doğası gereği daha yorumlanabilir (çünkü güven skorları öğrenme sürecinin temel bir parçası olacaktır) bir cilt kanseri tespit modeli oluşturulabileceğidir.

---

## **Bölüm 1: Intuitor Paradigması: İçsel Geri Bildirimden Pekiştirmeli Öğrenmenin (RLIF) Yapısal Analizi**

Bu bölüm, ilgili makale ve GitHub deposuna dayanarak Intuitor sisteminin, teorik temellerinin ve uygulamasının temel, uzman düzeyinde bir anlayışını sunacaktır.

### **1.1. Denetimsiz Öğrenmede Yeni Bir Ufuk**

Geleneksel model hizalama yöntemleri, maliyetli dış geri bildirimlere dayanmaktadır. İnsan Geri Bildiriminden Pekiştirmeli Öğrenme (Reinforcement Learning from Human Feedback \- RLHF), kapsamlı insan etiketlemesi gerektirirken 7, Doğrulanabilir Ödüllerle Pekiştirmeli Öğrenme (Reinforcement Learning with Verifiable Rewards \- RLVR), alana özgü doğrulayıcılarla (örneğin, kod için birim testleri, matematik problemleri için doğru cevaplar) sınırlıdır.7 Bu kısıtlamalar, özellikle tıbbi görüntüleme gibi doğrulanabilir ödüllerin genellikle mevcut olmadığı ve insan etiketlemesinin bir darboğaz olduğu alanlarda YZ'nin ölçeklenmesini engellemektedir.

Bu zorluklara bir yanıt olarak Intuitor, İçsel Geri Bildirimden Pekiştirmeli Öğrenme (RLIF) çerçevesini sunmaktadır. Bu çerçevede modeller, herhangi bir dış ödül, altın standart etiket veya doğrulayıcı olmadan içsel sinyallerden öğrenir.9 Bu paradigma kayması, modelin kendi kendisinin denetçisi haline gelmesini sağlar; model, dışsal doğruluk sinyalleri yerine kendi içsel güvenini optimize eder.6 Bu yaklaşım, insan geri bildiriminin veya doğrulanabilir denetimin pahalı ya da mevcut olmadığı ortamlarda, Büyük Dil Modellerinin (LLM'ler) ölçeklenebilir ve alandan bağımsız bir şekilde ince ayarlanmasına olanak tanır.

### **1.2. İçsel Ödül Sinyali: Bir Güven Ölçütü Olarak "Öz-Kesinlik"**

Intuitor'un tek ödül sinyali "öz-kesinlik"tir. Bu metrik, modelin çıktı token dağılımı ile kelime dağarcığı üzerindeki düzgün (uniform) dağılım arasındaki ortalama Kullback-Leibler (KL) ıraksaması olarak resmi olarak tanımlanır.7

Matematiksel olarak, bir $q$ istemi (prompt) verildiğinde üretilen bir $o$ çıktısı için öz-kesinlik şu şekilde formüle edilir 10:

$$\\text{Self-certainty}(o \\mid q) \= \\frac{1}{|o|} \\sum\_{i=1}^{|o|} \\mathrm{KL}(U \\parallel p\_{\\pi\_\\theta}(\\cdot \\mid q, o\_{\<i}))$$  
Bu formülde $U$, kelime dağarcığı $\\mathcal{V}$ üzerindeki düzgün dağılımı, $p\_{\\pi\_\\theta}(\\cdot \\mid q, o\_{\<i})$ ise modelin $i$-inci pozisyondaki token için tahmin ettiği olasılık dağılımını temsil eder. Düzgün dağılımdan daha yüksek bir KL ıraksaması, daha "sivri" ve dolayısıyla daha güvenli bir olasılık dağılımı anlamına gelir. Model, her adımda yerel olarak en emin olduğu dizileri üretmesi için ödüllendirilir. Bu metriğin, yüksek kaliteli yanıtları kusurlu olanlardan ayırt etmede etkili olduğu kanıtlanmıştır.7 Modelin öğrendiği bilgiyi pekiştirerek, içsel "dünya modelini" güçlendiren çıktılar üretmesini teşvik eder.

### **1.3. Optimizasyon Motoru: Grup Göreceli Politika Optimizasyonu (GRPO)**

Intuitor, yeni bir pekiştirmeli öğrenme algoritması icat etmek yerine, mevcut bir algoritmadaki ödül sinyalini akıllıca değiştirir. Özellikle, Grup Göreceli Politika Optimizasyonu (Group Relative Policy Optimization \- GRPO) içindeki harici ödülleri, kendi öz-kesinlik skorlarıyla değiştirir.5

GRPO, belirli bir istem için birden fazla aday çıktı üreterek çalışan bir politika optimizasyon algoritmasıdır. Daha sonra bu çıktıları karşılaştırır, "daha iyi" çıktılara yol açan politikayı ödüllendirir ve "daha kötü" olanlara yol açan politikayı cezalandırır. Orijinal GRPO'da "daha iyi"nin ne olduğu harici bir doğrulayıcı tarafından belirlenirken, Intuitor'da "daha iyi" basitçe daha yüksek bir öz-kesinlik skoruna sahip olmak anlamına gelir.8 Bu yaklaşımın stratejik bir önemi vardır; sistemin bir çıktının mutlak anlamda "güvenilir" olup olmadığını bilmesi gerekmez. Yalnızca A çıktısının B çıktısından *daha güvenilir* olduğunu belirlemesi yeterlidir. Bu, kalibrasyon ve ödül ölçeklendirme sorunlarından kaçınan, çok daha kolay ve kararlı bir öğrenme sinyali sağlar. Mutlak ödül değerleri yerine göreceli karşılaştırmalar kullanmak, öz-kesinlik sinyalinin ölçeğine ve varyansına karşı dayanıklı, kararlı ve ölçeklenebilir bir öğrenme süreci sağlar.10

### **1.4. sunblaze-ucb Deposundan Mimari Bilgiler**

Intuitor'un temelindeki yenilik, belirli bir model mimarisi değil, bir eğitim felsefesidir. Bu, projenin odak noktasını mimari tasarımdan algoritmik ve metodolojik yeniliğe kaydırır. Resmi GitHub deposu, bu felsefenin pratik uygulamasını gösteren iki bağımsız implementasyon sunmaktadır: Hugging Face'in Open-R1 tabanlı open-r1-intuitor ve yüksek performanslı bir RL kütüphanesi olan VERL tabanlı verl-intuitor.9 Bu, çerçevenin farklı RL eğitim altyapılarına uyarlanabilir olduğunu göstermektedir.

Depodaki README dosyası, MATH ve Codecontests gibi veri setleri üzerinde kabuk betikleri (run\_intuitor.sh, run\_intuitor\_code.sh) kullanarak eğitim için net talimatlar sunar.9 Ayrıca, implementasyonun öz-kesinliği diğer ödül sinyalleriyle birleştirmeye izin vermesi dikkat çekicidir; bu durumda sinyaller ayrı ayrı normalize edilir ve ardından toplanır.9 Bu ayrıntı, bu raporda önerilen güven skorunu ince ayar sırasında diğer sinyallerle entegre etmek için bir yol sunması açısından kritik öneme sahiptir. sunblaze-ucb grubu, Qwen2.5-3B-Intuitor-MATH-1EPOCH gibi Intuitor ile eğitilmiş birkaç model kontrol noktasını Hugging Face üzerinde yayınlamıştır 11, bu da yöntemin etkinliğinin doğrudan analiz edilmesine olanak tanır.

Aşağıdaki tablo, RLIF paradigmasını yerleşik yöntemlerle karşılaştırarak, kendi kendine öğrenen bir sistem oluşturma hedefi için benzersiz avantajlarını vurgulamaktadır.

**Tablo 1: Model Hizalama için Pekiştirmeli Öğrenme Paradigmalarının Karşılaştırılması**

| Paradigma | Ödül Kaynağı | Veri Gereksinimi | Ölçeklenebilirlik | Temel Kısıtlama |
| :---- | :---- | :---- | :---- | :---- |
| **RLHF** 7 | İnsan Tercih Verileri | Kapsamlı insan etiketlemesi | Düşük (Maliyetli) | İnsan geri bildirimine bağımlılık, maliyet, öznellik |
| **RLVR** 7 | Alana Özgü Doğrulayıcılar | Altın standart çözümler, test senaryoları | Orta | Uygulama alanıyla sınırlı, genel görevlere uygulanamaz |
| **RLIF (Intuitor)** 7 | İçsel Model Güveni (Öz-Kesinlik) | Sadece etiketlenmemiş istemler | Yüksek | İçsel güven sinyalinin kalitesine ve güvenilirliğine bağlı |

---

## **Bölüm 2: YZ Destekli Dermatolojik Tanıda Mevcut Durum**

Bu bölüm, projeyi dermatoloji için tıbbi YZ'nin mevcut gerçeklerine dayandıracak ve Intuitor'dan esinlenen sistemimizin çözmeyi amaçladığı belirli sorunları ortaya koyacaktır.

### **2.1. Modern Tanı Hattı**

Dermatolojide YZ'nin mimari evrimi, erken dönem Evrişimli Sinir Ağları'ndan (CNN'ler) (AlexNet, VGG, ResNet) 13, EfficientNet gibi daha gelişmiş mimarilere ve şimdi de büyük umut vaat eden Görüntü Transformatörlerine (Vision Transformers \- ViT'ler) doğru ilerlemiştir.14 ViT'lerin görüntüleri yama dizileri olarak işlemesi, LLM'lerin sıralı doğasıyla kavramsal bir bağ kurar.17 Baskın yaklaşım, genellikle ImageNet üzerinde önceden eğitilmiş modellerden transfer öğrenmeyi ve ardından belirli dermatoloji veri setleri üzerinde ince ayar yapmayı içeren denetimli öğrenmedir.19

### **2.2. Temel Veri Setleri ve Doğal Zorluklar**

Araştırmalarda kullanılan birincil halka açık veri setleri arasında yıllık yarışmalara ev sahipliği yapan ISIC arşivleri ve HAM10000 bulunmaktadır.21 Bu veri setleri, melanom, nevüs ve bazal hücreli karsinom gibi çeşitli sınıflarda binlerce dermoskopik görüntü sunar.24

Ancak bu veri setlerinde kritik ve yaygın bir sorun mevcuttur: **uzun kuyruk problemi** (long-tail problem). Veri setleri, yaygın iyi huylu durumlar (baş sınıflar) tarafından domine edilirken, nadir fakat hayatı tehdit eden maligniteler (kuyruk sınıflar) yetersiz temsil edilmektedir.26 Bu durum, çoğunluk sınıflarına yönelik yanlılık gösteren ve en kritik vakalarda düşük performans sergileyen modellerin ortaya çıkmasına neden olur.28 Halka açık veri setlerine rağmen, yüksek kaliteli, etiketlenmiş tıbbi verilerin genel miktarı doğal görüntülere kıyasla azdır, bu da veri-verimli öğrenme yöntemlerini oldukça arzu edilir kılmaktadır.1

### **2.3. Güven Açığı: Klinik YZ'de Yorumlanabilirlik ve Belirsizlik**

Birçok derin öğrenme modeli şeffaflıktan yoksundur, bu da klinisyenlerin tahminlerine güvenmesini zorlaştırır.3 Yanlış bir tahminin ciddi sonuçları olabilir. Bu bağlamda, **Belirsizlik Ölçümü (Uncertainty Quantification \- UQ)**, tıbbi YZ için kritik bir alan olarak ortaya çıkmaktadır. Bir modelin sadece doğru olması yeterli değildir; aynı zamanda ne zaman *emin olmadığını* da bilmesi gerekir.31 Bu noktada, aleatorik (veri kaynaklı) ve epistemik (model kaynaklı) belirsizlik arasında ayrım yapmak önemlidir.32 Aşırı güvenli yanlış sınıflandırmalar büyük bir risk oluşturmaktadır.34

Bu güven açığını kapatmaya yönelik bir diğer önemli alan ise **Açıklanabilir YZ'dir (Explainable AI \- XAI)**. Grad-CAM gibi teknikler, modelin tahminini yapmak için görüntünün hangi bölümlerine odaklandığını vurgulayan görsel ısı haritaları üretir.35 Bu, modelin klinik olarak anlamlı özellikler öğrendiğini ve artefaktlara (örneğin, kıl, yansıma) dayanmadığını doğrulamak için hayati önem taşır.37

Bu alandaki mevcut durum, güçlü araçların varlığına rağmen, veri verimliliği, sınıf dengesizliği ve klinik güven gibi temel zorlukların devam ettiğini göstermektedir. Intuitor'un "öz-kesinlik" kavramı, tıbbi görüntülemede UQ'nun hedefleriyle doğrudan bir analoji oluşturur. Her ikisi de modelin içsel bilgi durumunu ölçmekle ilgilenir. Temel fark, bu bilgiyle ne yapıldığıdır: UQ genellikle bunu kullanıcı için sonradan bir metrik olarak kullanırken ("bu vakayı bir insana yönlendir"), Intuitor bunu modelin kendisini iyileştirmek için bir *eğitim sinyali* olarak kullanır. Bu ayrım, mevcut UQ araştırmalarından yararlanarak görsel modelimiz için sağlam bir "öz-kesinlik" skoru tanımlama ve bunu pasif bir ölçümden aktif bir öğrenme mekanizmasına dönüştürme fırsatını ortaya koymaktadır.

---

## **Bölüm 3: Özgün Bir Sentez: Intuitor Felsefesini Görüntü Sınıflandırmasına Uyarlama**

Bu bölüm, Intuitor'un üretken, sıralı dünyası ile görüntü sınıflandırmasının ayırt edici, statik dünyası arasındaki boşluğu dolduran temel teorik çerçeveyi sunmaktadır.

### **3.1. Kavramsal Köprü: Sıralı Akıl Yürütmeden Görüntü Tanımaya**

Intuitor'un temelindeki "üretken yörünge" kavramını, bir sınıflandırıcının tek bir ileri geçişine uyarlamak temel zorluktur. Bu çeviriyi yapmak için, derin bir ağın (özellikle bir ViT'nin) ileri geçişini bir "akıl yürütme süreci" olarak çerçevelemeyi öneriyoruz. Bilgi, erken katmanlardaki düşük seviyeli özelliklerden, sonraki katmanlardaki yüksek seviyeli anlamsal kavramlara doğru dönüştürülür ve rafine edilir. Amacımız, "güvenilir bir akıl yürütme sürecini" ödüllendirmektir.

RLIF ilkesinin en doğrudan uyarlaması, tam bir pekiştirmeli öğrenme kurulumu yerine, gelişmiş bir **kendi kendine eğitim (self-training) veya sözde etiketleme (pseudo-labeling)** biçimidir. Sözde etiketler için ikili bir eşik kullanmak yerine, her bir etiketlenmemiş örneğin eğitim kaybına katkısını ağırlıklandırmak için sürekli bir "öz-kesinlik" skoru kullanılacaktır. Yüksek güvenli örnekler yüksek bir etkiye sahip olurken, düşük güvenli örneklerin ağırlığı azaltılacak veya keşif için işaretlenecektir.

### **3.2. Önerilen Mimari: Çok Aşamalı Bir Kendi Kendine Öğrenme Çerçevesi**

Bu yaklaşım, "genel özellikleri öğrenme" ile "klinik etiketlere hizalama" süreçlerini ayırır ki bu, veri-verimli öğrenme için en iyi uygulamalardan biridir. Bu ayrıştırma, sürecin daha sağlam olmasını sağlar ve öğrenmenin büyük kısmının ucuz, etiketlenmemiş veriler üzerinde gerçekleşmesine olanak tanırken, pahalı etiketlenmiş verileri son hizalama adımı için saklar.39

* **Aşama I: Kendi Kendine Denetimli Öğrenme (SSL) ile Temel Oluşturma:**  
  * **Amaç:** Büyük bir *etiketlenmemiş* cilt görüntüleri külliyatından zengin, genelleştirilebilir görsel özellikler öğrenmek. Bu aşama, herhangi bir uzman etiketlemesi olmadan güçlü bir "temel" oluşturarak veri kıtlığı sorununu doğrudan ele alır.1  
  * **Metodoloji:** DINO veya MAE gibi son teknoloji bir SSL yöntemi kullanılacaktır. Bu önceden eğitilmiş kodlayıcı, sınıflandırıcımızın omurgasını oluşturacaktır.  
* **Aşama II: Güven Tabanlı Kendi Kendine Eğitim için "Intuitor Döngüsü":**  
  * **Amaç:** Modeli, aynı büyük, etiketlenmemiş veri setini kullanarak, ancak bu kez modelin kendi içsel güveni tarafından yönlendirilerek ince ayar yapmak.  
  * **Döngü:**  
    1. SSL ile önceden eğitilmiş model, tüm etiketlenmemiş görüntüler için tahminler (sözde etiketler) üretir.  
    2. Her bir tahmin için bir "öz-kesinlik" skoru hesaplanır (ayrıntılar 3.3'te).  
    3. Her bir örneğin kayıp fonksiyonuna katkısının öz-kesinlik skoru ile ağırlıklandırıldığı yeni bir eğitim veri seti oluşturulur.  
    4. Model, bu ağırlıklandırılmış veri seti üzerinde bir epok için yeniden eğitilir.  
    5. Bu adımlar tekrarlanır. Bu yinelemeli süreç, modelin performansını artırmasına, giderek daha güvenli ve doğru hale gelmesine olanak tanır. Bu döngü, özellikle dermatolojideki uzun kuyruk problemini ele almak için dinamik bir yaklaşım sunar; model başlangıçta baş sınıflarda kendine güvenirken, zamanla belirsiz olduğu ve dolayısıyla kuyruk sınıflarına ait olma olasılığı daha yüksek olan örneklerden öğrenmeye doğal olarak odaklanacaktır.  
* **Aşama III: Denetimli İnce Ayar ve Kalibrasyon:**  
  * **Amaç:** Modelin öğrendiği özellikleri klinik gerçeklikle hizalamak ve nihai çıktı olasılıklarını kalibre etmek.  
  * **Metodoloji:** Küçük, yüksek kaliteli *etiketli* bir veri seti (örneğin, ISIC'in bir alt kümesi) kullanılarak son bir ince ayar adımı gerçekleştirilir. Bu, modelin anlayışını gerçek dünya tanı etiketlerine demirler. Ayrıca, %90'lık bir tahmin olasılığının gerçekten %90'lık bir doğru olma olasılığına karşılık gelmesini sağlamak için kalibrasyon teknikleri uygulanacaktır.

### **3.3. Görsel Modeller için Öz-Kesinliğin Tanımlanması**

Bu projenin başarısı, kendi kendine eğitim döngüsünü yönlendirecek güvenilir bir içsel güven metriğine sahip olmaya bağlıdır. Yalnızca maksimum softmax olasılığı gibi basit bir metrik kullanmak, modelin kendi hatalarında aşırı kendine güvenmesine yol açabileceğinden, yerleşik Belirsizlik Ölçümü (UQ) literatüründen yararlanmak esastır.31

* **Öneri 1 (Çıktı Tabanlı):** Temel fikir uyarlanabilir. C sınıflı bir sınıflandırıcı için çıktı, bir p olasılık vektörüdür. "En belirsiz" dağılım, düzgün dağılım olan $U \= \[1/C, 1/C,..., 1/C\]$'dir. Öz-kesinliği, çıktı dağılımının negatif entropisi veya çıktıdan düzgün dağılıma olan KL ıraksaması olarak tanımlayabiliriz. Düşük entropili (sivri) bir dağılım, yüksek kesinlik anlamına gelir. Bu, UQ literatüründeki kavramlarla doğrudan bağlantılıdır.31  
* **Öneri 2 (İçsel Tutarlılık \- Gelişmiş):** Monte-Carlo Dropout gibi yöntemlerden esinlenerek 31, aynı görüntüyü dropout etkinken ağdan birden çok kez geçirebiliriz. "Güvenilir" bir tahmin, bu farklı geçişler boyunca çıktı sınıfının sabit kaldığı bir tahmindir. Tahminlerin varyansı, öz-kesinliğin ters bir ölçüsü olarak hizmet edebilir. Bu, epistemik (model) belirsizliği yakalar.  
* **Öneri 3 (ViT'ye Özgü \- Deneysel):** Bir ViT için, son katmanlardaki yama düzeyindeki temsillerin tutarlılığını analiz edebiliriz. Lezyona karşılık gelen yamaların tümü oldukça benzer temsillere sahipken, arka plan yamaları farklıysa, bu yüksek kesinlik gösterebilir. Bu, mimariden doğrudan esinlenen yeni bir araştırma yönüdür.

---

## **Bölüm 4: Uygulama ve Geliştirme için Pratik Bir Yol Haritası**

Bu bölüm, Bölüm 3'teki teorik çerçeveyi somut, adım adım bir mühendislik planına dönüştürmektedir.

### **4.1. Aşama 1: Temeli Oluşturma (Kendi Kendine Denetimli Ön Eğitim)**

* **Model Seçimi:** Omurga olarak bir **Görüntü Transformatörü (ViT)**, özellikle ViT-Base veya ViT-Small önerilmektedir.18 Yama boyutunun (örneğin, 16x16'ya karşı 8x8) seçimi önemli bir hiperparametredir; daha küçük yamalar, daha yüksek hesaplama maliyetiyle daha ince ayrıntıları yakalar ki bu tıbbi görüntüleme için kritik öneme sahiptir.44  
* **SSL Yöntemi Seçimi: DINO vs. MAE:** Bu seçim, küresel anlambilim ve yerel ayrıntıları öğrenme arasında bir denge kurmayı gerektirir. Cilt kanseri tanısı hem lezyonun küresel yapısına (örneğin asimetri) hem de yerel doku/renk ayrıntılarına (örneğin globüller) dayandığından, bu iki yöntem arasındaki farklar önemlidir. DINO'nun ortaya çıkan segmentasyon özellikleri 44, lezyonu deriden ayırmaya oldukça benzer bir görev olan nesneleri arka plandan ayırmayı öğrendiğini düşündürmektedir. Bu, onu cilt lezyonlarının morfolojik özelliklerini öğrenmek için biraz daha iyi bir başlangıç noktası yapar. Aşağıdaki tablo, bu yöntemlerin bir karşılaştırmasını sunmaktadır.

**Tablo 2: Kendi Kendine Denetimli Öğrenme Ön Eğitim Stratejilerinin Karşılaştırmalı Analizi**

| Yöntem | Paradigma | Ön Metin Görevi (Pretext Task) | Öğrenilen Özelliklerin Doğası | Hesaplama Maliyeti | Dermatolojiye Uygunluk |
| :---- | :---- | :---- | :---- | :---- | :---- |
| **SimCLR/MoCo** 45 | Kontrastif | Görüntünün farklı artırılmış görünümlerini eşleştirme | Küresel, örnek düzeyinde ayırt edici özellikler | Yüksek (Büyük batch'ler veya hafıza bankası gerektirir) | Orta; genel özellikler öğrenir |
| **DINO** 46 | Öz-damıtma / Kontrastif | Öğrenci ağının, öğretmen ağının çıktılarını eşleştirmesi | Küresel anlamsal özellikler, ortaya çıkan segmentasyon | Orta-Yüksek | Yüksek; lezyon sınırlarını ve yapısını öğrenme potansiyeli |
| **MAE** 47 | Üretken / Yeniden Yapılandırmacı | Görüntünün maskelenmiş yamalarını yeniden oluşturma | Yerel, ince taneli doku ve desen özellikleri | Düşük (Sadece görünür yamaları işler) | Yüksek; lezyon içi doku ve renk analizi için uygun |
| **Öneri:** |  |  |  |  | **DINO** ile başlanması, tıbbi görüntüleme ölçütlerindeki güçlü performansı ve anlamsal özellikleri öğrenme yeteneği nedeniyle tavsiye edilir.46 |

* **Veri ve Artırma (Augmentation):** Büyük, etiketlenmemiş bir veri seti (örneğin, birden fazla yıldan verileri birleştiren tam ISIC arşivi) kullanılmalıdır. DINO tarafından kullanılan çoklu-kesim (multi-crop), renk titremesi, Gauss bulanıklığı ve solarizasyon gibi güçlü artırmalar uygulanmalıdır.46 Gerçek dünya varyasyonlarını yansıtan ancak temel tanı özelliklerini yok etmeyen artırmaların kullanılması kritik öneme sahiptir.50

### **4.2. Aşama 2: Kendi Kendine Öğrenme Döngüsünün Uygulanması**

* **Algoritma Tasarımı:** 3.2'de açıklanan yinelemeli eğitim döngüsü şu adımları içerecektir:  
  1. Önceden eğitilmiş omurgayı dondur.  
  2. Modeli başlatmak için küçük etiketli veri setinde basit bir doğrusal sınıflandırıcı başlığını eğit.  
  3. Etiketlenmemiş veri seti üzerinde yinele:  
     * Her görüntü için modelin tahminini ($p\_i$) al.  
     * 3.3'teki yöntemlerden birini (örneğin, negatif entropi) kullanarak öz-kesinlik skorunu ($s\_i$) hesapla.  
     * $p\_i$ ile sözde etiketi ($\\hat{y}\_i \= \\text{argmax}(p\_i)$) arasındaki çapraz entropi kaybını ($L\_i$) hesapla.  
     * Modeli ağırlıklı bir kayıpla güncelle: $L\_{\\text{total}} \= \\sum (s\_i \\cdot L\_i)$.  
* **Doğrulama Yanlılığının (Confirmation Bias) Azaltılması:** Modelin kendi hatalarını pekiştirmesi önemli bir risktir. Bu yanlılık, özellikle modelin en çok gördüğü baş sınıflar üzerinde daha emin olmasından kaynaklanır ve basit bir kendi kendine eğitim döngüsü bu dengesizliği daha da artırabilir. Bu riski azaltmak için şu stratejiler esastır:  
  * **Etiket Düzgünleştirme:** Sert argmax etiketleri yerine yumuşak sözde etiketler kullan.  
  * **Momentum Öğretmeni:** Daha kararlı sözde etiketler üretmek için yavaş gelişen bir "öğretmen" modeli kullan (DINO ve MoCo'da olduğu gibi).45 Bu, hızla değişen öğrenci modelinden daha az yanlı bir denetim sinyali sağlayarak bir düzenlileştirme etkisi yaratır.  
  * **Belirsizlik Eşikleme:** Periyodik olarak yalnızca belirsizliğin azaldığı örnekler üzerinde yeniden eğit veya açıkça yüksek ancak azalan belirsizliğe sahip örneklere odaklan.

### **4.3. Aşama 3: İnce Ayar ve Titiz Değerlendirme**

* **Doğrusal Sonda (Linear Probing) vs. Tam İnce Ayar (Full Fine-Tuning):**  
  * **Doğrusal Sonda:** Aşama 1 ve 2'de öğrenilen tüm omurgayı dondur ve etiketli verileri kullanarak yalnızca yeni bir doğrusal sınıflandırıcı eğit. Bu, öğrenilen temsillerin kalitesini değerlendirmenin hızlı ve sağlam bir yoludur.52  
  * **Tam İnce Ayar:** Tüm modeli (veya son birkaç katmanı) çöz ve etiketli veriler üzerinde çok küçük bir öğrenme oranıyla eğit. Bu daha yüksek performans sağlayabilir ancak daha önce öğrenilen genel özelliklerin "feci şekilde unutulması" riskini taşır.54  
  * **Öneri:** Özellik kalitesini doğrulamak için doğrusal sonda ile başla, ardından tam ince ayara geç. LP-FT (Doğrusal Sonda sonra İnce Ayar) iki aşamalı yaklaşımının oldukça etkili olduğu gösterilmiştir.54  
* **Temel Değerlendirme Metrikleri:**  
  * **Standart Metrikler:** Genel performans için Doğruluk, Kesinlik, Duyarlılık, F1-Skoru ve AUC-ROC gereklidir.57  
  * **Kalibrasyon Metriği:** **Beklenen Kalibrasyon Hatası (Expected Calibration Error \- ECE)** kritiktir. Bu metrik, bir modelin tahmin edilen güveni ile gerçek doğruluğu arasındaki farkı ölçer. Sıfıra yakın bir ECE'ye sahip iyi kalibre edilmiş bir model daha güvenilirdir.32  
  * **Uzun Kuyruk Metrikleri:** Nadir durumlar üzerindeki performansı açıkça değerlendirmek için metrikleri sınıf başına veya "baş", "orta" ve "kuyruk" sınıf grupları için raporla.

Aşağıdaki tablo, projenin tüm iş akışı için hızlı bir başvuru "reçetesi" olarak hizmet etmek üzere tasarlanmıştır.

**Tablo 3: Kendi Kendine Öğrenen Sistem için Önerilen Çok Aşamalı Eğitim Protokolü**

| Aşama | Amaç | Kullanılan Veri Set(ler)i | Temel Algoritma | Beklenen Sonuç |
| :---- | :---- | :---- | :---- | :---- |
| **Aşama I** | Zengin, genelleştirilebilir görsel özellikler öğrenme | Geniş, etiketlenmemiş (örn. ISIC arşivi) | SSL (DINO) | Güçlü, alana özgü bir özellik çıkarıcı (omurga modeli) |
| **Aşama II** | Modelin kendi güveniyle performansını artırması | Geniş, etiketlenmemiş (Aşama I ile aynı) | Ağırlıklı Kendi Kendine Eğitim (Intuitor Döngüsü) | Kuyruk sınıflarında geliştirilmiş temsiller ve daha yüksek genel güven |
| **Aşama III** | Klinik etiketlere hizalama ve olasılık kalibrasyonu | Küçük, yüksek kaliteli etiketli (örn. HAM10000) | LP-FT ve Kalibrasyon Teknikleri | Doğru, güvenilir ve klinik olarak anlamlı bir sınıflandırıcı |

---

## **Bölüm 5: Klinik Entegrasyon ve Güvenilirliğe Doğru**

Bu son bölüm, bir araştırma modelinden klinik olarak uygulanabilir bir araca geçmek için gereken kritik algoritmik olmayan yönleri ele almaktadır.

### **5.1. "Sezginin" Doğrulanması: Sağlamlık Kontrolleri için XAI Kullanımı**

İyi eğitilmiş bir modelin, bir lezyonun klinik olarak anlamlı özelliklerini doğru bir şekilde tanımlayıp odaklandığında yüksek öz-kesinliğe sahip olması beklenir. Bu hipotezi test etmek için eğitimden sonra **Grad-CAM** gibi XAI teknikleri kullanılmalıdır.35 Yüksek güvenli doğru tahminler, yüksek güvenli yanlış tahminler ve düşük güvenli tahminler için ısı haritaları oluşturulmalıdır.

Beklenen sonuca göre, yüksek güvenli doğru tahminler için ısı haritaları, bir dermatoloğun inceleyeceği şeye karşılık gelen lezyonun kendisini vurgulamalıdır. Yanlış veya düşük güvenli tahminler için ise ısı haritaları dağınık olabilir veya artefaktlara (örneğin kıl, yansımalar) odaklanabilir, bu da güçlü bir hata ayıklama ve doğrulama aracı sağlar.37

### **5.2. Algoritmik Adaletin Sağlanması**

Dermatoloji YZ'sinde belgelenmiş önemli bir sorun, farklı cilt tonlarında performans eşitsizliğidir.59 Ağırlıklı olarak daha açık ten tonları üzerinde eğitilmiş modeller, daha koyu tenlerde zayıf performans göstererek sağlık hizmetlerindeki eşitsizlikleri derinleştirmektedir.61 Bu nedenle, modelin performansı farklı Fitzpatrick Cilt Tonu (FST) grupları arasında ayrıştırılarak değerlendirilmelidir. Fitzpatrick17k gibi veri setleri bu amaç için tasarlanmıştır.60

Önerilen kendi kendine öğrenme çerçevesi, bu yanlılığı proaktif olarak ele almak için yeni bir mekanizma sunar. Eğitim döngüsü sırasında modelin farklı FST gruplarındaki ortalama kesinliği izlenebilir. Eğer model, FST 5/6 görüntülerinde FST 1/2 görüntülerine göre sistematik olarak daha az eminse, bu ortaya çıkan bir yanlılığın canlı bir göstergesidir. Eğitim döngüsü daha sonra, düşük kesinlikli gruba daha fazla öğrenme kapasitesi odaklamak için dinamik olarak ayarlanabilir. Bu, yanlılığın pasif bir denetiminden, eğitim içinde aktif bir düzeltme mekanizmasına geçişi temsil eder ki bu çok daha gelişmiş bir yaklaşımdır.

### **5.3. MLOps ve Düzenleyici Hususlar**

Önerilen aracın bir dermatoloğun iş akışına nasıl uyacağı düşünülmelidir. Bu araç bir yerine geçme değil, bir triyaj veya karar destek aracı olarak konumlandırılmalıdır.62 Modelin belirsizlik skoru burada anahtar bir rol oynar; yüksek güvenli tahminler hızlı bir şekilde işleme alınabilirken, düşük güvenli olanlar derhal uzman incelemesi için işaretlenir. Bu, güven metriğini, güvenliği ve kullanılabilirliği doğrudan artıran, kullanıcıya yönelik bir özelliğe dönüştürür.63

Tanı için kullanılan herhangi bir YZ modeli, düzenlemeye tabi bir tıbbi cihazdır ve Tıbbi Cihaz Olarak Yazılım (Software as a Medical Device \- SaMD) olarak kabul edilir.66 FDA gibi düzenleyici kurumlar, İyi Makine Öğrenmesi Uygulamaları (Good Machine Learning Practice \- GMLP) ve uyarlanabilir algoritmalar için Önceden Belirlenmiş Değişiklik Kontrol Planı (Predetermined Change Control Plan) gerekliliğini vurgulamaktadır.66 Önerilen sistemin kendi kendine öğrenme doğası güçlü bir özellik olmakla birlikte düzenleyici bir zorluktur. Model zamanla "kayabilir". Performansı izlemek, güncellemeleri bir sanal alanda doğrulamak ve klinik ortama yeniden dağıtmadan önce model sürümlerini yönetmek için sağlam bir MLOps hattı gereklidir.

---

## **Bölüm 6: Sonuç ve Stratejik Öneriler**

Bu rapor, LLM'lerdeki RLIF paradigmasını, veri kıtlığı, sınıf dengesizliği ve klinik güven gibi temel zorlukları ele alan dinamik, kendi kendini geliştiren bir tıbbi görüntü sınıflandırma sistemi oluşturmak için tercüme eden özgün bir çerçeve sunmuştur. Modelin içsel güvenini bir eğitim sinyali olarak kullanma temel katkısı, daha otonom ve güvenilir tanısal YZ'ye doğru bir yol açmaktadır.

**Uygulanabilir Öneriler:**

1. **Ön Eğitimle Başlayın:** En önemli ilk adım, mevcut en büyük etiketlenmemiş cilt görüntüleri veri setinde DINO kullanarak güçlü bir ViT omurgasını başarılı bir şekilde ön eğitmektir. Bu temelin kalitesi, sonraki tüm adımların başarısını belirleyecektir.  
2. **Kesinlik Metriğini Doğrulayın:** Tam kendi kendine eğitim döngüsünü uygulamadan önce, seçilen öz-kesinlik metriğini (örneğin, negatif entropi, MC-dropout varyansı) yalnızca küçük etiketli sette eğitilmiş bir model üzerinde titizlikle test edin. Metriğin, gerçek model doğruluğu ile iyi bir korelasyon gösterdiğinden emin olun.  
3. **Yineleyin ve Değerlendirin:** Kendi kendine eğitim döngüsü deneyseldir. Birkaç yineleme ile başlayın ve hem genel doğruluk hem de kuyruk sınıfı performansı üzerindeki etkiyi kapsamlı bir şekilde değerlendirin.

**Gelecekteki Araştırma Yönleri:**

* Daha gelişmiş, ViT'ye özgü kesinlik metriklerini araştırmak.  
* Doğruluğu ve güveni daha da artırmak için, muhtemelen çok modlu bir mimari kullanarak, tablosal hasta meta verilerini (yaş, cinsiyet, lezyon konumu) modele entegre etmek.69  
* Bu kendi kendine öğrenme çerçevesinin, etiketlenmemiş verilerin bol ancak etiketli verilerin kıt olduğu diğer tıbbi görüntüleme modalitelerine (örneğin, radyoloji, patoloji) uygulanmasını araştırmak.

#### **Works cited**

1. Self-supervised learning for medical image analysis: a comprehensive review | Request PDF \- ResearchGate, accessed October 19, 2025, [https://www.researchgate.net/publication/379044578\_Self-supervised\_learning\_for\_medical\_image\_analysis\_a\_comprehensive\_review](https://www.researchgate.net/publication/379044578_Self-supervised_learning_for_medical_image_analysis_a_comprehensive_review)  
2. Self-supervised learning methods and applications in medical imaging analysis: a survey, accessed October 19, 2025, [https://peerj.com/articles/cs-1045/](https://peerj.com/articles/cs-1045/)  
3. Developments in Deep Learning Artificial Neural Network Techniques for Medical Image Analysis and Interpretation \- MDPI, accessed October 19, 2025, [https://www.mdpi.com/2075-4418/15/9/1072](https://www.mdpi.com/2075-4418/15/9/1072)  
4. Explainable Deep Learning Models in Medical Image Analysis \- PMC, accessed October 19, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC8321083/](https://pmc.ncbi.nlm.nih.gov/articles/PMC8321083/)  
5. \[2505.19590\] Learning to Reason without External Rewards \- arXiv, accessed October 19, 2025, [https://arxiv.org/abs/2505.19590](https://arxiv.org/abs/2505.19590)  
6. Paper page \- Learning to Reason without External Rewards \- Hugging Face, accessed October 19, 2025, [https://huggingface.co/papers/2505.19590](https://huggingface.co/papers/2505.19590)  
7. Learning to Reason without External Rewards \- arXiv, accessed October 19, 2025, [https://arxiv.org/pdf/2505.19590](https://arxiv.org/pdf/2505.19590)  
8. Learning to Reason without External Rewards \- ChatPaper, accessed October 19, 2025, [https://chatpaper.com/chatpaper/paper/141608](https://chatpaper.com/chatpaper/paper/141608)  
9. sunblaze-ucb/Intuitor: Code for the paper: "Learning to ... \- GitHub, accessed October 19, 2025, [https://github.com/sunblaze-ucb/Intuitor](https://github.com/sunblaze-ucb/Intuitor)  
10. Intuitor: Intrinsic RL for LLM Reasoning \- Emergent Mind, accessed October 19, 2025, [https://www.emergentmind.com/topics/intuitor](https://www.emergentmind.com/topics/intuitor)  
11. sunblaze-ucb \- Hugging Face, accessed October 19, 2025, [https://huggingface.co/sunblaze-ucb](https://huggingface.co/sunblaze-ucb)  
12. Intuitor \- a sunblaze-ucb Collection \- Hugging Face, accessed October 19, 2025, [https://huggingface.co/collections/sunblaze-ucb/intuitor-684f895c78ed2d3ef3a678b3](https://huggingface.co/collections/sunblaze-ucb/intuitor-684f895c78ed2d3ef3a678b3)  
13. Systematic Review of Deep Learning Techniques in Skin Cancer Detection \- MDPI, accessed October 19, 2025, [https://www.mdpi.com/2673-7426/4/4/121](https://www.mdpi.com/2673-7426/4/4/121)  
14. Deep Learning Technique Based State-Of-The-Art in Skin Cancer Detection: A Review, accessed October 19, 2025, [https://www.researchgate.net/publication/374731686\_Deep\_Learning\_Technique\_Based\_State-Of-The-Art\_in\_Skin\_Cancer\_Detection\_A\_Review](https://www.researchgate.net/publication/374731686_Deep_Learning_Technique_Based_State-Of-The-Art_in_Skin_Cancer_Detection_A_Review)  
15. Skin Cancer Segmentation and Classification Using Vision Transformer for Automatic Analysis in Dermatoscopy-based Non-invasive D \- arXiv, accessed October 19, 2025, [https://arxiv.org/pdf/2401.04746](https://arxiv.org/pdf/2401.04746)  
16. Comparison of Vision Transformers and Convolutional Neural Networks in Medical Image Analysis: A Systematic Review \- PubMed Central, accessed October 19, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC11393140/](https://pmc.ncbi.nlm.nih.gov/articles/PMC11393140/)  
17. Transformers for image modeling, accessed October 19, 2025, [https://slazebni.cs.illinois.edu/spring25/lec14\_vision\_transformers.pdf](https://slazebni.cs.illinois.edu/spring25/lec14_vision_transformers.pdf)  
18. Unbiased single-cell morphology with self-supervised vision transformers \- PMC, accessed October 19, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC10312751/](https://pmc.ncbi.nlm.nih.gov/articles/PMC10312751/)  
19. Skin Cancer Classification Using Fine-Tuned Transfer Learning of DENSENET-121 \- MDPI, accessed October 19, 2025, [https://www.mdpi.com/2076-3417/14/17/7707](https://www.mdpi.com/2076-3417/14/17/7707)  
20. Self-Supervised Multi-Modality Learning for Multi-Label Skin Lesion Classification \- arXiv, accessed October 19, 2025, [https://arxiv.org/pdf/2310.18583](https://arxiv.org/pdf/2310.18583)  
21. ISIC | International Skin Imaging Collaboration, accessed October 19, 2025, [https://www.isic-archive.com/](https://www.isic-archive.com/)  
22. ISIC Challenge Datasets, accessed October 19, 2025, [https://challenge.isic-archive.com/data/](https://challenge.isic-archive.com/data/)  
23. Skin Cancer MNIST: HAM10000 \- Kaggle, accessed October 19, 2025, [https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)  
24. Skin Cancer ISIC \- Kaggle, accessed October 19, 2025, [https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic](https://www.kaggle.com/datasets/nodoubttome/skin-cancer9-classesisic)  
25. Skin Cancer Detection and Classification Using Neural Network Algorithms: A Systematic Review \- PMC, accessed October 19, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC10888121/](https://pmc.ncbi.nlm.nih.gov/articles/PMC10888121/)  
26. \[Literature Review\] Saliency-guided and Patch-based Mixup for Long-tailed Skin Cancer Image Classification \- Moonlight, accessed October 19, 2025, [https://www.themoonlight.io/en/review/saliency-guided-and-patch-based-mixup-for-long-tailed-skin-cancer-image-classification](https://www.themoonlight.io/en/review/saliency-guided-and-patch-based-mixup-for-long-tailed-skin-cancer-image-classification)  
27. Saliency-guided and Patch-based Mixup for Long-tailed Skin Cancer Image Classification, accessed October 19, 2025, [https://arxiv.org/html/2406.10801v1](https://arxiv.org/html/2406.10801v1)  
28. \[2307.04136\] ECL: Class-Enhancement Contrastive Learning for Long-tailed Skin Lesion Classification \- arXiv, accessed October 19, 2025, [https://arxiv.org/abs/2307.04136](https://arxiv.org/abs/2307.04136)  
29. Self-Supervised Learning to Increase the Performance of Skin Lesion Classification, accessed October 19, 2025, [https://www.researchgate.net/publication/347286570\_Self-Supervised\_Learning\_to\_Increase\_the\_Performance\_of\_Skin\_Lesion\_Classification](https://www.researchgate.net/publication/347286570_Self-Supervised_Learning_to_Increase_the_Performance_of_Skin_Lesion_Classification)  
30. Self-supervised learning for skin cancer diagnosis with limited training data \- arXiv, accessed October 19, 2025, [https://arxiv.org/abs/2401.00692](https://arxiv.org/abs/2401.00692)  
31. Uncertainty Estimation in Deep Neural Networks for Dermoscopic Image Classification \- CVF Open Access, accessed October 19, 2025, [https://openaccess.thecvf.com/content\_CVPRW\_2020/papers/w42/Combalia\_Uncertainty\_Estimation\_in\_Deep\_Neural\_Networks\_for\_Dermoscopic\_Image\_Classification\_CVPRW\_2020\_paper.pdf](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w42/Combalia_Uncertainty_Estimation_in_Deep_Neural_Networks_for_Dermoscopic_Image_Classification_CVPRW_2020_paper.pdf)  
32. Quantifying Uncertainty in Deep Learning of Radiologic Images \- RSNA Journals, accessed October 19, 2025, [https://pubs.rsna.org/doi/full/10.1148/radiol.222217](https://pubs.rsna.org/doi/full/10.1148/radiol.222217)  
33. A Review of Uncertainty Estimation and its Application in Medical Imaging \- arXiv, accessed October 19, 2025, [https://arxiv.org/pdf/2302.08119](https://arxiv.org/pdf/2302.08119)  
34. Confidence Calibration and Predictive Uncertainty Estimation for Deep Medical Image Segmentation \- PMC, accessed October 19, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC7704933/](https://pmc.ncbi.nlm.nih.gov/articles/PMC7704933/)  
35. Explainability agreement between dermatologists and five visual explanations techniques in deep neural networks for melanoma AI classification \- Frontiers, accessed October 19, 2025, [https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2023.1241484/full](https://www.frontiersin.org/journals/medicine/articles/10.3389/fmed.2023.1241484/full)  
36. Explainable AI-Based Skin Cancer Detection Using CNN, Particle Swarm Optimization and Machine Learning \- MDPI, accessed October 19, 2025, [https://www.mdpi.com/2313-433X/10/12/332](https://www.mdpi.com/2313-433X/10/12/332)  
37. Skin cancer classification using vision transformers and explainable artificial intelligence, accessed October 19, 2025, [https://jmai.amegroups.org/article/view/8962/html](https://jmai.amegroups.org/article/view/8962/html)  
38. Melanoma Skin Cancer Identification with Explainability Utilizing Mask Guided Technique, accessed October 19, 2025, [https://www.mdpi.com/2079-9292/13/4/680](https://www.mdpi.com/2079-9292/13/4/680)  
39. Decoupling Representation and Classifier for Long-Tailed Recognition \- ResearchGate, accessed October 19, 2025, [https://www.researchgate.net/publication/336716333\_Decoupling\_Representation\_and\_Classifier\_for\_Long-Tailed\_Recognition](https://www.researchgate.net/publication/336716333_Decoupling_Representation_and_Classifier_for_Long-Tailed_Recognition)  
40. DECOUPLING REPRESENTATION AND CLASSIFIER FOR LONG-TAILED RECOGNITION \- OpenReview, accessed October 19, 2025, [https://openreview.net/attachment?id=r1gRTCVFvB\&name=original\_pdf](https://openreview.net/attachment?id=r1gRTCVFvB&name=original_pdf)  
41. Maximizing Confidence Alone Improves Reasoning \- arXiv, accessed October 19, 2025, [https://arxiv.org/pdf/2505.22660](https://arxiv.org/pdf/2505.22660)  
42. Uncertainty Quantification to Improve the Classification of Melanoma and Basal Skin Cancer Using ResNet Model | Journal of Uncertain Systems \- World Scientific Publishing, accessed October 19, 2025, [https://www.worldscientific.com/doi/full/10.1142/S1752890922420107](https://www.worldscientific.com/doi/full/10.1142/S1752890922420107)  
43. Pretrained ViTs Yield Versatile Representations For Medical Images \- arXiv, accessed October 19, 2025, [https://arxiv.org/html/2303.07034v3](https://arxiv.org/html/2303.07034v3)  
44. DINO: Unlocking Emergent Visual Intelligence in Self-Supervised Vision Transformers, accessed October 19, 2025, [https://medium.com/@kdk199604/dino-unlocking-emergent-visual-intelligence-in-self-supervised-vision-transformers-fbb2be1d7344](https://medium.com/@kdk199604/dino-unlocking-emergent-visual-intelligence-in-self-supervised-vision-transformers-fbb2be1d7344)  
45. What are the differences between SimCLR and MoCo, two popular contrastive learning frameworks? \- Milvus, accessed October 19, 2025, [https://milvus.io/ai-quick-reference/what-are-the-differences-between-simclr-and-moco-two-popular-contrastive-learning-frameworks](https://milvus.io/ai-quick-reference/what-are-the-differences-between-simclr-and-moco-two-popular-contrastive-learning-frameworks)  
46. Self-Supervision for Medical Image Classification: State-of-the-Art Performance with \~100 Labeled Training Samples per Class \- PMC, accessed October 19, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC10451977/](https://pmc.ncbi.nlm.nih.gov/articles/PMC10451977/)  
47. MAE/SimMIM for Pre-Training Like a Masked Language Model | by Akihiro FUJII | Medium, accessed October 19, 2025, [https://akichan-f.medium.com/mae-simmim-for-pre-training-like-a-masked-language-model-9b42579e25a9](https://akichan-f.medium.com/mae-simmim-for-pre-training-like-a-masked-language-model-9b42579e25a9)  
48. Towards General Purpose Vision Foundation Models for Medical Image Analysis: An Experimental Study of DINOv2 on Radiology Benchmarks \- arXiv, accessed October 19, 2025, [https://arxiv.org/html/2312.02366v3](https://arxiv.org/html/2312.02366v3)  
49. DINO — LightlySSL 1.5.22 documentation, accessed October 19, 2025, [https://docs.lightly.ai/self-supervised-learning/examples/dino.html](https://docs.lightly.ai/self-supervised-learning/examples/dino.html)  
50. \[R\] Big Self-Supervised Models Advance Medical Image Classification \- Reddit, accessed October 19, 2025, [https://www.reddit.com/r/MachineLearning/comments/kxlnwd/r\_big\_selfsupervised\_models\_advance\_medical\_image/](https://www.reddit.com/r/MachineLearning/comments/kxlnwd/r_big_selfsupervised_models_advance_medical_image/)  
51. Data augmentation in dermatology image recognition using machine learning | Request PDF \- ResearchGate, accessed October 19, 2025, [https://www.researchgate.net/publication/333462637\_Data\_augmentation\_in\_dermatology\_image\_recognition\_using\_machine\_learning](https://www.researchgate.net/publication/333462637_Data_augmentation_in_dermatology_image_recognition_using_machine_learning)  
52. A multimodal vision foundation model for clinical dermatology \- PMC, accessed October 19, 2025, [https://pmc.ncbi.nlm.nih.gov/articles/PMC12353815/](https://pmc.ncbi.nlm.nih.gov/articles/PMC12353815/)  
53. Health-specific embedding tools for dermatology and pathology \- Google Research, accessed October 19, 2025, [https://research.google/blog/health-specific-embedding-tools-for-dermatology-and-pathology/](https://research.google/blog/health-specific-embedding-tools-for-dermatology-and-pathology/)  
54. Understanding Linear Probing then Fine-tuning Language Models from NTK Perspective \- NIPS papers, accessed October 19, 2025, [https://proceedings.neurips.cc/paper\_files/paper/2024/file/fcc22e5b7d5d2155d994da22d045f0a6-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2024/file/fcc22e5b7d5d2155d994da22d045f0a6-Paper-Conference.pdf)  
55. Fusion of Foundation and Vision Transformer Model Features for Dermatoscopic Image Classification \- ResearchGate, accessed October 19, 2025, [https://www.researchgate.net/publication/391991165\_Fusion\_of\_Foundation\_and\_Vision\_Transformer\_Model\_Features\_for\_Dermatoscopic\_Image\_Classification](https://www.researchgate.net/publication/391991165_Fusion_of_Foundation_and_Vision_Transformer_Model_Features_for_Dermatoscopic_Image_Classification)  
56. Understanding Linear Probing then Fine-tuning Language Models from NTK Perspective, accessed October 19, 2025, [https://openreview.net/forum?id=1v4gKsyGfe\&referrer=%5Bthe%20profile%20of%20Issei%20Sato%5D(%2Fprofile%3Fid%3D\~Issei\_Sato2)](https://openreview.net/forum?id=1v4gKsyGfe&referrer=%5Bthe+profile+of+Issei+Sato%5D\(/profile?id%3D~Issei_Sato2\))  
57. Skin Cancer Detection and Classification Through Medical Image Analysis Using EfficientNet \- MDPI, accessed October 19, 2025, [https://www.mdpi.com/2813-477X/3/4/23](https://www.mdpi.com/2813-477X/3/4/23)  
58. Performance evaluation metrics of the three models. \- ResearchGate, accessed October 19, 2025, [https://www.researchgate.net/figure/Performance-evaluation-metrics-of-the-three-models\_tbl2\_366259362](https://www.researchgate.net/figure/Performance-evaluation-metrics-of-the-three-models_tbl2_366259362)  
59. The Impact of Skin Tone Label Granularity on the Performance and Fairness of AI Based Dermatology Image Classification Models \- arXiv, accessed October 19, 2025, [https://arxiv.org/html/2509.11184v1](https://arxiv.org/html/2509.11184v1)  
60. Are generative models fair? A study of racial bias in dermatological image generation \- arXiv, accessed October 19, 2025, [https://arxiv.org/html/2501.11752v1](https://arxiv.org/html/2501.11752v1)  
61. A Framework for Evaluating the Efficacy of Foundation Embedding Models in Healthcare \- medRxiv, accessed October 19, 2025, [https://www.medrxiv.org/content/10.1101/2024.04.17.24305983v1.full.pdf](https://www.medrxiv.org/content/10.1101/2024.04.17.24305983v1.full.pdf)  
62. Artificial Intelligence in Dermatology: A Review of Methods, Clinical Applications, and Perspectives \- MDPI, accessed October 19, 2025, [https://www.mdpi.com/2076-3417/15/14/7856](https://www.mdpi.com/2076-3417/15/14/7856)  
63. AI in Dermatological Diagnosis and Workflow Optimization, accessed October 19, 2025, [https://dermatology-innovation.com/technology-dermatology/ai-applications/ai-in-dermatological-diagnosis-workflow-optimization/](https://dermatology-innovation.com/technology-dermatology/ai-applications/ai-in-dermatological-diagnosis-workflow-optimization/)  
64. Integrating Artificial Intelligence in dermatology: progress, challenges and perspectives \- Romanian Medical Journal, accessed October 19, 2025, [https://rmj.com.ro/articles/2024.2/RMJ\_2024\_2\_Art-05.pdf](https://rmj.com.ro/articles/2024.2/RMJ_2024_2_Art-05.pdf)  
65. The Emerging Role of Artificial Intelligence in Dermatology: A Systematic Review of Its Clinical Applications \- MDPI, accessed October 19, 2025, [https://www.mdpi.com/2673-6179/5/2/9](https://www.mdpi.com/2673-6179/5/2/9)  
66. Artificial Intelligence in Software as a Medical Device \- FDA, accessed October 19, 2025, [https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-software-medical-device](https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-software-medical-device)  
67. FDA-Approved Artificial Intelligence and Machine Learning (AI/ML)-Enabled Medical Devices: An Updated Landscape \- MDPI, accessed October 19, 2025, [https://www.mdpi.com/2079-9292/13/3/498](https://www.mdpi.com/2079-9292/13/3/498)  
68. Good Machine Learning Practice for Medical Device Development: Guiding Principles \- FDA, accessed October 19, 2025, [https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles](https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles)  
69. \[2505.23709\] Skin Lesion Phenotyping via Nested Multi-modal Contrastive Learning \- arXiv, accessed October 19, 2025, [https://arxiv.org/abs/2505.23709](https://arxiv.org/abs/2505.23709)  
70. TIME: TabPFN-Integrated Multimodal Engine for Robust Tabular-Image Learning \- arXiv, accessed October 19, 2025, [https://arxiv.org/html/2506.00813v1](https://arxiv.org/html/2506.00813v1)