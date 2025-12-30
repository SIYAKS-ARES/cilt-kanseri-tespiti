```
1️⃣ GENEL VERİ BİLGİLERİ
--------------------------------------------------------------------------------
Toplam Kayıt Sayısı: 81,722
Toplam Kolon Sayısı: 29
Veri Seti Boyutu: 90.37 GB

Kolonlar ve Veri Tipleri:
isic_id                     object
attribution                 object
copyright_license           object
acquisition_day            float64
age_approx                 float64
anatom_site_general         object
benign_malignant            object
clin_size_long_diam_mm     float64
concomitant_biopsy          object
dermoscopic_type            object
diagnosis                   object
diagnosis_confirm_type      object
family_hx_mm                object
fitzpatrick_skin_type       object
image_type                  object
lesion_id                   object
mel_class                   object
mel_mitotic_index           object
mel_thick_mm               float64
mel_type                    object
mel_ulcer                   object
melanocytic                 object
nevus_type                  object
patient_id                  object
personal_hx_mm              object
pixels_x                     int64
pixels_y                     int64
sex                         object
age_group                 category
dtype: object


📈 Sayısal Değişkenler İçin Özet İstatistikler:
       acquisition_day    age_approx  clin_size_long_diam_mm  mel_thick_mm  \
count     23493.000000  79702.000000              4003.00000    739.000000   
mean        438.165709     47.849489                 6.65271      0.463464   
std         548.889441     19.865311                 4.70387      1.199795   
min           0.000000      0.000000                 0.80000      0.000000   
25%          12.000000     35.000000                 4.00000      0.000000   
50%         264.000000     50.000000                 5.70000      0.190000   
75%         575.000000     65.000000                 8.00000      0.445000   
max        6477.000000     85.000000               100.00000     24.000000   

           pixels_x      pixels_y  
count  81722.000000  81722.000000  
mean    2803.371503   1956.325763  
std     2049.545926   1335.347260  
min       85.000000     85.000000  
25%     1024.000000   1024.000000  
50%     2240.000000   1936.000000  
75%     4288.000000   3024.000000  
max     7360.000000   6688.000000  
```




<pre><br class="Apple-interchange-newline"/>
2️⃣ EKSİK DEĞER ANALİZİ
--------------------------------------------------------------------------------
                 Kolon  Eksik_Sayısı  Eksik_Yüzdesi
     mel_mitotic_index         81667          99.93
              mel_type         81514          99.75
             mel_ulcer         81505          99.73
          mel_thick_mm         80983          99.10
             mel_class         80645          98.68
            nevus_type         80353          98.32
 fitzpatrick_skin_type         78037          95.49
clin_size_long_diam_mm         77719          95.10
          family_hx_mm         67859          83.04
        personal_hx_mm         67350          82.41
      dermoscopic_type         59797          73.17
       acquisition_day         58229          71.25
            patient_id         40594          49.67
           melanocytic         29311          35.87
             diagnosis         27896          34.14
             lesion_id         17756          21.73
   anatom_site_general         16979          20.78
      benign_malignant          8134           9.95
diagnosis_confirm_type          3404           4.17
            age_approx          2020           2.47
                   sex          1909           2.34
    concomitant_biopsy           106           0.13
            image_type             1           0.00
</pre>




<pre><br class="Apple-interchange-newline"/>
3️⃣ TANISAL ANALİZ
--------------------------------------------------------------------------------
🔬 Benign/Malignant Dağılımı:
  benign: 64,047 (87.03%)
  malignant: 9,239 (12.56%)
  indeterminate: 150 (0.20%)
  indeterminate/malignant: 85 (0.12%)
  indeterminate/benign: 67 (0.09%)

🩺 Tanı (Diagnosis) Dağılımı:
  nevus: 32,697 (40.01%)
  melanoma: 7,349 (8.99%)
  basal cell carcinoma: 4,921 (6.02%)
  seborrheic keratosis: 1,926 (2.36%)
  squamous cell carcinoma: 1,372 (1.68%)
  actinic keratosis: 1,367 (1.67%)
  pigmented benign keratosis: 1,339 (1.64%)
  solar lentigo: 562 (0.69%)
  dermatofibroma: 420 (0.51%)
  vascular lesion: 348 (0.43%)
  lichenoid keratosis: 312 (0.38%)
  acrochordon: 301 (0.37%)
  lentigo NOS: 241 (0.29%)
  atypical melanocytic proliferation: 143 (0.17%)
  AIMP: 121 (0.15%)

✓ Tanı Onay Tipi:
  histopathology: 30,424 (37.23%)
  serial imaging showing no change: 25,700 (31.45%)
  single image expert consensus: 21,348 (26.12%)
  confocal microscopy with consensus dermoscopy: 846 (1.04%)
</pre>



<pre><br class="Apple-interchange-newline"/>
4️⃣ DEMOGRAFİK ANALİZ
--------------------------------------------------------------------------------
👤 Yaş İstatistikleri:
  Ortalama Yaş: 47.8
  Medyan Yaş: 50.0
  Min Yaş: 0
  Max Yaş: 85
  Standart Sapma: 19.9

📍 Anatomik Bölge Dağılımı:
  lower extremity: 16,173 (19.79%)
  anterior torso: 13,999 (17.13%)
  posterior torso: 13,639 (16.69%)
  upper extremity: 10,053 (12.30%)
  head/neck: 8,800 (10.77%)
  lateral torso: 1,036 (1.27%)
  palms/soles: 845 (1.03%)
  oral/genital: 198 (0.24%)

🎨 Fitzpatrick Cilt Tipi Dağılımı:
  Tip I: 315 (8.55%)
  Tip II: 2,748 (74.57%)
  Tip III: 545 (14.79%)
  Tip IV: 77 (2.09%)
</pre>



<pre><br class="Apple-interchange-newline"/>
5️⃣ GÖRÜNTÜ ÖZELLİKLERİ
--------------------------------------------------------------------------------
📷 Görüntü Tipi:
  dermoscopic: 81,155 (99.31%)
  clinical: overview: 432 (0.53%)
  clinical: close-up: 98 (0.12%)
  TBP tile: overview: 36 (0.04%)

🔬 Dermoskopik Tip:
  contact non-polarized: 13,486 (16.50%)
  contact polarized: 7,364 (9.01%)
  non-contact polarized: 1,075 (1.32%)

📏 Lezyon Boyutu (mm):
  Ortalama: 6.65 mm
  Medyan: 5.70 mm
  Min: 0.80 mm
  Max: 100.00 mm
</pre>



<pre><br class="Apple-interchange-newline"/>
6️⃣ İLİŞKİ ANALİZLERİ
--------------------------------------------------------------------------------
👴 Yaş ve Benign/Malignant İlişkisi:
                              mean   50%        std
benign_malignant                               
benign                   43.522818  45.0  18.749482
indeterminate            58.333333  60.0  14.765126
indeterminate/benign     61.417910  65.0  14.296799
indeterminate/malignant  61.764706  65.0  17.588313
malignant                62.890336  65.0  15.511500

🏥 Veri Kaynakları:
  Anonymous: 19,640 (24.03%)
  ViDIR Group, Department of Dermatology, Medical University of Vienna: 16,094 (19.69%)
  Memorial Sloan Kettering Cancer Center: 13,147 (16.09%)
  Hospital Clínic de Barcelona: 12,413 (15.19%)
  The University of Queensland Diamantina Institute, The University of Queensland, Dermatology Research Centre: 8,449 (10.34%)
  Department of Dermatology, Hospital Clínic de Barcelona: 7,311 (8.95%)
  Sydney Melanoma Diagnostic Center at Royal Prince Alfred Hospital, Pascale Guitera: 1,884 (2.31%)
  Hospital Italiano de Buenos Aires: 1,635 (2.00%)
  "Repeated dermoscopic images of melanocytic lesions" by University Hospital Basel / CC-BY-NC: 585 (0.72%)
  Department of Dermatology, Medical University of Vienna: 328 (0.40%)
</pre>





<pre><br class="Apple-interchange-newline"/>
8️⃣ ÇAPRAZ ANALIZ TABLOLARI
--------------------------------------------------------------------------------

📊 En Sık 10 Tanı x Benign/Malignant:
benign_malignant            benign  indeterminate  indeterminate/benign  \
diagnosis                                                             
actinic keratosis              478              3                     0   
basal cell carcinoma           320              0                     0   
dermatofibroma                 136              0                     0   
melanoma                         0              0                     0   
nevus                        32670             15                    12   
pigmented benign keratosis       1              0                     0   
seborrheic keratosis           984              0                     0   
solar lentigo                  353              0                     0   
squamous cell carcinoma         52              0                     0   
vascular lesion                 57              0                     0   

benign_malignant            indeterminate/malignant  malignant  
diagnosis                                                   
actinic keratosis                                 0          0  
basal cell carcinoma                              0       1165  
dermatofibroma                                    0          0  
melanoma                                         22       7320  
nevus                                             0          0  
pigmented benign keratosis                        0          0  
seborrheic keratosis                              0         13  
solar lentigo                                     0          0  
squamous cell carcinoma                           0        653  
vascular lesion                                   0          0  


📊 Anatomik Bölge x Yaş Grubu (Top 5 Bölge):
age_group            0-20  21-40  41-60  61-80  80+
anatom_site_general                            
anterior torso        401   4173   5625   3230  444
head/neck             217   1289   2802   3591  851
lower extremity       505   4349   7036   3677  484
posterior torso       411   4130   5778   2979  240
upper extremity       302   2621   4042   2635  368
</pre>




<pre><br class="Apple-interchange-newline"/>
9️⃣ ÖZET VE BULGULAR
--------------------------------------------------------------------------------
✓ Veri seti başarıyla yüklendi ve analiz edildi
✓ Toplam 81,722 görüntü metadata'sı işlendi
✓ Vakaların %78.4'i benign karakterde
✓ En sık görülen tanı: nevus
✓ Ortalama hasta yaşı: 47.8

💡 ANALİZ ÖNERİLERİ:
  • Makine öğrenmesi modelleri için dengesiz veri seti problemi dikkate alınmalı
  • Eksik değerler için uygun imputation yöntemleri kullanılmalı
  • Görüntü augmentation teknikleri az temsil edilen sınıflar için önerilir
  • Cross-validation stratejisi benign/malignant dağılımını korumalı

================================================================================
📊 ANALİZ TAMAMLANDI!
================================================================================</pre>




|     | isic_id      | attribution                            | copyright_license | acquisition_day | age_approx | anatom_site_general | benign_malignant | clin_size_long_diam_mm | concomitant_biopsy | dermoscopic_type      | ... | mel_type | mel_ulcer | melanocytic | nevus_type | patient_id | personal_hx_mm | pixels_x | pixels_y | sex    | age_group |
| --- | ------------ | -------------------------------------- | ----------------- | --------------- | ---------- | ------------------- | ---------------- | ---------------------- | ------------------ | --------------------- | --- | -------- | --------- | ----------- | ---------- | ---------- | -------------- | -------- | -------- | ------ | --------- |
| 0   | ISIC_7559201 | Memorial Sloan Kettering Cancer Center | CC-BY             | 2497.0          | 55.0       | anterior torso      | benign           | 6.6                    | NaN                | contact non-polarized | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | True           | 3264     | 2448     | female | 41-60     |
| 22  | ISIC_5921373 | Memorial Sloan Kettering Cancer Center | CC-BY             | 1464.0          | 50.0       | anterior torso      | benign           | NaN                    | NaN                | NaN                   | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | NaN            | 3264     | 2448     | female | 41-60     |
| 24  | ISIC_3855124 | Memorial Sloan Kettering Cancer Center | CC-BY             | 1464.0          | 50.0       | anterior torso      | benign           | NaN                    | NaN                | contact non-polarized | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | NaN            | 3264     | 2448     | female | 41-60     |
| 25  | ISIC_2407661 | Memorial Sloan Kettering Cancer Center | CC-BY             | 1688.0          | 55.0       | anterior torso      | benign           | NaN                    | NaN                | contact non-polarized | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | NaN            | 3264     | 2448     | female | 41-60     |
| 26  | ISIC_6957959 | Memorial Sloan Kettering Cancer Center | CC-BY             | 2287.0          | 55.0       | anterior torso      | benign           | NaN                    | NaN                | contact non-polarized | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | NaN            | 3264     | 2448     | female | 41-60     |
| 35  | ISIC_6779786 | Memorial Sloan Kettering Cancer Center | CC-BY             | 2287.0          | 55.0       | anterior torso      | benign           | NaN                    | NaN                | NaN                   | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | NaN            | 3264     | 2448     | female | 41-60     |
| 52  | ISIC_1136887 | Memorial Sloan Kettering Cancer Center | CC-BY             | 1688.0          | 55.0       | anterior torso      | benign           | NaN                    | NaN                | non-contact polarized | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | NaN            | 3264     | 2448     | female | 41-60     |
| 73  | ISIC_5574004 | Memorial Sloan Kettering Cancer Center | CC-BY             | 2497.0          | 55.0       | anterior torso      | benign           | 6.6                    | NaN                | NaN                   | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | True           | 3264     | 2448     | female | 41-60     |
| 81  | ISIC_3747716 | Memorial Sloan Kettering Cancer Center | CC-BY             | 1688.0          | 55.0       | anterior torso      | benign           | NaN                    | NaN                | NaN                   | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | NaN            | 3264     | 2448     | female | 41-60     |
| 86  | ISIC_2719795 | Memorial Sloan Kettering Cancer Center | CC-BY             | 2287.0          | 55.0       | anterior torso      | benign           | NaN                    | NaN                | contact polarized     | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | NaN            | 3264     | 2448     | female | 41-60     |
| 87  | ISIC_0705204 | Memorial Sloan Kettering Cancer Center | CC-BY             | 1464.0          | 50.0       | anterior torso      | benign           | NaN                    | NaN                | non-contact polarized | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | NaN            | 3264     | 2448     | female | 41-60     |
| 98  | ISIC_8413742 | Memorial Sloan Kettering Cancer Center | CC-BY             | 2287.0          | 55.0       | anterior torso      | benign           | NaN                    | NaN                | non-contact polarized | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | NaN            | 3264     | 2448     | female | 41-60     |
| 102 | ISIC_3831079 | Memorial Sloan Kettering Cancer Center | CC-BY             | 2497.0          | 55.0       | anterior torso      | benign           | 6.6                    | NaN                | non-contact polarized | ... | NaN      | NaN       | True        | NaN        | IP_1238256 | True           | 3264     | 2448     | female | 41-60     |

13 rows × 29 columns
