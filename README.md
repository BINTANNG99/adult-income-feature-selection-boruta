# Feature Selection for Adult Income Classification Using Boruta and XGBoost

## Overview
Project ini membahas **seleksi fitur** untuk klasifikasi tingkat pendapatan tahunan seseorang pada **Adult Income Dataset** dari **UCI Machine Learning Repository**.

Target klasifikasi:
- `<=50K`
- `>50K`

Model utama yang dievaluasi adalah **XGBoost**, sedangkan metode seleksi fitur yang digunakan adalah **Boruta** berbasis **Random Forest**.

Fokus project ini mencari model dengan skor tertinggi dan menjawab pertanyaan yang lebih penting, yakni:

> Apakah seluruh fitur hasil preprocessing benar-benar dibutuhkan untuk mempertahankan performa klasifikasi?

---

## Why This Project Exists
Project ini lahir sebagai kelanjutan dari project klasifikasi Adult Income sebelumnya.

Pada project sebelumnya, model XGBoost sudah mampu memberikan performa yang baik. Namun muncul pertanyaan lanjutan:
- apakah semua fitur memang relevan?
- apakah model masih tetap kuat jika hanya menggunakan fitur yang benar-benar penting?
- apakah seleksi fitur bisa membuat model lebih ringkas tanpa penurunan performa yang besar?

Pertanyaan itulah yang menjadi alasan dibuatnya project ini.

Jadi ide project ini bukanlah menambahkan metode baru atau memaksa Boruta terlihat lebih baik, melainkan:
- menguji apakah **feature selection** memberi manfaat nyata
- membandingkan **full feature space** vs **Boruta-selected feature space**
- melihat trade-off antara **kompleksitas model** dan **kualitas prediksi**

---

## Problem Statement
Adult Income Dataset memiliki fitur numerik dan kategorikal. Setelah preprocessing menggunakan imputasi dan one-hot encoding, ruang fitur bertambah dari fitur asli menjadi jauh lebih banyak.

Masalah yang ingin diuji dalam project ini adalah:
1. apakah semua fitur hasil transformasi benar-benar penting?
2. apakah ada fitur yang bisa dibuang tanpa merusak performa model?
3. apakah model yang lebih ringkas bisa tetap kompetitif dibanding model dengan seluruh fitur?

Dengan kata lain, project ini mencoba menjawab persoalan klasik dalam machine learning:
> lebih banyak fitur belum tentu lebih efisien, tetapi terlalu sedikit fitur juga bisa menurunkan performa.

---

## Thinking Process Behind the Methodology
Saya tidak langsung memutuskan memakai Boruta begitu saja. Saya mempertimbangkan beberapa hal:

### 1. XGBoost sudah kuat sebagai baseline
Karena model XGBoost pada project sebelumnya sudah cukup kuat, maka pendekatan yang paling masuk akal adalah **bukan mengganti model**, tetapi **menguji relevansi fitur** terhadap model tersebut.

### 2. Feature importance biasa belum cukup
XGBoost memang punya feature importance, tetapi feature importance biasa hanya menunjukkan tingkat kontribusi relatif. Itu belum tentu cukup untuk menjawab:
- fitur mana yang benar-benar relevan
- fitur mana yang hanya tampak penting secara relatif

Boruta dipilih karena:
- membandingkan fitur asli dengan **shadow features**
- memberi keputusan yang lebih tegas:
  - confirmed
  - tentative
  - rejected

### 3. Boruta klasik lebih stabil dengan Random Forest
Boruta paling umum dan paling stabil digunakan dengan **Random Forest**. Karena itu, Boruta dipakai sebagai **alat seleksi fitur**, sedangkan model evaluasi akhir tetap **XGBoost**.

Keputusan metodologisnya menjadi:
- **Boruta + Random Forest** untuk seleksi fitur
- **XGBoost** untuk evaluasi performa model akhir

### 4. Evaluasi harus fair
Agar perbandingan adil:
- baseline model dilatih pada seluruh fitur hasil preprocessing
- model kedua dilatih hanya pada fitur hasil seleksi Boruta
- keduanya dievaluasi pada validation dan external test yang sama

---

## Dataset
Dataset yang digunakan adalah **Adult Income Dataset** dari UCI Machine Learning Repository.

```text
https://archive-beta.ics.uci.edu/dataset/2/adult
```

### Dataset Summary
- **Instances:** 48,842
- **Original Features:** 14
- **Task:** Binary Classification
- **Feature Types:** Numerical and Categorical
- **Target:** Income (`<=50K` atau `>50K`)

### Files Used
```text
data/raw/adult.data
data/raw/adult.test
data/raw/adult.names
```

---

## Development Environment
Project ini dikembangkan menggunakan:

```text
Visual Studio Code
Anaconda
base environment (Python 3.13.9)
```

---

## Project Structure
```text
adult-income-feature-selection-boruta/
│
├── data/
│   └── raw/
│       ├── adult.data
│       ├── adult.test
│       └── adult.names
│
├── notebooks/
│   └── feature_selection_boruta.ipynb
│
├── models/
│   ├── xgb_full_features_bundle.joblib
│   ├── xgb_boruta_selected_bundle.joblib
│   └── best_model_bundle.joblib
│
├── results/
│   ├── age_distribution_by_income.png
│   ├── best_model_selection.json
│   ├── boruta_confirmed_features.csv
│   ├── boruta_feature_rankings.csv
│   ├── boruta_rejected_features.csv
│   ├── boruta_tentative_features.csv
│   ├── class_distribution_test.png
│   ├── class_distribution_train.png
│   ├── cm_test_xgb_boruta_selected.png
│   ├── cm_test_xgb_full_features.png
│   ├── cm_validation_xgb_boruta_selected.png
│   ├── cm_validation_xgb_full_features.png
│   ├── f1_comparison_test.png
│   ├── f1_comparison_validation.png
│   ├── feature_space_summary.csv
│   ├── feature_space_summary.json
│   ├── final_selected_features.csv
│   ├── gender_vs_income.png
│   ├── metrics_comparison.csv
│   ├── metrics_report.json
│   ├── metrics_report.txt
│   ├── missing_values_percentage.png
│   ├── pr_curve_comparison_test.png
│   ├── pr_curve_comparison_validation.png
│   ├── project_summary.json
│   ├── roc_auc_comparison_test.png
│   ├── roc_auc_comparison_validation.png
│   ├── roc_curve_comparison_test.png
│   ├── roc_curve_comparison_validation.png
│   ├── sample_inference_results.csv
│   ├── selected_feature_origin_counts.csv
│   ├── selected_feature_origin_counts.png
│   ├── xgb_boruta_selected_importance.csv
│   ├── xgb_boruta_selected_importance.png
│   ├── xgb_full_features_importance.csv
│   └── xgb_full_features_importance.png
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## Methodology

## 1. Data Loading and Cleaning
- membaca `adult.data` dan `adult.test`
- membersihkan target label agar train dan test konsisten
- memisahkan fitur dan target

## 2. Data Splitting
- `adult.data` dibagi menjadi **train** dan **validation**
- `adult.test` dipakai sebagai **external test set**
- split dilakukan secara **stratified**

## 3. Preprocessing
Karena dataset mengandung fitur numerik dan kategorikal, preprocessing dilakukan dengan:

### Numerical Features
- median imputation
- standard scaling

### Categorical Features
- most frequent imputation
- one-hot encoding

Setelah preprocessing, ruang fitur bertambah menjadi:

```text
105 transformed features
```

## 4. Baseline Model
Model baseline utama:
- **XGBoost Full Features**

Model ini dilatih menggunakan seluruh fitur hasil preprocessing.

## 5. Boruta Feature Selection
Boruta dijalankan pada:
- **training set saja**
- setelah preprocessing
- menggunakan **Random Forest** sebagai estimator Boruta

Boruta kemudian membagi fitur menjadi:
- confirmed
- tentative
- rejected

## 6. Selected-Feature Model
Setelah fitur terpilih diperoleh:
- hanya fitur confirmed yang dipakai
- model XGBoost kedua dilatih pada subset fitur tersebut

Model ini dinamai:
- **XGBoost Boruta Selected Features**

## 7. Comparative Evaluation
Kedua model dibandingkan pada:
- validation set
- external test set

Metrik yang dipakai:
- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- PR-AUC
- Specificity

---

## Feature Selection Result

### Feature Space Summary
- **Total transformed features:** 105
- **Confirmed Boruta features:** 26
- **Rejected Boruta features:** 79
- **Tentative features:** 0
- **Feature reduction:** 75.24%

Artinya, Boruta berhasil mengurangi ruang fitur secara sangat signifikan.

### Examples of Selected Features
Beberapa fitur yang dikonfirmasi Boruta antara lain:
- `age`
- `education-num`
- `capital-gain`
- `capital-loss`
- `hours-per-week`
- `education_Bachelors`
- `education_Doctorate`
- `marital-status_Married-civ-spouse`
- `occupation_Exec-managerial`
- `relationship_Husband`
- `sex_Female`
- `sex_Male`

Fitur-fitur ini secara intuitif juga masuk akal untuk tugas prediksi income.

---

## Results

## Validation Set
| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost Full Features | 0.8333 | 0.8482 | 0.6063 | 0.8769 | 0.7169 | 0.9310 | 0.8365 | 0.8194 |
| XGBoost Boruta Selected Features | 0.8285 | 0.8470 | 0.5973 | 0.8827 | 0.7125 | 0.9282 | 0.8313 | 0.8113 |

## External Test Set
| Model | Accuracy | Balanced Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Specificity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost Full Features | 0.8318 | 0.8423 | 0.6003 | 0.8622 | 0.7078 | 0.9265 | 0.8223 | 0.8224 |
| XGBoost Boruta Selected Features | 0.8257 | 0.8400 | 0.5891 | 0.8671 | 0.7016 | 0.9248 | 0.8196 | 0.8129 |

### Best Model
Model terbaik yang dipilih berdasarkan:
- validation ROC-AUC
- lalu F1-score
- lalu feature count lebih kecil

Hasilnya:

```text
Best model selected: XGBoost Full Features
```

---

## Interpretation of the Results

### What worked well
Boruta berhasil:
- mengurangi fitur dari **105 menjadi 26**
- mempertahankan performa model pada level yang masih cukup dekat
- menghasilkan subset fitur yang logis dan mudah dipahami

### What did not happen
Boruta **tidak berhasil mengungguli** model full-features.

Secara konsisten:
- ROC-AUC sedikit lebih rendah
- F1-score sedikit lebih rendah
- PR-AUC sedikit lebih rendah

Jadi hasil akhir project ini bukan:
> Boruta meningkatkan performa

melainkan:
> Boruta berhasil mereduksi fitur secara drastis, tetapi model dengan seluruh fitur tetap memberikan performa terbaik.

---

## Positive Impact
Kelebihan dari pendekatan Boruta pada project ini:

1. **Feature space menjadi jauh lebih kecil**  
   Reduksi fitur lebih dari 75% adalah hasil yang signifikan.

2. **Model menjadi lebih ringkas**  
   Ini berguna jika fokusmu adalah penyederhanaan feature space.

3. **Interpretasi fitur lebih kuat**  
   Fitur-fitur yang lolos Boruta memberi gambaran lebih jelas tentang faktor pendapatan.

4. **Eksperimen metodologis lebih matang**  
   Project ini menunjukkan proses seleksi fitur yang lebih serius daripada sekadar melihat feature importance.

---

## Negative Impact
Kekurangan dan trade-off dari hasil project ini:

1. **Performa tetap sedikit turun**  
   Walaupun kecil, model Boruta-selected tetap kalah dari full-features model.

2. **Seleksi dilakukan pada encoded feature space**  
   Jadi hasil Boruta berada di level dummy features, bukan fitur mentah original secara langsung.

3. **Boruta tidak otomatis memberi model terbaik**  
   Untuk dataset ini, full-features XGBoost tetap unggul.

4. **Tambahan kompleksitas eksperimen**  
   Seleksi fitur menambah proses dan waktu komputasi, tetapi tidak menghasilkan peningkatan performa.

---

## Strengths
- metodologi jelas
- tidak ada leakage pada tahap Boruta
- perbandingan full vs selected dilakukan fair
- hasil konsisten pada validation dan external test
- reduksi fitur besar dengan penurunan performa kecil

## Limitations
- Boruta memakai Random Forest, sedangkan model akhir memakai XGBoost
- seleksi fitur dilakukan pada ruang hasil one-hot encoding
- hyperparameter tuning ulang setelah seleksi fitur belum dilakukan
- dataset asli hanya memiliki 14 fitur mentah, sehingga manfaat feature selection lebih banyak terjadi pada level encoded features

---

## Conclusion
Kesimpulan paling jujur dari project ini adalah:

> **Boruta berhasil melakukan reduksi fitur secara besar pada Adult Income Dataset, tetapi XGBoost dengan seluruh fitur tetap memberikan performa terbaik.**

Dengan demikian:
- jika prioritas utama adalah **skor terbaik**, gunakan **XGBoost Full Features**
- jika prioritas utama adalah **reduksi fitur dan model yang lebih ringkas**, maka **Boruta-selected features** masih layak dipertimbangkan

---

## Saved Models
Model yang disimpan:

```text
models/xgb_full_features_bundle.joblib
models/xgb_boruta_selected_bundle.joblib
models/best_model_bundle.joblib
```

---

## How to Run

### 1. Clone repository
```bash
git clone https://github.com/BINTANNG99/adult-income-feature-selection-boruta.git
cd adult-income-feature-selection-boruta
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Pastikan dataset tersedia pada folder berikut
```text
data/raw/adult.data
data/raw/adult.test
data/raw/adult.names
```

### 4. Buka notebook
```text
notebooks/feature_selection_boruta.ipynb
```

### 5. Jalankan seluruh cell secara berurutan
Notebook akan menjalankan:
- data loading
- data cleaning
- preprocessing
- full-features baseline training
- Boruta feature selection
- selected-feature model training
- metrics comparison
- feature importance analysis
- model saving
- report saving

---

## Requirements
Library utama yang digunakan:
- pandas
- numpy
- scikit-learn
- xgboost
- boruta
- matplotlib
- seaborn
- joblib
- notebook
- ipykernel

---

## Author
```text
Bintang Hutagalung
```