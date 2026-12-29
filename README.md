# LungScan AI

Klasifikasi penyakit paru dari citra X-Ray dada menggunakan CNN dan MobileNetV2.

## Deskripsi Proyek
Aplikasi web yang menerima foto X-Ray dada dan memprediksi salah satu dari 4 kelas: COVID-19, Lung Opacity, Viral Pneumonia, atau Normal. Dibuat untuk Ujian Akhir Pembelajaran Mesin, Universitas Muhammadiyah Malang. Aplikasi ini hanya untuk pembelajaran dan bukan alat diagnosis medis.

## Dataset
- Sumber: COVID-19 Radiography Database (Kaggle, Tawsifur Rahman)
- Link: https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database
- Total 21.165 gambar, 4 kelas: Normal (10.192), Lung Opacity (6.012), COVID (3.616), Viral Pneumonia (1.345)
- Pembagian data (stratified): train 14.815, validasi 3.175, test 3.175
- Data tidak seimbang, ditangani dengan class weight

## Langkah Instalasi
    git clone https://github.com/ebbyhatuina597-star/lungscan-ai.git
    cd lungscan-ai
    pip install -r requirements.txt
    streamlit run app.py

## Deskripsi Model
1. CNN buatan sendiri: 3 blok Conv2D + BatchNorm + MaxPooling, GlobalAveragePooling, Dropout 0,4, Dense softmax, dengan augmentasi rotasi dan zoom.
2. MobileNetV2 (transfer learning): bobot ImageNet dibekukan, ditambah GlobalAveragePooling, Dropout 0,3, dan Dense softmax.

Keduanya memakai input 128x128, optimizer Adam, 3 epoch, dan class weight.

## Hasil dan Analisis
Evaluasi pada 3.175 gambar data test:

| Model | Akurasi | Macro F1 | F1 COVID | F1 Lung Opacity | F1 Normal | F1 Viral Pneumonia |
|---|---|---|---|---|---|---|
| CNN buatan sendiri | 0,707 | 0,669 | 0,640 | 0,640 | 0,771 | 0,625 |
| MobileNetV2 | 0,846 | 0,827 | 0,803 | 0,843 | 0,873 | 0,788 |

![Perbandingan F1-score](perbandingan_f1.png)

![Confusion matrix](confusion_matrix.png)

Analisis:
- MobileNetV2 unggul di semua kelas karena memakai transfer learning (bobot ImageNet), sedangkan CNN dilatih dari nol hanya 3 epoch.
- Pada MobileNetV2, Viral Pneumonia punya recall 0,995 tetapi presisi 0,653, efek class weight yang besar pada kelas langka.
- Pada CNN, Viral Pneumonia presisinya tinggi (0,949) tetapi recall rendah (0,465).
- Keterbatasan: hanya 3 epoch, gambar 128x128, dilatih di CPU.

## Demo Langsung
https://lungscan-ai-petvx7d9lf2gdvwqsve7ts.streamlit.app
