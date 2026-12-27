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
2. MobileNetV2: (diisi setelah model dibuat)

## Hasil dan Analisis
(diisi setelah training selesai)

## Demo Langsung
(diisi setelah deploy)
