# Dehazer

Dehazer adalah aplikasi Android berbasis Flutter untuk mengurangi efek kabut
pada gambar. Aplikasi menyediakan pilihan gambar dari perangkat atau Google
Drive, mengirimkannya ke server pemrosesan yang dikonfigurasi, lalu menampilkan
hasil dehazing untuk ditinjau dan disimpan.

## Deskripsi umum

- Model yang digunakan adalah **Style Dehaze** dan dijalankan di server.
- Gambar masukan harus berupa gambar yang valid, berukuran maksimal 10 MB, dan
  memiliki sisi minimal 16 piksel.
- Gambar referensi opsional dapat disertakan untuk menampilkan metrik PSNR dan
  SSIM apabila dimensinya sesuai dengan hasil.
- Hasil dapat disimpan ke galeri perangkat dalam album **Dehazed** sebagai PNG.
- Aplikasi membutuhkan koneksi ke server pemrosesan. Alamat server dapat
  diperiksa atau diubah melalui menu aplikasi.

## Alur kerja

1. Hubungkan aplikasi ke server melalui menu **Server** dan gunakan **Tes
   koneksi** untuk memeriksa konektivitas.
2. Pilih sumber gambar: galeri perangkat atau Google Drive.
3. Secara opsional, tambahkan gambar referensi.
4. Jalankan proses dehazing. Aplikasi mengirim gambar masukan (dan referensi,
   jika dipilih) ke server yang menjalankan model **Style Dehaze**.
5. Tinjau gambar hasil, waktu pemrosesan, dan metrik yang tersedia. PSNR/SSIM
   hanya ditampilkan jika referensi yang cocok tersedia.
6. Simpan hasil PNG ke galeri perangkat bila diperlukan.

## Tools yang digunakan

- **Flutter** dan **Dart** untuk aplikasi lintas platform.
- **Android SDK** dan **Gradle** untuk membangun aplikasi Android.
- Paket Flutter:
  - `image_picker` untuk memilih gambar dari perangkat.
  - `http` untuk komunikasi dengan server pemrosesan.
  - `gal` untuk menyimpan hasil ke galeri.

## Build APK

Jalankan perintah berikut dari folder `dehazer`:

```shell
flutter build apk --release --split-per-abi
```

APK hasil build tersedia di:

```text
build/app/outputs/flutter-apk/
```

Build split menghasilkan APK untuk ABI yang didukung, seperti
`app-arm64-v8a-release.apk`, `app-armeabi-v7a-release.apk`, dan
`app-x86_64-release.apk`. Untuk instalasi biasa, pilih APK yang sesuai dengan
arsitektur perangkat Android.
