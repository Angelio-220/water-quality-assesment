# DESIGN.md: Arah Visual Water Quality Assessment System (v2)

Dokumen ini menetapkan arah visual, palet warna, tipografi, tata letak, dan alasan keputusan desain untuk **Water Quality Assessment System** bergaya *modern digital hydrology instrument*.

---

## 1. Identitas dan Karakter Produk

* **Identitas:** Instrumen web analisis kualitas air (*Digital Hydrology Lab*) yang jernih, modern, dan kredibel.
* **Kepribadian:** Analitis, langsung pada informasi, transparan terhadap keterbatasan statistik, dan nyaman dipakai masyarakat umum maupun saat presentasi akademik.
* **Suasana (Mood):** Kontras tegas antara *hero band* laut-dalam (`#0C2D3A`) dan ruang kerja terang berpermukaan mineral (`#F2F6F5`) dengan kartu putih bersih (`#FFFFFF`).

---

## 2. Three Dials (Skala Desain)

| Dial | Nilai | Penjelasan Penerapan |
| --- | --- | --- |
| **ENERGY** | **2 (Balanced)** | Terlihat seperti aplikasi riset/analitik modern (bukan template bawaan Streamlit yang datar), tetap tenang tanpa hiasan promosional. |
| **RHYTHM** | **2 (Balanced)** | Top bar horizontal tanpa sidebar sempit; Beranda memakai hero lebar + split asimetris (`1,22 : 1,0`); Penilaian memakai *split workspace* (form terkelompok di kiri, panel verdict + meter probabilitas + range bar langsung di kanan); Informasi Parameter memakai filter interaktif + grid kartu 2 kolom. |
| **MOTION** | **1 (Minimal)** | Transisi hover/border halus (`0,15s`) dan indikator `st.spinner` saat proses memuat/inferensi, tanpa animasi loop dekoratif. |

---

## 3. Palet Warna (Terverifikasi Kontras WCAG AA/AAA)

| Peran | Hex | Penggunaan | Rasio Kontras Terukur |
| --- | --- | --- | --- |
| Deep Marine Hero | `#0C2D3A` | Latar *hero band* Beranda dan monogram `WQA` | `13,62:1` (teks `#F4F9FA`) · `9,27:1` (subteks `#B7D4DC`) |
| Canvas Mineral | `#F2F6F5` | Latar ruang kerja utama | `14,73:1` (teks `#0F242C`) |
| Permukaan Kartu | `#FFFFFF` (border `#DCE6E4`) | Kartu form, panel metrik, meter probabilitas, kartu parameter | `16,04:1` (teks `#0F242C`) · `6,46:1` (teks sekunder `#4A626B`) |
| Hidro-Teal Utama | `#0E6B7E` | Tombol aksi utama, tab navigasi aktif, titik dalam rentang latih | `6,13:1` (teks `#FFFFFF` di atas `#0E6B7E`) |
| Status Layak (Kelas 1) | `#103D2B` di `#ECF7F2` (border `#1D6F4E`) | Kartu verdict dan bar probabilitas Kelas 1 | `11,11:1` |
| Status Tidak Layak (Kelas 0) | `#5C1B1B` di `#FDF1F1` (border `#A63434`) | Kartu verdict dan bar probabilitas Kelas 0 | `11,69:1` |
| Aksen Peringatan / Disclaimer | `#6B3410` di `#FDF5ED` (border `#C26D2D`) | Peringatan *out-of-distribution* dan kotak disclaimer | `9,10:1` |

---

## 4. Tipografi

* **Font Utama:** `Plus Jakarta Sans` (dengan fallback `sans-serif` sistem) untuk keterbacaan teks bahasa Indonesia yang modern dan tegas.
* **Font Numerik & Teknis:** `IBM Plex Mono` (`font-variant-numeric: tabular-nums`) pada nilai input, metrik, probabilitas, threshold, dan nama kolom dataset agar angka sejajar rapi secara vertikal.

---

## 5. Keputusan Desain Utama (Alasan Satu Baris - R-31)

* **Mengapa mengganti sidebar bawaan dengan Top Navigation Bar?** Menghilangkan kesan kaku template Streamlit lama dan memberi ruang penuh bagi *split workspace* di desktop maupun mobile.
* **Mengapa memakai hero gelap `#0C2D3A` di atas ruang kerja terang `#F2F6F5`?** Menciptakan titik fokus pembuka yang berwibawa sambil menjaga keterbacaan tabel dan formulir di latar terang.
* **Mengapa menyembunyikan tombol stepper `+/-` pada `number_input`?** Membebaskan ruang visual dari 18 tombol kecil yang berisik sehingga 9 kolom angka tampak seperti lembar laboratorium modern.
* **Mengapa 9 input dibagi menjadi 5 Parameter Sinyal Utama (`CORE5`) dan 4 Parameter Pendukung?** Mencerminkan temuan uji statistik notebook secara transparan dan memudahkan pengguna memindai form.
* **Mengapa Penilaian memakai layout 2 kolom (Form kiri, Hasil kanan)?** Pengguna langsung melihat kartu *verdict*, meter probabilitas berpenanda threshold `45%`, dan *range bar* tanpa harus menggulir jauh ke bawah.
* **Mengapa menambahkan filter `st.segmented_control` di Informasi Parameter?** Membantu pengguna fokus membedakan 5 fitur sinyal inti dari 4 parameter pendukung tanpa membanjiri layar.
* **Mengapa motif kontur lingkaran tipis pada hero?** Merujuk langsung pada riak air / kontur hidrologi pada opasitas rendah (`0,09`) sebagai identitas produk tanpa mengganggu keterbacaan teks.
