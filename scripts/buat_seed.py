"""Membuat data/seed_train.csv. SEMUA contoh di sini buatan (sintetis), bukan caption asli."""
import csv
from pathlib import Path

DATA = {
"promosi_menu": """Lapar siang? Rice Bowl Chicken Pop Lada Hitam siap nemenin kamu
Toast Beef and Cheese, kejunya lumer di setiap gigitan
Chicken Pop Korek buat kamu pencinta pedas
Sarapan praktis pakai toast sosis keju dari Jo Toast
Nasi hangat plus chicken pop renyah, kenyang dan nikmat
Ngopi sore paling pas ditemani roti bakar hangat
Yuk mampir, cobain rice bowl favorit mahasiswa
Roti panggang garing di luar lembut di dalam, pesan sekarang
Menu andalan kami masih juara: chicken pop lada hitam
Perut keroncongan? Pesan toast gurih Jo Toast aja
Kopi susu dingin, teman nugas paling setia
Rice bowl porsi pas untuk makan malam kamu""",
"promo_diskon": """Diskon 20 persen semua toast khusus hari Sabtu
Beli 2 rice bowl gratis 1 es kopi
Promo akhir pekan, hemat sampai lima ribu rupiah
Potongan harga untuk mahasiswa yang menunjukkan KTM
Paket hemat toast plus kopi cuma sampai Minggu
Buy one get one coffee jam 2 sampai 4 sore
Flash sale chicken pop, buruan sebelum kehabisan
Gratis topping keju untuk pembelian hari ini
Cashback bayar pakai QRIS selama promo berlangsung
Tanggal gajian, ada harga spesial buat kamu
Voucher potongan untuk 50 pembeli pertama
Promo Jumat berkah, makan kenyang bayar lebih murah""",
"produk_baru": """Menu baru sudah hadir: rice bowl saus matah
Kenalin varian toast terbaru kami, coklat pisang
Baru launching hari ini, kopi gula aren
Segera hadir rasa baru yang bikin penasaran
Pertama kalinya di Jo Toast, topping mozzarella
New menu alert, chicken pop sambal bawang
Varian anyar sudah bisa dipesan mulai besok
Ada yang baru nih di daftar menu kami
Resmi dirilis, toast tiramisu edisi perdana
Tebak menu baru kami minggu ini
Rasa baru telah tiba, jadilah yang pertama mencoba
Kami menambah pilihan minuman baru di etalase""",
"proses_dapur": """Intip proses memanggang toast di dapur kami
Dari penggorengan ke mangkuk, chicken pop digoreng dadakan
Behind the scene meracik saus lada hitam
Suara renyah ayam saat diangkat dari minyak panas
Begini cara kami menyusun rice bowl pesananmu
Roti dioles mentega lalu dipanggang sampai keemasan
Persiapan dapur pagi hari sebelum toko buka
Plating pesanan satu per satu dengan teliti
Lihat barista kami menyeduh espresso
Adonan dan bumbu disiapkan segar setiap hari
Keju dilelehkan langsung di atas pemanggang
Proses masak dari nol sampai siap disajikan""",
"testimoni": """Kata kak Rina, chicken pop-nya bikin nagih
Review jujur pelanggan: porsinya banyak dan enak
Makasih ulasan bintang limanya, bikin kami semangat
Pelanggan setia kami bilang toastnya paling juara
Reaksi mahasiswa pertama kali coba rice bowl kami
Testimoni pembeli: harganya ramah, rasanya mantap
Katanya sudah tiga kali repeat order minggu ini
Dengar sendiri pendapat mereka setelah mencicipi
Kiriman foto dari pelanggan yang puas
Menurut Dimas, kopinya pas dan tidak kemanisan
Banyak yang bilang bakal balik lagi, terima kasih
Mukbang bareng pelanggan, ekspresinya gak bisa bohong""",
"edukasi_tips": """Tips menyimpan roti supaya tetap empuk
Tahukah kamu beda arabika dan robusta
Cara memanaskan ulang chicken pop agar tetap renyah
Kenapa sarapan penting sebelum kuliah pagi
Fakta menarik tentang lada hitam
Begini tips memilih menu kalau budget terbatas
Mengenal tingkat kematangan roti panggang
Jangan simpan kopi susu terlalu lama, ini alasannya
Trik makan rice bowl supaya bumbunya merata
Edukasi singkat: apa itu HPP dalam usaha kuliner
Panduan memadukan kopi dengan roti bakar
Sudah tahu cara mengatur jam makan saat ujian""",
"event_momen": """Selamat Hari Raya Idul Fitri dari keluarga Jo Toast
Dirgahayu Republik Indonesia, merdeka
Semangat ujian akhir semester untuk semua mahasiswa
Jo Toast ulang tahun pertama, terima kasih sudah bersama
Selamat tahun baru, semoga rezeki lancar
Besok toko libur karena cuti bersama
Merayakan wisuda bersama teman kampus
Marhaban ya Ramadan, jam buka kami berubah
Selamat Hari Sumpah Pemuda
Kami ikut bazar kampus akhir pekan ini
Nonton bareng timnas di Jo Toast malam ini
Selamat Hari Ibu untuk semua ibu hebat""",
}

out = Path(__file__).resolve().parents[1] / "data" / "seed_train.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["text", "label", "source"])
    for label, block in DATA.items():
        for line in block.splitlines():
            w.writerow([line.strip(), label, "seed_sintetis"])
print("ditulis", out)
