# City Synth LiDAR

Sentetik şehir sahnesi kurup üzerinde LiDAR taraması simüle eden Python uygulaması. Binaları, ağaçları ve yolları düz veya engebeli bir arazi üzerine 3B editörde yerleştirir; sanal bir sensörden ışın izleme (ray casting) ile sınıflandırılmış LAS 1.4 nokta bulutu ve nokta düzeyinde ground truth üretir.

*English: a PySide6/PyVista desktop app and CLI that builds synthetic city scenes and ray-casts them into labelled LAS 1.4 point clouds with per-point ground truth.*

![Örnek sahneden üretilen nokta bulutu](docs/demo_pointcloud.png)

![Tarama sürerken uygulama arayüzü](docs/ui.png)

## Özellikler

- Varlık yerleştirme, taşıma, döndürme, ölçekleme, yol çizimi, katmanlar ve geri al/yinele
- Arazi: altı hazır tip (düz, dalgalı, tepelik, dağlık, vadi, teraslı) veya kendi arazi modeliniz; binalar ve yollar yüzeye oturur
- Canlı tarama: noktalar üretildikçe 3B görünümde, sınıf renginde ve sensörün konumuyla birlikte görünür
- Sensör ön ayarları: DJI L1/L2/L3, RIEGL miniVUX-1UAV ve VUX-120, genel bir havadan haritalama profili
- Izgara uçuş hatları, tek hat veya CSV'den okunan yörünge
- Çoklu dönüş, menzil gürültüsü, uçuş boyunca yavaş değişen konum hatası, ışın sapması, dropout ve yoğunluk (intensity) modeli
- Nokta başına sınıf, nesne kimliği (instance) ve yüzey normali; nesne başına AABB/OBB
- Sabit seed ile tekrarlanabilir çıktı
- Arayüzsüz komut satırı kullanımı

## Kurulum

Python 3.10 veya üzeri gerekir. Uygulama `data/` klasörünü depodan okuduğu için düzenlenebilir (`-e`) kurulum kullanın.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

İsteğe bağlı ekler:

| Ek | Komut | Etkisi |
|---|---|---|
| Embree | `python -m pip install -e ".[raytrace]"` | Işın izlemeyi hızlandırır; büyük sahnelerde önerilir |
| CUDA | `python -m pip install -e ".[cuda12]"` veya `".[cuda11]"` | Yalnızca gürültü ve intensity adımlarını GPU'da çalıştırır |
| Geliştirme | `python -m pip install -e ".[dev]"` | pytest ve ruff |

## Kullanım

### Masaüstü uygulaması

```powershell
python app.py
```

1. **Varlıklar** sekmesinden bir model seçin, **Yerleştir** (P) ile sahneye tıklayarak ekleyin. Hızlı başlangıç için *Dosya > Örnek Şehri Aç*.
2. **Arazi** sekmesinden bir arazi tipi seçin veya **Dosyadan Arazi Seç…** ile kendi modelinizi açın.
3. **Yol Çiz** (R) ile noktaları tıklayın, **Yolu Oluştur**'a basın. Esc etkin aracı bırakır.
4. İsterseniz **Alan Seç** ile tarama alanını iki köşeden sınırlayın.
5. **LiDAR** sekmesinden sensörü ve uçuşu ayarlayıp simülasyonu başlatın (F5). Çıktılar `data/exports/` altına yazılır.

Tarama sırasında sahne düzenlemeye kapanır, kamera serbest kalır. Görünümde noktaların bir örneklemi çizilir; LAS dosyasına hepsi yazılır. **Noktalar** düğmesi son taramayı gizler veya gösterir.

*Görünüm > Python Konsolu* panelindeki `sim` nesnesiyle sahne betikle de kurulabilir:

```python
with sim.batch("ağaç sırası"):
    for i in range(10):
        sim.add_tree(x=i * 5, y=0)
```

### Komut satırı

```powershell
python -m city_synth_lidar.cli examples/demo_city.json -o demo.las --density 20
```

`--preset DJI_L2` sensör parametrelerini ön ayardan alır; `--density` verilmezse yoğunluk darbe hızı, uçuş yüksekliği, hız ve FOV'dan hesaplanır ve yüzlerce nokta/m² olabilir. Tüm seçenekler için `--help`.

Örnek sahne `python examples/make_demo_scene.py --blocks 4 --seed 7` ile yeniden üretilir.

### Arazi

```powershell
python -m city_synth_lidar.cli examples/demo_city.json -o tepe.las --density 20 --terrain hills
python -m city_synth_lidar.cli examples/demo_city.json -o arazi.las --density 20 --terrain-file arazi.asc
```

| Biçim | Beklenen içerik |
|---|---|
| `.asc` | ESRI ASCII yükseklik gridi |
| `.obj`, `.ply`, `.stl`, `.off`, `.glb` | Yüzey modeli; birim metre, Z yukarı. Seçilen hücre boyutunda gride örneklenir |

- Model varsayılan olarak ortası X=Y=0, en alçak noktası Z=0 olacak biçimde ötelenir. Öteleme rapora yazılır; arayüzde *Sahne merkezine taşı* ile kapatılır.
- `data/assets/terrain/` altına konan dosyalar Arazi sekmesinde kendiliğinden listelenir.
- Varlıkların Z değeri arazi üstündeki yüksekliktir. Bina, tabanının altındaki en alçak zemine oturur. Arazi modelinin dışında kalan varlık varsa tarama hata verip durur.

### CSV yörüngesi

`X, Y, Z` zorunludur. `Timestamp` (saniye), `Roll`, `Pitch`, `Yaw` (radyan) isteğe bağlıdır. Dönüş sırası Rz(yaw)·Ry(pitch)·Rx(roll), gövde eksenleri ileri-sol-yukarıdır; yaw = 0 doğuya (+X) bakar. `Yaw` sütunu yoksa hareket yönü kullanılır.

## Çıktılar

`demo.las` için:

| Dosya | İçerik |
|---|---|
| `demo.las` | LAS 1.4, nokta formatı 6 |
| `demo.gt_chunk*.npy` | Yapısal NumPy dizileri: xyz, intensity, sınıf, instance, normal, dönüş numaraları |
| `demo.ground_truth.json` | Parça listesi ve dtype |
| `demo.instances.json`, `demo.bboxes.json` | Nesne listesi ve sınır kutuları |
| `demo.trajectory.csv` | Sensör yörüngesi (açılar radyan) |
| `demo.export_report.json` | Parametreler, nokta sayısı, sınıf dağılımı, arazi ve yoğunluk bilgisi |

Sınıf kodları: 2 zemin, 5 bitki, 6 bina, 11 yol. LAS alanları:

| Alan | Anlamı |
|---|---|
| `instance_id` (ek boyut, uint32) | Nesne kimliği; 0 zemindir |
| `point_source_id` | Uçuş hattı numarası |
| `gps_time` | Uçuş başından itibaren saniye veya CSV zaman damgası. Bir haftaya sığmayan damgalar ilk poza göre yazılır, fark raporda `gps_time_offset` olur |
| `scan_angle` | Tarama açısı; uçuş yönünün solu negatiftir |

JSON dosyalarına tam klasör yolları değil yalnızca dosya adları yazılır.

## Koordinat sistemi

Sahne koordinatları yerel ve metriktir. Yeni sahnelerde LAS başlığına varsayılan olarak **EPSG:32635** yazılır, ancak koordinatlara dönüşüm veya öteleme uygulanmaz. Orijin çevresinde kurulan bir sahne bu nedenle gerçek konumunda görünmez. Yalnızca yerel koordinat istiyorsanız CLI'da `--local-crs`, sahne dosyasında `"crs": {"epsg": null}` kullanın. Örnek sahne CRS içermez.

## Modelin sınırları

Sonuçlar gerçek sensör verisiyle karşılaştırılıp doğrulanmamıştır. Yorumlarken şunları göz önünde bulundurun:

- Işının yerdeki ayak izi modellenmez. Bu yüzden gerçek veride bina kenarlarında görülen çoklu dönüşler oluşmaz; çoklu dönüş yalnızca geçirgen nesnelerde (bitki) üretilir.
- Arazi 2.5B bir yükseklik yüzeyidir: sarp duvar, çıkıntı ve mağara içermez. GeoTIFF okunmaz; önce `.asc` biçimine dönüştürün.
- Konum hatası yalnızca yataydır. 60 saniyelik korelasyon süresi bir varsayımdır, belirli bir GNSS/IMU sisteminden türetilmemiştir.
- Sensör ön ayarları üretici değerlerini kullanır, ancak hepsi aynı doğrusal yelpaze tarama desenini paylaşır.
- Uçuş yüksekliği sahnenin en yüksek noktasına eklenir. Yüksek yapılı veya engebeli sahnelerde alçak zemindeki tarama genişliği artar, yoğunluk düşer. `--density` kullanılırsa geçiş başına yoğunluk en az 1 nokta/m²'dir.
- CSV yörüngesinin satırları arasında ara değer hesaplanmaz; seyrek satırlar tarama hatları arasında boşluk bırakır.
- Çoklu dönüş, geçirgenlik ve enerji eşiğine dayalı basit bir yaklaşımdır; dalga formu simülasyonu değildir. Birbirine 5 cm'den yakın dönüşler birleştirilir; zemine oturan kapalı bir ağaç modelinin tabanı bu yüzden altındaki zemini örter.
- Ground truth koordinatları `float32` tutulur; büyük (ör. UTM) koordinatlarda duyarlılık kaybolur.

## Kendi modellerinizi ekleme

OBJ, GLB/GLTF, STL, PLY veya OFF dosyalarını `data/assets/buildings/` ya da `data/assets/trees/` altına koyun. Birim metre, Z ekseni yukarı olmalıdır. Paylaşmadan önce modellerin lisansını kontrol edin.

Sahne dosyasında bir varlığın `metadata` alanına `reflectivity` ve `transmittance` (0–1) ekleyerek malzeme değerlerini değiştirebilirsiniz.

## Geliştirme

```powershell
python -m pytest
python -m ruff check .
```

```text
city_synth_lidar/
  core/      sahne modeli, varlıklar, yollar, komutlar
  lidar/     ışın izleme, gürültü, simülatör, LAS ve ground truth yazımı
  sensors/   sensör ön ayarları
  ui/        Qt/PyVista arayüzü
  cli.py     komut satırı
data/assets/ örnek bina modelleri
examples/    örnek sahne ve üreticisi
tests/       pytest testleri
```

## Lisans

[PolyForm Noncommercial License 1.0.0](LICENSE.md). Kaynak kodu görülebilir, ticari olmayan amaçlarla kullanılabilir, değiştirilebilir ve paylaşılabilir. **Ticari kullanım yasaktır;** ayrı izin için hak sahibiyle iletişime geçin ([NOTICE.md](NOTICE.md)). Bu, OSI tanımına göre açık kaynak lisansı değildir.
