# Changelog

## 0.3.0

Aynı seed ile bile sonuçlar 0.2.0'dan farklıdır; karşılaştırma yapacaksanız eski verileri yeniden üretin.

Eklenenler

- Arazi: altı hazır tip ve `.asc` / yüzey modeli dosyası desteği (arayüz, sahne dosyası ve CLI).
- Tarama sırasında noktaların, sensörün ve tarama yelpazesinin canlı gösterimi.
- Yenilenen arayüz: sekmeli paneller, arazi galerisi, araç yönergeleri, Türkçe model adları, kaydedilmemiş değişiklik uyarısı.
- LAS: GPS zamanı, tarama açısı, uçuş hattı numarası ve `instance_id` ek boyutu.
- PolyForm Noncommercial 1.0.0 lisansı.

Düzeltmeler

- CSV yörüngesindeki roll/pitch/yaw artık tarama yönüne uygulanıyor.
- Ön ayar kullanıldığında nokta sayısı darbe hızından hesaplanıyor; uçuş hızı yoğunluğu etkiliyor.
- Konum hatası noktadan noktaya bağımsız değil, uçuş boyunca ilişkili (birinci derece Gauss-Markov).
- Bulunamayan model kutuyla değiştirilmiyor; eksik modelleri listeleyen bir hata veriliyor.
- Rapor ve JSON dosyalarına bilgisayardaki tam klasör yolları yazılmıyor.
- Nesneler fareyle sürüklenebiliyor; önceden kamera dönüyordu.
- 3B görünümde ışıklar siliniyor, modeller gölgesiz tek renk çiziliyordu.
- Işın izleme hızlandırıldı: hızlandırma yapısı tarama boyunca bir kez kuruluyor.

Uyumluluğu bozan değişiklikler

- `point_source_id` nesne kimliği değil uçuş hattı numarasıdır; nesne kimliği `instance_id` boyutundadır.
- `*.ground_truth.json` içindeki parça adları ve rapordaki dosyalar göreli addır.

## 0.2.0

- Kod `city_synth_lidar` paketi altında toplandı; `pip install -e .` çalışır hale geldi. İçe aktarma yolları değişti (`core.scene` → `city_synth_lidar.core.scene`). Sahne dosyası biçimi aynı.
- Arayüzsüz kullanım için komut satırı ve örnek sahne eklendi.
- `generate_lidar` isteğe bağlı `out_path` alıyor.
- Düzeltme: Embree kurulu değilken `max_returns=1` ile üretilen verilerde ışınlar görünen yüzey yerine arkasındaki bir yüzeyi seçebiliyordu. Bu ayarla üretilmiş eski çıktılar yeniden üretilmelidir.
- Düzeltme: çoğaltılan varlık dönüş ve ölçeğini kaybediyordu.
- Düzeltme: taşınmış yollar görünüm yenilendiğinde eski yerinde çiziliyordu.
- Düzeltme: varlık arama kutusundaki bozuk karakterler.
- Arayüzde kalan İngilizce etiketler Türkçeleştirildi.
- Kullanılmayan `pydantic` bağımlılığı kaldırıldı, `pytest` geliştirme ekine taşındı.
- README kodla eşleştirildi (CRS varsayılanı, model sınırları).

## 0.1.0

- Initial MVP: UI shell, asset tarama fallbackları, road aracı, scene save/load, undo/redo, LiDAR simülasyon ve LAS export, pytestler.
