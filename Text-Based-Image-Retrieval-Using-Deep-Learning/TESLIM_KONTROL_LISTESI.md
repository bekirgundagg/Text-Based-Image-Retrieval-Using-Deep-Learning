# Teslim öncesi kontrol listesi

Kod ve nihai deney sonuçları bu klasörde birleştirilmiştir. Rapor ve grup sunumu henüz hazırlanmadığından **tüm proje teslimi tamamlanmış değildir**.

## Yapılacaklar

- [ ] Grup kimliğini ve tüm üyelerin adlarını/öğrenci numaralarını rapor ve sunuma ekleyin.
- [ ] İngilizce raporu verilen LaTeX şablonunda hazırlayın: başlıklar ve kaynakça hariç en az 1000 kelime; Introduction, Methodology, Experiments and Findings, Discussion, Conclusion bölümleri.
- [ ] A/B/C yöntemlerini, eğitim ayarlarını, veri bölmelerini ve nihai sonuçları rapora aktarın. `results/unified_results.md` 22 satır; C'nin 10 nihai satırı `person_c/results/` altında.
- [ ] CUB dual-encoder için dört epoch'luk rescue çalışmasını kullanın; başarısız önceki çalışmayı nihai sonuç diye sunmayın. Flowers'ın rastgele bölme kullandığını ve C'nin görüntü başına bir altyazıyla ölçüldüğünü açıkça belirtin.
- [ ] Sonuçları yorumlayın: BLIP fine-tuning iyileştiriyor; ITM her veri setinde iyileştirmiyor. Farklı galerilerdeki A/B/C skorlarını doğrudan model üstünlüğü olarak karşılaştırmayın.
- [ ] Kaynakçayı tamamlayın; metni grup olarak doğrulayıp kendi anlatımınızla yazın. Belgede %30 üzeri benzerlik (AI üretim skoru dahil) değerlendirme dışı bırakılıyor.
- [ ] Grup sunumunu tamamlayın: İngilizce, en fazla 20 slayt, slayt başına en fazla 2 cümle; toplam 5 dakika. Her üye kendi çalışmasını anlatsın. `presentation/slides_part_c.md` yalnızca C taslağıdır, teslim edilecek grup PDF'i değildir.
- [ ] Raporu `[group_id_cmpe460_final].pdf`, sunumu `[group_id_cmpe460_project_presentation].pdf`, kodu `[group_id_cmpe460_project].zip` adıyla hazırlayın; köşeli parantezli örnekleri gerçek grup kimliğiyle değiştirin.
- [ ] Kod ZIP'ine yalnızca bu klasördeki kod ve gerekli küçük sonuç/belgeleri koyun. Datasets, checkpoint/model ağırlıkları, önbellekler ve `.git` klasörü eklenmesin. Drive'daki ağırlıkları silmeyin.
- [ ] Tek grup üyesi üç ayrı teslim alanına rapor/kod/sunum dosyalarını yüklesin; yüklenen dosyaları tekrar açıp kontrol etsin.

## Son doğrulama

Bu klasörün içinden:

```bash
python tools/validate_results.py
cd person_c
python -m unittest discover -s tests -p test_checkpoint_routing.py
```

C sonuçları, tablo tutarlılığı, Python/notebook sözdizimi ve model yönlendirme kontrolleri geçti. A/B dosyaları mevcut `demo1` iç klasörüyle aynı tutuldu; A/B eğitimleri yeniden çalıştırılmadı. Bekir, Colab demo testini tamamladığını bildirdi. Canlı demo proje belgesinde zorunlu değil.

Proje belgesindeki tarihler: teslim **6 Aralık 2026 12.00**, sunum **7–8 Aralık 2026 09.00**. Ders sistemindeki güncel duyuruyu da kontrol edin.
