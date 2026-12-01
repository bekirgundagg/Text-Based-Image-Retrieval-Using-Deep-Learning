# Kişi C: İnce Taneli (Fine-Grained) Görsel-Metin Erişimi

Bu klasör, **Çapraz-Modal Görsel-Metin Erişimi** projesinin **Kişi C (İnce taneli)** bölümüne ait tüm kodları, deney sonuçlarını, birleşik sonuç tablosunu, Gradio demosunu ve sunum slaytlarını içerir.

## Dizin Yapısı

- `data/` — `cub200.py`, `flowers102.py`, `base.py` (CUB-200-2011 ve Oxford-102 Flowers + Scott Reed altyazıları için veri hazırlama ve loader'lar)
- `models/` — `dual_encoder.py` (ConvNeXt + BERT Dual-Encoder) ve `blip_retrieval.py` (BLIP ITC + ITM yeniden sıralama)
- `eval/` — `metrics.py` (I2T & T2I `R@1, R@5, R@10, MedR, MeanR`) ve `results_aggregator.py` (birleşik CSV / Markdown / LaTeX tablo üreteci)
- `scripts/` — Eğitim, değerlendirme ve Colab yardımcı betikleri
- `results/` — Kişi C deney sonuçları (`*.json`) ve birleşik sonuç tabloları (`unified_results.{csv,md,tex}`)
- `demo/` — Gradio tabanlı interaktif arama arayüzü (`app.py`)
- `presentation/` — Sunum slaytları (`slides.md`)
- `tests/` — Birim testleri (`test_metrics.py`)

## Sonuçlar (Kişi C)

| Veri Seti | Model | I2T R@1 | I2T R@5 | I2T R@10 | T2I R@1 | T2I R@5 | T2I R@10 | Rsum |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **CUB-200** | ConvNeXt + BERT Dual-Encoder | 2.99 | 10.86 | 17.57 | 2.99 | 10.03 | 16.85 | 61.27 |
| **CUB-200** | BLIP (ITC-only) | 2.30 | 11.40 | 19.40 | 2.60 | 10.10 | 16.10 | 61.90 |
| **CUB-200** | BLIP (ITC + ITM@16) | **4.40** | **14.30** | **20.90** | **3.50** | **14.20** | **20.60** | **77.90** |
| **Oxford-102** | ConvNeXt + BERT Dual-Encoder | **9.45** | **29.80** | **43.81** | **9.45** | **28.50** | **43.81** | **164.82** |
| **Oxford-102** | BLIP (ITC-only) | 3.30 | 11.00 | 17.60 | 2.10 | 8.10 | 14.40 | 56.50 |
| **Oxford-102** | BLIP (ITC + ITM@16) | 4.50 | 13.30 | 19.30 | 3.80 | 12.80 | 16.90 | 70.60 |

## Hızlı Kullanım

```bash
# Birleşik sonuç tablosunu güncellemek için:
python -m eval.results_aggregator --results-dir results

# Gradio demosunu başlatmak için:
python -m demo.app --data-root datasets --share
```
