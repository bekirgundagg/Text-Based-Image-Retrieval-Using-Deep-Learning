---
marp: true
theme: default
paginate: true
---

# Çapraz-Modal Görsel-Metin Erişimi
## İnce Taneli (Fine-Grained) Alan & Ortak Sunum

- **Kişi A:** Genel alan (Flickr8k, Flickr30k) — VSE++, CLIP ViT-B/32
- **Kişi B:** Uzaktan algılama (RSICD, RSITMD) — ResNet-50+DistilBERT, SigLIP
- **Kişi C (Bu Bölüm):** İnce taneli (CUB-200, Oxford-102 Flowers) — ConvNeXt+BERT, BLIP (ITC+ITM)

---

## Kişi C: Veri Setleri

1. **CUB-200-2011 (Reed Altyazıları)**
   - 200 kuş türü, 11.788 görsel
   - Görsel başına 10 ince taneli İngilizce betimleme (gaga, kanat, renk desenleri)
2. **Oxford-102 Flowers (Reed Altyazıları)**
   - 102 çiçek türü, 8.189 görsel
   - Görsel başına 10 ince taneli taç yaprak/renk/şekil betimlemesi

---

## Model 1: ConvNeXt + BERT Dual-Encoder

- **Görsel Kodlayıcı:** `convnext_small` (`timm`) -> Lineer + LayerNorm projeksiyon (512-d)
- **Metin Kodlayıcı:** `bert-base-uncased` (`[CLS]`) -> Lineer + LayerNorm projeksiyon (512-d)
- **Eğitim Hedefi:** Simetrik InfoNCE (Contrastive Loss) + öğrenilebilir sıcaklık ($\tau$)
- **Avantaj:** Hızlı çıkarım ($O(N + M)$ embedding araması)

---

## Model 2: BLIP (ITC + ITM Yeniden Sıralama)

1. **Aşama 1 — ITC (Image-Text Contrastive):**
   - Kosinüs benzerliği ile tüm korpus üzerinden hızlı ön-arama (Top-$K$ aday)
2. **Aşama 2 — ITM (Image-Text Matching):**
   - Cross-attention başlığı ile Top-$K$ adayın ince taneli yeniden sıralaması
- **Hipotez:** İnce taneli renk/parça ayrımlarında ITM yeniden sıralaması R@1 skorunu belirgin biçimde artırır.

---

## Birleşik Sonuç Tablosu

> Deneyler tamamlandığında `eval/results_aggregator.py` çıktısı (`results/unified_results.md`) buraya yerleştirilecektir.

| Kişi | Alan | Veri Seti | Model | I2T R@1 | I2T R@5 | T2I R@1 | T2I R@5 | Rsum |
|---|---|---|---|---|---|---|---|---|
| Kişi A | Genel alan | Flickr8k / 30k | VSE++ / CLIP | TBD | TBD | TBD | TBD | TBD |
| Kişi B | Uzaktan algılama | RSICD / RSITMD | Dual-Enc / SigLIP | TBD | TBD | TBD | TBD | TBD |
| Kişi C | İnce taneli | CUB-200 | ConvNeXt+BERT | TBD | TBD | TBD | TBD | TBD |
| Kişi C | İnce taneli | CUB-200 | BLIP (ITC+ITM) | TBD | TBD | TBD | TBD | TBD |
| Kişi C | İnce taneli | Oxford-102 | ConvNeXt+BERT | TBD | TBD | TBD | TBD | TBD |
| Kişi C | İnce taneli | Oxford-102 | BLIP (ITC+ITM) | TBD | TBD | TBD | TBD | TBD |

---

## İnteraktif Demo (Gradio)

- **Metinden Görsel Arama (T2I):** İnce taneli açıklama girilerek ITC vs ITC+ITM farkı canlı gösterilir.
- **Görselden Metin Arama (I2T):** Yüklenen kuş/çiçek görseli için en yakın betimlemeler sıralanır.
- Çalıştırma komutu: `python -m demo.app --data-root datasets --share`
