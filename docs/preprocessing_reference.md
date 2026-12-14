# Preprocessing reference: what the model was given

BREST-AI is sensitive to how DICOM images are converted. This page states the properties of the images prepared for the published model and gives reference statistics, so that you can check your own conversion before scoring. All figures are aggregates; no patient data are included.

## Source images

The images prepared with the original converter came from Hologic (Lorad Selenia, Selenia Dimensions) and Siemens (Mammomat Inspiration, MAMMOMAT Revelation) systems. In a census of 771,360 Hologic and 92,587 Siemens images, every image had the following header values.

| Tag | Value |
|---|---|
| Presentation Intent Type | FOR PRESENTATION |
| Bits Stored | 12 (16 allocated) |
| Photometric Interpretation | MONOCHROME2 |
| VOI LUT Function | absent |
| Window Center / Width | one declared window |

These were the only two manufacturers among the censused images: no GE or Philips image was prepared with the original converter. The model has not been validated on those systems, and no preparation profile is provided for them.

## Rendering

Both profiles call `dcmj2pnm` without a windowing option, and this is deliberate. With DCMTK 3.6.7, no VOI window or VOI LUT is applied by default. We checked 24 original images: the output is the stored value scaled by the declared bit depth, not by the observed minimum and maximum. For 16-bit output (`+on2`) a 12-bit stored value is multiplied by 16, so 4,095 becomes 65,520; 8-bit output (`+on`) scales the same declared range to 0–255.

Two consequences follow for other data.

- An image whose Bits Stored differs from the true depth of its pixel values will be rendered darker or brighter than the model expects. Check Bits Stored against the observed maximum before conversion.
- Applying a VOI LUT or a window before conversion gives the model a contrast mapping it has not seen.

The DCMTK version used for the original conversion was not recorded; 3.6.7 is the version we use to reproduce it.

## Reference statistics of prepared images

The statistics below describe the final 2048 × 2048 16-bit PNGs, sampled as 300 images from 300 women per manufacturer. Pixels are divided by 65,535. An Otsu threshold is taken on the full histogram of each image, which separates breast from background without a mask. Each cell gives the median across images and, in brackets, the 5th to 95th percentile.

| Statistic | Hologic | Siemens |
|---|---|---|
| Otsu threshold | 0.194 (0.142–0.274) | 0.181 (0.169–0.205) |
| Fraction of pixels above threshold | 0.180 (0.082–0.329) | 0.284 (0.156–0.422) |
| 5% quantile above threshold | 0.206 (0.158–0.285) | 0.217 (0.196–0.244) |
| Median above threshold | 0.337 (0.253–0.485) | 0.348 (0.340–0.375) |
| 95% quantile above threshold | 0.674 (0.466–0.853) | 0.519 (0.419–0.633) |
| 99.9% quantile above threshold | 0.972 (0.860–0.999) | 0.690 (0.643–0.846) |
| Image maximum | 1.000 (0.983–1.000) | 0.870 (0.727–0.996) |
| Fraction of pixels equal to zero | 0.714 (0.008–0.843) | 0.667 (0.005–0.829) |

To compute the same statistics on your images:

```bash
python scripts/check_prepared_images.py /data/processed_png
```

If your values fall well outside these ranges, most often in the median above threshold or the image maximum, the conversion differs from the one the model was trained on, and scores should not be interpreted until the difference is understood. Agreement with these ranges is necessary for a faithful conversion; it does not by itself establish that the model performs as published in your population.
