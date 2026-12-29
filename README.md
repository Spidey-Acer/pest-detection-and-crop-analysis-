# What can a leaf photo give away at its corners?

How well can a classifier identify the crop and condition with all but thin strips at the four corners covered? On 8,131 held-out PlantVillage photos, accuracy was **57.3% with 4.30% of each picture visible**, compared with **92.6%** for full photos.

![Accuracy by input alongside a leaf drawing showing the visible corner strips](figures/accuracy.png)

On each side of the resized photo, you can see only the first and last 24 pixels in a strip four pixels wide.

| Input or rule | Accuracy | Average F1 by class |
|---|---:|---:|
| Full photo | 92.6% | 0.882 |
| Corners | 57.3% | 0.413 |
| Average colour | 31.2% | 0.144 |
| Largest class | 10.2% | 0.005 |

The colour model uses the average amounts of red, green and blue in the full photo. F1 balances how often a predicted label is right with how many photos of that class the model finds. The average gives every class equal weight.

The corner strips beat both simple rules. They can show parts of the leaf, and lighting or the surface under the leaf may give clues. We cannot tell which clues the full model used.

The full model recognised just 2 of 24 healthy potato leaves. These are laboratory photos of individual leaves. Field performance is unknown. It is not advice for farmers.

## How it works

[Peter Kibet’s notebook](plant-leaf-diseases.ipynb) groups repeat views using the authors’ leaf list, file checksums and image similarity. Each of the six groups with more than one label stayed in a single split with its original labels. Only one copy per checksum counted. For 11,672 photos there was no leaf ID or match, so different views of one leaf may still cross splits.

A frozen MobileNetV2 supplies features to a linear classifier. CPU feature extraction took 15.31 minutes for both views together. The notebook reuses cached features when available. Validation photos determine each penalty. The test results were known when the penalty range was set, so this comparison is retrospective.

## Run locally

Use a fresh Python environment and follow [the data instructions](data/README.md). For offline execution, place the Keras ImageNet weights without the classification head at `weights/mobilenet_v2_128_no_top.h5`. Otherwise Keras will fetch them on first use.

```sh
python -m pip install -r requirements.txt
jupyter nbconvert --execute --to notebook --inplace --ExecutePreprocessor.timeout=-1 plant-leaf-diseases.ipynb
python -m pytest -q
```

## Data and credit

[PlantVillage colour photos and leaf list](https://github.com/spMohanty/PlantVillage-Dataset) by Hughes and Salathé and by Mohanty, Hughes and Salathé. The source states no licence for the photos. This project includes no photos. The MIT licence covers the code.
