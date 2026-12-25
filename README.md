# What breed is it?

**Try it: <https://abelbobygh.github.io/pet-breed-classifier/>**

Choose a photo of a cat or dog, and this page names its breed and shows which parts of the photo pointed to it. It knows 37 breeds. The model runs in your browser, so **your photo never leaves your device**.

It started as a college assignment that was right 79% of the time. This version is right **95%** of the time on the same test photos.

| On 3,669 photos it had never seen | First version | This version |
|---|---|---|
| Right breed | 78.6% | **94.7%** |
| Right breed in its top 3 | | 99.0% |
| Bombay cats recognised (88 photos) | 0 | **87** |
| Cat or dog right | | 99.9% |

## Run it yourself

It is a plain web page with no build step, but it needs a local server. From this folder:

```powershell
python -m http.server 8092 --directory web
```

Then open <http://localhost:8092>. The samples work at once. Your first own photo downloads the model (49 MB with the software that runs it), and later ones take about a quarter of a second on my laptop.

The `gh-pages` branch is a copy of `web`, and GitHub Pages hosts it. After committing a change to `web`, publish it with:

```powershell
git subtree push --prefix web origin gh-pages
```

## The cat it could never name

An overall score of 79% hid something: the first version got **every** Bombay cat wrong. I kept its network and trained only new last layers (`training/why_bombay_failed.py`):

| Last layer | Overall | Bombay found |
|---|---|---|
| The original | 79% | 0% |
| New, trained on all the photos | 90% | 94% |
| New, trained with the Bombay photos left out | 88% | 0% |

So the network could already see what makes a Bombay. The original behaves as if its last layer never learned from one. I can't prove why, because the original training run wasn't saved.

## How it works

- **Model:** ConvNeXt-Tiny, pretrained on ImageNet, with all of its layers trained further on 3,129 photos. 551 more were kept aside for making choices.
- **Evidence:** the last steps of this network are an average and one linear layer, so each breed's score can be divided *exactly* between 49 squares of the photo. A test checks that they add up. Choose another breed in the list to see what pointed to that one instead.
- **"Not sure":** below 64% confidence it doesn't name a breed. That limit was chosen on the 551 photos, not the test photos.
- **In the browser:** the model is stored with 8-bit numbers, which cuts it from 111 MB to 34 MB. On all the test photos it gives the same answer as the full model 99.8% of the time, and is right equally often.

## Is the evidence real?

| Check | Result |
|---|---|
| Strongest square is on the animal | 97.6% of photos |
| Share of the evidence that is on the animal, which fills 42% of the photo | 70% |
| Accuracy after hiding the 10 squares it calls most important | 75.5% |
| Accuracy after hiding 10 random squares | 93.4% |

Hiding the important squares hurts far more, so the map shows something the model really uses.

## When not to trust it

- **Bull breeds.** It recognises 65% of American Pit Bull Terriers and 75% of Staffordshire Bull Terriers, and mixes them up with each other. It can be 99% sure and wrong.
- **Other breeds and mixes.** It only knows 37 breeds.
- **Its confidence** is off by about 2 percentage points on average. When it does name a breed, it is right 96% of the time.
- **Photos with no pet.** It said "not sure" for 99.7% of 600 flower photos. I haven't tested other animals, which are likely to be harder.
- **The test photos** come from the same collection as the training photos, so photos from your phone may do worse. 19 test photos look nearly identical to a training photo. Without them, accuracy is 94.6%.

## Train it again

It needs Python 3.13 and about 1 GB for the photos, which download by themselves. Training took 13 minutes on a laptop with a 4 GB RTX 3050.

```powershell
uv venv --python 3.13
uv pip install -r requirements.txt
```

Run these in order:

```powershell
.venv\Scripts\python training/train.py
```
```powershell
.venv\Scripts\python training/evaluate.py
```
```powershell
.venv\Scripts\python training/export.py
```

| Then, if you like | What it does |
|---|---|
| `training/check_export.py` | Compares the browser model with the full one on every test photo |
| `training/not_a_pet.py` | Shows it 600 flower photos |
| `training/samples.py` | Prepares the page's sample photos again |
| `python -m pytest` | Runs the tests |

Every number here is in `results/`.

## Credits

- Photos: [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) by O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The copies in `web/samples/` and `web/preview.jpg` keep that licence.
- Sunflower: [Svetoslav Nikolov](https://www.flickr.com/photos/svenikolov/5923085671/), [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/).
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) (MIT) and [Bricolage Grotesque](https://github.com/ateliertriay/bricolage) (OFL).
