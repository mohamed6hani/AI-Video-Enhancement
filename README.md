# AI Video Enhancement

Makes a low-resolution video or picture 4 times wider and taller, using AI models that restore detail. A 426×240 video becomes 1704×960.

The project compares three AI models with ordinary resizing, to see which ones really help.

![A cat's face upscaled by each method, next to the original](images/comparison.png)

The first version was a notebook written in 2024. In December 2026 it was corrected, turned into a small command-line tool and measured again.

## Results

Three sharp pictures were shrunk to a quarter of their size, enlarged again by each method, and compared with the originals. Higher is better in both columns.

| Method | PSNR | SSIM |
|---|---|---|
| **EDSR** (default) | **28.15** | **0.849** |
| Ordinary resizing, then sharpening | 26.02 | 0.785 |
| Ordinary resizing (bicubic) | 25.79 | 0.775 |
| ESPCN | 25.60 | 0.764 |
| SwinIR | 23.44 | 0.712 |

- **EDSR** came closest to the originals.
- **ESPCN** did no better than ordinary resizing here.
- **SwinIR** looks the sharpest but scores lowest, because it invents fine detail that was not in the original. It is made for worn or compressed footage, which this test does not cover.

This is a small test: the middle 256×256 pixels of three sample pictures. Repeat it with `python compare.py --size 256`.

## Run it

You need Python 3.10, 3.11 or 3.12.

```bash
pip install -r requirements.txt
python enhance.py input.mp4 output.mp4
```

It works on pictures too, and you can choose the method:

```bash
python enhance.py photo.png bigger.png --method swinir
python enhance.py input.mp4 trial.mp4 --max-frames 20
```

The methods are `edsr`, `swinir`, `espcn`, `sharpen` and `bicubic`. Each AI model downloads by itself the first time you use it (SwinIR is 142 MB, the others are under 7 MB).

An NVIDIA graphics card makes EDSR and SwinIR much faster. On Windows, the command above installs the version of PyTorch without graphics card support; the [PyTorch site](https://pytorch.org/get-started/previous-versions/) has the other one.

Run the checks with `python -m unittest`. They need no downloads.

## Corrections to the 2024 version

- **Quality scores:** the enlarged frame was shrunk back and compared with the same small frame it was made from. That gave a high score (38.7) that did not show whether detail was restored. Methods are now compared with a sharp original they never saw.
- **SwinIR:** the model was built with 8 of its 9 layer groups and the mismatch was ignored, so it did not run as designed. Its output was also shrunk back to the original size.
- **ESPCN:** frames were 4 times larger, but the video file was set up for 3 times, and OpenCV drops frames of the wrong size.

## Limits

- Sound is not kept.
- Frames are enhanced one at a time, so fine detail may flicker.
- SwinIR is very slow. In 2024 it took about three hours for a 327-frame clip.
- Restored detail is a guess. Do not use it to identify a person or read a number plate.

## Files

| File | Contents |
|---|---|
| `enhance.py` | Enhances a video or picture |
| `compare.py` | Measures each method |
| `edsr_model.py` | The layout of the EDSR network |
| `test_enhance.py` | Quick checks |

## Credits

The AI models were designed and trained by others. This project runs and compares them.

- EDSR: [eugenesiow/edsr-base](https://huggingface.co/eugenesiow/edsr-base), Apache 2.0. Design by B. Lim et al., "Enhanced Deep Residual Networks for Single Image Super-Resolution," 2017.
- SwinIR: [JingyunLiang/SwinIR](https://github.com/JingyunLiang/SwinIR), Apache 2.0. J. Liang et al., "SwinIR: Image Restoration Using Swin Transformer," 2021.
- ESPCN: [fannymonori/TF-ESPCN](https://github.com/fannymonori/TF-ESPCN), Apache 2.0. Design by W. Shi et al., 2016.
- Sample pictures come with [scikit-image](https://scikit-image.org). The cat is "Chelsea" by Stefan van der Walt, CC0.
