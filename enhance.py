"""Upscale a video or picture to 4x its size.

Examples:
    python enhance.py input.mp4 output.mp4
    python enhance.py photo.png bigger.png --method swinir
"""

import argparse
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np
from tqdm import tqdm

SCALE = 4
MODELS = Path(__file__).resolve().parent / "models"
ESPCN_URL = "https://github.com/fannymonori/TF-ESPCN/raw/master/export/ESPCN_x4.pb"
EDSR_URL = "https://huggingface.co/eugenesiow/edsr-base/resolve/main/pytorch_model_4x.pt"
SWINIR_URL = (
    "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
    "003_realSR_BSRGAN_DFOWMFC_s64w8_SwinIR-L_x4_GAN.pth"
)
PICTURES = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def fetch(url):
    """Download a model once and return its path."""
    path = MODELS / url.rsplit("/", 1)[-1]
    if not path.exists():
        MODELS.mkdir(exist_ok=True)
        part = path.with_suffix(".part")
        with urlopen(url) as response, open(part, "wb") as file:
            size = int(response.headers.get("Content-Length", 0))
            with tqdm(total=size, unit="B", unit_scale=True, desc=path.name) as bar:
                while chunk := response.read(1 << 20):
                    file.write(chunk)
                    bar.update(len(chunk))
        part.replace(path)
    return path


def bicubic():
    """Ordinary resizing, with no AI. The other methods should beat this."""
    def run(frame):
        return cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    return run


def sharpen():
    """Ordinary resizing followed by light sharpening, with no AI."""
    resize = bicubic()

    def run(frame):
        large = resize(frame)
        return cv2.addWeighted(large, 1.5, cv2.GaussianBlur(large, (0, 0), 2), -0.5, 0)
    return run


def espcn():
    """ESPCN: a tiny, fast network."""
    network = cv2.dnn_superres.DnnSuperResImpl_create()
    network.readModel(str(fetch(ESPCN_URL)))
    network.setModel("espcn", SCALE)
    return network.upsample


def _torch_method(model, device, multiple=1):
    """Wrap a PyTorch model that takes and returns RGB values from 0 to 1."""
    import torch

    def run(frame):
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
        # Some models need a size that divides evenly, so pad and crop back.
        padding = (0, -width % multiple, 0, -height % multiple)
        image = torch.nn.functional.pad(image, padding, mode="reflect")
        with torch.inference_mode():
            large = model(image)[0, :, : height * SCALE, : width * SCALE]
        rgb = (large.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return run


def _device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def edsr():
    """EDSR: a medium network that aims to stay close to the original."""
    from edsr_model import load_edsr

    device = _device()
    return _torch_method(load_edsr(fetch(EDSR_URL)).to(device), device)


def swinir():
    """SwinIR: a very large network for worn or compressed footage. Slow."""
    from spandrel import ModelLoader

    device = _device()
    # Spandrel reads the model's exact layout from the file. Loading fails if
    # any part does not match, instead of leaving random values behind.
    model = ModelLoader(device=device).load_from_file(str(fetch(SWINIR_URL)))
    return _torch_method(model.model.eval(), device, multiple=8)


METHODS = {f.__name__: f for f in (bicubic, sharpen, espcn, edsr, swinir)}


def enhance_picture(source, target, method):
    frame = cv2.imread(str(source))
    if frame is None:
        raise ValueError(f"Could not open {source}")
    if not cv2.imwrite(str(target), method(frame)):
        raise ValueError(f"Could not write {target}")


def enhance_video(source, target, method, max_frames=None):
    """Upscale every frame and return how many were written. Sound is not kept."""
    video = cv2.VideoCapture(str(source))
    if not video.isOpened():
        raise ValueError(f"Could not open {source}")
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    speed = video.get(cv2.CAP_PROP_FPS) or 25
    writer, written = None, 0
    try:
        with tqdm(total=min(total, max_frames or total), unit="frame") as bar:
            while max_frames is None or written < max_frames:
                found, frame = video.read()
                if not found:
                    break
                large = method(frame)
                if writer is None:
                    # Take the size from the real output. OpenCV silently drops
                    # frames that do not match the size it was opened with.
                    height, width = large.shape[:2]
                    codec = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(target), codec, speed, (width, height))
                    if not writer.isOpened():
                        raise ValueError(f"Could not write {target}")
                writer.write(large)
                written += 1
                bar.update()
    finally:
        video.release()
        if writer is not None:
            writer.release()
    if not written:
        raise ValueError(f"No frames found in {source}")
    return written


def main():
    parser = argparse.ArgumentParser(description="Upscale a video or picture to 4x its size.")
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--method", choices=METHODS, default="edsr")
    parser.add_argument("--max-frames", type=int, help="stop early, to try a method out")
    options = parser.parse_args()

    if options.source.resolve() == options.target.resolve():
        parser.error("the output must not overwrite the input")
    if options.max_frames is not None and options.max_frames < 1:
        parser.error("--max-frames must be at least 1")
    # Check the files before downloading a model.
    if not options.source.is_file():
        parser.error(f"there is no file called {options.source}")
    if not options.target.parent.is_dir():
        parser.error(f"there is no folder called {options.target.parent}")
    is_picture = options.source.suffix.lower() in PICTURES
    if is_picture != (options.target.suffix.lower() in PICTURES):
        parser.error("a picture must be saved as a picture, and a video as a video")
    method = METHODS[options.method]()
    try:
        if is_picture:
            enhance_picture(options.source, options.target, method)
        else:
            enhance_video(options.source, options.target, method, options.max_frames)
    except ValueError as error:
        parser.error(str(error))
    print(f"Saved {options.target}")


if __name__ == "__main__":
    main()
