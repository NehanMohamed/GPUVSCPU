import time
from statistics import median
import os
import torch
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights

def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights).eval()
preprocess = weights.transforms()
categories = weights.meta["categories"]

@torch.inference_mode()
def run_once(device, batch):
    batch = batch.to(device)
    _sync(device)
    start = time.perf_counter()
    out = model(batch)
    _sync(device)
    end = time.perf_counter()
    return out, end - start

def warmup(device, batch, n=2):
    model.to(device)
    for _ in range(n):
        run_once(device, batch)

def timed_trials(device, batch, trials=5):
    times = []
    for _ in range(trials):
        _, t = run_once(device, batch)
        times.append(t)
    return median(times)

def main(image_path, warmups=2, trials=7):
    if not os.path.isfile(image_path):
        raise FileNotFoundError("Image not found")

    img = Image.open(image_path).convert("RGB")
    batch = preprocess(img).unsqueeze(0)

    print("Model: ResNet50")
    print("Image path:", image_path)

    cpu = torch.device("cpu")
    warmup(cpu, batch, n=warmups)
    cpu_logits, _ = run_once(cpu, batch)
    cpu_time = timed_trials(cpu, batch, trials=trials)

    probs = torch.nn.functional.softmax(cpu_logits, dim=1)
    top1_id = int(probs.argmax(dim=1).item())
    top1_label = categories[top1_id]
    confidence = float(probs[0, top1_id].item()) * 100.0

    print("Identified object:", top1_label, "with confidence =", format(confidence, ".3f") + "%")
    print("CPU time", format(cpu_time, ".6f"), "seconds")

    if torch.cuda.is_available():
        cuda = torch.device("cuda")
        warmup(cuda, batch, n=warmups)
        cuda_time = timed_trials(cuda, batch, trials=trials)
        print("CUDA time", format(cuda_time, ".6f"), "seconds")
        if cuda_time > 0:
            speedup = cpu_time / cuda_time
            print("CUDA was", format(speedup, ".2f") + "× faster than CPU")
    else:
        print("CUDA not available")

    if torch.backends.mps.is_available():
        mps = torch.device("mps")
        warmup(mps, batch, n=warmups)
        mps_time = timed_trials(mps, batch, trials=trials)
        print("MPS time", format(mps_time, ".6f"), "seconds")
        if mps_time > 0:
            mps_speedup = cpu_time / mps_time
            print("MPS was", format(mps_speedup, ".2f") + "× faster than CPU")
    else:
        print("MPS not available")

if __name__ == "__main__":
    # Change this path to point to your own image
    IMAGE = "/Users/nehanmohamed/Downloads/Bear.jpg"
    main(IMAGE, warmups=2, trials=7)
