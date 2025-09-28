import time
from pathlib import Path
import torch
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights

def _sync(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

weights = ResNet50_Weights.DEFAULT
model = resnet50(weights=weights).eval()
preprocess = weights.transforms()
categories = weights.meta["categories"]

@torch.inference_mode()
def run_once(device: torch.device, batch: torch.Tensor):
    batch = batch.to(device, non_blocking=True)
    _sync(device)
    start = time.perf_counter()
    out = model(batch)
    _sync(device)
    end = time.perf_counter()
    return out, end - start

def warmup(device: torch.device, batch: torch.Tensor, n: int = 2):
    model.to(device)
    for _ in range(n):
        _ = run_once(device, batch)

def main(image_path: str, warmups: int = 5):
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError("Image not found")

    img = Image.open(p).convert("RGB")
    batch = preprocess(img).unsqueeze(0)

    cpu = torch.device("cpu")
    warmup(cpu, batch, n=warmups)
    cpu_logits, cpu_time = run_once(cpu, batch)

    probs = torch.nn.functional.softmax(cpu_logits, dim=1)
    top1_id = int(probs.argmax(dim=1).item()) 
    top1_label = categories[top1_id]
    top1_prob = float(probs[0, top1_id].item())
    confidence = top1_prob * 100.0  

    print("Model: ResNet50")
    print("Image path:", p)
    print("Identified object:", top1_label, "with confidence =", round(confidence, 3), "%")
    print("CPU time:", cpu_time, "seconds")

    if torch.cuda.is_available():
        cuda = torch.device("cuda")
        warmup(cuda, batch, n=warmups)
        _, cuda_time = run_once(cuda, batch)
        print("CUDA time:", cuda_time, "seconds")
        if cuda_time > 0:
            print("CUDA was", round(cpu_time / cuda_time, 2), "x faster than CPU")
        else:
            print("CUDA measured 0 seconds; re-run for stable timing")
    else:
        print("CUDA not available")

    if torch.backends.mps.is_available():
        mps = torch.device("mps")
        warmup(mps, batch, n=warmups)
        _, mps_time = run_once(mps, batch)
        print("MPS time:", mps_time, "seconds")
        if mps_time > 0:
            print("MPS was", round(cpu_time / mps_time, 2), "x faster than CPU")
        else:
            print("MPS measured 0 seconds; re-run for stable timing")
    else:
        print("MPS not available")

if __name__ == "__main__":
    IMAGE = "/Users/nehanmohamed/Downloads/Bear.jpg"
    main(IMAGE, warmups=2)
