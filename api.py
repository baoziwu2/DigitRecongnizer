import base64
import io
import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image, ImageOps

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PredictReq(BaseModel):
    image_base64: str  # data:image/png;base64,...

# MLP Inference
def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(z)
    return exp / np.sum(exp, axis=1, keepdims=True)

class MLPInfer:
    def __init__(self, npz_path="mnist_mlp.npz"):
        d = np.load(npz_path)
        self.W1 = d["W1"].astype(np.float32)
        self.b1 = d["b1"].astype(np.float32)
        self.W2 = d["W2"].astype(np.float32)
        self.b2 = d["b2"].astype(np.float32)

    def forward(self, x: np.ndarray) -> np.ndarray:
        # x: (N, 784)
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0, z1)
        z2 = a1 @ self.W2 + self.b2
        return z2

    def predict(self, x: np.ndarray):
        logits = self.forward(x)
        probs = softmax(logits)[0]
        pred = int(np.argmax(probs))
        return pred, probs

model = MLPInfer("mnist_mlp.npz")

def _composite_on_black(img: Image.Image) -> Image.Image:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        img = Image.alpha_composite(bg, img.convert("RGBA")).convert("RGB")
    return img

def _center_of_mass_shift(arr_28: np.ndarray) -> np.ndarray:
    # arr_28: float32, shape (28,28), range [0,1]
    total = float(arr_28.sum())
    if total <= 1e-8:
        return arr_28

    yy, xx = np.indices(arr_28.shape)
    cy = float((yy * arr_28).sum() / total)
    cx = float((xx * arr_28).sum() / total)

    # 目标中心（14,14）附近
    shift_y = int(np.round(14.0 - cy))
    shift_x = int(np.round(14.0 - cx))

    shifted = np.roll(arr_28, shift=(shift_y, shift_x), axis=(0, 1))

    # roll 会环绕，把环绕进来的边缘清零
    if shift_y > 0:
        shifted[:shift_y, :] = 0.0
    elif shift_y < 0:
        shifted[shift_y:, :] = 0.0
    if shift_x > 0:
        shifted[:, :shift_x] = 0.0
    elif shift_x < 0:
        shifted[:, shift_x:] = 0.0

    return shifted

def preprocess_canvas_png(pil_img: Image.Image) -> np.ndarray:
    pil_img = _composite_on_black(pil_img)
    img = ImageOps.grayscale(pil_img)  # "L"
    arr = np.array(img, dtype=np.uint8)
    thresh = 20  
    ys, xs = np.where(arr > thresh)

    if len(xs) == 0:
        x = np.zeros((1, 784), dtype=np.float32)
        x = (x - MNIST_MEAN) / MNIST_STD
        return x

    left, right = int(xs.min()), int(xs.max())
    top, bottom = int(ys.min()), int(ys.max())


    margin = 10
    left = max(left - margin, 0)
    top = max(top - margin, 0)
    right = min(right + margin, arr.shape[1] - 1)
    bottom = min(bottom + margin, arr.shape[0] - 1)

    img = img.crop((left, top, right + 1, bottom + 1))
    img.thumbnail((20, 20), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28), 0)
    px = (28 - img.size[0]) // 2
    py = (28 - img.size[1]) // 2
    canvas.paste(img, (px, py))
    img = canvas

    arr28 = np.array(img, dtype=np.float32) / 255.0
    arr28 = _center_of_mass_shift(arr28)

    x = arr28.reshape(1, 784).astype(np.float32)
    x = (x - MNIST_MEAN) / MNIST_STD
    return x

@app.post("/predict")
def predict(req: PredictReq):
    b64 = req.image_base64
    if "," in b64:
        b64 = b64.split(",", 1)[1]
    raw = base64.b64decode(b64)

    img = Image.open(io.BytesIO(raw))
    x = preprocess_canvas_png(img)

    pred, probs = model.predict(x)
    return {"pred": pred, "probs": [float(p) for p in probs]}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
