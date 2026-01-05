# Digit Recognizer

这是一个 MLP 手写数字识别项目。后端使用 FastAPI 提供服务，前端是一个简单的 HTML 画板。

## 项目结构

- `api.py`: FastAPI 后端服务，提供 `/predict` 接口进行推理。
- `train_mnist.py`: 模型训练脚本。
- `mnist_mlp.npz`: 训练好的模型权重文件。
- `static/index.html`: 前端画板页面。

## 环境安装

本项目运行在 Python 3.10+ 环境下。

安装依赖：
   ```bash
   pip install -r requirements.txt
   ```

## 运行指南

### 1. 启动后端服务

在 `digit_recognizer` 目录下运行：

```bash
python api.py
```

服务默认运行在 `http://127.0.0.1:8000`。

### 2. 使用前端

直接在浏览器中打开 `static/index.html` 文件即可。

### 3. 重新训练模型

如果你想重新训练模型，可以运行：

```bash
python train_mnist.py
```

训练完成后会生成新的 `mnist_mlp.npz` 文件。

## 依赖说明

- **推理 (Inference)**: `numpy`, `fastapi`, `uvicorn`, `pydantic`, `pillow`
- **训练 (Training)**: `torch`, `torchvision` (仅用于下载和加载 MNIST 数据集)
