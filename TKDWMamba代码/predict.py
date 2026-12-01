import os
import shutil
import torch
import argparse
import numpy as np
import imageio.v2 as imageio
from models.get_model import get_model
from train import test
from utils.dataset import load_mat_hsi
from utils.utils import Draw

def parse_args():
    parser = argparse.ArgumentParser(description="HSI classification inference only")

    parser.add_argument("--model", type=str, default="tkdwmaba")
    parser.add_argument("--dataset_name", type=str, default="pu")
    parser.add_argument("--dataset_dir", type=str, default="./data")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--patch_size", type=int, default=9)
    parser.add_argument("--use_pca", type=bool, default=True)
    parser.add_argument("--pca_num", type=int, default=28)
    
    # 权重路径：可以直接指向一个 .pth 文件
    parser.add_argument("--weights", type=str, default="./checkpoints/tkdwmaba/pu/0/model_best.pth")
    parser.add_argument("--outputs", type=str, default="./results_predict")

    return parser.parse_args()

def percentile_stretch(channel, low=2, high=98):
    ch = channel.astype(np.float32)
    vmin = np.percentile(ch, low)
    vmax = np.percentile(ch, high)
    if vmax - vmin < 1e-12:
        return np.zeros_like(ch, dtype=np.uint8)
    ch = np.clip((ch - vmin) / (vmax - vmin), 0, 1)
    return (ch * 255).astype(np.uint8)

def make_rgb_image(image_ori, rgb_bands):
    h, w, c = image_ori.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for i, b in enumerate(rgb_bands):
        b = min(max(0, int(b)), c - 1)
        rgb[:, :, i] = percentile_stretch(image_ori[:, :, b])
    return rgb

def build_palette(num_classes):
    palette_arr = np.array([
        [255, 0, 0], [0, 0, 255], [255, 255, 0], [0, 255, 0], [255, 0, 255],
        [0, 255, 255], [128, 0, 128], [128, 0, 0], [0, 0, 128], [0, 128, 0],
        [255, 165, 0], [192, 0, 255], [255, 128, 0], [0, 128, 128], [128, 128, 0],
        [220, 255, 175], [0, 185, 50], [80, 180, 255], [224, 224, 224],
        [225, 190, 225], [150, 150, 105], [245, 135, 105]
    ], dtype=np.uint8)
    palette = {0: (0, 0, 0)}
    for i in range(num_classes):
        palette[i + 1] = tuple(palette_arr[i].tolist())
    return palette

def color_results(arr2d, palette):
    arr_3d = np.zeros((arr2d.shape[0], arr2d.shape[1], 3), dtype=np.uint8)
    for c, color in palette.items():
        mask = (arr2d == c)
        arr_3d[mask] = color
    return arr_3d

if __name__ == "__main__":
    opts = parse_args()
    device = torch.device(f"cuda:{opts.device}" if torch.cuda.is_available() else "cpu")
    
    # 1. 加载数据
    image_ori, image, gt, labels, _, _, rgb_bands = load_mat_hsi(
        opts.dataset_name, opts.dataset_dir, opts.pca_num, opts.model, opts.use_pca
    )
    num_classes = len(labels)
    outfile = os.path.join(opts.outputs, opts.dataset_name, opts.model)
    os.makedirs(outfile, exist_ok=True)

    # 2. 加载模型
    model = get_model(opts.model, opts.dataset_name, opts.patch_size).to(device)
    if not os.path.exists(opts.weights):
        raise FileNotFoundError(f"Weight file not found: {opts.weights}")
    
    model.load_state_dict(torch.load(opts.weights, map_location=device))
    model.eval()

    # 3. 图像预测 (推理)
    print(f"Start predicting using model: {opts.model} ...")
    probabilities = test(
        model, os.path.dirname(opts.weights), image, opts.patch_size, num_classes, device=device
    )
    prediction = np.argmax(probabilities, axis=-1)

    # 4. 生成 4 张图
    palette = build_palette(num_classes)

    # (1) rgb.png
    rgb_img = make_rgb_image(image_ori, rgb_bands)
    imageio.imwrite(os.path.join(outfile, "rgb.png"), rgb_img)

    # (2) gt_pseudocolor.png
    # 将标签映射到 1..K, 背景为0
    gt_labels = np.where(gt >= 0, gt + 1, 0).astype(np.uint8) if np.min(gt) < 0 else gt.astype(np.uint8)
    gt_pseudo = color_results(gt_labels, palette)
    imageio.imwrite(os.path.join(outfile, "gt_pseudocolor.png"), gt_pseudo)

    # (3) pred_pseudocolor.png
    ignore_mask = (gt < 0) if np.min(gt) < 0 else (gt == 0)
    pred_labels = np.where(ignore_mask, 0, prediction + 1).astype(np.uint8)
    pred_pseudo = color_results(pred_labels, palette)
    imageio.imwrite(os.path.join(outfile, "pred_pseudocolor.png"), pred_pseudo)

    # (4) pred.png (使用原工具库的 Draw 函数，通常带图例)
    temp_filename = f"{opts.dataset_name}{opts.model}.png"
    temp_path = os.path.join(os.getcwd(), temp_filename)
    if os.path.exists(temp_path): os.remove(temp_path)
    
    Draw(model, image_ori, image, gt, opts.patch_size, opts.dataset_name, opts.model, num_classes, device)
    
    if os.path.exists(temp_path):
        shutil.move(temp_path, os.path.join(outfile, "pred.png"))

    print(f"\nAll images saved to: {outfile}")
    print("1. rgb.png")
    print("2. gt_pseudocolor.png")
    print("3. pred_pseudocolor.png")
    print("4. pred.png")