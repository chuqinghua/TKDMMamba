import os
import io
import time
import shutil
import torch
import argparse
import numpy as np
import imageio.v2 as imageio
  
## nihao
from contextlib import redirect_stdout

from utils.dataset import (
    load_mat_hsi,
    sample_gt_train_val_test,
    sample_gt_disjoint,
    export_split_table,
)
from models.get_model import get_model
from train import test
from utils.utils import metrics, show_results, Draw


def parse_args():
    parser = argparse.ArgumentParser(description="HSI classification evaluation")

    parser.add_argument("--model", type=str, default="tkdwmaba")
    parser.add_argument("--dataset_name", type=str, default="pu")
    parser.add_argument("--dataset_dir", type=str, default="./data")
    parser.add_argument("--device", type=str, default="0")

    parser.add_argument("--patch_size", type=int, default=9)
    parser.add_argument("--bs", type=int, default=128)

    parser.add_argument("--use_pca", type=bool, default=True)
    parser.add_argument("--pca_num", type=int, default=28)

    parser.add_argument("--ratio_tr", type=float, default=0.0075)
    parser.add_argument("--ratio_val", type=float, default=0.0015)
    parser.add_argument("--disjoint_val_ratio", type=float, default=0.1)

    parser.add_argument("--weights", type=str, default="./checkpoints/tkdwmaba/pu")
    parser.add_argument("--outputs", type=str, default="./results")

    parser.add_argument("--eval_all_runs", type=bool, default=True)
    parser.add_argument("--num_run", type=int, default=5)

    # 新增：控制是否绘制所有图像
    parser.add_argument("--is_draw", type=bool, default=False)

    return parser.parse_args()


def get_weight_paths(weights_root, eval_all_runs=True, num_run=5):
    paths = []

    if eval_all_runs:
        for run in range(num_run):
            p = os.path.join(weights_root, str(run), "model_best.pth")
            if os.path.exists(p):
                paths.append((run, p))
    else:
        if weights_root.endswith(".pth"):
            paths.append((0, weights_root))
        else:
            p = os.path.join(weights_root, "model_best.pth")
            paths.append((0, p))

    return paths


def build_split_for_run(gt, train_mask, test_mask, opts, seed):
    if train_mask is not None and test_mask is not None:
        if opts.disjoint_val_ratio is not None and opts.disjoint_val_ratio > 0:
            train_gt, val_gt, test_gt = sample_gt_disjoint(
                gt,
                train_mask,
                test_mask,
                val_ratio=opts.disjoint_val_ratio,
                seed=seed
            )
        else:
            train_gt, test_gt = sample_gt_disjoint(
                gt,
                train_mask,
                test_mask,
                val_ratio=None,
                seed=seed
            )
            val_gt = None
    else:
        train_gt, val_gt, test_gt = sample_gt_train_val_test(
            gt,
            train_ratio=opts.ratio_tr,
            val_ratio=opts.ratio_val,
            seed=seed
        )
    return train_gt, val_gt, test_gt


def format_split_table_text(train_gt=None, val_gt=None, test_gt=None, labels=None, title="Paper Table Format"):
    rows = export_split_table(train_gt, val_gt, test_gt, labels)

    max_name_len = max(len(str(row[1])) for row in rows[:-1]) if len(rows) > 1 else 10
    col_widths = [6, max(20, max_name_len + 2), 10, 10, 10]

    def make_line(char='-'):
        line = "+"
        for w in col_widths:
            line += char * w + "+"
        return line

    def make_row(row, align_left=(False, True, False, False, False)):
        line = "|"
        for i, (item, w) in enumerate(zip(row, col_widths)):
            if align_left[i]:
                line += f"{str(item):<{w}}|"
            else:
                line += f"{str(item):^{w}}|"
        return line

    lines = []
    lines.append(title)
    lines.append(make_line('='))
    lines.append(make_row(["No.", "Class Name", "Tr.", "Val.", "Te."]))
    lines.append(make_line('='))

    for row in rows[:-1]:
        lines.append(make_row(row))

    lines.append(make_line('-'))
    lines.append(make_row(rows[-1]))
    lines.append(make_line('='))

    return "\n".join(lines)


def aggregate_run_results(results, labels):
    agg_buffer = io.StringIO()
    with redirect_stdout(agg_buffer):
        show_results(results, label_values=labels, agregated=True)
    return agg_buffer.getvalue()


def compute_oa_percent(prediction, test_gt):
    valid_mask = test_gt >= 0
    y_true = test_gt[valid_mask]
    y_pred = prediction[valid_mask]
    if y_true.size == 0:
        return 0.0
    return float((y_true == y_pred).mean() * 100.0)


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


def get_ignore_mask_from_gt(gt):
    if np.min(gt) < 0:
        return gt < 0
    return gt == 0


def gt_to_vis_labels(gt):
    """
    ratio模式:
        -1 -> 0
         0..K-1 -> 1..K
    disjoint原始gt:
         0 -> 0
         1..K -> 1..K
    """
    if np.min(gt) < 0:
        return np.where(gt >= 0, gt + 1, 0).astype(np.uint8)
    return gt.astype(np.uint8)


def pred_to_vis_labels(prediction, gt):
    ignore_mask = get_ignore_mask_from_gt(gt)
    out = np.where(ignore_mask, 0, prediction + 1)
    return out.astype(np.uint8)


def build_palette_from_drawresult(num_classes):
    """
    与 utils.utils.DrawResult 中一致的颜色
    """
    palette_arr = np.array(
        [
            [255, 0, 0],
            [0, 0, 255],
            [255, 255, 0],
            [0, 255, 0],
            [255, 0, 255],
            [0, 255, 255],
            [128, 0, 128],
            [128, 0, 0],
            [0, 0, 128],
            [0, 128, 0],
            [255, 165, 0],
            [192, 0, 255],
            [255, 128, 0],
            [0, 128, 128],
            [128, 128, 0],
            [220, 255, 175],
            [0, 185, 50],
            [80, 180, 255],
            [224, 224, 224],
            [225, 190, 225],
            [150, 150, 105],
            [245, 135, 105]
        ],
        dtype=np.uint8
    )

    palette_arr = palette_arr[:num_classes]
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


def save_rgb_and_gt_pseudocolor(image_ori, gt, rgb_bands, num_classes, outfile):
    """
    保存:
    1) rgb.png
    2) gt_pseudocolor.png
    """
    os.makedirs(outfile, exist_ok=True)

    rgb_img = make_rgb_image(image_ori, rgb_bands)
    gt_labels = gt_to_vis_labels(gt)

    palette = build_palette_from_drawresult(num_classes)
    gt_pseudo = color_results(gt_labels, palette)

    imageio.imwrite(os.path.join(outfile, "rgb.png"), rgb_img)
    imageio.imwrite(os.path.join(outfile, "gt_pseudocolor.png"), gt_pseudo)

    print(f"Saved: {os.path.join(outfile, 'rgb.png')}")
    print(f"Saved: {os.path.join(outfile, 'gt_pseudocolor.png')}")


def save_pred_pseudocolor(best_prediction, gt, num_classes, outfile):
    """
    保存 pred_pseudocolor.png
    """
    os.makedirs(outfile, exist_ok=True)

    pred_labels = pred_to_vis_labels(best_prediction, gt)
    palette = build_palette_from_drawresult(num_classes)
    pred_pseudo = color_results(pred_labels, palette)

    imageio.imwrite(os.path.join(outfile, "pred_pseudocolor.png"), pred_pseudo)
    print(f"Saved: {os.path.join(outfile, 'pred_pseudocolor.png')}")


def draw_best_prediction_png(best_model, image_ori, image, gt, opts, num_classes, device, outfile):
    """
    使用 utils.utils.Draw 绘制最优权重对应的预测伪彩色图
    最终保存为 pred.png
    """
    os.makedirs(outfile, exist_ok=True)

    temp_filename = f"{opts.dataset_name}{opts.model}.png"
    temp_path = os.path.join(os.getcwd(), temp_filename)
    final_path = os.path.join(outfile, "pred.png")

    if os.path.exists(temp_path):
        os.remove(temp_path)

    Draw(
        best_model,
        image_ori,
        image,
        gt,
        opts.patch_size,
        opts.dataset_name,
        opts.model,
        num_classes,
        device
    )

    if not os.path.exists(temp_path):
        raise FileNotFoundError(f"Draw() did not generate expected file: {temp_path}")

    if os.path.exists(final_path):
        os.remove(final_path)

    shutil.move(temp_path, final_path)
    print(f"Saved: {final_path}")


if __name__ == "__main__":
    opts = parse_args()

    device = torch.device(f"cuda:{opts.device}" if torch.cuda.is_available() else "cpu")

    print(f"dataset: {opts.dataset_name}")
    print(f"patch size: {opts.patch_size}")
    print(f"model: {opts.model}")
    print(f"device: {device}")
    print(f"is_draw: {opts.is_draw}")

    seeds = [202201, 202202, 202203, 202204, 202205]

    # =====================================================
    # Load data
    # =====================================================
    image_ori, image, gt, labels, train_mask, test_mask, rgb_bands = load_mat_hsi(
        opts.dataset_name,
        opts.dataset_dir,
        opts.pca_num,
        opts.model,
        opts.use_pca
    )

    num_classes = len(labels)
    num_bands = image.shape[-1]

    print(f"image shape: {image.shape}")
    print(f"gt shape: {gt.shape}")
    print(f"num_classes: {num_classes}")
    print(f"num_bands: {num_bands}")
    print(f"rgb_bands: {rgb_bands}")
    print(f"gt unique: {np.unique(gt)}")

    # =====================================================
    # Get all weights
    # =====================================================
    weight_paths = get_weight_paths(
        weights_root=opts.weights,
        eval_all_runs=opts.eval_all_runs,
        num_run=opts.num_run
    )

    if len(weight_paths) == 0:
        raise FileNotFoundError("No checkpoint found. Please check --weights and --num_run.")

    print("\nWeight paths to evaluate:")
    for run_idx, w in weight_paths:
        print(f"  run {run_idx}: {w}")

    # =====================================================
    # Evaluate all runs
    # =====================================================
    all_run_results = []
    all_infer_times = []
    all_oa = []

    split_table_text = None
    best_run_idx = None
    best_weight_path = None
    best_oa = -1.0
    best_prediction = None

    outfile = os.path.join(opts.outputs, opts.dataset_name, opts.model)
    os.makedirs(outfile, exist_ok=True)

    for run_idx, weight_path in weight_paths:
        seed = seeds[run_idx] if run_idx < len(seeds) else 202201 + run_idx

        print(f"\n===== Evaluating run {run_idx} =====")

        train_gt, val_gt, test_gt = build_split_for_run(
            gt, train_mask, test_mask, opts, seed
        )

        if split_table_text is None:
            split_table_text = format_split_table_text(
                train_gt=train_gt,
                val_gt=val_gt,
                test_gt=test_gt,
                labels=labels,
                title="Paper Table Format"
            )
            print("\n" + split_table_text)

        model = get_model(opts.model, opts.dataset_name, opts.patch_size)
        model = model.to(device)

        state_dict = torch.load(weight_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()

        start_time = time.perf_counter()
        probabilities = test(
            model,
            os.path.dirname(weight_path),
            image,
            opts.patch_size,
            num_classes,
            device=device
        )
        infer_time = time.perf_counter() - start_time
        all_infer_times.append(infer_time)

        prediction = np.argmax(probabilities, axis=-1)

        run_results = metrics(prediction, test_gt, n_classes=num_classes)
        all_run_results.append(run_results)

        oa = compute_oa_percent(prediction, test_gt)
        all_oa.append(oa)

        single_buffer = io.StringIO()
        with redirect_stdout(single_buffer):
            show_results(run_results, label_values=labels)
        single_metrics_text = single_buffer.getvalue()

        print(f"inference time (s): {infer_time:.6f}")
        print(f"OA for run {run_idx}: {oa:.4f}")
        print(single_metrics_text)

        if oa > best_oa:
            best_oa = oa
            best_run_idx = run_idx
            best_weight_path = weight_path
            best_prediction = prediction.copy()

        del model

    # =====================================================
    # Aggregated results
    # =====================================================
    aggregated_text = None
    if len(all_run_results) > 1:
        aggregated_text = aggregate_run_results(all_run_results, labels)
        print("\n===== Aggregated Results =====")
        print(aggregated_text)

    infer_time_mean = float(np.mean(all_infer_times))
    infer_time_std = float(np.std(all_infer_times))
    oa_mean = float(np.mean(all_oa))
    oa_std = float(np.std(all_oa))

    print(f"\nBest run: {best_run_idx}")
    print(f"Best weight: {best_weight_path}")
    print(f"Best OA: {best_oa:.4f}")
    print(f"Inference time mean ± std (s): {infer_time_mean:.6f} ± {infer_time_std:.6f}")

    # =====================================================
    # Drawing control
    # =====================================================
    if opts.is_draw:
        save_rgb_and_gt_pseudocolor(
            image_ori=image_ori,
            gt=gt,
            rgb_bands=rgb_bands,
            num_classes=num_classes,
            outfile=outfile
        )

        save_pred_pseudocolor(
            best_prediction=best_prediction,
            gt=gt,
            num_classes=num_classes,
            outfile=outfile
        )

        best_model = get_model(opts.model, opts.dataset_name, opts.patch_size)
        best_model = best_model.to(device)
        best_state_dict = torch.load(best_weight_path, map_location=device)
        best_model.load_state_dict(best_state_dict)
        best_model.eval()

        draw_best_prediction_png(
            best_model=best_model,
            image_ori=image_ori,
            image=image,
            gt=gt,
            opts=opts,
            num_classes=num_classes,
            device=device,
            outfile=outfile
        )

        del best_model
    else:
        print("is_draw=False, skip all image drawing and saving.")

    # =====================================================
    # Save to results.txt
    # =====================================================
    results_txt_path = os.path.join(outfile, "results.txt")

    with open(results_txt_path, "w", encoding="utf-8") as f:
        f.write(f"dataset: {opts.dataset_name}\n")
        f.write(f"model: {opts.model}\n")
        f.write(f"weights root: {opts.weights}\n")
        f.write(f"patch size: {opts.patch_size}\n")
        f.write(f"use_pca: {opts.use_pca}\n")
        f.write(f"pca_num: {opts.pca_num}\n")
        f.write(f"is_draw: {opts.is_draw}\n")
        f.write(f"num_classes: {num_classes}\n")
        f.write(f"num_bands: {num_bands}\n")
        f.write(f"rgb_bands: {rgb_bands}\n")
        f.write(f"number of runs evaluated: {len(weight_paths)}\n")
        f.write(f"gt unique: {np.unique(gt)}\n\n")

        if split_table_text is not None:
            f.write(split_table_text + "\n\n")

        for (run_idx, weight_path), infer_time, run_results, oa in zip(
            weight_paths, all_infer_times, all_run_results, all_oa
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                show_results(run_results, label_values=labels)
            run_metrics_text = buf.getvalue()

            f.write(f"===== Run {run_idx} =====\n")
            f.write(f"weight: {weight_path}\n")
            f.write(f"inference time (s): {infer_time:.6f}\n")
            f.write(f"OA: {oa:.6f}\n\n")

            f.write("----- Metrics -----\n")
            f.write(run_metrics_text + "\n")

        if aggregated_text is not None:
            f.write("===== Aggregated Results =====\n")
            f.write(aggregated_text + "\n")

        f.write("===== Best Run =====\n")
        f.write(f"best run index: {best_run_idx}\n")
        f.write(f"best weight: {best_weight_path}\n")
        f.write(f"best OA: {best_oa:.6f}\n\n")

        f.write(f"OA mean ± std: {oa_mean:.6f} ± {oa_std:.6f}\n")
        f.write(f"inference time mean ± std (s): {infer_time_mean:.6f} ± {infer_time_std:.6f}\n\n")

        if opts.is_draw:
            f.write("Saved images:\n")
            f.write(os.path.join(outfile, "rgb.png") + "\n")
            f.write(os.path.join(outfile, "gt_pseudocolor.png") + "\n")
            f.write(os.path.join(outfile, "pred_pseudocolor.png") + "\n")
            f.write(os.path.join(outfile, "pred.png") + "\n")

    print(f"Results saved to: {results_txt_path}")