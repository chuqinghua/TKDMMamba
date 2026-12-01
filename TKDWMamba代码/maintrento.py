import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
import os
import sys
from contextlib import redirect_stdout

from utils.dataset import (
    load_mat_hsi,
    sample_gt,
    sample_gt_disjoint,
    HSIDataset,
    print_split_table,
)
from utils.utils import metrics, show_results
from utils.scheduler import load_scheduler
from models.get_model import get_model
from train import train, test
from utils.utils import Draw


class Tee:
    """
    同时把 print 输出到终端和日志文件
    """
    def __init__(self, *files):
        self.files = files

    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()

    def flush(self):
        for f in self.files:
            f.flush()


def write_log(log_file, text):
    print(text)
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(text + "\n")


def save_args_to_log(log_file, opts):
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("========== Experiment Args ==========\n")
        for k, v in vars(opts).items():
            f.write(f"{k}: {v}\n")
        f.write("====================================\n\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="run patch-based HSI classification")
    parser.add_argument("--model", type=str, default="tkdwmaba")
    parser.add_argument("--dataset_name", type=str, default="Trento")
    parser.add_argument("--dataset_dir", type=str, default="./data")
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--patch_size", type=int, default=9)
    parser.add_argument("--num_run", type=int, default=5)
    parser.add_argument("--epoch", type=int, default=200)
    parser.add_argument("--bs", type=int, default=128)
    parser.add_argument("--use_pca", type=bool, default=True)
    parser.add_argument("--pca_num", type=int, default=28)
    parser.add_argument("--is_draw", type=bool, default=False)
    parser.add_argument("--ratio_tr", type=float, default=0.005)
    parser.add_argument("--ratio_val", type=float, default=0.0015)

    opts = parser.parse_args()

    device = torch.device(f"cuda:{opts.device}" if torch.cuda.is_available() else "cpu")

    # 基本信息
    print(f"experiments will run on GPU device {opts.device}")
    print(f"model = {opts.model}")
    print(f"dataset = {opts.dataset_name}")
    print(f"dataset folder = {opts.dataset_dir}")
    print(f"patch size = {opts.patch_size}")
    print(f"batch size = {opts.bs}")
    print(f"total epoch = {opts.epoch}")
    print(f"{opts.ratio_tr} for training, {opts.ratio_val} for validation and {1 - opts.ratio_tr - opts.ratio_val} testing")
    print(f"use pca = {opts.use_pca}")
    print(f"pca_num = {opts.pca_num}")

    # 加载数据
    image_ori, image, gt, labels, train_mask, test_mask, rgb_bands = load_mat_hsi(
        opts.dataset_name,
        opts.dataset_dir,
        opts.pca_num,
        opts.model,
        opts.use_pca
    )

    num_classes = len(labels)
    num_bands = image.shape[-1]

    print(f"image shape = {image.shape}")
    print(f"gt shape = {gt.shape}")
    print(f"num_classes = {num_classes}")
    print(f"num_bands = {num_bands}")

    # 随机种子
    seeds = [202201, 202202, 202203, 202204, 202205]

    # 保存多次运行结果
    results = []

    for run in range(opts.num_run):
        torch.cuda.empty_cache()
        np.random.seed(seeds[run])
        torch.manual_seed(seeds[run])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seeds[run])

        # checkpoint 路径
        model_dir = os.path.join("./checkpoints", opts.model, opts.dataset_name, str(run))
        os.makedirs(model_dir, exist_ok=True)

        # 每个 run 一个 train.log
        log_file = os.path.join(model_dir, "train.log")

        # 先清空并写入参数
        with open(log_file, "w", encoding="utf-8") as f:
            f.write("")
        save_args_to_log(log_file, opts)

        write_log(log_file, f"seed: {seeds[run]}")
        write_log(log_file, f"run {run + 1} / {opts.num_run}")
        write_log(log_file, f"running an experiment with the {opts.model} model")
        write_log(log_file, f"image shape = {image.shape}")
        write_log(log_file, f"gt shape = {gt.shape}")
        write_log(log_file, f"num_classes = {num_classes}")
        write_log(log_file, f"num_bands = {num_bands}")

        # =====================================================
        # 数据划分
        # =====================================================
        if train_mask is None:
            write_log(log_file, "Using ratio-based split (random sampling)")

            trainval_gt, test_gt = sample_gt(
                gt,
                opts.ratio_tr + opts.ratio_val,
                seeds[run]
            )

            train_gt, val_gt = sample_gt(
                trainval_gt,
                opts.ratio_tr / (opts.ratio_tr + opts.ratio_val),
                seeds[run]
            )

            del trainval_gt

        else:
            write_log(log_file, "Using disjoint split (predefined train/test masks)")

            train_gt_full, test_gt = sample_gt_disjoint(
                gt,
                train_mask,
                test_mask,
                val_ratio=None,
                seed=seeds[run]
            )

            train_gt, val_gt = sample_gt(
                train_gt_full,
                opts.ratio_tr / (opts.ratio_tr + opts.ratio_val),
                seeds[run]
            )

            del train_gt_full

        # 只在第一次 run 打印论文表格，同时保存到 log
        if run == 0:
            with open(log_file, "a", encoding="utf-8") as f:
                tee = Tee(sys.stdout, f)
                with redirect_stdout(tee):
                    print("\n========== Paper Table Format ==========")
                    print_split_table(
                        train_gt=train_gt,
                        val_gt=val_gt,
                        test_gt=test_gt,
                        labels=labels,
                        title="Paper Table Format"
                    )
                    print("=======================================\n")

        # =====================================================
        # 构建数据集与 DataLoader
        # =====================================================
        train_set = HSIDataset(image, train_gt, patch_size=opts.patch_size, data_aug=True)
        val_set = HSIDataset(image, val_gt, patch_size=opts.patch_size, data_aug=False)

        train_loader = torch.utils.data.DataLoader(
            train_set,
            batch_size=opts.bs,
            drop_last=False,
            shuffle=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_set,
            batch_size=opts.bs,
            drop_last=False,
            shuffle=False
        )

        write_log(log_file, f"train samples = {len(train_set)}")
        write_log(log_file, f"val samples = {len(val_set)}")

        # =====================================================
        # 加载模型、优化器、调度器、损失函数
        # =====================================================
        model = get_model(opts.model, opts.dataset_name, opts.patch_size)
        model = model.to(device)

        optimizer, scheduler = load_scheduler(opts.model, model)
        criterion = nn.CrossEntropyLoss()

        # =====================================================
        # 训练
        # =====================================================
        try:
            train(
                model,
                optimizer,
                criterion,
                train_loader,
                val_loader,
                opts.epoch,
                model_dir,
                device,
                scheduler
            )
        except KeyboardInterrupt:
            write_log(log_file, '"ctrl+c" is pushed, the training is over')

        # =====================================================
        # 测试
        # =====================================================
        probabilities = test(
            model,
            model_dir,
            image,
            opts.patch_size,
            num_classes,
            device
        )

        torch.cuda.empty_cache()

        prediction = np.argmax(probabilities, axis=-1)

        # 只对 test_gt 评估
        run_results = metrics(prediction, test_gt, n_classes=num_classes)
        results.append(run_results)

        # show_results 输出同时写入 log
        with open(log_file, "a", encoding="utf-8") as f:
            tee = Tee(sys.stdout, f)
            with redirect_stdout(tee):
                print("\n========== Run Results ==========")
                show_results(run_results, label_values=labels)
                print("=================================\n")

        # =====================================================
        # 绘制分类图
        # =====================================================
        if opts.is_draw:
            Draw(
                model,
                image_ori,
                image,
                gt,
                opts.patch_size,
                opts.dataset_name,
                opts.model,
                num_classes,
                device
            )

        del model, train_set, train_loader, val_set, val_loader

    # 多次运行时输出汇总结果，并写入最后一个 run 的 log
    if opts.num_run > 1:
        final_log_file = os.path.join("./checkpoints", opts.model, opts.dataset_name, str(opts.num_run - 1), "train.log")
        with open(final_log_file, "a", encoding="utf-8") as f:
            tee = Tee(sys.stdout, f)
            with redirect_stdout(tee):
                print("\n========== Aggregated Results ==========")
                show_results(results, label_values=labels, agregated=True)
                print("========================================\n")