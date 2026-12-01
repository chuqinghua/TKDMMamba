import os
import numpy as np
from tqdm import tqdm
import torch
from utils.utils import grouper, sliding_window, count_sliding_window


import os
import numpy as np
from tqdm import tqdm

import os
import numpy as np
from tqdm import tqdm

import os
import numpy as np
from tqdm import tqdm

def train(network, optimizer, criterion, train_loader, val_loader, epoch, saving_path, device, scheduler=None):
    best_acc = -0.1

    os.makedirs(saving_path, exist_ok=True)
    log_file = os.path.join(saving_path, "train.log")
    loss_png = os.path.join(saving_path, "loss.png")

    epoch_loss_list = []

    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\n========== Training Log ==========\n")
        f.write("Epoch,Train Loss,Val Acc\n")

    for e in tqdm(range(1, epoch + 1), desc="Training"):
        network.train()
        epoch_losses = []

        for batch_idx, (images, targets) in enumerate(train_loader):
            images, targets = images.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = network(images)
            loss = criterion(outputs, targets)

            loss.backward()
            optimizer.step()

            epoch_losses.append(loss.item())

        mean_loss = np.mean(epoch_losses)
        epoch_loss_list.append(mean_loss)

        val_acc = validation(network, val_loader, device)

        log_info = f"Epoch [{e}/{epoch}] - Train Loss: {mean_loss:.6f} | Val Acc: {val_acc:.4f}"
        # print(log_info)

        with open(log_file, "a", encoding="utf-8") as f:
            f.write(log_info + "\n")

        if scheduler is not None:
            scheduler.step()

        is_best = val_acc >= best_acc
        best_acc = max(val_acc, best_acc)
        save_checkpoint(network, is_best, saving_path, epoch=e, acc=best_acc)
    # plt.figure(figsize=(8, 6))
    # plt.plot(range(1, epoch + 1), epoch_loss_list, marker='o')
    # plt.xlabel("Epoch")
    # plt.ylabel("Train Loss")
    # plt.title("Training Loss Curve")
    # plt.grid(True)
    # plt.tight_layout()
    # plt.savefig(loss_png, dpi=300)
    # plt.close()

def validation(network, val_loader, device):
    num_correct = 0.
    total_num = 0.
    network.eval()
    for batch_idx, (images, targets) in enumerate(val_loader):
        images, targets = images.to(device), targets.to(device)
        outputs = network(images)
        _, outputs = torch.max(outputs, dim=1) 
        for output, target in zip(outputs, targets):
            num_correct = num_correct + (output.item() == target.item())
            total_num = total_num + 1
    overall_acc = num_correct / total_num
    return overall_acc


def test(network, model_dir, image, patch_size, n_classes, device):
    network.load_state_dict(torch.load(model_dir + "/model_best.pth"))
    network.eval()

    patch_size = patch_size
    batch_size = 128
    window_size = (patch_size, patch_size)
    image_w, image_h = image.shape[:2]
    pad_size = patch_size // 2

    # pad the image
    image = np.pad(image, ((pad_size, pad_size), (pad_size, pad_size), (0, 0)), mode='reflect')

    probs = np.zeros(image.shape[:2] + (n_classes, ))

    iterations = count_sliding_window(image, window_size=window_size) // batch_size
    for batch in tqdm(grouper(batch_size, sliding_window(image, window_size=window_size)),
                      total=iterations,
                      desc="inference on the HSI"):
        with torch.no_grad():
            data = [b[0] for b in batch]
            data = np.copy(data)
            data = data.transpose((0, 3, 1, 2))
            data = torch.from_numpy(data)
            data = data.unsqueeze(1)

            indices = [b[1:] for b in batch]
            data = data.to(device)
            output = network(data)
            if isinstance(output, tuple):
                output = output[0]
            output = output.to('cpu').numpy()

            for (x, y, w, h), out in zip(indices, output):
                probs[x + w // 2, y + h // 2] += out
    return probs[pad_size:image_w + pad_size, pad_size:image_h + pad_size, :]


def save_checkpoint(network, is_best, saving_path, **kwargs):
    if not os.path.isdir(saving_path):
        os.makedirs(saving_path, exist_ok=True)

    if is_best:
        # tqdm.write("epoch = {epoch}: best OA = {acc:.4f}".format(**kwargs))
        torch.save(network.state_dict(), os.path.join(saving_path, 'model_best.pth'))
    else:  # save the ckpt for each 10 epoch
        # if kwargs['epoch'] % 10 == 0:
        #     torch.save(network.state_dict(), os.path.join(saving_path, 'model.pth'))
        pass


