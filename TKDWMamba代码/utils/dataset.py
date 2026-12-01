from scipy import io
import os
import numpy as np
import sklearn.model_selection
import torch
import torch.utils.data
from .utils import applyPCA


# =========================================================
# Paper table utils
# =========================================================
def export_split_table(train_gt=None, val_gt=None, test_gt=None, labels=None):
    """
    导出论文表格所需的数据

    参数
    ----------
    train_gt, val_gt, test_gt : 2D np.ndarray
        标签图，格式为:
        -1 = ignore
         0...(K-1) = class id
    labels : list[str]
        不包含 'Undefined' 的类别名列表

    返回
    ----------
    rows : list[list]
        [
            [1, 'Apples', 81, 8, 3945],
            [2, 'Buildings', 58, 6, 2839],
            ...
            ['Total', '', 603, 61, 29550]
        ]
    """
    all_classes = set()

    for arr in [train_gt, val_gt, test_gt]:
        if arr is not None:
            valid = np.unique(arr[arr >= 0])
            all_classes.update(valid.tolist())

    all_classes = sorted(list(all_classes))

    rows = []
    total_tr, total_val, total_te = 0, 0, 0

    for c in all_classes:
        tr = int(np.sum(train_gt == c)) if train_gt is not None else 0
        va = int(np.sum(val_gt == c)) if val_gt is not None else 0
        te = int(np.sum(test_gt == c)) if test_gt is not None else 0

        total_tr += tr
        total_val += va
        total_te += te

        class_name = labels[c] if (labels is not None and c < len(labels)) else f"Class-{c + 1}"
        rows.append([c + 1, class_name, tr, va, te])

    rows.append(["Total", "", total_tr, total_val, total_te])
    return rows


def print_split_table(train_gt=None, val_gt=None, test_gt=None, labels=None, title="Paper Table Format"):
    rows = export_split_table(train_gt, val_gt, test_gt, labels)

    col_widths = [6, 25, 10, 10, 10]

    def print_line(char='-'):
        line = "+"
        for w in col_widths:
            line += char * w + "+"
        print(line)

    def print_row(row, align_left=(False, True, False, False, False)):
        line = "|"
        for i, (item, w) in enumerate(zip(row, col_widths)):
            if align_left[i]:
                line += f"{str(item):<{w}}|"
            else:
                line += f"{str(item):^{w}}|"
        print(line)

    print("\n" + title)
    print_line('=')
    print_row(["No.", "Class Name", "Tr.", "Val.", "Te."])
    print_line('=')

    for row in rows[:-1]:
        print_row(row)

    print_line('-')
    print_row(rows[-1])
    print_line('=')


# =========================================================
# Load dataset
# =========================================================
def load_mat_hsi(dataset_name, dataset_dir, pca_num, model_name, use_pca=False, samples_type='ratio'):
    """load HSI .mat dataset"""

    available_sets = [
        'sa', 'pu', 'whulk', 'hrl', 'flt', 'ksc', 'ip', 'hus',
        'MUUFL', 'Trento', 'botswana', 'whuhh', 'pc',
        'berlin', 'augsburg', 'whulk_disjoint'
    ]
    assert dataset_name in available_sets, "dataset should be one of " + str(available_sets)

    image = None
    gt = None
    labels = None
    train_mask = None
    test_mask = None
    rgb_bands = None

    if dataset_name == 'sa':
        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "Salinas_corrected.mat"))['salinas_corrected']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "Salinas_gt.mat"))['salinas_gt']
        labels = [
            "Undefined",
            "Brocoli_green_weeds_1",
            "Brocoli_green_weeds_2",
            "Fallow",
            "Fallow_rough_plow",
            "Fallow_smooth",
            "Stubble",
            "Celery",
            "Grapes_untrained",
            "Soil_vinyard_develop",
            "Corn_senesced_green_weeds",
            "Lettuce_romaine_4wk",
            "Lettuce_romaine_5wk",
            "Lettuce_romaine_6wk",
            "Lettuce_romaine_7wk",
            "Vinyard_untrained",
            "Vinyard_vertical_trellis",
        ]
        rgb_bands = [50, 27, 13]

    elif dataset_name == 'pu':
        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "PaviaU.mat"))['paviaU']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "PaviaU_gt.mat"))['paviaU_gt']
        labels = [
            "Undefined",
            "Asphalt",
            "Meadows",
            "Gravel",
            "Trees",
            "Painted metal sheets",
            "Bare Soil",
            "Bitumen",
            "Self-Blocking Bricks",
            "Shadows",
        ]
        rgb_bands = [55, 41, 12]

    elif dataset_name == 'whulk':
        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "WHU_Hi_LongKou.mat"))['WHU_Hi_LongKou']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "WHU_Hi_LongKou_gt.mat"))['WHU_Hi_LongKou_gt']
        labels = [
            'Undefined',
            'Corn',
            'Cotton',
            'Sesame',
            'Broad-leaf soybean',
            'Narrow-leaf soybean',
            'Rice',
            'Water',
            'Roads and houses',
            'Mixed weed',
        ]
        rgb_bands = [40, 20, 10]

    elif dataset_name == 'hrl':
        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "Loukia.mat"))['loukia']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "Loukia_GT.mat"))['loukia_gt']
        labels = [
            'Undefined',
            'Dense Urban Fabric',
            'Mineral Extraction Sites',
            'Non Irrigated Arable Land',
            'Fruit Trees',
            'Olive Groves',
            'Broad-leaved Forest',
            'Coniferous Forest',
            'Mixed Forest',
            'Dense Sclerophyllous Vegetation',
            'Sparce Sclerophyllous Vegetation',
            'Sparcely Vegetated Areas',
            'Rocks and Sand',
            'Water',
            'Coastal Water'
        ]
        rgb_bands = [40, 20, 10]

    elif dataset_name == 'flt':
        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "PHI_FangluTeaFarm.mat"))['PHI_FangluTeaFarm']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "PHI_GroundTruthFanglu.mat"))['PHI_GroundTruthFanglu']
        labels = [
            'Undefined',
            'Masson pine',
            'Bamboo forest',
            'Tea tree',
            'Reed',
            'Rice',
            'Sweet potato',
            'Coriander',
            'Waste grass',
            'Ponds',
            'Building/road',
        ]
        rgb_bands = [50, 30, 10]

    elif dataset_name == 'ksc':
        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "KSC_corrected.mat"))['KSC']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "KSC_gt.mat"))['KSC_gt']
        labels = [
            'Undefined',
            "Scrub",
            "Willow swamp",
            "Cabbage palm hammock",
            "Cabbage palm/oak hammock",
            "Slash pine",
            "Oak/broadleaf hammock",
            "Hardwood swamp",
            "Graminoid marsh",
            "Spartina marsh",
            "Cattail marsh",
            "Salt marsh",
            "Mud flats",
            "Water",
        ]
        rgb_bands = [80, 50, 20]

    elif dataset_name == 'ip':
        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "Indian_pines_corrected.mat"))['indian_pines_corrected']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "Indian_pines_gt.mat"))['indian_pines_gt']
        labels = [
            'Undefined',
            "Alfalfa",
            "Corn-notill",
            "Corn-mintill",
            "Corn",
            "Grass-pasture",
            "Grass-trees",
            "Grass-pasture-mowed",
            "Hay-windrowed",
            "Oats",
            "Soybean-notill",
            "Soybean-mintill",
            "Soybean-clean",
            "Wheat",
            "Woods",
            "Buildings-Grass-Trees-Drives",
            "Stone-Steel-Towers",
        ]
        rgb_bands = [40, 20, 10]

    elif dataset_name == 'hus':

        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "houston.mat"))['Houston']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "houston_gt_sum.mat"))['Houston_GT']
        labels = [
            "Undefined",
            "Healthy grass",
            "Stressed grass",
            "Synthetic grass",
            "Trees",
            "Soil",
            "Water",
            "Residential",
            "Commercial",
            "Road",
            "Highway",
            "Railway",
            "Parking Lot 1",
            "Parking Lot 2",
            "Tennis Court",
            "Running Track",
        ]
        rgb_bands = [64, 43, 20]

    elif dataset_name == 'MUUFL':
        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "MUUFL.mat"))['HSI']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "MUUFL_gt.mat"))['gt']
        labels = [
            'Undefined',
            'Tree',
            'Graaa-Pure',
            'Grass-Groundsurface',
            'Dirt-And-Sand',
            'Road-Materials',
            'Water',
            'Buildings\'-Shadow',
            'Buildings',
            'Sidewalk',
            'Yellow-Curb',
            'ClothPanels'
        ]
        rgb_bands = [40, 20, 10]

    elif dataset_name == 'Trento':
        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "Trento.mat"))['hsi_trento']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "Trento_gt.mat"))['gt_trento']
        labels = [
            'Undefined',
            'Apples',
            'Buildings',
            'Groud',
            'Woods',
            'Vineyard',
            'Roads',
        ]
        rgb_bands = [20, 15, 5]

    elif dataset_name == 'botswana':
        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "botswana.mat"))['Botswana']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "botswana_gt.mat"))['Botswana_gt']
        labels = [
            'Undefined',
            'Water',
            'Hippo grass',
            'Hippo grass 1',
            'Hippo grass 2',
            'Reeds',
            'Riparian',
            'Firescar',
            'Island interior',
            'Acacia woodlands',
            'Acacia shrublands',
            'Acacia grasslands',
            'Short mopanc',
            'Mixed mopanc',
            'Chalcedony',
        ]
        rgb_bands = [100, 60, 20]

    elif dataset_name == 'whuhh':
        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "WHU_Hi_HongHu.mat"))['WHU_Hi_HongHu']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "WHU_Hi_HongHu_gt.mat"))['WHU_Hi_HongHu_gt']
        labels = [
            'Undefined',
            'Red roof',
            'Road',
            'Bare soil',
            'Cotton',
            'Cotton firewood',
            'Rape',
            'Chinese cabbage',
            'Pakchoi',
            'Cabbage',
            'Tuber mustard',
            'Brassica parachinensis',
            'Brassica chinensis',
            'Small Brassica chinensis',
            'Lactuca sativa',
            'Celtuce',
            'Film covered lettuce',
            'Romaine lettuce',
            'Carrot',
            'White radish',
            'Garlic sprout',
            'Broad bean',
            'Tree',
        ]
        rgb_bands = [60, 30, 10]

    elif dataset_name == 'pc':
        image = io.loadmat(os.path.join(dataset_dir, dataset_name, "Pavia.mat"))['pavia']
        gt = io.loadmat(os.path.join(dataset_dir, dataset_name, "Pavia_gt.mat"))['pavia_gt']
        labels = [
            'Undefined',
            'Water',
            'Trees',
            'Asphalt',
            'Self-Blocking Bricks',
            'Bitumen',
            'Tiles',
            'Shadows',
            'Meadows',
            'Bare Soil',
        ]
        rgb_bands = [55, 41, 12]

    elif dataset_name == 'berlin':
        data = io.loadmat(os.path.join(dataset_dir, 'HSIC', 'Berlin', "data_HS_LR.mat"))
        image = data['data_HS_LR']

        data_train = io.loadmat(os.path.join(dataset_dir, 'HSIC', 'Berlin', "TrainImage.mat"))
        data_test = io.loadmat(os.path.join(dataset_dir, 'HSIC', 'Berlin', "TestImage.mat"))

        train_mask = data_train['TrainImage']
        test_mask = data_test['TestImage']
        gt = train_mask + test_mask

        labels = [
            'Undefined',
            'Forest',
            'Residential Area',
            'Industrial Area',
            'Low Plants',
            'Soil',
            'Allotment',
            'Commercial Area',
            'Water'
        ]
        rgb_bands = [43, 21, 11]

    elif dataset_name == 'augsburg':
        data = io.loadmat(os.path.join(dataset_dir, 'Augsburg', "data_HS_LR.mat"))
        image = data['data_HS_LR']

        data_train = io.loadmat(os.path.join(dataset_dir, 'Augsburg', "TrainImage.mat"))
        data_test = io.loadmat(os.path.join(dataset_dir, 'Augsburg', "TestImage.mat"))
        train_mask = data_train['TrainImage']
        test_mask = data_test['TestImage']
        gt = train_mask + test_mask

        labels = [
            'Undefined', 'Forest', 'Residential Area', 'Industrial Area',
            'Low Plants', 'Allotment', 'Commercial Area', 'Water'
        ]
        rgb_bands = [20, 15, 10]

    elif dataset_name == 'whulk_disjoint':
        data = io.loadmat(os.path.join(dataset_dir, 'whulk', "WHU_Hi_LongKou.mat"))
        image = data['WHU_Hi_LongKou']

        data_train = io.loadmat(os.path.join(dataset_dir, 'whulk', "Training samples and test samples/Train100.mat"))
        data_test = io.loadmat(os.path.join(dataset_dir, 'whulk', "Training samples and test samples/Test100.mat"))
        train_mask = data_train['LKtrain100']
        test_mask = data_test['LKtest100']
        gt = train_mask + test_mask

        labels = [
            'Undefined', 'Corn', 'Cotton', 'Sesame', 'Broad-leaf soybean',
            'Narrow-leaf soybean', 'Rice', 'Water', 'Roads and houses', 'Mixed weed'
        ]
        rgb_bands = [40, 20, 10]

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    # =========================================================
    # step1 remove nan
    # =========================================================
    image_ori = image.copy()
    nan_mask = np.isnan(image.sum(axis=-1))
    if np.count_nonzero(nan_mask) > 0:
        image[nan_mask] = 0
        gt[nan_mask] = 0
        if train_mask is not None:
            train_mask[nan_mask] = 0
        if test_mask is not None:
            test_mask[nan_mask] = 0

    # =========================================================
    # step2 normalize
    # =========================================================
    image = np.asarray(image, dtype=np.float32)
    image = (image - np.min(image)) / (np.max(image) - np.min(image) + 1e-12)
    mean_by_c = np.mean(image, axis=(0, 1))
    for c in range(image.shape[-1]):
        image[:, :, c] = image[:, :, c] - mean_by_c[c]

    if use_pca:
        if model_name == 'slimamba':
            image_pca = applyPCA(image, pca_num)
            image = np.concatenate([image, image_pca], axis=2)
        else:
            image = applyPCA(image, pca_num)

    # =========================================================
    # step3 label processing
    # =========================================================
    if train_mask is None:
        # ratio模式:
        # 0=Undefined, 1...K=类别
        # -> -1=ignore, 0...(K-1)=类别
        gt = gt.astype(np.int32) - 1
    else:
        # disjoint模式:
        # 保留原始 train_mask/test_mask
        # 真正划分时再转换成 -1 / 0...(K-1)
        gt = gt.astype(np.int32)
        train_mask = train_mask.astype(np.int32)
        test_mask = test_mask.astype(np.int32)

    # 去掉 Undefined 类别名
    labels = labels[1:]

    # 防止 rgb_bands 越界
    if rgb_bands is None:
        rgb_bands = [0, 1, 2]
    rgb_bands = [min(max(0, b), image_ori.shape[-1] - 1) for b in rgb_bands]

    return image_ori, image, gt, labels, train_mask, test_mask, rgb_bands


# =========================================================
# Split functions
# =========================================================
def sample_gt(gt, percentage, seed):
    """
    保持旧接口兼容:
    输入:
        gt: -1=ignore, 0...(K-1)=类别
        percentage: train ratio
    返回:
        train_gt, test_gt
    """
    indices = np.where(gt >= 0)
    X = list(zip(*indices))
    y = gt[indices].ravel()

    train_gt = np.full_like(gt, fill_value=-1)
    test_gt = np.full_like(gt, fill_value=-1)

    train_indices, test_indices = sklearn.model_selection.train_test_split(
        X,
        train_size=percentage,
        random_state=seed,
        stratify=y
    )

    train_indices = [list(t) for t in zip(*train_indices)]
    test_indices = [list(t) for t in zip(*test_indices)]

    train_gt[tuple(train_indices)] = gt[tuple(train_indices)]
    test_gt[tuple(test_indices)] = gt[tuple(test_indices)]

    return train_gt, test_gt


def sample_gt_train_val_test(gt, train_ratio, val_ratio, seed):
    """
    生成 train / val / test 三个集合
    """
    indices = np.where(gt >= 0)
    X = list(zip(*indices))
    y = gt[indices].ravel()

    train_gt = np.full_like(gt, fill_value=-1)
    val_gt = np.full_like(gt, fill_value=-1)
    test_gt = np.full_like(gt, fill_value=-1)

    X_train, X_temp, y_train, y_temp = sklearn.model_selection.train_test_split(
        X,
        y,
        train_size=train_ratio,
        random_state=seed,
        stratify=y
    )

    if val_ratio is None or val_ratio == 0:
        X_val = []
        X_test = X_temp
    else:
        temp_ratio = 1.0 - train_ratio
        val_ratio_in_temp = val_ratio / temp_ratio

        X_val, X_test, _, _ = sklearn.model_selection.train_test_split(
            X_temp,
            y_temp,
            train_size=val_ratio_in_temp,
            random_state=seed,
            stratify=y_temp
        )

    if len(X_train) > 0:
        train_indices = [list(t) for t in zip(*X_train)]
        train_gt[tuple(train_indices)] = gt[tuple(train_indices)]

    if len(X_val) > 0:
        val_indices = [list(t) for t in zip(*X_val)]
        val_gt[tuple(val_indices)] = gt[tuple(val_indices)]

    if len(X_test) > 0:
        test_indices = [list(t) for t in zip(*X_test)]
        test_gt[tuple(test_indices)] = gt[tuple(test_indices)]

    return train_gt, val_gt, test_gt


def sample_gt_disjoint(gt, train_mask, test_mask, val_ratio=None, seed=0):
    """
    预划分数据集:
        train_mask/test_mask 原始格式:
            0=Undefined
            1...K=类别
    """
    if train_mask is None or test_mask is None:
        raise ValueError("train_mask and test_mask cannot be None in disjoint mode")

    full_train_gt = np.full_like(gt, fill_value=-1)
    test_gt = np.full_like(gt, fill_value=-1)

    train_indices = np.where(train_mask > 0)
    if len(train_indices[0]) > 0:
        full_train_gt[train_indices] = train_mask[train_indices] - 1

    test_indices = np.where(test_mask > 0)
    if len(test_indices[0]) > 0:
        test_gt[test_indices] = test_mask[test_indices] - 1

    if val_ratio is None or val_ratio == 0:
        train_gt = full_train_gt
        return train_gt, test_gt
    else:
        train_gt, val_gt, _ = sample_gt_train_val_test(
            full_train_gt,
            train_ratio=1.0 - val_ratio,
            val_ratio=0.0,
            seed=seed
        )
        return train_gt, val_gt, test_gt


# =========================================================
# Dataset class
# =========================================================
class HSIDataset(torch.utils.data.Dataset):
    def __init__(self, image, gt, patch_size, data_aug=True):
        """
        image: 3D float np.ndarray [H, W, C]
        gt:    2D int np.ndarray
               -1=ignore, 0...(K-1)=类别
        """
        super().__init__()
        self.data_aug = data_aug
        self.patch_size = patch_size
        self.ps = self.patch_size // 2

        self.data = np.pad(
            image,
            ((self.ps, self.ps), (self.ps, self.ps), (0, 0)),
            mode='reflect'
        )
        self.label = np.pad(
            gt,
            ((self.ps, self.ps), (self.ps, self.ps)),
            mode='reflect'
        )

        mask = np.ones_like(self.label)
        mask[self.label < 0] = 0
        x_pos, y_pos = np.nonzero(mask)

        self.indices = np.array([
            (x, y) for x, y in zip(x_pos, y_pos)
            if self.ps <= x < image.shape[0] + self.ps
            and self.ps <= y < image.shape[1] + self.ps
        ])
        self.labels = [self.label[x, y] for x, y in self.indices]
        np.random.shuffle(self.indices)

    def hsi_augment(self, data):
        do_augment = np.random.random()
        if do_augment > 0.5:
            prob = np.random.random()
            if 0 <= prob <= 0.2:
                data = np.fliplr(data)
            elif 0.2 < prob <= 0.4:
                data = np.flipud(data)
            elif 0.4 < prob <= 0.6:
                data = np.rot90(data, k=1)
            elif 0.6 < prob <= 0.8:
                data = np.rot90(data, k=2)
            elif 0.8 < prob <= 1.0:
                data = np.rot90(data, k=3)
        return data

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, y = self.indices[i]
        x1, y1 = x - self.patch_size // 2, y - self.patch_size // 2
        x2, y2 = x1 + self.patch_size, y1 + self.patch_size

        data = self.data[x1:x2, y1:y2]
        label = self.label[x, y]

        if self.data_aug:
            data = self.hsi_augment(data)

        data = np.asarray(np.copy(data).transpose((2, 0, 1)), dtype='float32')
        label = np.asarray(np.copy(label), dtype='int64')

        data = torch.from_numpy(data)
        label = torch.from_numpy(label)

        data = data.unsqueeze(0)

        return data, label