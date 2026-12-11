import os
import glob
import numpy as np
import nibabel as nib
from skimage.transform import resize
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from model import MCDropoutUNet

IMG_SIZE = 128
MODALITIES = ["flair", "t1", "t1ce", "t2"]


def normalize_slice(slice_2d: np.ndarray) -> np.ndarray:
    """Z-score normalization on non-zero brain/tissue voxels."""
    mask = slice_2d > 0
    if np.any(mask):
        mean = slice_2d[mask].mean()
        std = slice_2d[mask].std() + 1e-8
        slice_2d = np.where(mask, (slice_2d - mean) / std, 0.0)
    return slice_2d.astype(np.float32)


def dice_coefficient(preds: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-6) -> float:
    """Computes binary Dice Similarity Coefficient."""
    preds_bin = (preds > 0.5).float()
    intersection = (preds_bin * targets).sum(dim=(1, 2, 3))
    union = preds_bin.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice.mean().item()


class MedicalSliceDataset(Dataset):
    """Loads multimodal NIfTI volumes and extracts standardized 2D axial slices."""

    def __init__(self, data_dir: str, min_slices: int = 240):
        self.samples: list[tuple[np.ndarray, np.ndarray]] = []
        subject_dirs = sorted(glob.glob(os.path.join(data_dir, "BraTS*")))

        if subject_dirs:
            for subj in subject_dirs:
                subj_id = os.path.basename(subj)
                vols = [
                    nib.load(os.path.join(subj, f"{subj_id}_{mod}.nii.gz")).get_fdata()
                    for mod in MODALITIES
                ]
                seg = nib.load(os.path.join(subj, f"{subj_id}_seg.nii.gz")).get_fdata()

                for z in range(30, vols[0].shape[2] - 30):
                    if np.sum(seg[:, :, z] > 0) < 25:
                        continue
                    channels = [
                        normalize_slice(resize(v[:, :, z], (IMG_SIZE, IMG_SIZE), preserve_range=True))
                        for v in vols
                    ]
                    mask = resize((seg[:, :, z] > 0).astype(np.float32), (IMG_SIZE, IMG_SIZE), order=0)
                    self.samples.append((np.stack(channels, axis=0), mask[None, ...]))
                    if len(self.samples) >= min_slices:
                        break
                if len(self.samples) >= min_slices:
                    break
        else:
            print(f"[INFO] No BraTS volumes found in '{data_dir}'. Generating {min_slices} synthetic multimodal MRI slices...")
            rng = np.random.default_rng(42)
            yy, xx = np.mgrid[:IMG_SIZE, :IMG_SIZE]
            for _ in range(min_slices):
                cx, cy = rng.integers(40, 88, size=2)
                rx, ry = rng.integers(10, 22, size=2)
                tumor = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
                brain = (((xx - 64) / 52) ** 2 + ((yy - 64) / 56) ** 2) <= 1.0

                channels = []
                for m_idx in range(4):
                    base = brain.astype(np.float32) * (1.0 + 0.2 * m_idx)
                    lesion_signal = tumor.astype(np.float32) * rng.uniform(1.2, 2.5)
                    noise = rng.normal(0, 0.25, size=(IMG_SIZE, IMG_SIZE)).astype(np.float32)
                    channels.append(normalize_slice(np.clip(base + lesion_signal + noise, 0, None)))
                self.samples.append((np.stack(channels, axis=0), tumor.astype(np.float32)[None, ...]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img, mask = self.samples[idx]
        return torch.from_numpy(img), torch.from_numpy(mask)


def train_and_evaluate(data_dir: str = "./data/BraTS2021", epochs: int = 12, batch_size: int = 16) -> None:
    os.makedirs("checkpoints", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = MedicalSliceDataset(data_dir=data_dir, min_slices=240)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_ds, test_ds = random_split(
        dataset, [train_size, test_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = MCDropoutUNet(in_channels=4, out_channels=1, dropout_p=0.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    bce_loss = nn.BCEWithLogitsLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = bce_loss(logits, masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train BCE Loss: {running_loss / len(train_loader):.4f}")

    test_dice_scores = []
    sample_batch = None
    for imgs, masks in test_loader:
        imgs, masks = imgs.to(device), masks.to(device)
        mean_probs, entropy = model.predict_with_uncertainty(imgs, num_passes=10)
        test_dice_scores.append(dice_coefficient(mean_probs, masks))
        if sample_batch is None:
            sample_batch = (imgs.cpu().numpy(), masks.cpu().numpy())

    mean_test_dice = float(np.mean(test_dice_scores))
    print(f"\n[EVALUATION] Held-Out Test Set ({test_size} slices) Mean Dice Score: {mean_test_dice:.4f}")

    torch.save(
        {"model_state_dict": model.state_dict(), "test_dice": mean_test_dice},
        "checkpoints/mc_unet.pt",
    )
    np.savez("checkpoints/test_volume_samples.npz", images=sample_batch[0], masks=sample_batch[1])


if __name__ == "__main__":
    train_and_evaluate()
