"""Source-style Phase Two input: user-owned cached compact attributes."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from pcdet.models.channel_coding.attribute import (
    channel_encoder,
    channel_decoder,
    ComplexAWGN,
)


class CachedAttributes(Dataset):
    def __init__(self, root, train_list, max_points=15000000):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError("Feature cache root not found: " + str(self.root))
        path = Path(train_list)
        if not path.is_file():
            raise FileNotFoundError("Training ID list not found: " + str(path))
        self.ids = [s.strip() for s in path.read_text().splitlines() if s.strip()]
        self.max_points = max_points
        if not self.ids:
            raise ValueError("Feature training ID list is empty")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        path = self.root / self.ids[index] / "features.npy"
        values = np.load(path, allow_pickle=False)
        if values.ndim != 2 or values.shape[1] != 8 or not len(values):
            raise ValueError(
                "Cached features must have nonempty shape [N,8]: " + str(path)
            )
        return torch.from_numpy(np.asarray(values[: self.max_points], dtype=np.float32))


class AttributeTrainingCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.channel_encoder_attri = channel_encoder(8, 5)
        self.channel_decoder_attri = channel_decoder(40, 5)
        self.channel = ComplexAWGN()

    def forward(self, features, true_snr, estimated_snr):
        encoded = self.channel_encoder_attri(features, estimated_snr)
        return self.channel_decoder_attri(
            self.channel(encoded, true_snr), estimated_snr
        )


def train_cached_attributes(args, cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CachedAttributes(args.feature_root, args.train_list, cfg["max_points"])
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.workers)
    model = AttributeTrainingCodec().to(device)
    if args.init_checkpoint:
        checkpoint = torch.load(args.init_checkpoint, map_location="cpu")
        state = checkpoint.get("model_state", checkpoint)
        state = {
            k[len("backbone_3d.") :]: v
            for k, v in state.items()
            if k.startswith(
                (
                    "backbone_3d.channel_encoder_attri.",
                    "backbone_3d.channel_decoder_attri.",
                )
            )
        }
        model.load_state_dict(state, strict=True)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs or cfg["epochs"]):
        model.train()
        for values in loader:
            features = values[0].to(device)
            snr = (
                torch.rand((), device=device) * (cfg["snr_max"] - cfg["snr_min"])
                + cfg["snr_min"]
            )
            decoded = model(features, snr, snr + cfg["estimated_snr_offset"])
            loss = nn.functional.mse_loss(decoded, features)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        state = {
            "backbone_3d." + k: v.detach().cpu() for k, v in model.state_dict().items()
        }
        torch.save(
            {"model_state": state, "phase": 2, "epoch": epoch + 1, "config": cfg},
            output / f"checkpoint_epoch_{epoch+1}.pth",
        )
        print("phase 2 epoch", epoch + 1, "last attribute MSE", float(loss.detach()))
