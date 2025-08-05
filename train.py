import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from dataset import PolygonColorDataset
from model import UNet
import wandb

wandb.init(project="ayna-ml-assignment")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_ds = PolygonColorDataset("dataset/training")
val_ds = PolygonColorDataset("dataset/validation")
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=16)

model = UNet().to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

model.load_state_dict(torch.load("models/unet_model.pth", map_location="cpu"))

for epoch in range(100):
    model.train()
    running_loss = 0.0
    for batch in train_loader:
        inp = batch["input_polygon"].to(device)
        out = batch["output_image"].to(device)
        color = batch["colour"].to(device)

        optimizer.zero_grad()
        pred = model(inp, color)
        loss = criterion(pred, out)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    wandb.log({"train_loss": running_loss / len(train_loader)})

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch in val_loader:
            inp = batch["input_polygon"].to(device)
            out = batch["output_image"].to(device)
            color = batch["colour"].to(device)
            pred = model(inp, color)
            val_loss += criterion(pred, out).item()

    wandb.log({"val_loss": val_loss / len(val_loader)})

torch.save(model.state_dict(), "models/unet_model.pth")
