"""
PrivMed-Caps: Hierarchical Federated Capsule–CNN Framework
Single-file reproducible implementation
Author: [Your Name]
License: For academic research use only
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import random

# ==========================================================
# 1. Global Configuration
# ==========================================================

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MRI_DIM = (1, 182, 218, 182)
CLINICAL_DIM = 312
GENOMIC_DIM = 1024
PROJECTION_DIM = 128
FUSION_DIM = 256
NUM_CLASSES = 4
ROUTING_ITERATIONS = 3
PRIVACY_EPSILON = 1.8
LEARNING_RATE = 0.0005
BATCH_SIZE = 4
LOCAL_EPOCHS = 1
CLIENTS = 5

# ==========================================================
# 2. Synthetic Dataset (Replace with real loader)
# ==========================================================

class BrainDataset(Dataset):
    def __init__(self, size=100):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        mri = torch.randn(MRI_DIM)
        clinical = torch.randn(CLINICAL_DIM)
        genomic = torch.randn(GENOMIC_DIM)
        label = torch.randint(0, NUM_CLASSES, (1,)).item()
        return mri, clinical, genomic, label

# ==========================================================
# 3. Capsule–CNN Encoder
# ==========================================================

class PrimaryCapsule(nn.Module):
    def __init__(self, in_channels=128, num_capsules=32, dim_capsule=8):
        super().__init__()
        self.num_capsules = num_capsules
        self.dim_capsule = dim_capsule
        self.conv = nn.Conv3d(in_channels, num_capsules * dim_capsule, 3, padding=1)

    def forward(self, x):
        x = self.conv(x)
        batch_size = x.size(0)
        x = x.view(batch_size, self.num_capsules, self.dim_capsule, -1)
        x = x.mean(dim=-1)
        return x

class CapsuleLayer(nn.Module):
    def __init__(self, num_capsules=16, in_dim=8, out_dim=16):
        super().__init__()
        self.num_capsules = num_capsules
        self.W = nn.Parameter(torch.randn(1, 32, num_capsules, out_dim, in_dim))

    def squash(self, s):
        norm = torch.norm(s, dim=-1, keepdim=True)
        return (norm**2 / (1 + norm**2)) * (s / (norm + 1e-8))

    def forward(self, x):
        batch_size = x.size(0)
        x = x.unsqueeze(2).unsqueeze(-1)
        W = self.W.repeat(batch_size, 1, 1, 1, 1)
        u_hat = torch.matmul(W, x).squeeze(-1)
        b = torch.zeros(batch_size, 32, self.num_capsules).to(x.device)

        for _ in range(ROUTING_ITERATIONS):
            c = F.softmax(b, dim=2)
            s = (c.unsqueeze(-1) * u_hat).sum(dim=1)
            v = self.squash(s)
            b = b + (u_hat * v.unsqueeze(1)).sum(-1)

        return v

class CapsuleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d(1, 64, 3, padding=1)
        self.conv2 = nn.Conv3d(64, 128, 3, padding=1)
        self.primary = PrimaryCapsule()
        self.capsule = CapsuleLayer()
        self.fc = nn.Linear(16 * 16, 256)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.primary(x)
        x = self.capsule(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# ==========================================================
# 4. Multimodal Harmonization
# ==========================================================

class MultimodalFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj_caps = nn.Linear(256, PROJECTION_DIM)
        self.proj_clin = nn.Linear(CLINICAL_DIM, PROJECTION_DIM)
        self.proj_gen = nn.Linear(GENOMIC_DIM, PROJECTION_DIM)
        self.fc = nn.Linear(PROJECTION_DIM * 3, FUSION_DIM)

    def forward(self, caps, clin, gen):
        z1 = self.proj_caps(caps)
        z2 = self.proj_clin(clin)
        z3 = self.proj_gen(gen)
        z = torch.cat([z1, z2, z3], dim=1)
        return F.relu(self.fc(z))

# ==========================================================
# 5. Classification + Retrieval
# ==========================================================

class DiagnosticHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(FUSION_DIM, 128)
        self.fc2 = nn.Linear(128, 64)
        self.out = nn.Linear(64, NUM_CLASSES)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        logits = self.out(x)
        return logits

# ==========================================================
# 6. Full Model
# ==========================================================

class PrivMedCaps(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = CapsuleCNN()
        self.fusion = MultimodalFusion()
        self.head = DiagnosticHead()

    def forward(self, mri, clin, gen):
        caps = self.encoder(mri)
        fused = self.fusion(caps, clin, gen)
        logits = self.head(fused)
        return logits

# ==========================================================
# 7. Privacy Noise
# ==========================================================

def add_privacy_noise(model):
    with torch.no_grad():
        for param in model.parameters():
            noise = torch.normal(0, 1.0 / PRIVACY_EPSILON, size=param.shape).to(param.device)
            param.add_(noise)

# ==========================================================
# 8. Federated Training Simulation
# ==========================================================

def federated_training():
    global_model = PrivMedCaps().to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    for round in range(5):
        client_models = []
        for client in range(CLIENTS):
            local_model = PrivMedCaps().to(DEVICE)
            local_model.load_state_dict(global_model.state_dict())
            optimizer = torch.optim.Adam(local_model.parameters(), lr=LEARNING_RATE)
            dataset = BrainDataset(20)
            loader = DataLoader(dataset, batch_size=BATCH_SIZE)

            for _ in range(LOCAL_EPOCHS):
                for mri, clin, gen, label in loader:
                    mri = mri.to(DEVICE)
                    clin = clin.to(DEVICE)
                    gen = gen.to(DEVICE)
                    label = label.to(DEVICE)

                    optimizer.zero_grad()
                    output = local_model(mri, clin, gen)
                    loss = criterion(output, label)
                    loss.backward()
                    optimizer.step()

            add_privacy_noise(local_model)
            client_models.append(local_model.state_dict())

        # Aggregation
        new_state = global_model.state_dict()
        for key in new_state.keys():
            new_state[key] = torch.stack([client_models[i][key] for i in range(CLIENTS)], 0).mean(0)

        global_model.load_state_dict(new_state)
        print(f"Federated Round {round+1} completed.")

    return global_model

# ==========================================================
# 9. Evaluation
# ==========================================================

def evaluate(model):
    model.eval()
    dataset = BrainDataset(50)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE)
    correct = 0
    total = 0

    with torch.no_grad():
        for mri, clin, gen, label in loader:
            mri = mri.to(DEVICE)
            clin = clin.to(DEVICE)
            gen = gen.to(DEVICE)
            label = label.to(DEVICE)

            output = model(mri, clin, gen)
            pred = torch.argmax(output, dim=1)
            correct += (pred == label).sum().item()
            total += label.size(0)

    print("Accuracy:", correct / total)

# ==========================================================
# 10. Main Execution
# ==========================================================

if __name__ == "__main__":
    print("Starting PrivMed-Caps Training...")
    model = federated_training()
    evaluate(model)