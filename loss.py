import torch
import torch.nn as nn
import torch.nn.functional as F

class lossAV(nn.Module):
    def __init__(self):
        super(lossAV, self).__init__()
        self.criterion = nn.BCELoss()
        self.FC = nn.Linear(128, 2)

    def forward(self, x, labels=None, r=1):
        x = x.squeeze(1)
        x = self.FC(x)
        if labels is None:
            predScore = x[:, 1]
            predScore = predScore.t()
            predScore = predScore.view(-1).detach().cpu().numpy()
            return predScore
        else:
            x1 = x / r
            x1 = F.softmax(x1, dim=-1)[:, 1]
            nloss = self.criterion(x1, labels.float())
            predScore = F.softmax(x, dim=-1)
            predLabel = torch.round(F.softmax(x, dim=-1))[:, 1]
            correctNum = (predLabel == labels).sum().float()
            return nloss, predScore, predLabel, correctNum


class lossV(nn.Module):
    def __init__(self):
        super(lossV, self).__init__()
        self.criterion = nn.BCELoss()
        self.FC = nn.Linear(128, 2)

    def forward(self, x, labels, r=1):
        x = x.squeeze(1)
        x = self.FC(x)

        x = x / r
        x = F.softmax(x, dim=-1)

        nloss = self.criterion(x[:, 1], labels.float())
        return nloss


class DisentanglementLoss(nn.Module):
    def __init__(self, beta=1.0, gamma=0.1):
        super(DisentanglementLoss, self).__init__()
        self.beta = beta    # Weight for MI between Z_irrelevant and Audio
        self.gamma = gamma  # Weight for MI between Z_relevant and Z_irrelevant

        # Discriminators for MI estimation
        self.disc_relevant_audio = nn.Sequential(
            nn.Linear(64 + 128, 128),  # 64 (relevant) + 128 (audio)
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

        self.disc_irrelevant_audio = nn.Sequential(
            nn.Linear(64 + 128, 128),  # 64 (irrelevant) + 128 (audio)
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

        self.disc_relevant_irrelevant = nn.Sequential(
            nn.Linear(64 + 64, 128),   # 64 (relevant) + 64 (irrelevant)
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def estimate_mutual_information(self, x, y, discriminator):
        # Ensure proper tensor dimensions
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if y.dim() == 2:
            y = y.unsqueeze(0)

        # Average over time if time dimension exists
        if x.dim() > 2:
            x = x.mean(dim=1)
        if y.dim() > 2:
            y = y.mean(dim=1)

        # Positive samples: pairs from same index
        pos_samples = torch.cat([x, y], dim=1)
        pos_scores = discriminator(pos_samples)

        batch_size = x.size(0)
        if batch_size == 1:
            # For batch size 1, skip negative sampling
            return torch.tensor(0.1, device=x.device)
        else:
            # Negative samples: shuffled pairs
            neg_indices = torch.randperm(batch_size)
            neg_samples = torch.cat([x, y[neg_indices]], dim=1)
            neg_scores = discriminator(neg_samples)

            temperature = 1.0
            pos_exp = torch.exp(pos_scores / temperature)
            neg_exp = torch.exp(neg_scores / temperature)

            denominator = pos_exp + neg_exp.sum(dim=0, keepdim=True)
            mi_est = torch.mean(torch.log(pos_exp / denominator))

            return mi_est

        # Alternative InfoNCE-style MI estimate:
        # mi_est = torch.mean(torch.log(pos_scores + 1e-8) + torch.log(1 - neg_scores + 1e-8))
        # return mi_est

    def forward(self, z_relevant, z_irrelevant, audio_embed):
        # 1. Maximize MI(Z_relevant, Audio)
        mi_relevant_audio = self.estimate_mutual_information(
            z_relevant, audio_embed, self.disc_relevant_audio)

        # 2. Minimize MI(Z_irrelevant, Audio)
        mi_irrelevant_audio = self.estimate_mutual_information(
            z_irrelevant, audio_embed, self.disc_irrelevant_audio)

        # 3. Minimize MI(Z_relevant, Z_irrelevant)
        mi_relevant_irrelevant = self.estimate_mutual_information(
            z_relevant, z_irrelevant, self.disc_relevant_irrelevant)

        # Total loss: maximize (use negative), minimize (positive)
        total_loss = -mi_relevant_audio + self.beta * mi_irrelevant_audio + self.gamma * mi_relevant_irrelevant

        return total_loss, mi_relevant_audio, mi_irrelevant_audio, mi_relevant_irrelevant
