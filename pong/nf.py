import torch
import torch.nn as nn
from torch.nn import functional as F

torch.manual_seed(0)

# Scale Network
class ScaleNet(nn.Module):
    def __init__(self, hidden_dim=32, condition_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),  # Output: scale
        )

        self.net[-1].weight.data.zero_()
        self.net[-1].bias.data.zero_()

    def forward(self, x):
        return self.net(x)  # Output shape: [batch_size, 1]

# Shift Network
class ShiftNet(nn.Module):
    def __init__(self, hidden_dim=32, condition_dim=6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),  # Output: shift
        )

        self.net[-1].weight.data.zero_()
        self.net[-1].bias.data.zero_()

    def forward(self, x):
        return self.net(x)  # Output shape: [batch_size, 1]


# ---------- Affine Coupling Layer ----------
class AffineCoupling(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale_net = ScaleNet()
        self.shift_net = ShiftNet()

    def forward(self, x, condition):

        scale = self.scale_net(condition)
        shift = self.shift_net(condition)
        
        y = x * torch.exp(scale) + shift
 
        log_det_jacobian = scale.squeeze(1)
        return y, log_det_jacobian

    def inverse(self, y, condition):
        
        scale = self.scale_net(condition)
        shift = self.shift_net(condition)
      
        x = (y - shift) * torch.exp(-scale)

        log_det_jacobian = -scale.squeeze(1)
        
        return x, log_det_jacobian

# ---------- Flow Model ----------
class NormalizingFlow(nn.Module):
    def __init__(self, num_layers=10):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            self.layers.append(AffineCoupling())

    def forward(self, a, condition):
        log_det = torch.zeros(a.shape[0], device=a.device)  # Initialize log_det
        a = torch.clamp(a, -1.0 + 1e-6, 1.0 - 1e-6)
        #log_det += torch.sum(-torch.log(1 - a**2), dim=1)  # Adjust for tanh scaling
        log_det -= torch.log(1 - a**2)  # Adjust for tanh scaling

        a = torch.atanh(a)  # Apply inverse tanh
        for layer in self.layers:
            a, ldj = layer(a, condition)
         
            log_det += ldj

        return a, log_det

    def inverse(self, z, condition):
        log_det = torch.zeros(z.shape[0], device=z.device)  # Initialize log_det
        for layer in reversed(self.layers):
            z, ldj = layer.inverse(z, condition)
            log_det -= ldj
        
        z = torch.tanh(z).squeeze(1)  # Apply tanh first
        #log_det -= torch.sum(torch.log(1.0 - z**2 + 1e-6))
        log_det -= torch.log(1.0 - z**2 + 1e-6)
       
        return z, log_det

    def log_prob(self, z, log_det=None):
        #log_prob_z = -0.5 * torch.sum(z**2, dim=1) - 0.5 * z.shape[1] * torch.log(torch.tensor(2 * torch.pi))
        log_prob_z = -0.5 * z**2 - 0.5 * torch.log(torch.tensor(2 * torch.pi))
        return log_prob_z + log_det
