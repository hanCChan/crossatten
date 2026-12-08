"""Paper-specific networks and optimizer math; no HStem training dependencies."""
from shen_tifs22_native import Residual, torch, nn, F
import math


class WiSigCNN(nn.Module):
    """Exact five-convolution network in official d003/d004 create_net()."""
    def __init__(self, classes, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.convs = nn.ModuleList([nn.Conv2d(1, 8, (3, 2)), nn.Conv2d(8, 16, (3, 2)), nn.Conv2d(16, 16, (3, 2)), nn.Conv2d(16, 32, (3, 1)), nn.Conv2d(32, 16, (3, 1))])
        self.dense1 = nn.Linear(256, 100)
        self.dense2 = nn.Linear(100, 80)
        self.dropout = nn.Dropout(.5)
        self.classifier = nn.Linear(80, classes)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        if x.shape[1:] != (2, 256):
            raise ValueError('WiSig native input is [B,2,256]')
        x = x.transpose(1, 2).unsqueeze(1)
        for index, conv in enumerate(self.convs):
            x = F.relu(conv(F.pad(x, (0, 1, 1, 1) if index < 3 else (0, 0, 1, 1))))
            if index < 4:
                x = F.max_pool2d(x, (2, 2) if index == 2 else (2, 1))
        x = x.permute(0, 2, 3, 1).reshape(len(x), -1)
        x = F.relu(self.dense1(x))
        x = self.dropout(F.relu(self.dense2(x)))
        return self.classifier(x)

    def regularization(self):
        return .0001 * sum(layer.weight.square().sum() for layer in (self.dense1, self.dense2, self.classifier))


class LengthVersatileCNN(nn.Module):
    """Official TIFS23 FCN_model; all residual layers and online AWGN retained."""
    def __init__(self, classes=10, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.stem = nn.Conv2d(1, 64, 5, padding=2)
        self.blocks = nn.Sequential(Residual(64, 64), Residual(64, 64), Residual(64, 128, True), Residual(128, 128))
        self.classifier = nn.Linear(128, classes)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, cis):
        x = F.max_pool2d(F.relu(self.stem(cis)), 2)
        return self.classifier(self.blocks(x).mean((2, 3)))


def length_cis(x):
    z = torch.complex(x[:, 0].double(), x[:, 1].double())
    z = z / z.abs().square().mean(-1, keepdim=True).sqrt()
    spectrum = torch.fft.fft(z.unfold(-1, 64, 32), dim=-1) / 64
    spectrum = torch.fft.fftshift(spectrum, dim=-1).transpose(1, 2)
    x = torch.log10((spectrum[:, :, 1:] / spectrum[:, :, :-1]).abs().square()).float().unsqueeze(1)
    if not torch.isfinite(x).all():
        raise FloatingPointError('Nonfinite TIFS23 CIS')
    return x


class KerasAdam(torch.optim.Optimizer):
    """Legacy Keras Adam uses epsilon on the uncorrected second moment."""
    def __init__(self, params, lr=.001, beta1=.9, beta2=.999, eps=1e-7):
        super().__init__(params, dict(lr=lr, beta1=beta1, beta2=beta2, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            for parameter in group['params']:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                if not state:
                    state.update(step=0, m=torch.zeros_like(parameter), v=torch.zeros_like(parameter))
                state['step'] += 1
                m, v = state['m'], state['v']
                m.mul_(group['beta1']).add_(parameter.grad, alpha=1-group['beta1'])
                v.mul_(group['beta2']).addcmul_(parameter.grad, parameter.grad, value=1-group['beta2'])
                rate = group['lr'] * math.sqrt(1-group['beta2']**state['step']) / (1-group['beta1']**state['step'])
                parameter.addcdiv_(m, v.sqrt().add(group['eps']), value=-rate)
