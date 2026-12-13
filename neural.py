"""Optional PyTorch retraining for the convolutional and Fourier controls."""
import argparse

from reproduce import augment, basis, group, inputs, project, report, split
import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn
from torch.nn import functional as F

WIDTH = 16
SEEDS = (417, 921, 1151)
BATCH = 64
EPOCHS = 48

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv3d(WIDTH,WIDTH,3,padding=1)
        self.mix=nn.Conv3d(WIDTH,WIDTH,1)
    def forward(self,z,mask):
        return (z+self.mix(F.silu(self.conv(z))))*mask

class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip=nn.Conv3d(2,1,3,padding=1,bias=False)
        self.start=nn.Conv3d(4,WIDTH,1)
        self.blocks=nn.ModuleList([Block() for _ in range(3)])
        self.head=nn.Conv3d(WIDTH,1,1,bias=False)
    def forward(self,x):
        mask=x[:,2:3]
        z=self.start(x)*mask
        for b in self.blocks:z=b(z,mask)
        d=self.skip(x[:,:2])+self.head(z)
        mu=(d*mask).sum((2,3,4),keepdim=True)/mask.sum((2,3,4),keepdim=True)
        return (d-mu)*mask


class FourierLayer(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.w=nn.Parameter(torch.randn(72,w,w,2)/(2*w)**.5)
        self.mix=nn.Linear(w,w)
    def forward(self,x):
        # Retain z=-3,...,2; y=-3,...,2; x=0,1. Real inverse handles the conjugate half.
        a=torch.fft.rfftn(x,dim=(1,2,3),norm='ortho')
        ix=torch.tensor([0,1,2,-3,-2,-1])
        low=a[:,ix[:,None],ix[None,:],:2,:].reshape(x.shape[0],72,x.shape[-1])
        u=torch.bmm(low.transpose(0,1),torch.view_as_complex(self.w)).transpose(0,1).reshape(x.shape[0],6,6,2,x.shape[-1])
        out=torch.zeros_like(a)
        out[:,ix[:,None],ix[None,:],:2,:]=u
        y=torch.fft.irfftn(out,s=x.shape[1:4],dim=(1,2,3),norm='ortho')
        return self.mix(x)+y
class Fourier(nn.Module):
    def __init__(self,w=8):
        super().__init__()
        self.start=nn.Linear(4,w)
        self.blocks=nn.ModuleList(FourierLayer(w) for _ in range(3))
        self.head=nn.Sequential(nn.Linear(w,16),nn.GELU(),nn.Linear(16,1))
        self.skip=nn.Conv3d(2,1,3,padding=1,bias=False)
    def forward(self,x):
        m=x[:,2]
        u=self.start(x.movedim(1,-1))
        for layer in self.blocks:u=F.gelu(layer(u))
        y=self.skip(x[:,:2])[:,0]+self.head(u)[...,0]
        return (y-(y*m).sum((1,2,3),keepdim=True)/m.sum((1,2,3),keepdim=True))*m


def grid(array, mask):
    values = np.zeros((array.shape[1], *mask.shape), dtype=np.float32)
    values[:, mask] = array.T
    return values


def features(x, c, mask, scales, device):
    shape = (x.shape[1], *mask.shape)
    dist = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1, 1:-1]
    channels = np.stack((grid(x/scales[0], mask), grid(c/scales[1], mask),
                         np.broadcast_to(mask, shape),
                         np.broadcast_to(dist / dist.max(), shape)), axis=1)
    return torch.as_tensor(channels, dtype=torch.float32, device=device).contiguous(
        memory_format=torch.channels_last_3d)


def train(name, X, Y, mask, seed):
    torch.manual_seed(seed)
    cnn = name == "cnn"
    net = Correction() if cnn else Fourier()
    net.to(X.device)
    if cnn:
        net.to(memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=1.e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.00015)
    for epoch in range(EPOCHS):
        losses = []
        for idx in torch.randperm(len(X), device=X.device).split(BATCH):
            opt.zero_grad(set_to_none=True)
            batch = X[idx]
            if cnn:
                batch = batch.contiguous(memory_format=torch.channels_last_3d)
            estimate = net(batch)
            if cnn:
                estimate = estimate[:, 0]
            loss = F.mse_loss(estimate, Y[idx]) * (mask.size / mask.sum())
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            losses.append(loss.detach())
        schedule.step()
        if (epoch + 1) % 12 == 0:
            print(name, seed, epoch+1, "training MSE", torch.stack(losses).mean().item())
    return net.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("cnn", "fourier"))
    parser.add_argument("--cpu", action="store_true", help="Use the CPU for the CNN")
    args = parser.parse_args()
    use_gpu = args.model == "cnn" and not args.cpu and torch.cuda.is_available()
    device = "cuda" if use_gpu else "cpu"
    torch.set_num_threads(1 if use_gpu else 4)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    data = inputs()
    mask = data["mask"]
    x, c, f, _, _ = split(data, "cal")
    test = split(data, "test")
    g = group(mask)
    _, _, U, B, _ = basis(x, f, c, g)
    scales = [np.sqrt(np.mean(t*t)) for t in (x, c, c-f)]
    X = features(augment(x,g), augment(c,g), mask, scales, device)
    Y = torch.as_tensor(grid(augment(c-f,g)/scales[2], mask), device=device)
    models = [train(args.model, X, Y, mask, seed) for seed in SEEDS]
    X_test = features(augment(test[0],g), augment(test[1],g), mask, scales, device)
    predictions = []
    with torch.inference_mode():
        for model in models:
            out = torch.cat([model(b) for b in X_test.split(BATCH)])
            if args.model == "cnn":
                out = out[:, 0]
            responses = out.cpu().numpy()[:, mask].T.astype(float) * scales[2]
            views = np.split(responses, len(g), axis=1)
            aligned = [z[np.argsort(p)] for p, z in zip(g, views)]
            predictions.append(test[1] - np.mean(aligned, axis=0))
    raw = np.mean(predictions, axis=0)
    print("Method                   E2 (%)      Work (%)   Overlap (%)")
    report(args.model, raw, test)
    report("projected", project(raw, test[0], U, B), test)


if __name__ == "__main__":
    main()
