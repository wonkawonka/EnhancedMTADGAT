"""Project research variants, not reproductions of published models."""
import torch
from torch import nn
from src.models.rcr import RCRBackbone, condition_features

class ConditionalReconstruction(RCRBackbone):
    """Continuous controls modulate temporal features; raw inputs otherwise unchanged."""
    def __init__(self, enabled=True, **kwargs):
        super().__init__(7, **kwargs)
        self.enabled = enabled
        h = self.fusion.out_features
        self.condition = nn.Sequential(nn.Linear(8, h), nn.GELU(), nn.Linear(h, 2*h))
        # Same additional parameter count in enabled/constant-condition control.
    def forward(self, x):
        h = self.encode_temporal(self.embed(x))
        q = condition_features(x, 1, 2)
        if not self.enabled:
            q = torch.zeros_like(q)
        scale, bias = self.condition(q).chunk(2, -1)
        return self.decoder(h * (1 + torch.tanh(scale[:, None])) + bias[:, None])

def corrupt(x, kind, generator=None):
    """Zeros are missing-input tokens; original clean x is never modified."""
    z=x.clone(); b,t,d=x.shape
    if kind=='time':
        width=max(1,t//4)
        start=torch.randint(t-width+1,(b,),device=x.device,generator=generator)
        mask=(torch.arange(t,device=x.device)[None,:]>=start[:,None]) & (torch.arange(t,device=x.device)[None,:]<start[:,None]+width)
        z[mask]=0
    elif kind=='variable':
        target=torch.randint(d,(b,),device=x.device,generator=generator)
        z[torch.arange(b,device=x.device),:,target]=0
    else: raise ValueError(kind)
    return z

def loo_predict(model,x):
    """Mask a target's whole window BEFORE graph/temporal encoding; no clean context path."""
    predictions=[]
    for j in range(x.shape[-1]):
        masked=x.clone();masked[:,:,j]=0
        predictions.append(model(masked)[:,:,j])
    return torch.stack(predictions,-1)
