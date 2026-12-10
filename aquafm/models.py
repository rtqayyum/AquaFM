"""Reference-inspired numeric-token implementation; parity with released code remains to be checked."""
import torch
from torch import nn

class RMSNorm(nn.Module):
    def __init__(self,d): super().__init__(); self.w=nn.Parameter(torch.ones(d))
    def forward(self,x): return self.w*x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)

class Trend(nn.Module):
    def __init__(self,L):
        super().__init__(); self.gates=nn.ModuleList([nn.Linear(L,L),nn.Linear(L,L)]); self.conv=nn.Conv2d(2,64,1); self.fuse=nn.Conv2d(64,1,1)
    def forward(self,x,s):
        a=torch.stack([v*torch.softmax(torch.relu(g(v)),dim=-1) for g,v in zip(self.gates,[x,s])],dim=1)
        return x+self.fuse(torch.relu(self.conv(a))).squeeze(1)

class Encoder(nn.Module):
    def __init__(self,L):
        super().__init__(); self.proj=nn.Linear(L,L); self.norm=RMSNorm(L)
        self.convs=nn.ModuleList([nn.Conv2d(1,64,(3,1),padding=(d,0),dilation=(d,1)) for d in [1,2,4]])
        self.fuse=nn.ModuleList([nn.Conv2d(64,1,1) for _ in range(3)]); self.grus=nn.ModuleList([nn.GRU(L,12,batch_first=True) for _ in range(3)])
        self.mix=nn.Linear(36,12); self.norm2=RMSNorm(12); self.ff=nn.Sequential(nn.Linear(12,48),nn.ReLU(),nn.Linear(48,12))
    def forward(self,x,raw):
        y=self.norm(self.proj(x)).unsqueeze(1)
        features=[g(f(torch.relu(c(y))).squeeze(1)+raw)[0] for c,f,g in zip(self.convs,self.fuse,self.grus)]
        h=self.mix(torch.cat(features,-1)); return h+self.ff(self.norm2(h))

BACKBONES={'gpt2':'openai-community/gpt2','gpt2_random':'openai-community/gpt2','qwen':'Qwen/Qwen2.5-0.5B','smollm':'HuggingFaceTB/SmolLM2-135M'}

class AquaFM(nn.Module):
    def __init__(self,L,kind='encoder',depth=2,revision=None,ablation='full'):
        super().__init__(); self.kind=kind; self.ablation=ablation; self.trend=Trend(L); self.encoder=Encoder(L); self.backbone=None
        if kind=='encoder': self.head=nn.Sequential(nn.Linear(12,32),nn.ReLU(),nn.Linear(32,1)); return
        from transformers import AutoConfig, AutoModel
        source=BACKBONES[kind]
        if not revision: raise ValueError('Backbone revision must be pinned')
        cfg=AutoConfig.from_pretrained(source,revision=revision,local_files_only=True,trust_remote_code=False)
        cfg.num_hidden_layers=depth; cfg.use_cache=False
        self.backbone=(AutoModel.from_config(cfg,trust_remote_code=False) if kind=='gpt2_random' else AutoModel.from_pretrained(source,config=cfg,revision=revision,local_files_only=True,trust_remote_code=False))
        width=cfg.hidden_size
        # Numerical embeddings bypass vocabulary token embeddings. Do not train unused vocabulary weights.
        self.backbone.set_input_embeddings(nn.Embedding(1,width)); self.backbone.get_input_embeddings().weight.requires_grad_(False)
        self.raw=nn.Linear(L,width//2); self.enc=nn.Linear(12,width-width//2); self.head=nn.Sequential(nn.Linear(width,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,x,s):
        h=self.encoder(self.trend(x,s),x)
        if self.backbone is not None:
            tokens=torch.cat((self.raw(x),self.enc(h)),dim=-1); h=self.backbone(inputs_embeds=tokens,use_cache=False,return_dict=True).last_hidden_state
        return self.head(h).squeeze(-1)
    def freeze_attention(self):
        if self.backbone is not None:
            for n,p in self.backbone.named_parameters():
                if any(q in n for q in ('.attn.','.self_attn.')): p.requires_grad_(False)

class LSTM(nn.Module):
    def __init__(self,L): super().__init__(); self.r=nn.LSTM(1,32,batch_first=True); self.h=nn.Linear(32,1)
    def forward(self,x,s):
        B,N,L=x.shape; h=self.r(x.reshape(B*N,L,1))[0][:,-1]; return self.h(h).reshape(B,N)
    def freeze_attention(self): pass

class CNN(nn.Module):
    def __init__(self,L): super().__init__(); self.net=nn.Sequential(nn.Conv1d(1,32,3,padding=1),nn.ReLU(),nn.Conv1d(32,32,3,padding=1),nn.ReLU(),nn.Flatten(),nn.Linear(32*L,1))
    def forward(self,x,s):
        B,N,L=x.shape; return self.net(x.reshape(B*N,1,L)).reshape(B,N)
    def freeze_attention(self): pass

def build_model(c,kind,depth,revision=None):
    return {'lstm':LSTM,'cnn':CNN}[kind](c['lookback']) if kind in ('lstm','cnn') else AquaFM(c['lookback'],kind,depth,revision)
