# SPDX-License-Identifier: Apache-2.0
"""Yuzu-TTS Pico. Sparse layers and parallel low-rank paths. Modified from Mini v1 for the single released voice. Reader, mixed-phase vocoder and pitch/detail controls."""
import torch,math
from torch import nn
from torch.nn import functional as F
# SPDX-License-Identifier: Apache-2.0
import warnings
class Sparse(nn.Module):
    """One independent scalar per edge. Optional parallel low-rank branch."""
    exact=False
    def __init__(self,i,o,rank=0,bias=True):
        super().__init__()
        self.shape=(o,i)
        self.values=nn.Parameter(torch.empty(0))
        self.register_buffer('cols',torch.empty(0,dtype=torch.uint8 if i<=256 else torch.int16))
        self.register_buffer('crow',torch.empty(o+1,dtype=torch.int32))
        self.bias=nn.Parameter(torch.empty(o)) if bias else None
        if rank:
            self.down=nn.Parameter(torch.empty(rank,i))
            self.up=nn.Parameter(torch.empty(o,rank))
    def _load_from_state_dict(self,data,prefix,*args):
        n=data[prefix+'values'].numel()
        self.values=nn.Parameter(self.values.new_empty(n))
        self.cols.resize_(n)
        super()._load_from_state_dict(data,prefix,*args)
    def matrix(self):
        # Compatibility mode only. This scratch matrix lasts for one operation.
        w=self.values.new_zeros(self.shape)
        rows=torch.arange(self.shape[0]).repeat_interleave(self.crow.diff())
        w[rows,self.cols.int()]=self.values
        if hasattr(self,'down'):
            w+=torch.from_numpy((self.down.detach().numpy().T@self.up.detach().numpy().T).T)
        return w
    def forward(self,x):
        if self.exact:return F.linear(x,self.matrix(),self.bias)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='Sparse CSR tensor support is in beta state.*')
            w=torch.sparse_csr_tensor(self.crow,self.cols.int(),self.values,size=self.shape)
        flat=x.reshape(-1,self.shape[1])
        y=torch.sparse.mm(w,flat.T.contiguous()).T
        if hasattr(self,'down'):
            y=y+F.linear(F.linear(flat,self.down),self.up)
        if self.bias is not None:y=y+self.bias
        return y.reshape(*x.shape[:-1],self.shape[0])

class AlignedFF(nn.Sequential):
    def forward(self,x):
        norm,up,act,down=self
        if not up.exact:return super().forward(x)
        x=norm(x)
        p=2*down.shape[0]-up.shape[0]
        if x.numel()//x.size(-1)<=3:
            y=F.linear(x,F.pad(up.matrix(),(0,0,0,p)),F.pad(up.bias,(0,p)))
        else:y=F.pad(up(x),(0,p))
        return F.linear(act(y),F.pad(down.matrix(),(0,p)),down.bias)

class Sentence(nn.Module):
    """Bidirectional GRU with sparse input projections."""
    def __init__(self):
        super().__init__()
        for suffix in ('','_reverse'):
            setattr(self,'ih'+suffix,Sparse(144,288,bias=False))
            for key,shape in [('weight_hh',(288,96)),('bias_hh',(288,)),('bias_ih',(288,))]:
                setattr(self,key+'_l0'+suffix,nn.Parameter(torch.empty(shape)))
    def forward(self,x):
        if self.ih.exact:
            weights=[]
            for s in ('','_reverse'):
                weights.append(getattr(self,'ih'+s).matrix())
                weights.extend(getattr(self,k+'_l0'+s) for k in ('weight_hh','bias_ih','bias_hh'))
            return torch._VF.gru(x,x.new_zeros(2,len(x),96),weights,True,1,0.,False,True,True)
        outs=[]
        for suffix in ('','_reverse'):
            u=getattr(self,'ih'+suffix)(x)+getattr(self,'bias_ih_l0'+suffix)
            wh=getattr(self,'weight_hh_l0'+suffix)
            bh=getattr(self,'bias_hh_l0'+suffix)
            h=x.new_zeros(len(x),96)
            states=[]
            for j in (u.flip(1) if suffix else u).unbind(1):
                rt,zt,nt=j.chunk(3,1)
                r,z,n=F.linear(h,wh,bh).chunk(3,1)
                g=(zt+z).sigmoid()
                n=(nt+(rt+r).sigmoid()*n).tanh()
                h=(h-n)*g+n
                states.append(h)
            outs.append(torch.stack(states[::-1] if suffix else states,1))
        return torch.cat(outs,-1),None

class Block(nn.Module):
    def __init__(self,c,d,h,k=7):
        super().__init__()
        self.conv=nn.Conv1d(c,c,k,padding=k//2*d,groups=c,dilation=d)
        self.ff=AlignedFF(nn.LayerNorm(c),Sparse(c,h,3 if c==176 else 0),nn.SiLU(),Sparse(h,c,3 if c==176 else 0))
    def forward(self,x):
        return x+self.ff(self.conv(x.transpose(1,2)).transpose(1,2))
def stack(c,widths,*ds):
    return nn.Sequential(*(Block(c,d,h) for d,h in zip(ds,widths,strict=True)),nn.LayerNorm(c))
class Symbols(nn.Embedding):
    # ID zero is a fixed zero vector. No trainable padding row.
    def forward(self,idx):
        return F.embedding(idx,F.pad(self.weight,(0,0,1,0)))

class Read(nn.Module):
    def __init__(self):
        super().__init__()
        self.phone=Symbols(71,144)
        self.tag=Symbols(7,144)
        self.speaker=nn.Parameter(torch.zeros(144))
        self.text=stack(144,(230, 230, 230, 230),1,2,1,3)
        self.sentence=Sentence()
        self.proj=Sparse(192,144)
        self.norm=nn.LayerNorm(144)
        self.pros=nn.Sequential(Sparse(144,96),nn.SiLU(),nn.Linear(96,4))
        self.cue=nn.Linear(4,144)
        self.frame=Sparse(144+6,176,4)
        self.trunk=stack(176,(310, 306, 289, 268, 246),1,2,4,1,2)
        self.head=Sparse(176,80,4)
def position(local,total):
    u=(local+.5)/total
    return torch.stack([2*u-1,torch.cos(u*math.pi),torch.sin(u*math.pi),torch.exp(-local*.35),torch.exp((local+1-total)*.35),torch.log(total)/3],-1)

class Reader(Read):
    def __init__(self,variant,symbols):
        super().__init__()
        assert variant=='F'
        self.feedback=self.context=True
        self.orthogonal=variant in ('F','G')
        self.clause=variant=='G'
        self.passes=3
        self.frame_passes=2
        if self.feedback:
            self.track=nn.Sequential(nn.LayerNorm(176),Sparse(176,96,4),nn.SiLU(),nn.Linear(96,3))
            self.condition=nn.Sequential(nn.Linear(3,48),nn.SiLU(),Sparse(48,352,4))
        if self.context:
            stress=torch.zeros(72,dtype=torch.long)
            for ph,i in symbols.items():
                if ph[-1].isdigit():stress[i]=1+int(ph[-1])
            self.register_buffer('stress',stress)
            self.emph=Symbols(3,144)
            self.syntax=nn.Linear(8,144)
            self.probe=Sparse(144,3*80,bias=False)
            self.out=Sparse(80,144)
            self.post=nn.LayerNorm(144)
            self.ctrl=nn.Sequential(Sparse(144,64),nn.SiLU(),nn.Linear(64,3))
            self.restore=nn.Linear(3,144)
            if self.clause:
                self.ending=nn.Linear(6,144,bias=False)
                self.endctrl=nn.Linear(6,3,bias=False)
                nn.init.zeros_(self.endctrl.weight)
    def plan(self,ids,tags,sp):
        mask=(ids!=0)
        n=ids.shape[1]
        # Count real words, excluding padding even in mixed-length batches.
        start=(tags==7).float()
        word=start.cumsum(1)
        after=word[:,-1:]-word
        u=word/word[:,-1:].clamp_min(1)
        mark=((tags>=3)&(tags<=6))
        # Signed distances to the nearest phrase boundary on either side.
        ar=torch.arange(n,device=ids.device).expand_as(ids)
        left=ar-torch.where(mark,ar,0).cummax(1).values
        right=torch.where(mark,ar,n+99).flip(1).cummin(1).values.flip(1)-ar
        cues=torch.stack((u,1-u,(-word/2).exp(),(-after/2).exp(),(-left/10).exp(),(-right/10).exp(),
            (tags==5).any(1,True).expand_as(ids).float(),(tags==6).any(1,True).expand_as(ids).float()),-1)
        x=self.phone(ids)+self.tag(tags)+self.speaker
        x=(x+.35*self.emph(self.stress[ids])+self.syntax(cues))*mask[:,:,None]
        for m in self.text:x=m(x)*mask[:,:,None]
        g,_=self.sentence(F.pad(x,(0,0,0,12)))
        h=self.norm(x+self.proj(g[:,:n]))
        b=len(ids)
        for _ in range(self.passes):
            q,k,v=self.probe(h).reshape(b,n,3,4,20).permute(2,0,3,1,4).unbind()
            logits=q@k.transpose(-2,-1)/math.sqrt(20)
            weights=logits.masked_fill(~mask[:,None,None,:],-1e4).softmax(-1)
            pooled=weights@v
            if self.orthogonal:
                unit=F.normalize(v,dim=-1,eps=1e-5)
                pooled=pooled-(pooled*unit).sum(-1,keepdim=True)*unit
            h=self.post(h+.6*self.out(pooled.transpose(1,2).reshape(b,n,80)))
        p=self.pros(h)
        delta=self.ctrl(h)
        if self.clause:delta=delta+self.endctrl(tail)
        p=torch.cat([p[:,:,:1],p[:,:,1:]+delta],-1)
        return h+self.cue(p)+self.restore(delta),p[:,:,0]+1.55,p
    def render(self,h,frames,pos,sp):
        x=h.gather(1,frames[:,:,None].expand(-1,-1,h.shape[-1]))
        x=self.frame(torch.cat([x,pos],-1))
        x=self.trunk[1](self.trunk[0](x))
        # Pitch, voicing and energy are predicted here, never supplied from a recording.
        p,v,e=self.track(x).unbind(-1)
        cues=torch.stack([p.tanh(),v.sigmoid()*2-1,e.tanh()],-1)
        gain,bias=self.condition(cues).chunk(2,-1)
        x=x*(1+.45*gain.tanh())+.5*bias
        for _ in range(self.frame_passes):x=x+.7*(self.trunk[2](x)-x)
        for i in range(3,len(self.trunk)):x=self.trunk[i](x)
        return self.head(x),p,v,e

class Patch(nn.Module):
    """Small frame-rate corrections. Zero output is identity. No waveform input at inference."""
    def __init__(self,kind):
        super().__init__()
        assert kind in ['A','B','C','D']
        self.kind=kind
        self.net=nn.Sequential(Sparse(165,52),nn.SiLU(),nn.Conv1d(52,52,3,padding=1),
                               nn.SiLU(),nn.Conv1d(52,52,3,padding=2,dilation=2),
                               nn.SiLU(),nn.Conv1d(52,80,1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,z,m,f,v,ph):
        level=m.amax(-1)
        cues=torch.stack([v,torch.log(f/205),level/4,ph[:,:,0],ph[:,:,1]],2)
        u=self.net[1](self.net[0](torch.cat([z,cues],2))).transpose(1,2)
        for i in range(2,len(self.net)):u=self.net[i](u)
        # Three correction endpoints are identically zero.
        a,b,c,d=u.split([19,39,19,3],1)
        u=torch.cat([F.pad(z,(0,0,0,1)) for z in (a,b,c)]+[d],1)
        active=ph[:,:,:1]*(level[:,:,None]+3).clamp(0,1)
        core=active*F.avg_pool1d(active.transpose(1,2),3,1,1).transpose(1,2)
        return u.transpose(1,2).tanh()*core

class Detail(nn.Module):
    def __init__(self):
        super().__init__()
        self.pre=Sparse(82,160)
        self.net=stack(160,(198, 163, 134, 173, 147),1,2,4,1,2)
        self.parts=[80,80,64,64,48,128,4*17,3,64,16]
        self.head=Sparse(160,sum(self.parts))
        self.register_buffer('win',torch.hann_window(720))
        self.register_buffer('small',torch.hann_window(240))
        hz=torch.linspace(0,12000,513)
        u=(torch.log1p(hz/650)/math.log1p(12000/650)*81-1).clamp(0,79)
        self.register_buffer('interp',(1-(u[None]-torch.arange(80)[:,None]).abs()).clamp_min(0))
        self.register_buffer('tilt',hz/12000)
        self.register_buffer('lifter',1/(1+torch.arange(1,49)/6))
    @staticmethod
    def up(z,r):
        # Source features sit at n * 240. Preserve their sample clock exactly.
        return F.interpolate(F.pad(z.transpose(1,2),(0,1),mode='replicate'),size=r*z.size(1)+1,mode='linear',align_corners=True).transpose(1,2)
    @staticmethod
    def ola(y,w,hop):
        n=w.numel()
        y=torch.fft.irfft(y,dim=-1)[...,:n]*w
        out=F.fold(y.transpose(1,2),(1,hop*(y.size(1)-1)+n),(1,n),stride=(1,hop))
        return out.flatten(1)[:,n//2:-n//2]/(3*n/(8*hop))
    def forward(self,m,f,v,sp,noise=None,ph=None,patch=None,amount=1.,report=False):
        b,t=m.shape[:2]
        z=self.net(self.pre(torch.cat([(m+3)/3,torch.log(f[:,:,None]/155)*2,v[:,:,None]],-1)))
        env,air,harm,fine,anti,res,sub,g,curve,edge=self.head(z).split(self.parts,-1)
        base=(m+.6*env)@self.interp-2.6
        bands=lambda u:F.interpolate(u,size=513,mode='linear',align_corners=True)
        # Smooth causal phase with independent antisymmetric and per-band corrections.
        cep=torch.fft.irfft(base,n=1024)
        c=2*cep[:,:,1:161]+F.pad(anti.tanh()*self.lifter,(0,112))
        # Short maximum-phase component.
        c=c-F.pad(edge.tanh()*self.lifter[:16]*1.6,(0,144))
        phase=torch.fft.rfft(F.pad(c,(1,863)),n=1024).imag+.95*bands(res.tanh())
        vv=v[:,:,None]
        mix=(bands(harm)+5*vv-1.85-3*self.tilt).sigmoid()
        # Let the model bridge a missed pitch detection in otherwise voiced context.
        tonal=mix*(vv+(1-vv)*.35*g[:,:,2:3].sigmoid())
        if getattr(self,'soft',False):
            # Keep the main vowel. Limit tone in weak uncertain frames.
            low=torch.sigmoid(-3*(m.amax(2,keepdim=True)+1.5))
            tonal=tonal*(1-low*(1-vv))
        if getattr(self,'guard',False):
            tonal=tonal*vv
        envh=base+.45*bands(fine.tanh())+g[:,:,0:1]
        amp=envh.clamp(-13,4).exp()*tonal
        envn=(m+.85*air)@self.interp[:,::4]-2.6+g[:,:,1:2]
        airamp=envn.clamp(-13,4).exp()*(1-tonal[:,:,::4])
        if getattr(self,'soft',False):
            f=F.pad(f[:,None],(1,1),mode='replicate')[:,0].unfold(1,3,1).median(-1).values
        if patch is not None:
            # Only touch synthesis parameters on detected vowels. Overlap-add softens edges.
            corr=patch(z,m,f,v,ph)*amount
            tone,airfix,angle,shape,switch=corr.split([20,20,20,20,3],-1)
            if patch.kind=='D':
                # Hill-climb B. Use its spare outputs for a bounded correction, keeping
                # the noise envelope at or below its original level on every bin.
                high=(self.tilt*5-.55).clamp(0,1)
                extra=switch[:,:,:1]*(1-vv)*mix
                amp=(tonal+.27*extra).clamp_min(0)*envh.clamp(-13,4).exp()
                amp=amp*(bands(tone)*(.085+.36*high)).exp()
                db=F.interpolate(airfix,size=129,mode='linear',align_corners=True)
                airamp=airamp*(db.clamp(max=0)*(.30+.44*high[::4])).exp()
            if patch.kind in ('B','C','D'):
                # Allow phase and harmonic detail to follow neighboring frames, retaining transients.
                def neighbor(u):
                    dif=u[:,1:]-u[:,:-1]
                    return .5*(F.pad(dif,(0,0,0,1))-F.pad(dif,(0,0,1,0)))
                phase=phase+.65*switch[:,:,1:2]*neighbor(phase).clamp(-1.3,1.3)+.78*bands(angle)
                amp=amp*bands(.25*shape).exp()
                curve=curve*(1-.65*switch[:,:,2:])
        pitch=self.up(f[:,:,None],240)[:,1:,0].contiguous()
        cycles=torch.cumsum(pitch/24000,1,dtype=torch.float64)
        phase0=(cycles-cycles.round()).float()
        count=torch.floor(11000/pitch)
        pulse=((2*count+1)*torch.sinc((2*count+1)*phase0)/torch.sinc(phase0)-1)/(2*count).sqrt()
        def spec(x,w,step,n):
            h=len(w)//2
            return torch.fft.rfft(F.pad(x,(h,h)).unfold(1,len(w),step)*w,n=n)
        # Half-frame corrections in 32 bands for changing vowel detail.
        micro=bands(curve.reshape(b,2*t,32).tanh())
        detail=F.pad(micro,(0,0,0,1))
        env2=self.up(amp,2)*(.35*detail).exp()
        voiced=self.ola(spec(pulse,self.win,120,1024)*torch.polar(env2,self.up(phase,2)),self.win,120)
        if noise is None:noise=torch.randn_like(pulse)
        sub=sub.reshape(b,4*t,17)
        detail=F.interpolate(sub[:,:,:16],size=129,mode='linear',align_corners=True)+sub[:,:,16:]
        noise_scale=self.up(airamp,4)*F.pad(detail.tanh(),(0,0,0,1)).exp()
        breath=self.ola(spec(noise,self.small,60,256)*noise_scale,self.small,60)
        if report:return voiced,breath,corr if patch is not None else None
        return voiced+breath

def network():
    m=nn.Sequential(nn.Conv1d(15,24,5,padding=2),nn.SiLU(),
        nn.Conv1d(24,20,5,dilation=3,padding=6),nn.SiLU(),nn.Conv1d(20,2,1))
    nn.init.zeros_(m[-1].weight);nn.init.zeros_(m[-1].bias)
    return m
def avg(x,k):
    return F.avg_pool1d(x[:,None],k,1,k//2,count_include_pad=False)[:,0]
def cues(m,f,v,ph):
    bands=(m.reshape(*m.shape[:2],8,10).mean(-1)+3)/3
    u=(f-205)/80
    return torch.cat([bands,ph,torch.stack([u,v,avg(u,9),avg(v,7),avg(u,21)],-1)],-1).transpose(1,2)
class Adjustment(nn.Module):
    def __init__(self,kind,knee=282.,amount=.73):
        super().__init__()
        self.kind=kind
        self.register_buffer('knee',torch.tensor(float(knee)))
        self.register_buffer('amount',torch.tensor(float(amount)))
        self.register_buffer('blend',torch.tensor(0.))
        self.patch=Patch('D')
        self.pitch=network() if kind in 'AC' else None
        self.quality=network() if kind in 'BC' else None
        if kind=='A':self.patch.requires_grad_(False)
    def contour(self,x,f,v):
        if self.pitch is None:return f
        out=self.pitch(x).tanh()
        # Soft knee, followed by a positive slope. Keep movement on upper notes.
        d=f-self.knee
        above=torch.where(d>24,d,torch.relu(d+24).square()/96)
        # Share some pitch change across a syllable. A constant ratio in a short
        # neighborhood preserves more relative movement than compressing each peak alone.
        voiced=v.clamp(.05,1)
        frac=avg((above/f)*voiced,15)/avg(voiced,15)
        region=((f-210)/65).clamp(0,1)
        above=above+self.blend*region*(f*frac-above)
        slope=self.amount+.063*avg(out[:,0],11)
        offset=avg(out[:,1],7)*3.8*v*((335-f)/70).clamp(0,1)
        return (f-slope*above+offset).clamp(65,460)
    def prepare(self,args):
        m,f,v,sp,noise,ph=args
        x=cues(m,f,v,ph)
        pitch=self.contour(x,f,v)
        voice=v
        if self.quality is not None:
            z=self.quality(x)
            active=ph[:,:,0]*avg(ph[:,:,0],3)*(m.amax(-1)+3).clamp(0,1)
            high=((f-220)/105).clamp(0,1)
            amt=(.10+.76*high)*active
            voice=v+amt*(1-v)*torch.sigmoid(z[:,0]-1.3)
            # Small frequency-dependent shift of the input envelope, strongest on high vowels.
            tilt=torch.linspace(-.3,1,80,device=m.device)
            m=m+(.16*amt*z[:,1].tanh())[:,:,None]*tilt
        return m,pitch,voice,sp,noise,ph

def flags(symbols):
    lut=torch.zeros(72,2)
    for s,i in symbols.items():
        lut[i]=torch.tensor([float(s[-1].isdigit()),float(s.endswith('1'))])
    return lut

