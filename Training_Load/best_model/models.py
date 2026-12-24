"""Three-actuator inverse dynamics. Coordinate order throughout: AC, AF, BD."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import jacfwd, vmap


class RigidBody(nn.Module):
    def __init__(self, softplus_diagonal=False, inertia_floor=None):
        super().__init__()
        self.softplus_diagonal = softplus_diagonal
        self.inertia_floor = inertia_floor
        self.features = nn.Sequential(
            nn.Linear(3, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )
        self.diagonal = nn.Linear(128, 3)
        self.lower = nn.Linear(128, 3)
        self.gravity = nn.Linear(128, 3)
        nn.init.constant_(self.diagonal.bias, 1.0)

    def factors(self, q):
        """One sample. Return L for differentiation and (L, G) as auxiliary values."""
        h = self.features(q)
        logits = self.diagonal(h)
        diagonal = (F.softplus(logits) if self.softplus_diagonal else logits.relu()) + q.new_tensor(1e-4)
        a, b, c = diagonal.unbind()
        d, e, f = self.lower(h).unbind()
        z = torch.zeros_like(a)
        L = torch.stack((a, z, z, d, b, z, e, f, c)).reshape(3, 3)
        return L, (L, self.gravity(h))

    def forward(self, q, v, acc):
        # dL[s,i,j,r] = partial L_ij / partial q_r at sample s.
        dL, (L, gravity) = vmap(jacfwd(self.factors, has_aux=True))(q)
        mass = L @ L.mT
        if self.inertia_floor is not None:
            # Constant SI diagonal has zero configuration derivative.
            mass = mass + torch.diag(q.new_tensor(self.inertia_floor))
        partial = torch.einsum("bikr,bjk->bijr", dL, L)
        dM = partial + partial.transpose(1, 2)
        inertia = torch.einsum("bij,bj->bi", mass, acc)
        mdot_v = torch.einsum("bijr,br,bj->bi", dM, v, v)
        grad_T = 0.5 * torch.einsum("bijr,bi,bj->br", dM, v, v)
        return inertia + mdot_v - grad_T + gravity


class Stribeck(nn.Module):
    """Eq. (18), independently parameterized on each drive."""
    def __init__(self, scaled=False):
        super().__init__()
        # Initial physical values, before learning, in the configured SI coordinates.
        initial = torch.tensor([[0.1, 0.1, 0.02], [1., 1., 1.], [1., 1., 1.],
                                [0.5, 0.5, 0.5], [1., 1., 1.], [0.1, 0.1, 0.1]])
        if scaled:
            self.register_buffer("speed_scale", torch.ones(3))
            self.register_buffer("effort_scale", torch.ones(3))
            # Dimensionless initial values for vs, ds, a, fs-fc, fc and fv.
            initial = torch.tensor([1., 1., 1., .2, .8, .05])[:, None].repeat(1, 3)
        self.raw = nn.Parameter(torch.log(torch.expm1(initial)))

    def coefficients(self):
        vs, ds, a, excess, fc, fv = (F.softplus(self.raw) + 1e-7).unbind()
        if hasattr(self, "speed_scale"):
            # Return the coefficients of Eq. (18) in the original SI coordinates.
            vs = vs * self.speed_scale
            excess = excess * self.effort_scale
            fc = fc * self.effort_scale
            fv = fv * self.effort_scale / self.speed_scale.pow(a)
        return dict(vs=vs, ds=ds, a=a, fs=fc + excess, fc=fc, fv=fv)

    def forward(self, v):
        p = self.coefficients()
        # Positive placeholder at v=0 keeps exponent gradients finite; sign(0)=0.
        speed = torch.where(v == 0, torch.ones_like(v), v.abs())
        # For exp(ds * log(speed/vs)) above exp(10), lambda rounds to zero.
        power = (p["ds"] * (speed.log() - p["vs"].log())).clamp(max=10.).exp()
        lam = torch.exp(-power)
        return v.sign() * (p["fc"] + (p["fs"] - p["fc"]) * lam
                           + p["fv"] * speed.pow(p["a"]))


class BasePINN(nn.Module):
    def __init__(self, scaled_friction=False, softplus_diagonal=False, inertia_floor=None):
        super().__init__()
        self.rigid = RigidBody(softplus_diagonal, inertia_floor)
        self.friction = Stribeck(scaled_friction)

    @classmethod
    def from_config(cls, cfg):
        if cfg.get('load_model'):
            return LoadedPINN(cfg)
        return cls(cfg.get("scaled_friction", False), cfg.get("softplus_diagonal", False), cfg.get("inertia_floor"))

    def forward(self, state):
        q, v, acc = state.split(3, dim=-1)
        return self.rigid(q, v, acc) + self.friction(v)


class CausalConv(nn.Conv1d):
    def forward(self, x):
        left = (self.kernel_size[0] - 1) * self.dilation[0]
        return super().forward(F.pad(x, (left, 0)))


def frequency_branch():
    layers = []
    inputs = 12  # [q, v, a, u_measured]
    for dilation, kernels in ((1, (3, 5)), (2, (5, 5)), (4, (5, 5)), (8, (5, 5))):
        for kernel in kernels:
            layers.extend((CausalConv(inputs, 25, kernel, dilation=dilation), nn.ReLU()))
            inputs = 25
    layers.append(nn.Conv1d(25, 3, 1))
    return nn.Sequential(*layers)


class ResidualTCN(nn.Module):
    def __init__(self):
        super().__init__()
        self.low = frequency_branch()
        self.high = frequency_branch()

    def forward(self, windows):
        return torch.cat((self.low(windows)[:, :, -1], self.high(windows)[:, :, -1]), dim=1)


def height_jac(q):
    # Project the differential of BD onto its direction. Geometry in m.
    ac, af, length = q.unbind(-1)
    x, z = ac.cos() - .2, ac.sin() + .225
    bc = (x*x+z*z).sqrt()
    angle = torch.atan2(z,x) - torch.acos((length**2+bc**2-1)/(2*length*bc))
    bx,bz = angle.cos(),angle.sin()
    tx,tz = length*bx-x,length*bz-z
    gain = 1.4*(tx*(1-.105**2)**.5 - tz*.105)/(bz*tx-bx*tz)
    return ac.cos()-gain*(bz*ac.cos()-bx*ac.sin()),gain


class LoadedPINN(BasePINN):
    def __init__(self,cfg):
        super().__init__(True, True, cfg["inertia_floor"])
        self.mass = cfg["payload_kg"]
        self.arm = nn.Parameter(torch.tensor([.2, .0]))
        self.modulation = nn.Linear(3,3)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        self.width = nn.Parameter(torch.full((3,), -3.0))

    def payload(self,q):
        ac,bd = height_jac(q)
        af = self.arm[0]*q[:,1].cos()+self.arm[1]*q[:,1].sin()
        return self.mass*9.81*torch.stack((ac,af,bd),1)

    def terms(self,state):
        q,v,acc = state.chunk(3,-1)
        scale = self.friction.speed_scale
        smooth = torch.tanh(v.abs()/(scale*self.width.exp()))
        factor = torch.exp(self.modulation(q-q.new_tensor([1.,1.,1.35])))
        f = self.friction(v)*smooth*factor
        return self.rigid(q,v,acc)+self.payload(q), f

    def forward(self,state):
        rigid,f = self.terms(state)
        return rigid+f
