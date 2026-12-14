import torch
from torch.func import jvp


class MeanFlowLoss:
    def __init__(self,
                 time_sampler='logit_normal',
                 time_mu=-0.4,
                 time_sigma=1.0,
                 ratio_r_not_equal_t=0.75,
                 cond_dropout_prob=0.1,
                 cfg_omega=1.0,
                 cfg_kappa=0.0,
                 cfg_min_t=0.0,
                 cfg_max_t=0.8):
        self.time_sampler = time_sampler
        self.time_mu = time_mu
        self.time_sigma = time_sigma
        self.ratio_r_not_equal_t = ratio_r_not_equal_t
        self.cond_dropout_prob = cond_dropout_prob
        self.cfg_omega = cfg_omega
        self.cfg_kappa = cfg_kappa
        self.cfg_min_t = cfg_min_t
        self.cfg_max_t = cfg_max_t

    def sample_time_steps(self,
                          n,
                          device):
        if self.time_sampler == 'uniform':
            samples = torch.rand(n, 2, device=device)
        elif self.time_sampler == 'logit_normal':
            samples = torch.sigmoid(torch.randn(n, 2, device=device) * self.time_sigma + self.time_mu)
        else:
            raise ValueError(f'Unknown time sampler: {self.time_sampler}')
        samples, _ = torch.sort(samples, dim=1)
        r, t = samples[:, 0], samples[:, 1]
        equal = torch.rand(n, device=device) < 1.0 - self.ratio_r_not_equal_t
        r = torch.where(equal, t, r)
        return r, t                                                          # r <= t

    @staticmethod
    def _jvp_target(model,
                    z,
                    v,
                    r,
                    t,
                    cond):
        """u_tgt = v - (t - r) * d/dt u(z_t, r, t), with the total derivative taken along v."""
        _, dudt = jvp(lambda z_, r_, t_: model(z_, r_, t_, cond),
                      (z, r, t), (v, torch.zeros_like(r), torch.ones_like(t)))
        return v - (t - r).view(-1, 1, 1) * dudt

    def __call__(self,
                 model,
                 x,
                 cond,
                 null_cond=None,
                 valid_mask=None):
        n, device = x.shape[0], x.device
        if null_cond is None:
            null_cond = torch.zeros_like(cond)

        dropped = torch.zeros(n, dtype=torch.bool, device=device)
        if self.cond_dropout_prob > 0:
            dropped = torch.rand(n, device=device) < self.cond_dropout_prob
            cond = cond.clone()
            cond[dropped] = null_cond[dropped]

        r, t = self.sample_time_steps(n, device)
        noise = torch.randn_like(x)
        tt = t.view(-1, 1, 1)
        z_t = (1 - tt) * x + tt * noise
        v_t = noise - x

        u = model(z_t, r, t, cond)

        u_target = torch.zeros_like(v_t)
        guided = (t >= self.cfg_min_t) & (t <= self.cfg_max_t) & ~dropped
        if guided.any():
            gi = torch.where(guided)[0]
            ui = torch.where(~guided)[0]
            if len(gi) > 0:
                z_g, t_g, cond_g = z_t[gi], t[gi], cond[gi]
                with torch.no_grad():
                    # instantaneous velocities (r = t) with and without the condition
                    u_both = model(torch.cat([
                        z_g,
                        z_g,
                    ]), torch.cat([
                        t_g,
                        t_g,
                    ]), torch.cat([
                        t_g,
                        t_g,
                    ]),
                                   torch.cat([
                                       cond_g,
                                       null_cond[gi],
                                   ]))
                    u_cond, u_uncond = torch.chunk(u_both, 2, dim=0)
                    v_guided = (self.cfg_omega * v_t[gi] + self.cfg_kappa * u_cond
                                + (1 - self.cfg_omega - self.cfg_kappa) * u_uncond)
                u_target[gi] = self._jvp_target(model, z_g, v_guided, r[gi], t_g, cond_g)
            if len(ui) > 0:
                u_target[ui] = self._jvp_target(model,
                                                z_t[ui],
                                                v_t[ui],
                                                r[ui],
                                                t[ui],
                                                cond[ui])
        else:
            u_target = self._jvp_target(model, z_t, v_t, r, t, cond)

        error = u - u_target.detach()
        if valid_mask is None:
            return torch.mean(error ** 2)
        mask = valid_mask.float().to(device).view(-1, 1, 1)
        return ((error ** 2) * mask).sum() / (mask.sum().clamp(min=1.0) * error.shape[-1])


@torch.no_grad()
def meanflow_sample(model,
                    noise,
                    cond,
                    num_steps=1):
    """Integrate from t = 1 (noise) to t = 0 with z_r = z_t - (t - r) * u(z_t, r, t)."""
    n, device = noise.shape[0], noise.device
    if num_steps == 1:
        r = torch.zeros(n, device=device)
        t = torch.ones(n, device=device)
        return noise - model(noise, r, t, cond)
    z = noise
    times = torch.linspace(1, 0, num_steps + 1, device=device)
    for i in range(num_steps):
        t = torch.full((n,), times[i], device=device)
        r = torch.full((n,), times[i + 1], device=device)
        z = z - (times[i] - times[i + 1]) * model(z, r, t, cond)
    return z
