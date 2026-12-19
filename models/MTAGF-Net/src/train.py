"""Final refitting on the official training files using the recorded training schedule.

This is an eager PyTorch implementation. It does not run a development search,
choose epochs from test performance or load any test arrays.
"""
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .personal import Personal
from .extension import Extension
from .cpfn import CPFN
from .trajectory import itp, PCTP
from .forecast import recent


def save(path, model, **extra):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'weights': model.cpu().state_dict(), **extra}
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def normalise(x):
    center = x.mean(0)
    scale = x.std(0).clip(.02)
    return ((x-center)/scale).clip(-8., 8.), dict(center=torch.from_numpy(center),
                                                 scale=torch.from_numpy(scale))


def optimise(net, row, batches, objective, smoke):
    name = row['branch']
    lr, floor, decay, clip = {
        'Personal': (.001, .00001, 0., 5.),
        'Extension': (.001, .00001, 0., 5.),
        'CPFN': (.001, .00001, .0001, 5.),
        'ITP': (.002, .0002, .015, 3.),
        'PCTP': (.0016, .00025, .016, 3.)
    }[name]
    cls = torch.optim.AdamW if decay else torch.optim.Adam
    opt = cls(net.parameters(), lr=lr, weight_decay=decay, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=int(row['cosine_period']), eta_min=floor)
    net.train()
    for epoch in range(1 if smoke else int(row['epochs'])):
        losses = []
        for index in batches():
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=name == 'Personal'):
                loss = objective(index)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), clip, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.detach())
            if smoke:
                break
        scheduler.step()
        value = torch.stack(losses).mean().item()
        if not math.isfinite(value):
            raise ArithmeticError('Non-finite loss')
        print(name, row['owner'], row['horizon'], row['seed'], epoch+1, round(value, 6), flush=True)
    net.eval()


def personal(data, output, first, second, smoke):
    # The extension is fitted after freezing the short-horizon model.
    g, i, m, last, y, mask = [torch.from_numpy(data[k]).cuda()
                              for k in ('G', 'I', 'M', 'last', 'y', 'valid')]
    def batches(step):
        eligible = torch.where(mask[:, step])[0]
        def draw():
            order = torch.randperm(len(eligible), device='cuda')
            return eligible[order].tensor_split(math.ceil(len(order)/64))
        return draw

    torch.manual_seed(int(first['initial_seed']))
    core = Personal()
    with torch.no_grad():
        core.g_adapter.weight.copy_(torch.eye(3, 5))
        core.g_adapter.bias.zero_()
    core.cuda()
    def short_loss(ix):
        pred, _ = core(g[ix], i[ix], m[ix], last[ix])
        return F.huber_loss(pred.float(), y[ix, 5], delta=10.)
    optimise(core, first, batches(5), short_loss, smoke)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        pairs = [core(*xs) for xs in zip(*(t.split(1024) for t in (g, i, m, last)))]
        short, context = [torch.cat(arr).float() for arr in zip(*pairs)]
    filename = 'patient_' + first['owner'] + '.pt'
    save(output / 'personal' / filename, core)
    take = mask[:, 11]
    z, stats = normalise(context[take].cpu().numpy())
    context[take] = torch.from_numpy(z).cuda()
    hist = recent(g, i, m)
    torch.manual_seed(int(second['initial_seed']))
    head = Extension().cuda()
    def long_loss(ix):
        pred = head(context[ix], hist[ix], last[ix], short[ix])
        loss = F.huber_loss(pred, y[ix, 6:], delta=10., reduction='none')
        valid = mask[ix, 6:11]
        counts = valid.sum(0)
        means = (loss[:, :-1]*valid).sum(0) / counts.clamp_min(1)
        return loss[:, -1].mean() + .1 * means.sum() / (counts > 0).sum().clamp_min(1)
    optimise(head, second, batches(11), long_loss, smoke)
    save(output / 'extension' / filename, head, **stats)


def pooled_point(records, output, row, smoke):
    step = int(row['horizon'])//5 - 1
    arrays = []
    for data in records:
        take = data['valid'][:, step]
        arrays.append([data[k][take] for k in ('cpG', 'cpI', 'cpM', 'last')]
                      + [data['y'][take, step]])
    sizes = [len(a[0]) for a in arrays]
    g, i, m, last, y = [torch.from_numpy(np.concatenate(col)).cuda() for col in zip(*arrays)]
    steps = math.ceil(max(sizes)/96)
    need = steps*96
    def batches():
        plan = []
        offset = 0
        for n in sizes:
            order = torch.cat([torch.randperm(n, device='cuda') for _ in range(math.ceil(need/n))])
            plan.append((order[:need]+offset).view(steps, 96))
            offset += n
        return torch.stack(plan, dim=1).reshape(steps, -1).unbind()
    torch.manual_seed(int(row['initial_seed']))
    model = CPFN().cuda()
    def objective(ix):
        return F.huber_loss(model(g[ix], i[ix], m[ix], last[ix]), y[ix], delta=10.)
    optimise(model, row, batches, objective, smoke)
    save(output / 'CPFN' / (row['horizon']+'min') / 'model.pt', model)


def trajectory_loss(pred, truth, mask, weight):
    err = (pred-truth).abs()
    cost = err.square() / (1.+.2*err)
    mid = mask.clone()
    mid[:, 5::6] = False
    end = mask[:, 5::6]
    primary = (cost[:, 5::6]*end).sum() / end.sum().clamp_min(1)
    return primary + weight*(cost*mid).sum()/mid.sum().clamp_min(1)


def trajectory(records, people, output, row, smoke):
    shared = row['branch'] == 'PCTP'
    device = 'cuda' if shared else 'cpu'
    chunks = []
    for j, data in enumerate(records):
        mask = data['pathmask' if shared else 'valid']
        take = mask[:, [5, 11]].any(1) if shared else mask.any(1)
        target = np.where(mask, (data['y']-data['last'][:, None])/30., 0.)
        chunks.append((data['trajectory'][take], target[take], mask[take],
                       np.full(take.sum(), j, dtype=np.int64)))
    x, y, valid, identity = [np.concatenate(col) for col in zip(*chunks)]
    x, stats = normalise(x)
    x, y, valid, identity = [torch.from_numpy(t).to(device) for t in (x, y, valid, identity)]
    init = int(row['initial_seed'])
    torch.manual_seed(init)
    if shared:
        model = PCTP(patients=len(people)).cuda()
        rng = torch.Generator(device=device).manual_seed(init)
        stats['patients'] = people
        path = output / 'PCTP/model.pt'
    else:
        model = itp()
        torch.manual_seed(init+1253)
        rng = None
        path = output / 'ITP' / ('patient_'+row['owner']+'.pt')
    def batches():
        return torch.randperm(len(x), device=device, generator=rng).split(768 if shared else 384)
    def objective(ix):
        pred = model(x[ix], identity[ix]) if shared else model(x[ix])
        return trajectory_loss(pred, y[ix], valid[ix], .5 if shared else .25)
    optimise(model, row, batches, objective, smoke)
    save(path, model, **stats)


def fit(cache, fitted, seeds, smoke, people, schedule):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Final refitting requires CUDA with BF16 support')
    if fitted.exists() and any(fitted.iterdir()):
        raise ValueError('Use an empty directory for each run')
    fitted.mkdir(parents=True, exist_ok=True)
    if smoke:
        (fitted / 'SMOKE_ONLY.txt').write_text('One batch per module. Do not report these scores.')
    def load(patient, keys):
        with np.load(Path(cache) / f'{patient}-train.npz') as source:
            return {k: source[k][:1024] if smoke else source[k] for k in keys}
    for seed in seeds:
        out = fitted / f'seed_{seed}'
        jobs = {(r['branch'], r['owner'], r['horizon']): r for r in schedule if int(r['seed']) == seed}
        if len(jobs) != 3*len(people)+3:
            raise ValueError('Incomplete training schedule')
        for pid in people:
            data = load(pid, ['G', 'I', 'M', 'last', 'y', 'valid', 'trajectory'])
            personal(data, out, jobs['Personal', pid, '30'], jobs['Extension', pid, '60'], smoke)
            trajectory([data], [pid], out, jobs['ITP', pid, '30+60'], smoke)
        for h in ('30', '60'):
            records = (load(p, ['cpG', 'cpI', 'cpM', 'last', 'y', 'valid']) for p in people)
            pooled_point(records, out, jobs['CPFN', 'pool', h], smoke)
        records = (load(p, ['trajectory', 'last', 'y', 'pathmask']) for p in people)
        trajectory(records, people, out, jobs['PCTP', 'pool', '30+60'], smoke)
