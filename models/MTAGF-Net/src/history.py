"""History-only feature builders for the shared point and trajectory predictors."""
import numpy as np
import pandas as pd

MINUTE_NS = 60_000_000_000


def amount(x, scale):
    return x[..., 0] * (scale['maximum'] - scale['minimum'] or 1.) + scale['minimum']


def trends(delta, lag, unique):
    features = []
    for span in (15., 30., 60., 120.):
        t = np.clip(lag / span, -1., 0.)
        basis = np.stack([t, t ** 2], axis=-1)
        used = unique & (lag >= -span)
        weight = np.where(used, np.exp(t), 0.)
        normal = np.einsum('nti,nt,ntj->nij', basis, weight, basis)
        prior = np.diag([.08, .30])
        rhs = np.einsum('nti,nt,nt->ni', basis, weight, delta)
        coef = np.linalg.solve(normal + prior, rhs[..., None])[..., 0]
        residual = delta - np.einsum('nti,ni->nt', basis, coef)
        # Reduce the influence of isolated readings on the local rate estimate.
        robust = weight / np.maximum(1., np.abs(residual) / .25)
        normal = np.einsum('nti,nt,ntj->nij', basis, robust, basis)
        rhs = np.einsum('nti,nt,nt->ni', basis, robust, delta)
        coef = np.linalg.solve(normal + prior, rhs[..., None])[..., 0]
        # Recompute residuals after the robust second fit.
        residual = delta - np.einsum('nti,ni->nt', basis, coef)
        features.extend([coef[:, 0], coef[:, 1], used.sum(1) * 5. / span,
                         np.sqrt((robust * residual ** 2).sum(1) / robust.sum(1).clip(1.))])
    return np.column_stack(features)


def patches(delta, used, age):
    features = []
    for length in (6, 12, 24, 48):
        d, w = delta[:, -length:], used[:, -length:].astype(float)
        scale = np.sqrt((d ** 2 * w).sum(1) / w.sum(1).clip(1.) + .10 ** 2)
        d, w = d.reshape(len(d), 6, -1), w.reshape(len(w), 6, -1)
        levels = (d * w).sum(2) / w.sum(2).clip(1.)
        features.extend([levels / scale[:, None], w.mean(2), scale[:, None],
                         age[:, -length:].reshape(len(d), 6, -1).mean(axis=2)])
    return np.column_stack(features)


def exposures(x, scale, peaks):
    delivered = amount(x, scale).clip(0)
    age = (np.arange(delivered.shape[1])[::-1] + .5) * 5.
    features = [np.log1p(delivered[:, -6:])]
    for peak in peaks:
        u = age / peak
        envelope = np.exp(-u)
        features.extend([np.log1p(delivered @ (u * envelope)),
                         np.arcsinh(delivered @ ((1. - u) * envelope))])
    return np.column_stack(features)


def trajectory(block, scalers):
    g, last = block['G'], block['last_g']
    age, observed = g[..., 4], g[..., 3]
    source, anchor, query = (block[k] for k in ('g_source_ns', 'anchor_ns', 'g_query_ns'))
    assert (source <= query).all() and (query <= anchor[:, None]).all()
    valid = (source > 0) & (age < 1.)
    lag = (np.where(valid, source, anchor[:, None]) - anchor[:, None]) / MINUTE_NS
    unique = valid & (source != np.column_stack([np.zeros(len(g), dtype=np.int64), source[:, :-1]]))
    delta = (amount(g, scalers['G']) - last[:, None]) / 60.
    delta = np.where(valid, delta, 0.)
    context = np.column_stack([(last - 135.) / 60., g[:, -1, 1:3],
                               delta[:, -6:], observed[:, -6:], age[:, -6:]])
    x = (
        context,
        trends(delta, lag, unique),
        patches(delta, valid, age),
        np.column_stack([exposures(block['I'], scalers['I'], (20., 60., 120., 240.)),
                         exposures(block['M'], scalers['M'], (10., 25., 60., 120.))]),
    )
    assert all(np.isfinite(v).all() for v in x)
    return tuple(v.astype(np.float32) for v in x)


COUNT = 56


class Observations:
    def __init__(self, rows):
        ns = pd.DatetimeIndex(pd.to_datetime(rows.ts)).asi8
        self.values = rows.value.to_numpy(np.float32)
        assert len(ns) > COUNT and (np.diff(ns)>0).all() and np.isfinite(self.values).all()
        self.ns = ns
        self.segment = np.cumsum(np.r_[False,np.diff(ns)>30*MINUTE_NS])

    def sequence(self, anchor):
        active = np.searchsorted(self.ns, anchor)
        np.testing.assert_array_equal(self.ns[active], anchor)
        index = active[:,None] - np.arange(COUNT-1, -1, -1)[None]
        selected = index.clip(0)
        ns = self.ns[selected]
        lag = (anchor[:,None] - ns) / MINUTE_NS
        assert (lag>=0).all() and (ns<=anchor[:,None]).all()
        valid = (index>=0) & (self.segment[selected]==self.segment[active,None]) & (lag<=240.)
        v = self.values[selected]
        relative = (v-v[:,-1:])/60.
        dt = np.diff(lag,axis=1,prepend=lag[:,:1]) * -1.
        change = np.diff(v,axis=1,prepend=v[:,:1])
        available_rate = valid & np.column_stack([np.zeros(len(v),dtype=bool),valid[:,:-1]])
        rate = np.divide(change,dt.clip(1.))*10./60.
        rate = np.where(available_rate,rate.clip(-2.,2.),0.)
        x = np.stack([np.where(valid,relative,0.), rate, np.where(valid,lag/240.,1.),
                      np.where(available_rate,dt.clip(0.,30.)/30.,0.), valid],axis=-1).astype(np.float32)
        return x


def summaries(seq):
    value,rate,age,gap,valid = np.moveaxis(seq,-1,0)
    lag = 240.*age
    stats = []
    for scale in (10.,20.,40.,80.,160.,240.):
        within = (lag<=scale)&(valid>0)
        weight = within*np.exp(-lag/scale)
        n = weight.sum(1).clip(1.)  # The current reading is always present.
        center = (weight*value).sum(1)/n
        volatility = np.sqrt((weight*(value-center[:,None])**2).sum(1)/n)
        latest = (weight*rate).sum(1)/n
        rate_dev = (weight*np.abs(rate-latest[:,None])).sum(1)/n
        t = lag/scale
        slope = -(weight*t*value).sum(1)/((weight*t*t).sum(1)+.08)
        net_gap = (weight*gap).sum(1)/n
        stats.extend([center,volatility,latest,rate_dev,slope,net_gap,within.sum(1)/(scale/5.+1.)])
    result = np.column_stack(stats).astype(np.float32)
    assert np.isfinite(result).all()
    return result


MAX_EVENTS = 48
CELL = MINUTE_NS*5


class RecordedEvents:
    def __init__(self, raw):
        bolus = raw['bolus']
        available = bolus.ts_end
        self.streams = {}
        for key,ts,dose in (('I',available,bolus.dose),('M',raw['meal'].ts,raw['meal'].carbs)):
            t = pd.DatetimeIndex(ts).asi8
            order = np.argsort(t,kind='stable')
            self.streams[key] = (t[order],dose.to_numpy(float)[order])

    def eligible(self,key,anchor):
        times,values = self.streams[key]
        stop = np.searchsorted(times,anchor,side='right')
        start = np.searchsorted(times,anchor-360*MINUTE_NS,side='right')
        assert np.all(stop-start<=MAX_EVENTS)
        idx = stop[:,None]-np.arange(MAX_EVENTS,0,-1)[None,:]
        valid = idx>=start[:,None]
        if not len(times):
            assert not valid.any()
            return np.zeros_like(idx,dtype=float),np.zeros_like(idx,dtype=float),valid
        picked = idx.clip(0,len(times)-1)
        chosen = times[picked]
        assert (chosen[valid]<=np.broadcast_to(anchor[:,None],idx.shape)[valid]).all()
        lag = (anchor[:,None]-np.where(valid,chosen,anchor[:,None]))/MINUTE_NS
        return lag,np.where(valid,values[picked],0.),valid

    def features(self, anchor, inputs, scalers, limits):
        tokens = []
        summary = []
        phases = []
        for key,peak,unit in (('I',(25.,55.,110.,220.),1.),('M',(12.,30.,60.,120.),10.)):
            t,q,valid = self.eligible(key,anchor)
            sc = scalers[key]
            period = inputs[key][:,-72:,0]
            cell = period.astype(float)*(sc['maximum']-sc['minimum'] or 1.)+sc['minimum']
            actual = cell[:,::-1].clip(0.)
            slot = np.where(valid,(t//5.).astype(int),0)
            assert slot.max()<72
            row = np.arange(len(anchor))[:,None]
            known = np.zeros_like(actual)
            np.add.at(known,(row,slot),q)
            if key=='M':
                np.testing.assert_allclose(known,actual,rtol=0,atol=5e-5)
            else:
                assert (known<=actual+5e-5).all()
            factor = np.minimum(1.,limits[key]/actual.clip(1e-9))
            capped = q*factor[row,slot]
            log_dose = np.log1p(capped/unit)
            tokens.append(np.stack([log_dose,t/360.,valid],axis=-1))
            blocks = [np.log1p(np.where(t<=m,capped,0).sum(1)/unit) for m in (15.,30.,60.,120.,240.,360.)]
            decay = [np.log1p((capped*np.exp(-t/m)).sum(1)/unit) for m in peak]
            summary.extend([*blocks,*decay,valid.sum(1)/12.,np.where(valid,t,360.).min(1)/360.])
            for horizon in (0.,15.,30.,60.):
                for p in peak:
                    phase = (t+horizon)/p
                    value = phase*np.exp(-phase)
                    slope = (1.-phase)*np.exp(-phase)
                    phases.extend([np.log1p((capped*value).sum(1)/unit),
                                   np.arcsinh((capped*slope).sum(1)/unit)])
            if key=='I':
                basal = (actual-known).clip(0)*factor
                summary.extend(np.log1p(basal[:,:n].sum(1)) for n in (3,6,12,24,48,72))
                summary.extend([basal[:,:12].mean(1)-basal[:,12:36].mean(1),
                                basal[:,:6].mean(1)-basal[:,6:18].mean(1)])
        result = (np.column_stack(summary),np.column_stack(phases),np.stack(tokens,axis=1))
        assert all(np.isfinite(x).all() for x in result)
        return tuple(x.astype(np.float32) for x in result)


def reconstruct(x,s):return x*(s['maximum']-s['minimum'] or 1.)+s['minimum']


def event(x,scaler,edges):
    values=reconstruct(x[...,0],scaler).clip(0)
    last=np.log1p(values[:,-12:]);feats=[last]
    for near,far in zip(edges,edges[1:]):
        l=values[:,values.shape[1]-far:values.shape[1]-near]
        feats.append(np.stack([np.log1p(l.sum(1)),np.log1p(l.max(1)),np.mean(l>1e-6,1)],1))
    return np.concatenate(feats,1).astype(np.float32)


def point(a,s):
    def get(k):return a[k]
    anchor=get('anchor_ns');last=get('last_g')
    for k in 'gim':
        src,query=get(k+'_source_ns'),get(k+'_query_ns')
        assert (src<=query).all() and (query<=anchor[:,None]).all()
    g=get('G');gval=reconstruct(g[...,0],s['G']);src=get('g_source_ns');query=get('g_query_ns')
    assert np.max(abs(gval[:,-1]-last))<1e-3
    age=g[...,4];fresh=g[...,3]
    reliable=(age<1)&(src<=query)&(src>0)
    # Keep 12 actual recent grid values, reliability and age. Invalid values use zero relative to current.
    recent=np.where(reliable,(gval-last[:,None])/60,0)[:,-12:]
    md=np.diff(recent,prepend=recent[:,:1],axis=1)
    md[:,1:]*=(reliable[:,-12:-1]&reliable[:,-11:])
    extra=[]
    for n in (6,12,24,48):
        ok=reliable[:,-n:];count=ok.sum(1).clip(1)
        d=(gval[:,-n:]-last[:,None])/60
        avg=np.where(ok,d,0.).sum(1)/count; var=np.where(ok,(d-avg[:,None])**2,0.).sum(1)/count
        extra.append(np.stack([avg,var**.5,ok.mean(1),fresh[:,-n:].mean(1)],1))
    gl=np.concatenate([recent,md,fresh[:,-12:],age[:,-12:],*extra,(last[:,None]-140.)/60,g[:,-1,1:3]],1).astype(np.float32)
    I=event(get('I'),s['I'],(0,3,6,12,24,48,96,288))
    M=event(get('M'),s['M'],(0,3,6,12,24,36,48,72))
    return gl,I,M
