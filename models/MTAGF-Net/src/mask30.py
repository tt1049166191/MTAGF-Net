"""Causal point construction with explicit sensor segments and real-label provenance."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

NAT=np.iinfo(np.int64).min

def load_xml(path,fmt):
    root=ET.parse(path).getroot();result={};counts={}
    specs={'cgm':('glucose_level',['ts'],['value']), 'basal':('basal',['ts'],['value']),
        'temp_basal':('temp_basal',['ts_begin','ts_end'],['value']),
        'bolus':('bolus',['ts_begin','ts_end'],['dose']), 'meal':('meal',['ts'],['carbs'])}
    for name,(tag,times,numbers) in specs.items():
        parent=root.find(tag);records=[] if parent is None else [dict(e.attrib) for e in parent if e.tag=='event']
        frame=pd.DataFrame(records)
        for col in times:
            if col not in frame:frame[col]=pd.Series(dtype='datetime64[ns]')
            else:frame[col]=pd.to_datetime(frame[col],format=fmt,errors='raise')
        for col in numbers:
            if col not in frame:frame[col]=pd.Series(dtype=float)
            else:frame[col]=pd.to_numeric(frame[col],errors='raise')
            if not np.isfinite(frame[col].to_numpy()).all() or (frame[col]<0).any():raise ValueError(f'Invalid {name}/{col}: {path}')
        frame['_xml_order']=np.arange(len(frame));frame=frame.sort_values(times[0],kind='stable')
        counts[name]=dict(records=len(frame),duplicate_times=int(frame[times[0]].duplicated().sum()))
        if name in ['cgm','basal']:frame=frame.drop_duplicates(times[0],keep='last')
        if len(times)==2 and (frame[times[1]]<frame[times[0]]).any():raise ValueError(f'Negative interval: {name}')
        result[name]=frame.reset_index(drop=True)
    if result['cgm'].empty or (result['cgm']['value']<=0).any():raise ValueError('Missing/nonpositive CGM')
    result['counts']=counts;result['source_file']=str(path)
    return result

def combine_past(train,test):
    result={}
    for name in ['cgm','basal','temp_basal','bolus','meal']:
        frame=pd.concat([train[name],test[name]],ignore_index=True)
        times='ts_begin' if name in ['temp_basal','bolus'] else 'ts'
        frame['_xml_order']=np.arange(len(frame));frame=frame.sort_values(times,kind='stable')
        if name in ['cgm','basal']:frame=frame.drop_duplicates(times,keep='last')
        result[name]=frame.reset_index(drop=True)
    result['counts']={'combined':True};return result

def impulse_sum(times,values,ends,minutes):
    order=np.argsort(np.asarray(times),kind='stable');ts=np.asarray(times,dtype=np.int64)[order]
    values=np.asarray(values,dtype=float)[order];ends=np.asarray(ends,dtype=np.int64)
    prefix=np.r_[0.,np.cumsum(values)];starts=ends-pd.Timedelta(minutes=minutes).value
    left=np.searchsorted(ts,starts,side='right');right=np.searchsorted(ts,ends,side='right')
    last=np.full(len(ends),NAT,dtype=np.int64);valid=right>0;last[valid]=ts[right[valid]-1]
    return prefix[right]-prefix[left],last

def basal_integrals(basal,temp,ends,minutes):
    """Integrate only past rate regimes, including temporary overrides and unknown coverage."""
    ends=np.asarray(ends,dtype=np.int64);starts=ends-pd.Timedelta(minutes=minutes).value
    bts=pd.DatetimeIndex(basal['ts']).asi8;bv=basal['value'].to_numpy(float)
    sts=pd.DatetimeIndex(temp['ts_begin']).asi8;ets=pd.DatetimeIndex(temp['ts_end']).asi8;tv=temp['value'].to_numpy(float)
    knots=np.unique(np.r_[bts,sts,ets])
    if not len(knots):return np.zeros(len(ends)),np.zeros(len(ends)),np.full(len(ends),NAT,dtype=np.int64)
    idx=np.searchsorted(bts,knots,side='right')-1;rate=np.zeros(len(knots));known=idx>=0
    if known.any():rate[known]=bv[idx[known]]
    # Stable later-start/later-XML temporary records win if records overlap.
    for s,e,v in zip(sts,ets,tv):
        active=(knots>=s)&(knots<e);rate[active]=v;known[active]=True
    widths=np.diff(knots)/3.6e12
    doses=np.r_[0.,np.cumsum(rate[:-1]*widths)]
    known_hours=np.r_[0.,np.cumsum(known[:-1]*widths)]
    def at(points,cumulative,values):
        i=np.searchsorted(knots,points,side='right')-1;good=i>=0;out=np.zeros(len(points))
        j=i[good];out[good]=cumulative[j]+values[j]*(points[good]-knots[j])/3.6e12
        return out
    delivery=at(ends,doses,rate)-at(starts,doses,rate)
    coverage=(at(ends,known_hours,known.astype(float))-at(starts,known_hours,known.astype(float)))/(minutes/60.)
    source=np.full(len(ends),NAT,dtype=np.int64);j=np.searchsorted(knots,ends,side='right')-1;good=j>=0;source[good]=knots[j[good]]
    return delivery,np.clip(coverage,0,1),source

MINUTE=60_000_000_000

def nearest_label(times,queries,tolerance=2.5):
    right=np.searchsorted(times,queries,side='left');left=np.clip(right-1,0,len(times)-1);rr=np.clip(right,0,len(times)-1)
    dl=np.abs(times[left]-queries);dr=np.abs(times[rr]-queries)
    index=np.where(dl<=dr,left,rr);valid=np.abs(times[index]-queries)<=tolerance*MINUTE
    return index,valid

def segment_ids(times,gap):return np.r_[0,np.cumsum(np.diff(times)>gap*MINUTE)].astype(np.int64)

def glucose(raw,anchors,length,gap=30):
    times=pd.DatetimeIndex(raw['cgm']['ts']).asi8;v=raw['cgm']['value'].to_numpy(float);segments=segment_ids(times,gap)
    query=anchors[:,None]-np.arange(length-1,-1,-1,dtype=np.int64)*5*MINUTE
    source=np.searchsorted(times,query,side='right')-1;index=np.clip(source,0,len(times)-1)
    anchor_index=np.searchsorted(times,anchors);assert np.array_equal(times[anchor_index],anchors)
    age=(query-times[index])/MINUTE;good=(source>=0)&(segments[index]==segments[anchor_index,None])&(age<=gap)
    fresh=good&(age<5-1e-9)
    return dict(query_ns=query,values=v[index],good=good,fresh=fresh,age=np.where(good,age,gap),
        source_ns=np.where(good,times[index],NAT),segment=segments[anchor_index],anchor_index=anchor_index)

def event_cells(raw,ends,period,key):
    shape=ends.shape;unique,inverse=np.unique(ends,return_inverse=True)
    if key=='I':
        basal,coverage,source=basal_integrals(raw['basal'],raw['temp_basal'],unique,period)
        b=raw['bolus'];available=b.ts_begin.where(b.ts_end<=b.ts_begin,b.ts_end)
        dose,bs=impulse_sum(pd.DatetimeIndex(available).asi8,b.dose.to_numpy(float),unique,period)
        values=basal+dose;source=np.maximum(source,bs)
    else:
        meal=raw['meal'];values,source=impulse_sum(pd.DatetimeIndex(meal.ts).asi8,meal.carbs.to_numpy(float),unique,period)
        coverage=np.ones(len(unique))
    return dict(query_ns=ends,values=values[inverse].reshape(shape),coverage=coverage[inverse].reshape(shape),source_ns=source[inverse].reshape(shape))

def representation(raw,anchors,model,gap=30):
    glen,ilen,mlen,period=(48,48,12,30) if model=='full' else (7,60,48,5)
    result=dict(G=glucose(raw,anchors,glen,gap))
    for key,length in [('I',ilen),('M',mlen)]:
        ends=anchors[:,None]-np.arange(length-1,-1,-1,dtype=np.int64)*period*MINUTE
        result[key]=event_cells(raw,ends,period,key)
    first=pd.Timestamp(raw['cgm'].ts.min()).value
    result['eligible']=(anchors-ilen*period*MINUTE>=first)&(result['I']['coverage'].min(1)>=1-1e-9)
    return result

def clock(times,model):
    t=pd.DatetimeIndex(times.reshape(-1));minutes=t.hour.to_numpy()*60+t.minute.to_numpy()
    if model=='full':
        theta=2*np.pi*minutes/1440;return np.stack([np.sin(theta),np.cos(theta)],-1).reshape(*times.shape,2)
    return (minutes//5+1).reshape(times.shape)

def fit_scalers(raw,rep,cutoff,model):
    c=raw['cgm'];g=c.loc[c.ts<=cutoff,'value'].to_numpy(float);s={}
    for key in ['G','I','M']:
        if key=='G':v=g
        else:
            cells=rep[key];valid=(cells['query_ns']<=cutoff.value)&(cells['coverage']>=1-1e-9)
            v=cells['values'][valid]
        assert len(v)>0 and np.isfinite(v).all()
        s[key]=dict(minimum=float(v.min()),maximum=float(v.max()),mean=float(v.mean()))
    if model=='acdl':
        queries=np.concatenate([rep[k]['query_ns'][rep[k]['query_ns']<=cutoff.value] for k in ['G','I','M']])
        times=clock(queries,model);s['T']=dict(minimum=float(times.min()),maximum=float(times.max()))
    return s

def scale(v,s):return (v-s['minimum'])/(s['maximum']-s['minimum'] or 1.)

def tensors(rep,scalers,model):
    result={}
    for key in ['G','I','M']:
        cells=rep[key];values=scale(cells['values'],scalers[key]);times=clock(cells['query_ns'],model)
        if key=='G':values=np.where(cells['good'],values,scale(scalers[key]['mean'],scalers[key]))
        if model=='full':out=np.concatenate([values[...,None],times],-1)
        else:out=np.stack([scale(times,scalers['T']),values],-1)
        if key=='G':out=np.concatenate([out,cells['fresh'][...,None],np.clip(cells['age']/30,0,1)[...,None]],-1)
        result[key]=out.astype(np.float32)
        result[key.lower()+'_query_ns']=cells['query_ns']
        result[key.lower()+'_source_ns']=cells['source_ns']
        if key=='I':result['basal_coverage']=cells['coverage'].astype(np.float32)
        assert np.isfinite(out).all() and (cells['source_ns']<=cells['query_ns']).all()
    return result

def transplant(array,key,scalers,old):
    a=array.copy();a0=a[...,0];old0=old[key];s=scalers[key]
    raw=a0*(old0['maximum']-old0['minimum'] or 1.)+old0['minimum']
    if key=='G':raw=np.where(a[...,4]<1.,raw,s['mean'])
    a[...,0]=(raw-s['minimum'])/(s['maximum']-s['minimum'] or 1.)
    assert np.isfinite(a).all()
    return a



def build_windows(raw, origins, calibration=None):
    """Return only valid origins. Main labels take precedence over intermediate labels."""
    from .history import RecordedEvents, Observations, trajectory, point, summaries
    training = calibration is None
    times = pd.DatetimeIndex(raw['cgm'].ts).asi8
    value = raw['cgm'].value.to_numpy(np.float32)
    ids = segment_ids(times, 30)
    pos = np.searchsorted(times, origins)
    assert np.array_equal(times[pos], origins)
    rep = representation(raw, origins, 'full')
    history_ok = rep['eligible'] & (rep['G']['fresh'].sum(1) >= 6)
    for k, n in [('I', 288), ('M', 72)]:
        queries = origins[:, None] - np.arange(n-1, -1, -1)[None, :] * 5 * MINUTE
        rep[k] = event_cells(raw, queries, 5, k)
    history_ok &= rep['I']['coverage'].min(1) >= 1-1e-9
    labels = np.full((len(origins), 12), NAT, dtype=np.int64)
    y = np.zeros(labels.shape, np.float32)
    for j in [5, 11] + [j for j in range(12) if j not in (5, 11)]:
        indices, ok = nearest_label(times, origins + (j+1)*5*MINUTE)
        target = times[indices]
        ok &= (target > origins) & (ids[indices] == ids[pos]) & history_ok
        ok &= ~(labels == target[:, None]).any(axis=1)
        labels[ok, j] = target[ok]
        y[ok, j] = value[indices[ok]]
    keep = (labels[:, [5, 11]] != NAT).any(1)
    if training:
        t = raw['cgm'].ts
        cut = (t.min() + (t.max() - t.min())*.80).floor('5min')
        scale5 = fit_scalers(raw, rep, cut, 'full')
    else:
        scale5, caps, personal = calibration
    a = {k:v[keep] for k,v in tensors(rep, scale5, 'full').items()}
    anchor, labels, y = origins[keep], labels[keep], y[keep]
    a.update(anchor_ns=anchor, last_g=value[pos[keep]])
    valid = labels != NAT
    mature = np.maximum(labels, anchor[:, None]+np.arange(1,13)*5*MINUTE+MINUTE*5//2)
    out = dict(anchor=anchor, last=a['last_g'], target=labels, y=y, valid=valid,
               pathmask=valid & (mature <= times[-1]))
    if training:
        starts = []
        validation = []
        for col in (5, 11):
            fit = valid[:,col] & (anchor < cut.value) & (labels[:,col] <= cut.value)
            va = valid[:,col] & (anchor >= cut.value)
            starts.append(anchor[fit][int(.85*fit.sum())])
            validation.append(anchor[va][int(.65*va.sum())])
        b = max(validation)
        dev = valid & (anchor[:,None] >= b) & (mature <= times[-1])
        c = max(anchor[dev[:,j]][int(.65*dev[:,j].sum())] for j in (5,11))
        out.update(initial=valid & (anchor[:,None]<cut.value) & (labels<=cut.value),
                   validation=valid & (anchor[:,None]>=cut.value),
                   fit=valid & (mature<b), calibration=dev & (mature<c),
                   sensitivity=dev & (anchor[:,None]>=c))
        caps, personal = {}, {}
        for k in 'GIM':
            sc = scale5[k]
            phys = a[k][...,0]*(sc['maximum']-sc['minimum'] or 1.)+sc['minimum']
            selected = valid[:,5] & (labels[:,5]<starts[0])
            v = phys[selected]
            if k=='G':
                v = v[a[k][selected,...,4]<1.]
            else:
                caps[k] = max(float(phys[valid[:,j] & (labels[:,j]<min(starts))].max()) for j in (5,11))
            personal[k] = dict(minimum=float(v.min()),maximum=float(v.max()),mean=float(v.mean()))
        calibration = (scale5, caps, personal)
    uncapped = {k:a[k] for k in 'IM'}
    for k in 'IM':
        a[k] = a[k].copy()
        a[k][...,0] = np.minimum(a[k][...,0], np.float32(scale(caps[k], scale5[k])))
    out.update({k:transplant(a[k],k,personal,scale5) for k in 'GIM'})
    out.update(dict(zip(('cpG','cpI','cpM'),point(a,scale5))))
    separate = RecordedEvents(raw).features(anchor,uncapped,scale5,caps)[0]
    native = summaries(Observations(raw['cgm']).sequence(anchor))
    out['trajectory'] = np.column_stack((*trajectory(a,scale5), separate, native)).astype(np.float32)
    assert out['trajectory'].shape[1]==215
    assert all(np.isfinite(v).all() for v in out.values())
    return out, calibration


def prepare(directory, dest, patient, include_test=False):
    def records(part):
        paths = list(Path(directory).rglob(f'{patient}-ws-{part}.xml'))
        if len(paths)!=1:
            raise ValueError(f'Expected one {patient}-ws-{part}.xml, found {len(paths)}')
        return load_xml(paths[0], '%d-%m-%Y %H:%M:%S')
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    train = records('training')
    pack, pars = build_windows(train, pd.DatetimeIndex(train['cgm'].ts).asi8)
    def save(part, data):
        print(patient, part, data['valid'][:,[5,11]].sum(0).tolist(), flush=True)
        temp = dest / f'.{patient}-{part}.tmp.npz'
        np.savez(temp, **data)
        temp.replace(dest / f'{patient}-{part}.npz')
    save('train', pack)
    del pack
    if include_test:
        test = records('testing')
        assert test['cgm'].ts.min() > train['cgm'].ts.max()
        block, _ = build_windows(combine_past(train,test), pd.DatetimeIndex(test['cgm'].ts).asi8, pars)
        save('test', block)
