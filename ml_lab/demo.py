"""Reproducible cross-sectional teaching data, not a real company's records."""
import numpy as np
import pandas as pd

def shipment_data(n=900,seed=2026,shift=False):
    rng=np.random.default_rng(seed)
    dist=rng.uniform(25,1600,n)*(1.35 if shift else 1)
    weight=rng.lognormal(2.2,.8,n)
    pallets=rng.integers(1,10,n)
    carrier=rng.choice(['Atlas','Beacon','Cedar'],n,p=[.4,.35,.25])
    region=rng.choice(['Northeast','South','Midwest','West'],n)
    priority=rng.choice(['Standard','Express'],n,p=[.75,.25])
    congestion=rng.beta(2,4,n)
    carrier_effect=pd.Series(carrier).map({'Atlas':0,'Beacon':22,'Cedar':-12}).to_numpy()
    cost=35+.28*dist+2.1*weight+11*pallets+carrier_effect+65*(priority=='Express')+.018*dist*weight+rng.normal(0,30,n)
    days=1+dist/550+2*congestion+.4*(carrier=='Beacon')-.8*(priority=='Express')+rng.normal(0,.5,n)
    late=np.where(days>3.4,'Late','On time')
    df=pd.DataFrame({'shipment_id':['S'+str(seed)+'-'+str(i+1).zfill(4) for i in range(n)],
                     'supplier_id':rng.choice(['Supplier '+str(i+1) for i in range(45)],n),
                     'distance_km':dist.round(1),'weight_kg':weight.round(2),'pallets':pallets,
                     'carrier':carrier,'region':region,'service_level':priority,'congestion_index':congestion.round(3),
                     'shipping_cost':np.maximum(cost,20).round(2),'delivery_status':late,
                     'observed_transit_days':np.maximum(days,.3).round(2)})
    for col in ['weight_kg','carrier','congestion_index']:
        df.loc[rng.random(n)<(.18 if shift else .07),col]=np.nan
    if shift:df.loc[rng.random(n)<.25,'carrier']='New carrier'
    return df

DICTIONARY = pd.DataFrame([
    ('shipment_id','Identifier','Unique shipment; exclude as predictor.'),
    ('supplier_id','Group identifier','Use for a new-supplier generalization exercise; exclude as predictor.'),
    ('distance_km','Numeric / before dispatch','Planned route distance.'),
    ('weight_kg','Numeric / before dispatch','Shipment mass; some values missing.'),
    ('pallets','Numeric / before dispatch','Pallet count.'),
    ('carrier','Categorical / before dispatch','Booked carrier; some values missing.'),
    ('region','Categorical / before dispatch','Destination region.'),
    ('service_level','Categorical / before dispatch','Standard or express.'),
    ('congestion_index','Numeric / before dispatch','Available dispatch-time congestion estimate.'),
    ('shipping_cost','Regression target','Final shipping charge; unavailable before dispatch.'),
    ('delivery_status','Classification target','Final late/on-time outcome; unavailable before dispatch.'),
    ('observed_transit_days','After-delivery measurement','Leakage trap: actual transit duration; exclude from dispatch-time prediction.')
],columns=['Column','Role','Meaning'])
