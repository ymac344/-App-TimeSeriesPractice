import copy
import numpy as np
import pandas as pd
import pytest
import skops.io as sio
from sklearn.base import clone
from sklearn.datasets import load_iris
from ml_lab.graph import default_graph, compile_graph, validate_graph, OPERATIONS
from ml_lab.engine import default_config,split_study,train_candidate,cv_splits
from ml_lab.artifacts import checked_load_skops


def node(key,operation,parent='input',**params):
    return {'id':key,'operation':operation,'parents':[parent] if isinstance(parent,str) else parent,'params':params,'label':key}


def test_default_is_exact_identity_including_missing_and_text():
    frame=pd.DataFrame({'text':[' A ','B',None],'x':[1.,np.nan,np.inf],'y':[2,3,4]},index=[9,2,4])
    graph=default_graph(list(frame))
    pipe=compile_graph(graph)
    pd.testing.assert_frame_equal(pipe.fit_transform(frame),frame)
    clone(pipe)
    restored=checked_load_skops(sio.dumps(pipe))
    pd.testing.assert_frame_equal(restored.transform(frame),frame)
    study=split_study(load_iris(as_frame=True).frame,'target','Classification')
    cfg=default_config(study)
    assert cfg['imputation']==cfg['categorical_imputation']==cfg['encoding']==cfg['scaling']=='None'
    assert not cfg['indicator'] and not cfg['convert_types']


def test_branched_graph_merges_align_rows_and_learns_only_fit_rows():
    frame=pd.DataFrame({'a':[1.,3.,np.nan,9.],'b':[2.,4.,8.,10.],'category':['A','B','A','C']},index=[8,2,5,1])
    graph=default_graph(list(frame))
    graph['nodes']=[node('num','Select columns',columns=['a','b']),node('impute','Simple imputation','num',strategy='median'),
                    node('scale','Standard scaling','impute'),node('poly','Polynomial features','impute',degree=2),
                    node('cat','Select columns',columns=['category']),node('encode','One-hot encoding','cat'),
                    node('join','Merge branches',['scale','poly','encode']),node('copy','Copy branch','join')]
    graph['output']='copy'
    pipeline=compile_graph(graph);out=pipeline.fit_transform(frame.iloc[:3])
    assert out.index.equals(frame.iloc[:3].index)
    assert out.columns.is_unique
    assert 'scale__a' in out and 'poly__a b' in out
    transformer=pipeline.named_steps['features']
    np.testing.assert_allclose(transformer.estimators_['impute'].statistics_,[2.,4.])
    new=pipeline.transform(frame.iloc[3:]);assert np.isfinite(new.to_numpy()).all()
    restored=checked_load_skops(sio.dumps(pipeline));pd.testing.assert_frame_equal(restored.transform(frame),pipeline.transform(frame))


@pytest.mark.parametrize('operation',[op for op in OPERATIONS if op not in ('Merge branches','Select columns','Multiply columns','Divide columns')])
def test_supported_operations_fit_clone_and_restore(operation):
    rng=np.random.default_rng(12)
    frame=pd.DataFrame(rng.uniform(.5,5,(40,3)),columns=['a','b','c'])
    if operation in ('One-hot encoding','Ordinal encoding'):
        frame=pd.DataFrame({'a':['A','B']*20,'b':['X','Y','Z','X']*10})
    graph=default_graph(list(frame));graph['nodes']=[node('step',operation)];graph['output']='step'
    pipeline=compile_graph(graph);out=pipeline.fit_transform(frame)
    assert len(out)==len(frame) and out.shape[1]>0
    clone(pipeline)
    restored=checked_load_skops(sio.dumps(pipeline))
    pd.testing.assert_frame_equal(restored.transform(frame),pipeline.transform(frame))


def test_graph_arithmetic_cycle_and_expansion_guards():
    frame=pd.DataFrame({'a':[2.,4.],'b':[0.,2.]})
    graph=default_graph(list(frame));graph['nodes']=[node('ratio','Divide columns',left='a',right='b',name='a_over_b')];graph['output']='ratio'
    out=compile_graph(graph).fit_transform(frame)
    assert np.isnan(out.a_over_b.iloc[0]) and out.a_over_b.iloc[1]==2
    bad=copy.deepcopy(graph);bad['nodes'][0]['parents']=['ratio']
    with pytest.raises(ValueError,match='cycle'):validate_graph(bad)
    graph['nodes']=[node('poly','Polynomial features',degree=6)];graph['output']='poly';graph['input_columns']=[f'x{i}' for i in range(20)]
    with pytest.raises(ValueError,match='exceeds'):compile_graph(graph).fit(pd.DataFrame(np.ones((40,20)),columns=graph['input_columns']))
