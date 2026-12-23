"""A cloneable, row-preserving sklearn transformer for explicit feature DAGs."""
import copy
import math
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (StandardScaler, MinMaxScaler, MaxAbsScaler, RobustScaler,
    Normalizer, PolynomialFeatures, SplineTransformer, PowerTransformer, QuantileTransformer,
    OneHotEncoder, OrdinalEncoder, Binarizer, KBinsDiscretizer)
from sklearn.impute import SimpleImputer, KNNImputer, MissingIndicator
from sklearn.decomposition import PCA
from sklearn.kernel_approximation import RBFSampler, Nystroem
from sklearn.feature_selection import VarianceThreshold
from sklearn.utils.validation import check_is_fitted
from ml_lab.missing import replace_markers

MAX_FEATURES = 2000
MAX_NODE_CELLS = 5_000_000
MAX_LIVE_CELLS = 15_000_000
# Defaults only take effect when the user explicitly adds that operation.
OPERATIONS = {
    'No transformation': {}, 'Copy branch': {}, 'Select columns': {'columns': []},
    'Merge branches': {}, 'Convert to numeric': {}, 'Convert to text': {},
    'Simple imputation': {'strategy':'median','fill_value':0.,'add_indicator':False},
    'KNN imputation': {'n_neighbors':5,'weights':'uniform','add_indicator':False},
    'Missing indicators': {},
    'Standard scaling': {'with_mean':True,'with_std':True},
    'Min-max scaling': {'minimum':0.,'maximum':1.,'clip':False},
    'Max-absolute scaling': {},
    'Robust scaling': {'with_centering':True,'with_scaling':True,'lower_quantile':25.,'upper_quantile':75.},
    'Row normalization': {'norm':'l2'},
    'One-hot encoding': {'handle_unknown':'ignore','drop':'none','max_categories':25},
    'Ordinal encoding': {'handle_unknown':'use_encoded_value','unknown_value':-1},
    'Polynomial features': {'degree':2,'interaction_only':False,'include_bias':False},
    'Spline basis': {'n_knots':5,'degree':3,'knots':'uniform','extrapolation':'constant','include_bias':False},
    'Power transform': {'method':'yeo-johnson','standardize':False},
    'Quantile transform': {'n_quantiles':100,'output_distribution':'uniform'},
    'Binning': {'n_bins':5,'encode':'ordinal','strategy':'quantile'},
    'Binarize': {'threshold':0.},
    'PCA': {'n_components':2,'whiten':False},
    'RBF basis': {'gamma':1.,'n_components':100},
    'Nystroem basis': {'kernel':'rbf','gamma':1.,'n_components':100},
    'Variance filter': {'threshold':0.},
    'Clip tails': {'lower_quantile':.01,'upper_quantile':.99},
    'Math basis': {'function':'signed log','keep_original':True},
    'Multiply columns': {'left':'','right':'','name':'product','keep_original':True},
    'Divide columns': {'left':'','right':'','name':'ratio','keep_original':True},
}
CHOICES = {
    'strategy': ['median','mean','most_frequent','constant'],
    'weights': ['uniform','distance'], 'norm':['l2','l1','max'],
    'drop':['none','first','if_binary'], 'handle_unknown':['ignore','error'],
    'knots':['uniform','quantile'], 'extrapolation':['constant','linear','continue','periodic','error'],
    'method':['yeo-johnson','box-cox'], 'output_distribution':['uniform','normal'],
    'encode':['ordinal','onehot-dense'], 'kernel':['rbf','poly','cosine'],
    'function':['signed log','log1p','square','sqrt','reciprocal','sin','cos','absolute'],
}


def default_graph(columns):
    return {'version':1,'input_columns':list(columns),'nodes':[],'output':'input'}


def validate_graph(graph):
    if not isinstance(graph,dict) or graph.get('version')!=1:raise ValueError('Expected a version-1 graph definition.')
    columns=graph.get('input_columns')
    if not isinstance(columns,list) or not columns or any(not isinstance(c,str) for c in columns) or len(set(columns))!=len(columns):
        raise ValueError('Graph input columns must be distinct column names.')
    nodes=graph.get('nodes',[])
    if not isinstance(nodes,list) or any(not isinstance(n,dict) for n in nodes):raise ValueError('Nodes must be a list of node definitions.')
    if len(nodes)>40:raise ValueError('Use at most 40 graph nodes.')
    ids=[n.get('id') for n in nodes]
    if len(set(ids))!=len(ids) or 'input' in ids or any(not isinstance(i,str) or not i for i in ids):
        raise ValueError('Node IDs must be unique, nonempty strings other than input.')
    known=set(ids)|{'input'}
    if graph.get('output') not in known:raise ValueError('Select an existing output node.')
    for node in nodes:
        if node.get('operation') not in OPERATIONS:raise ValueError('Unknown transformation.')
        parents=node.get('parents',[])
        if not parents or len(set(parents))!=len(parents) or not set(parents)<=known:
            raise ValueError(f"{node['id']}: select distinct existing parent nodes.")
        if node['operation']=='Merge branches':
            if len(parents)<2:raise ValueError('A merge needs at least two parent branches.')
        elif len(parents)!=1:raise ValueError('Only merge nodes accept multiple parents.')
        if set(node.get('params',{}))-set(OPERATIONS[node['operation']]):
            raise ValueError(f"{node['id']}: unsupported parameter name.")
    ordered=[];ready={'input'};pending=list(nodes)
    while pending:
        batch=[n for n in pending if set(n['parents'])<=ready]
        if not batch:raise ValueError('The graph contains a cycle. A node cannot depend on itself or its descendants.')
        ordered.extend(batch);ready.update(n['id'] for n in batch)
        pending=[n for n in pending if n not in batch]
    return ordered


def active_nodes(graph):
    ordered=validate_graph(graph)
    needed={graph['output']}
    for node in reversed(ordered):
        if node['id'] in needed:needed.update(node['parents'])
    return [node for node in ordered if node['id'] in needed]


def make_transformer(operation, params, seed, shape):
    p=copy.deepcopy(OPERATIONS[operation]);p.update(params)
    rows,columns=shape
    if operation=='Simple imputation':return SimpleImputer(keep_empty_features=True,**p)
    if operation=='KNN imputation':return KNNImputer(keep_empty_features=True,**p)
    if operation=='Missing indicators':return MissingIndicator(features='all',error_on_new=False)
    if operation=='Standard scaling':return StandardScaler(**p)
    if operation=='Min-max scaling':return MinMaxScaler(feature_range=(p['minimum'],p['maximum']),clip=p['clip'])
    if operation=='Max-absolute scaling':return MaxAbsScaler()
    if operation=='Robust scaling':return RobustScaler(with_centering=p['with_centering'],with_scaling=p['with_scaling'],quantile_range=(p['lower_quantile'],p['upper_quantile']))
    if operation=='Row normalization':return Normalizer(**p)
    if operation=='One-hot encoding':
        p['drop']=None if p['drop']=='none' else p['drop']
        return OneHotEncoder(sparse_output=False,**p)
    if operation=='Ordinal encoding':return OrdinalEncoder(encoded_missing_value=-1,**p)
    if operation=='Polynomial features':
        degree=int(p['degree'])
        if not 1<=degree<=6:raise ValueError('Polynomial degree must be between 1 and 6.')
        width=sum(math.comb(columns,i) for i in range(1,min(columns,degree)+1)) if p['interaction_only'] else math.comb(columns+degree,degree)-1
        if width+int(p['include_bias'])>MAX_FEATURES or rows*(width+int(p['include_bias']))>MAX_NODE_CELLS:raise ValueError('Polynomial expansion exceeds 2,000 features. Filter columns or lower degree.')
        return PolynomialFeatures(**p)
    if operation=='Spline basis':
        if columns*(int(p['n_knots'])+int(p['degree']))>MAX_FEATURES or rows*columns*(int(p['n_knots'])+int(p['degree']))>MAX_NODE_CELLS:raise ValueError('Spline expansion exceeds the feature limit.')
        return SplineTransformer(**p)
    if operation=='Power transform':return PowerTransformer(**p)
    if operation=='Quantile transform':
        p['n_quantiles']=min(int(p['n_quantiles']),rows)
        return QuantileTransformer(random_state=seed,**p)
    if operation=='Binning':return KBinsDiscretizer(random_state=seed,**p)
    if operation=='Binarize':return Binarizer(**p)
    if operation=='PCA':return PCA(random_state=seed,**p)
    if operation in ('RBF basis','Nystroem basis'):
        if not 1<=int(p['n_components'])<=MAX_FEATURES or rows*int(p['n_components'])>MAX_NODE_CELLS:raise ValueError('Choose 1–2,000 basis components.')
        return (RBFSampler if operation=='RBF basis' else Nystroem)(random_state=seed,**p)
    if operation=='Variance filter':return VarianceThreshold(**p)
    return None


class GraphTransformer(TransformerMixin, BaseEstimator):
    def __init__(self, graph, missing_rules=None, seed=42):
        self.graph=graph;self.missing_rules=missing_rules;self.seed=seed

    def _input(self,X):
        columns=self.graph['input_columns']
        missing=set(columns)-set(X.columns)
        if missing:raise ValueError('Missing input columns: '+', '.join(sorted(missing)))
        return replace_markers(X[columns],self.missing_rules)

    def _run(self,X,fit=False):
        values={'input':self._input(X)}
        if fit:self.estimators_={};self.bounds_={};self.schemas_={'input':list(values['input'].columns)}
        ordered=active_nodes(self.graph)
        remaining={key:sum(key in n['parents'] for n in ordered) for key in ['input']+[n['id'] for n in ordered]}
        for node in ordered:
            key=node['id'];op=node['operation'];p={**OPERATIONS[op],**node.get('params',{})}
            try:
                if op=='Merge branches':
                    if sum(values[parent].size for parent in node['parents'])>MAX_NODE_CELLS:raise ValueError('Merge is too wide for this dataset. Filter branch columns first.')
                    frames=[]
                    for parent in node['parents']:
                        frame=values[parent]
                        if not frame.index.equals(X.index):raise ValueError('Branch row alignment changed.')
                        frames.append(frame.add_prefix(parent+'__'))
                    out=pd.concat(frames,axis=1)
                else:
                    frame=values[node['parents'][0]]
                    if op in ('No transformation','Copy branch'):out=frame.copy()
                    elif op=='Select columns':
                        if not p['columns'] or len(set(p['columns']))!=len(p['columns']):raise ValueError('Select distinct columns, at least one.')
                        out=frame[p['columns']].copy()
                    elif op=='Convert to numeric':out=frame.apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
                    elif op=='Convert to text':out=frame.map(lambda v: str(v) if pd.notna(v) else np.nan)
                    elif op=='Clip tails':
                        if not 0<=p['lower_quantile']<p['upper_quantile']<=1:raise ValueError('Quantiles must satisfy 0 ≤ lower < upper ≤ 1.')
                        if fit:self.bounds_[key]=(frame.quantile(p['lower_quantile']).to_dict(),frame.quantile(p['upper_quantile']).to_dict())
                        lo,hi=self.bounds_[key];out=frame.clip(pd.Series(lo),pd.Series(hi),axis=1)
                    elif op in ('Multiply columns','Divide columns'):
                        left=pd.to_numeric(frame[p['left']],errors='raise');right=pd.to_numeric(frame[p['right']],errors='raise')
                        result=left*right if op=='Multiply columns' else left/right.replace(0,np.nan)
                        out=frame.copy() if p['keep_original'] else pd.DataFrame(index=frame.index)
                        if not p['name'] or p['name'] in out:raise ValueError('Choose a new, nonempty output column name.')
                        out[p['name']]=result.replace([np.inf,-np.inf],np.nan)
                    elif op=='Math basis':
                        numeric=frame.apply(pd.to_numeric,errors='raise')
                        with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
                            fn=p['function']
                            if fn=='signed log':result=np.sign(numeric)*np.log1p(np.abs(numeric))
                            elif fn=='log1p':result=np.log1p(numeric)
                            elif fn=='square':result=numeric**2
                            elif fn=='sqrt':result=np.sqrt(numeric)
                            elif fn=='reciprocal':result=1/numeric
                            elif fn=='sin':result=np.sin(numeric)
                            elif fn=='cos':result=np.cos(numeric)
                            elif fn=='absolute':result=np.abs(numeric)
                            else:raise ValueError('Unknown math function.')
                        result=result.replace([np.inf,-np.inf],np.nan).add_prefix(fn.replace(' ','_')+'__')
                        out=pd.concat([frame,result],axis=1) if p['keep_original'] else result
                    else:
                        # Normalize pandas missing sentinels for sklearn without changing observed values.
                        clean=frame.astype(object).where(frame.notna(),np.nan) if op in ('Simple imputation','One-hot encoding','Ordinal encoding') else frame
                        if fit:
                            transformer=make_transformer(op,node.get('params',{}),self.seed,frame.shape)
                            if transformer is None:raise ValueError('Unsupported operation.')
                            self.estimators_[key]=transformer
                            if op=='One-hot encoding':
                                width=sum(min(frame[c].nunique(dropna=False),int(p['max_categories'])) for c in frame)
                                if width>MAX_FEATURES or width*len(frame)>MAX_NODE_CELLS:raise ValueError('Encoding exceeds 2,000 features.')
                            array=transformer.fit_transform(clean)
                        else:
                            transformer=self.estimators_[key];array=transformer.transform(clean)
                        if hasattr(array,'toarray'):array=array.toarray()
                        names=[str(c) for c in transformer.get_feature_names_out(list(frame.columns))]
                        out=pd.DataFrame(array,index=frame.index,columns=names)
                if not out.columns.is_unique:raise ValueError('Duplicate output columns. Rename arithmetic outputs or merge branches to namespace them.')
                if out.shape[1]<1 or out.shape[1]>MAX_FEATURES:raise ValueError('Each node must output 1–2,000 features.')
                if not out.index.equals(X.index):raise ValueError('Transforms must preserve rows and row order.')
                if sum(v.size for v in values.values())+out.size>MAX_LIVE_CELLS:raise ValueError('Graph working data exceeds the memory budget. Reduce expansion or merge fewer wide branches.')
                values[key]=out
                for parent in node['parents']:
                    remaining[parent]-=1
                    if remaining[parent]==0 and parent!=self.graph['output']:values.pop(parent,None)
                if fit:self.schemas_[key]=list(out.columns)
            except (ValueError,TypeError,KeyError) as error:
                raise ValueError(f"Node {node.get('label',key)} ({op}): {error}") from error
        return values[self.graph['output']]

    def fit(self,X,y=None):
        out=self._run(X,fit=True)
        self.feature_names_in_=np.array(self.graph['input_columns'],dtype=object)
        self.n_features_in_=len(self.feature_names_in_)
        self.output_columns_=list(out.columns)
        return self

    def transform(self,X):
        check_is_fitted(self,'output_columns_')
        return self._run(X)

    def get_feature_names_out(self,input_features=None):
        check_is_fitted(self,'output_columns_')
        return np.asarray(self.output_columns_,dtype=object)


def compile_graph(graph,missing_rules=None,seed=42):
    validate_graph(graph)
    return Pipeline([('features',GraphTransformer(copy.deepcopy(graph),copy.deepcopy(missing_rules),seed))])
