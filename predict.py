"""Local batch inference using exactly the exported classroom pipeline."""
import argparse
from pathlib import Path
from ml_lab.engine import read_table
from ml_lab.artifacts import load_bundle, predict_batch, drift_report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True,type=Path)
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--monitor',type=Path,help='Optional monitoring CSV output')
    args=p.parse_args()
    model,meta=load_bundle(args.model.read_bytes())
    frame=read_table(args.input.read_bytes(),args.input.name)
    output=predict_batch(model,meta,frame)
    output.to_csv(args.output,index=False)
    if args.monitor:drift_report(meta,frame).to_csv(args.monitor,index=False)
    print(f'Predicted {len(output)} of {len(frame)} rows → {args.output}')

if __name__=='__main__':main()
