import argparse,json
from .metrics import read_curve,compare

def main():
    p=argparse.ArgumentParser(description='Compare observed time-to-quality from two DIRS CSV curves')
    p.add_argument('baseline'); p.add_argument('candidate'); p.add_argument('--target',type=float,required=True); p.add_argument('--full-depth',type=int,required=True); p.add_argument('--stable',type=int,default=1); p.add_argument('--direction',choices=['min','max'],default='min')
    a=p.parse_args(); print(json.dumps(compare(read_curve(a.baseline),read_curve(a.candidate),a.target,full_depth=a.full_depth,stable=a.stable,direction=a.direction),indent=2))
if __name__=='__main__': main()
