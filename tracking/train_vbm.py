import argparse
import os
import sys
from pathlib import Path

prj_path = os.path.join(os.path.dirname(__file__), '..')
if prj_path not in sys.path:
    sys.path.append(prj_path)

from lib.train.run_training import run_training


def main():
    parser = argparse.ArgumentParser(description='Train CSTRACK_VBM with a simple entrypoint.')
    parser.add_argument('--config', type=str, required=True,
                        help='Config name inside experiments/cstrack_vbm, e.g. cstrack_vbm_stage1 or cstrack_vbm_full')
    parser.add_argument('--save_dir', type=str, default='.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--local_rank', type=int, default=-1)
    args = parser.parse_args()
    run_training('cstrack_vbm', args.config, local_rank=args.local_rank, save_dir=args.save_dir, base_seed=args.seed)


if __name__ == '__main__':
    main()
