import argparse
import os
import sys

prj_path = os.path.join(os.path.dirname(__file__), '..')
if prj_path not in sys.path:
    sys.path.append(prj_path)

from lib.test.evaluation import get_dataset
from lib.test.evaluation.running import run_dataset
from lib.test.evaluation.tracker import trackerlist


def main():
    parser = argparse.ArgumentParser(description='Unified test entry for CSTRACK_VBM on RGB-only datasets.')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--dataset', type=str, required=True,
                        help='e.g. lasot, uav, got10k_test, trackingnet, tnl2k')
    parser.add_argument('--threads', type=int, default=0)
    parser.add_argument('--num_gpus', type=int, default=1)
    parser.add_argument('--debug', type=int, default=0)
    parser.add_argument('--checkpoint', type=str, default='', help='Optional checkpoint path override')
    args = parser.parse_args()
    trackers = trackerlist(name='cstrack_vbm', parameter_name=args.config, dataset_name=args.dataset)
    dataset = get_dataset(args.dataset)
    # Reuse the checkpoint resolved by the parameter file.
    for trk in trackers:
        params = trk.get_parameters()
        trk.checkpoints_path = args.checkpoint if args.checkpoint else params.checkpoint
    run_dataset(dataset, trackers, args.debug, args.threads, num_gpus=args.num_gpus)


if __name__ == '__main__':
    main()
