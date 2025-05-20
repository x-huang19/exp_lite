from argparse import ArgumentParser
from pathlib import Path

from src.eval import cal_mAP, pd_sort, score_norm, sv_eval, transfer_sr_format, compute_eer


def get_args():
    parser = ArgumentParser()
    parser.add_argument('mode', type=str, choices=['sv', 'sr'])
    parser.add_argument('embedding', type=str)
    parser.add_argument('trials', type=str)
    parser.add_argument('fscore', type=str)
    parser.add_argument('--asnorm-cohort', type=str, default=None)
    parser.add_argument('--asnorm-topk', type=int, default=500)
    parser.add_argument('--sr-top-n', type=str)
    parser.add_argument('--sr-metadir', type=str, default='null')
    parser.add_argument('--distance', type=str, default='cosine')

    return parser.parse_args()          

if __name__ == '__main__':
    args = get_args()
    if not Path(args.fscore).exists():
        sv_eval(args.embedding, args.trials, args.fscore, args.distance)
    fscore_norm = None
    if args.asnorm_cohort is not None:
        fscore_norm = f'{args.fscore}_norm{args.asnorm_topk}'
        if not Path(fscore_norm).exists():
            score_norm(
                args.asnorm_cohort, args.embedding, 
                args.fscore, fscore_norm,
                args.asnorm_topk, args.distance
            )
    if args.mode == 'sr':
        pd_sort(args.fscore, args.sr_top_n, args.fscore+'_top10')
        if args.sr_metadir != 'null':
            transfer_sr_format(
                args.fscore+'_top10', args.sr_metadir, 
                args.fscore+'_top10'+'_meta'
            )
            cal_mAP(args.fscore+'_top10'+'_meta')
        if fscore_norm is not None:
            pd_sort(fscore_norm, args.sr_top_n, f'{fscore_norm}_top10')
            if args.sr_metadir != 'null':
                transfer_sr_format(
                    fscore_norm+'_top10', args.sr_metadir, 
                    fscore_norm+'_top10'+'_meta'
                )
                cal_mAP(fscore_norm+'_top10'+'_meta')
