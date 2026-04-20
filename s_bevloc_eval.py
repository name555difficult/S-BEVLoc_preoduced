import argparse
import json
import os
import random
from os.path import exists, isdir, isfile, join

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import kitti_dataset
import nclt_dataset
from REIN import REIN
from s_bevloc_data import maybe_parse_seq_list, parse_seq_list


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate S-BEVLoc checkpoints on KITTI and NCLT')
    parser.add_argument('--dataset_path', type=str, default='./data/KITTI/')
    parser.add_argument('--nclt_dataset_path', type=str, default='./data/NCLT/')
    parser.add_argument('--kitti_eval_seqs', type=str, default='00,02,05,06,08')
    parser.add_argument(
        '--nclt_query_seqs',
        type=str,
        default='2012-02-04,2012-03-17,2012-06-15,2012-09-28,2012-11-16,2013-02-23',
    )
    parser.add_argument('--nclt_database_seq', type=str, default='2012-01-15')
    parser.add_argument('--cache_batch_size', type=int, default=64)
    parser.add_argument('--kitti_eval_sample_interval', type=int, default=1)
    parser.add_argument('--kitti_eval_sample_interval_08', type=int, default=5)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', type=str, default='')
    parser.add_argument('--load_from', type=str, default='')
    parser.add_argument('--checkpoint_path', type=str, default='')
    parser.add_argument('--ckpt', type=str, default='best', choices=['latest', 'best'])
    parser.add_argument('--rotations', type=int, default=8)
    parser.add_argument('--eval_metric', type=str, default='euclidean', choices=['euclidean', 'cosine'])
    parser.add_argument('--disable_global_descriptor_l2norm', dest='normalize_global_descriptor', action='store_false')
    parser.add_argument('--use_pretrained', dest='from_scratch', action='store_false')
    parser.add_argument('--output_json', type=str, default='')
    parser.add_argument('--seed', type=int, default=1024)
    parser.set_defaults(from_scratch=True, normalize_global_descriptor=True)
    return parser.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def resolve_device(device_arg):
    if device_arg:
        return torch.device(device_arg)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def resolve_checkpoint(load_from, checkpoint_path, ckpt_name):
    if checkpoint_path:
        if not isfile(checkpoint_path):
            raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
        return checkpoint_path

    if isfile(load_from):
        return load_from

    if not load_from or not isdir(load_from):
        raise FileNotFoundError('Provide either checkpoint_path or a valid load_from directory')

    name_map = {
        'latest': 'checkpoint.pth.tar',
        'best': 'model_best.pth.tar',
    }
    ckpt_path = join(load_from, name_map[ckpt_name])
    if not isfile(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')
    return ckpt_path


def strip_module_prefix(state_dict):
    if any(key.startswith('module.') for key in state_dict.keys()):
        return {key.replace('module.', '', 1): value for key, value in state_dict.items()}
    return state_dict


def load_model(args, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    checkpoint_args = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}
    rotations = int(checkpoint_args.get('rotations', args.rotations))
    from_scratch = bool(checkpoint_args.get('from_scratch', args.from_scratch))

    normalize_global_descriptor = bool(
        checkpoint_args.get('normalize_global_descriptor', args.normalize_global_descriptor)
    )
    model = REIN(
        from_scratch=from_scratch,
        rotations=rotations,
        normalize_global_descriptor=normalize_global_descriptor,
    ).to(device)
    state_dict = checkpoint.get('state_dict', checkpoint)
    state_dict = strip_module_prefix(state_dict)
    load_result = model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model, checkpoint, load_result


@torch.no_grad()
def infer_descriptors(model, dataset, device, batch_size, num_workers):
    loader = DataLoader(dataset=dataset, num_workers=num_workers, batch_size=batch_size, shuffle=False)
    model.eval()
    descriptors = []
    for imgs, _ in tqdm(loader, desc=f'infer:{getattr(dataset, "seq", "unknown")}', leave=False):
        imgs = imgs.to(device, non_blocking=True)
        _, _, global_desc = model(imgs)
        descriptors.append(global_desc.detach().cpu().numpy())
    return np.concatenate(descriptors, axis=0)


def evaluate_kitti(model, device, args):
    recalls = {}
    for seq in maybe_parse_seq_list(args.kitti_eval_seqs):
        sample_interval = args.kitti_eval_sample_interval_08 if seq == '08' else args.kitti_eval_sample_interval
        dataset = kitti_dataset.InferDataset(
            seq=seq,
            dataset_path=args.dataset_path,
            sample_inteval=sample_interval,
        )
        dataset.seq = seq
        global_descs = infer_descriptors(model, dataset, device, args.cache_batch_size, args.threads)
        recalls[seq] = float(kitti_dataset.evaluateResults(seq, global_descs, None, dataset, metric=args.eval_metric))
    return recalls


def evaluate_nclt(model, device, args):
    if not exists(args.nclt_dataset_path):
        return {}

    query_seqs = maybe_parse_seq_list(args.nclt_query_seqs)
    if not query_seqs:
        return {}

    eval_seqs = [args.nclt_database_seq] + query_seqs
    eval_datasets = []
    eval_global_descs = []
    for seq in eval_seqs:
        dataset = nclt_dataset.InferDataset(seq=seq, dataset_path=args.nclt_dataset_path)
        dataset.seq = seq
        eval_datasets.append(dataset)
        eval_global_descs.append(infer_descriptors(model, dataset, device, args.cache_batch_size, args.threads))
    recalls = nclt_dataset.evaluateResults(eval_global_descs, eval_datasets, metric=args.eval_metric)
    return {seq: float(recall) for seq, recall in zip(query_seqs, recalls)}


def main():
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    checkpoint_path = resolve_checkpoint(args.load_from, args.checkpoint_path, args.ckpt)

    print(f'checkpoint={checkpoint_path}', flush=True)
    print(f'device={device}', flush=True)
    print(f'eval_metric={args.eval_metric}', flush=True)

    model, checkpoint, load_result = load_model(args, checkpoint_path, device)
    missing_keys = list(getattr(load_result, 'missing_keys', []))
    unexpected_keys = list(getattr(load_result, 'unexpected_keys', []))
    print(f'missing_keys={len(missing_keys)} unexpected_keys={len(unexpected_keys)}', flush=True)

    kitti_recalls = evaluate_kitti(model, device, args) if maybe_parse_seq_list(args.kitti_eval_seqs) else {}
    nclt_recalls = evaluate_nclt(model, device, args)

    all_recalls = list(kitti_recalls.values()) + list(nclt_recalls.values())
    mean_recall = float(np.mean(all_recalls)) if all_recalls else None

    if kitti_recalls:
        print('\n################# Recall @ top 1 on KITTI ########################\n', flush=True)
        for seq, recall in kitti_recalls.items():
            print(f'{seq}: {recall * 100:.2f}', flush=True)
    if nclt_recalls:
        print('\n################# Recall @ top 1 on NCLT ########################\n', flush=True)
        for seq, recall in nclt_recalls.items():
            print(f'{seq}: {recall * 100:.2f}', flush=True)
    if mean_recall is not None:
        print(f'\nmean: {mean_recall * 100:.2f}', flush=True)

    if args.output_json:
        output_dir = os.path.dirname(args.output_json)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        payload = {
            'checkpoint': checkpoint_path,
            'kitti_recalls': kitti_recalls,
            'nclt_database_seq': args.nclt_database_seq,
            'nclt_recalls': nclt_recalls,
            'mean_recall': mean_recall,
            'missing_keys': missing_keys,
            'unexpected_keys': unexpected_keys,
            'checkpoint_epoch': int(checkpoint.get('epoch', -1)) if isinstance(checkpoint, dict) else -1,
        }
        with open(args.output_json, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f'output_json={args.output_json}', flush=True)


if __name__ == '__main__':
    main()
