import argparse
import json
import os
import random
from os.path import isfile, join

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import nclt_dataset
from REIN import REIN
from stml_model import STMLBEVPlace


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate supervised or STML checkpoints on NCLT')
    parser.add_argument('--dataset_path', type=str, default='./data/NCLT/')
    parser.add_argument('--database_seq', type=str, default='2012-01-15')
    parser.add_argument(
        '--query_seqs',
        type=str,
        default='2012-02-04,2012-03-17,2012-06-15,2012-09-28,2012-11-16,2013-02-23',
    )
    parser.add_argument('--cache_batch_size', type=int, default=128)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--device', type=str, default='')
    parser.add_argument('--load_from', type=str, default='')
    parser.add_argument('--checkpoint_path', type=str, default='')
    parser.add_argument('--ckpt', type=str, default='best', choices=['latest', 'best', 'eval_best', 'train_best'])
    parser.add_argument('--global_dim', type=int, default=2048)
    parser.add_argument('--rotations', type=int, default=8)
    parser.add_argument('--descriptor_branch', type=str, default='global', choices=['global', 'proj'])
    parser.add_argument('--use_pretrained', dest='from_scratch', action='store_false')
    parser.add_argument('--disable_global_descriptor_l2norm', dest='normalize_global_descriptor', action='store_false')
    parser.add_argument('--disable_proj_descriptor_l2norm', dest='normalize_proj_descriptor', action='store_false')
    parser.add_argument('--eval_metric', type=str, default='euclidean', choices=['euclidean', 'cosine'])
    parser.add_argument('--output_json', type=str, default='')
    parser.add_argument('--seed', type=int, default=1024)
    parser.set_defaults(
        from_scratch=True,
        normalize_global_descriptor=True,
        normalize_proj_descriptor=True,
    )
    return parser.parse_args()


def parse_seq_list(raw: str):
    seqs = [seq.strip() for seq in str(raw).split(',') if seq.strip()]
    if not seqs:
        raise ValueError('query_seqs must contain at least one sequence')
    return seqs


def resolve_checkpoint(load_from: str, checkpoint_path: str, ckpt_name: str):
    if checkpoint_path:
        if not isfile(checkpoint_path):
            raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
        return checkpoint_path

    if load_from and isfile(load_from):
        return load_from

    if not load_from:
        raise ValueError('Either load_from or checkpoint_path must be provided')

    name_map = {
        'latest': ['latest.pt', 'checkpoint.pth.tar'],
        'best': ['eval_best.pt', 'model_best.pth.tar'],
        'eval_best': ['eval_best.pt'],
        'train_best': ['train_best.pt'],
    }
    for candidate in name_map[ckpt_name.lower()]:
        ckpt_path = join(load_from, candidate)
        if isfile(ckpt_path):
            return ckpt_path

    tried = ', '.join(join(load_from, c) for c in name_map[ckpt_name.lower()])
    raise FileNotFoundError(f'Checkpoint not found. Tried: {tried}')


def extract_model_state(path: str):
    try:
        state = torch.load(path, map_location='cpu')
    except:
        state = torch.load(path, map_location='cpu', weights_only=False)

    if isinstance(state, dict):
        for key in ('model_state_dict', 'state_dict', 'model'):
            if key in state and isinstance(state[key], dict):
                return state[key], state
        if all(torch.is_tensor(v) for v in state.values()):
            return state, state
    raise ValueError(f'Unsupported checkpoint format: {path}')

def is_stml_state_dict(state_dict):
    return any(key.startswith('backbone.') or key.startswith('global_head.') for key in state_dict.keys())


def prefix_backbone_if_needed(model: torch.nn.Module, state_dict):
    model_keys = set(model.state_dict().keys())
    if set(state_dict.keys()).issubset(model_keys):
        return state_dict

    prefixed = {f'backbone.{k}': v for k, v in state_dict.items()}
    if any(k in model_keys for k in prefixed):
        return prefixed
    return state_dict


def build_model(args, checkpoint_path: str, device: torch.device):
    model_state, full_state = extract_model_state(checkpoint_path)
    ckpt_args = full_state.get('args', {}) if isinstance(full_state, dict) else {}
    ckpt_global_dim = int(ckpt_args.get('global_dim', args.global_dim))
    ckpt_rotations = int(ckpt_args.get('rotations', args.rotations))
    ckpt_from_scratch = bool(ckpt_args.get('from_scratch', args.from_scratch))
    ckpt_normalize_global_descriptor = bool(
        ckpt_args.get('normalize_global_descriptor', args.normalize_global_descriptor)
    )
    ckpt_normalize_proj_descriptor = bool(
        ckpt_args.get('normalize_proj_descriptor', args.normalize_proj_descriptor)
    )
    if is_stml_state_dict(model_state):
        model = STMLBEVPlace(
            global_dim=ckpt_global_dim,
            from_scratch=ckpt_from_scratch,
            rotations=ckpt_rotations,
            normalize_global_descriptor=ckpt_normalize_global_descriptor,
            normalize_proj_descriptor=ckpt_normalize_proj_descriptor,
        ).to(device)
        model_state = prefix_backbone_if_needed(model, model_state)
        load_result = model.load_state_dict(model_state, strict=False)
        model_type = 'stml'
    else:
        model = REIN(
            from_scratch=ckpt_from_scratch,
            rotations=ckpt_rotations,
            normalize_global_descriptor=ckpt_normalize_global_descriptor,
        ).to(device)
        load_result = model.load_state_dict(model_state, strict=False)
        model_type = 'supervised'
    model.eval()
    return model, full_state, load_result, model_type


@torch.no_grad()
def infer(model, dataset, device, batch_size: int, num_workers: int, model_type: str, branch: str):
    loader = DataLoader(
        dataset=dataset,
        num_workers=num_workers,
        batch_size=batch_size,
        shuffle=False,
    )

    model.eval()
    all_global_descs = []
    for imgs, _ in tqdm(loader, desc=f'infer:{getattr(dataset, "seq", "unknown")}', leave=False):
        imgs = imgs.to(device, non_blocking=True)
        outputs = model(imgs)
        if model_type == 'stml':
            global_desc = outputs[branch]
        else:
            _, _, global_desc = outputs
        all_global_descs.append(global_desc.detach().cpu().numpy())

    return np.concatenate(all_global_descs, axis=0)


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    device = torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    query_seqs = parse_seq_list(args.query_seqs)
    eval_seqs = [args.database_seq] + query_seqs
    ckpt_path = resolve_checkpoint(args.load_from, args.checkpoint_path, args.ckpt)

    print(f'checkpoint={ckpt_path}', flush=True)
    print(f'device={device}', flush=True)
    print(f'database_seq={args.database_seq}', flush=True)
    print(f'query_seqs={query_seqs}', flush=True)
    print(f'descriptor_branch={args.descriptor_branch}', flush=True)
    print(f'eval_metric={args.eval_metric}', flush=True)

    model, checkpoint, load_result, model_type = build_model(args, ckpt_path, device)
    missing_keys = list(getattr(load_result, 'missing_keys', []))
    unexpected_keys = list(getattr(load_result, 'unexpected_keys', []))
    print(f'model_type={model_type}', flush=True)
    print(f'missing_keys={len(missing_keys)} unexpected_keys={len(unexpected_keys)}', flush=True)

    eval_datasets = []
    eval_global_descs = []
    for seq in eval_seqs:
        dataset = nclt_dataset.InferDataset(seq=seq, dataset_path=args.dataset_path)
        dataset.seq = seq
        global_descs = infer(
            model=model,
            dataset=dataset,
            device=device,
            batch_size=args.cache_batch_size,
            num_workers=args.threads,
            model_type=model_type,
            branch=args.descriptor_branch,
        )
        eval_datasets.append(dataset)
        eval_global_descs.append(global_descs)

    recalls_nclt = nclt_dataset.evaluateResults(eval_global_descs, eval_datasets, metric=args.eval_metric)
    mean_recall = float(np.mean(recalls_nclt))

    print('\n################# Recall @ top 1 on NCLT ########################\n', flush=True)
    for seq, recall in zip(query_seqs, recalls_nclt):
        print(f'{seq}: {recall * 100:.2f}', flush=True)
    print(f'mean: {mean_recall * 100:.2f}', flush=True)

    if args.output_json:
        output_dir = os.path.dirname(args.output_json)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        payload = {
            'checkpoint': ckpt_path,
            'model_type': model_type,
            'descriptor_branch': args.descriptor_branch,
            'eval_metric': args.eval_metric,
            'database_seq': args.database_seq,
            'query_seqs': query_seqs,
            'recall_by_seq': {seq: float(recall) for seq, recall in zip(query_seqs, recalls_nclt)},
            'mean_recall': mean_recall,
            'missing_keys': missing_keys,
            'unexpected_keys': unexpected_keys,
        }
        with open(args.output_json, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f'output_json={args.output_json}', flush=True)


if __name__ == '__main__':
    main()
