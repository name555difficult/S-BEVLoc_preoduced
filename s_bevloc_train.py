import argparse
import json
import os
import random
import shutil
from datetime import datetime
from math import ceil
from os.path import exists, isdir, isfile, join

import faiss
import h5py
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, SubsetRandomSampler
from tqdm import tqdm

import kitti_dataset
import nclt_dataset
from REIN import REIN
from s_bevloc_data import (
    SBEVLocClusterDataset,
    SBEVLocTrainingDataset,
    maybe_parse_seq_list,
    parse_seq_list,
    s_bevloc_collate_fn,
)
from s_bevloc_loss import SoftCosLoss


def parse_args():
    parser = argparse.ArgumentParser(description='Train S-BEVLoc on top of the current BEVPlace++ codebase')
    parser.add_argument('--dataset_path', type=str, default='./data/KITTI/')
    parser.add_argument('--nclt_dataset_path', type=str, default='./data/NCLT/')
    parser.add_argument('--train_seqs', type=str, default='00')
    parser.add_argument('--eval_kitti_seqs', type=str, default='08')
    parser.add_argument(
        '--eval_nclt_query_seqs',
        type=str,
        default='2012-02-04,2012-03-17,2012-06-15,2012-09-28,2012-11-16,2013-02-23',
    )
    parser.add_argument('--eval_nclt_database_seq', type=str, default='2012-01-15')
    parser.add_argument('--output_root', type=str, default='./runs')
    parser.add_argument('--cache_path', type=str, default='./cache')
    parser.add_argument('--run_tag', type=str, default='s_bevloc')
    parser.add_argument('--subset_size', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--cache_batch_size', type=int, default=32)
    parser.add_argument('--kitti_eval_sample_interval', type=int, default=1)
    parser.add_argument('--kitti_eval_sample_interval_08', type=int, default=5)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--optimizer', type=str, default='AdamW', choices=['Adam', 'AdamW', 'SGD'])
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--seed', type=int, default=1024)
    parser.add_argument('--patch_size', type=int, default=201)
    parser.add_argument('--distance_threshold_m', type=float, default=5.0)
    parser.add_argument('--meters_per_pixel', type=float, default=0.4)
    parser.add_argument('--negatives_per_query', type=int, default=10)
    parser.add_argument('--tau', type=float, default=0.1)
    parser.add_argument('--rotations', type=int, default=8)
    parser.add_argument('--eval_metric', type=str, default='euclidean', choices=['euclidean', 'cosine'])
    parser.add_argument('--netvlad_clusters', type=int, default=64)
    parser.add_argument('--cluster_descriptors', type=int, default=10000)
    parser.add_argument('--cluster_descriptors_per_image', type=int, default=25)
    parser.add_argument('--fast_threshold', type=int, default=-1)
    parser.add_argument('--skip_eval', action='store_true')
    parser.add_argument('--device', type=str, default='')
    parser.add_argument('--resume_from', type=str, default='')
    parser.add_argument('--init_from', type=str, default='')
    parser.add_argument('--ckpt', type=str, default='best', choices=['latest', 'best'])
    parser.add_argument('--disable_global_descriptor_l2norm', dest='normalize_global_descriptor', action='store_false')
    parser.add_argument('--use_pretrained', dest='from_scratch', action='store_false')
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


def resolve_checkpoint_path(path_or_dir, ckpt_name):
    if not path_or_dir:
        return ''
    if isfile(path_or_dir):
        return path_or_dir
    if not isdir(path_or_dir):
        raise FileNotFoundError(f'Checkpoint path does not exist: {path_or_dir}')

    name_map = {
        'latest': 'checkpoint.pth.tar',
        'best': 'model_best.pth.tar',
    }
    ckpt_path = join(path_or_dir, name_map[ckpt_name])
    if not isfile(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')
    return ckpt_path


def strip_module_prefix(state_dict):
    if any(key.startswith('module.') for key in state_dict.keys()):
        return {key.replace('module.', '', 1): value for key, value in state_dict.items()}
    return state_dict


def load_checkpoint_state(model, checkpoint_path, optimizer=None):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    state_dict = strip_module_prefix(state_dict)
    model.load_state_dict(state_dict, strict=False)
    start_epoch = 0
    best_score = float('-inf')
    if optimizer is not None and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = int(checkpoint.get('epoch', -1)) + 1
        best_score = float(checkpoint.get('best_score', float('-inf')))
    return checkpoint, start_epoch, best_score


def build_optimizer(model, args):
    params = filter(lambda p: p.requires_grad, model.parameters())
    if args.optimizer == 'Adam':
        return optim.Adam(params, lr=args.lr, weight_decay=args.weight_decay)
    if args.optimizer == 'AdamW':
        return optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    return optim.SGD(params, lr=args.lr, weight_decay=args.weight_decay, momentum=0.9)


def get_cluster_cache_path(args):
    seq_tag = '-'.join(parse_seq_list(args.train_seqs))
    return join(args.cache_path, f's_bevloc_desc_cen_{seq_tag}.hdf5')


def init_netvlad_with_clusters(model, train_dataset, device, args):
    os.makedirs(args.cache_path, exist_ok=True)
    cache_file = get_cluster_cache_path(args)
    if not isfile(cache_file):
        cluster_dataset = SBEVLocClusterDataset(train_dataset)
        n_per_image = int(args.cluster_descriptors_per_image)
        n_descriptors = max(int(args.cluster_descriptors), int(args.netvlad_clusters))
        n_images = max(1, ceil(n_descriptors / n_per_image))
        sampled_indices = np.random.choice(
            len(cluster_dataset),
            n_images,
            replace=(len(cluster_dataset) < n_images),
        )
        sampler = SubsetRandomSampler(sampled_indices.tolist())
        loader = DataLoader(
            dataset=cluster_dataset,
            num_workers=args.threads,
            batch_size=args.cache_batch_size,
            shuffle=False,
            sampler=sampler,
        )

        total_descriptors = n_images * n_per_image
        with h5py.File(cache_file, mode='w') as h5:
            all_feats = h5.create_dataset(
                'descriptors',
                [total_descriptors, model.local_feat_dim],
                dtype=np.float32,
            )
            model.eval()
            write_index = 0
            with torch.no_grad():
                for query in tqdm(loader, desc='cluster:init', leave=False):
                    query = query.to(device, non_blocking=True)
                    local_feat, _, _ = model(query)
                    local_feat = local_feat.view(query.size(0), model.local_feat_dim, -1).permute(0, 2, 1)
                    for feat in local_feat:
                        sample_idx = np.random.choice(
                            feat.size(0),
                            n_per_image,
                            replace=(feat.size(0) < n_per_image),
                        )
                        sampled_feat = feat[sample_idx].detach().cpu().numpy()
                        all_feats[write_index:write_index + n_per_image] = sampled_feat
                        write_index += n_per_image

            kmeans = faiss.Kmeans(model.local_feat_dim, args.netvlad_clusters, niter=100, verbose=False)
            kmeans.train(all_feats[...])
            h5.create_dataset('centroids', data=kmeans.centroids)

    with h5py.File(cache_file, mode='r') as h5:
        clsts = h5['centroids'][...]
        traindescs = h5['descriptors'][...]
    model.pooling.init_params(clsts, traindescs)
    model.to(device)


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
    kitti_seqs = maybe_parse_seq_list(args.eval_kitti_seqs)
    if not kitti_seqs:
        return {}

    recalls = {}
    for seq in kitti_seqs:
        sample_interval = args.kitti_eval_sample_interval_08 if seq == '08' else args.kitti_eval_sample_interval
        dataset = kitti_dataset.InferDataset(
            seq=seq,
            dataset_path=args.dataset_path,
            sample_inteval=sample_interval,
        )
        global_descs = infer_descriptors(model, dataset, device, args.cache_batch_size, args.threads)
        recalls[seq] = float(kitti_dataset.evaluateResults(seq, global_descs, None, dataset, metric=args.eval_metric))
    return recalls


def evaluate_nclt(model, device, args):
    if not exists(args.nclt_dataset_path):
        return {}

    query_seqs = maybe_parse_seq_list(args.eval_nclt_query_seqs)
    if not query_seqs:
        return {}

    eval_seqs = [args.eval_nclt_database_seq] + query_seqs
    eval_datasets = []
    eval_global_descs = []
    for seq in eval_seqs:
        dataset = nclt_dataset.InferDataset(seq=seq, dataset_path=args.nclt_dataset_path)
        dataset.seq = seq
        eval_datasets.append(dataset)
        eval_global_descs.append(infer_descriptors(model, dataset, device, args.cache_batch_size, args.threads))

    recalls = nclt_dataset.evaluateResults(eval_global_descs, eval_datasets, metric=args.eval_metric)
    return {seq: float(recall) for seq, recall in zip(query_seqs, recalls)}


def evaluate_model(model, device, args):
    metrics = {
        'kitti': evaluate_kitti(model, device, args),
        'nclt': evaluate_nclt(model, device, args),
    }
    all_recalls = list(metrics['kitti'].values()) + list(metrics['nclt'].values())
    metrics['mean_recall'] = float(np.mean(all_recalls)) if all_recalls else None
    return metrics


def save_checkpoint(state, is_best, model_out_path, filename='checkpoint.pth.tar'):
    os.makedirs(model_out_path, exist_ok=True)
    filename = join(model_out_path, filename)
    torch.save(state, filename)
    if is_best:
        shutil.copyfile(filename, join(model_out_path, 'model_best.pth.tar'))


def train_one_epoch(epoch, model, train_loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    n_batches = len(train_loader)
    for iteration, batch in enumerate(train_loader, start=1):
        query, positive, negatives, _ = batch
        if query is None:
            continue

        batch_size = query.size(0)
        inputs = torch.cat([query, positive, negatives], dim=0).to(device, non_blocking=True)
        _, _, global_descs = model(inputs)

        negative_count = negatives.size(0) // batch_size
        global_descs_q, global_descs_p, global_descs_n = torch.split(
            global_descs,
            [batch_size, batch_size, negatives.size(0)],
            dim=0,
        )
        global_descs_n = global_descs_n.view(batch_size, negative_count, -1)

        optimizer.zero_grad(set_to_none=True)
        loss, stats = criterion(global_descs_q, global_descs_p, global_descs_n)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        if iteration % 20 == 0 or n_batches <= 10:
            print(
                f'epoch={epoch} step={iteration}/{n_batches} loss={loss.item():.4f} '
                f'pos_sim={stats["positive_sim"]:.4f} neg_sim={stats["negative_sim"]:.4f}',
                flush=True,
            )

    avg_loss = running_loss / max(1, n_batches)
    print(f'epoch={epoch} avg_loss={avg_loss:.4f}', flush=True)
    return avg_loss


def main():
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    print(f'device={device}', flush=True)
    print(f'train_seqs={parse_seq_list(args.train_seqs)}', flush=True)

    train_set = SBEVLocTrainingDataset(
        dataset_path=args.dataset_path,
        train_seqs=args.train_seqs,
        subset_size=args.subset_size,
        patch_size=args.patch_size,
        distance_threshold_m=args.distance_threshold_m,
        meters_per_pixel=args.meters_per_pixel,
        negatives_per_query=args.negatives_per_query,
        apply_rotation_aug=True,
        fast_threshold=(None if args.fast_threshold < 0 else args.fast_threshold),
    )
    print(f'train_samples={len(train_set)}', flush=True)

    model = REIN(
        from_scratch=args.from_scratch,
        rotations=args.rotations,
        normalize_global_descriptor=args.normalize_global_descriptor,
    ).to(device)
    optimizer = build_optimizer(model, args)
    criterion = SoftCosLoss(tau=args.tau).to(device)

    resume_ckpt = resolve_checkpoint_path(args.resume_from, args.ckpt) if args.resume_from else ''
    init_ckpt = resolve_checkpoint_path(args.init_from, args.ckpt) if args.init_from else ''

    start_epoch = 0
    best_score = float('-inf')

    if resume_ckpt:
        print(f'resume_from={resume_ckpt}', flush=True)
        checkpoint, start_epoch, best_score = load_checkpoint_state(model, resume_ckpt, optimizer=optimizer)
        if 'args' in checkpoint:
            print('resumed training state from checkpoint', flush=True)
    else:
        if init_ckpt:
            print(f'init_from={init_ckpt}', flush=True)
            load_checkpoint_state(model, init_ckpt)
        else:
            print('initializing NetVLAD clusters', flush=True)
            init_netvlad_with_clusters(model, train_set, device, args)

    os.makedirs(args.output_root, exist_ok=True)
    run_dir = join(args.output_root, f'{args.run_tag}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}')
    os.makedirs(run_dir, exist_ok=True)
    with open(join(run_dir, 'flags.json'), 'w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    print(f'run_dir={run_dir}', flush=True)

    train_loader = DataLoader(
        dataset=train_set,
        num_workers=args.threads,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=s_bevloc_collate_fn,
        pin_memory=(device.type == 'cuda'),
    )

    for epoch in range(start_epoch, args.epochs):
        avg_loss = train_one_epoch(epoch + 1, model, train_loader, optimizer, criterion, device)

        metrics = {'kitti': {}, 'nclt': {}, 'mean_recall': None}
        score = -avg_loss
        if not args.skip_eval:
            metrics = evaluate_model(model, device, args)
            if metrics['kitti']:
                for seq, recall in metrics['kitti'].items():
                    print(f'kitti seq={seq} recall@1={recall:.4f}', flush=True)
            if metrics['nclt']:
                for seq, recall in metrics['nclt'].items():
                    print(f'nclt seq={seq} recall@1={recall:.4f}', flush=True)
            if metrics['mean_recall'] is not None:
                score = metrics['mean_recall']
                print(f'eval mean_recall@1={metrics["mean_recall"]:.4f}', flush=True)

        is_best = score > best_score
        if is_best:
            best_score = score

        save_checkpoint(
            {
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'recalls': metrics['mean_recall'],
                'best_score': best_score,
                'optimizer': optimizer.state_dict(),
                'avg_loss': avg_loss,
                'metrics': metrics,
                'args': vars(args),
            },
            is_best,
            run_dir,
        )

    print(f'best_score={best_score:.4f}', flush=True)


if __name__ == '__main__':
    main()
