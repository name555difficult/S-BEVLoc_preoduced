import os
from os.path import join

import cv2
import numpy as np
import torch
import torch.utils.data as data
from tqdm import tqdm


def parse_seq_list(raw):
    if isinstance(raw, (list, tuple)):
        seqs = [str(seq).strip() for seq in raw if str(seq).strip()]
    else:
        seqs = [seq.strip() for seq in str(raw).split(',') if seq.strip()]
    if not seqs:
        raise ValueError('Expected at least one sequence')
    return seqs


def maybe_parse_seq_list(raw):
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(seq).strip() for seq in raw if str(seq).strip()]
    return [seq.strip() for seq in str(raw).split(',') if seq.strip()]


def build_fast_detector(threshold=None):
    if threshold is None:
        return cv2.FastFeatureDetector_create()
    return cv2.FastFeatureDetector_create(threshold=int(threshold))


def crop_patch_with_padding(image, center_xy, patch_size):
    height, width = image.shape[:2]
    half = patch_size // 2
    center_x, center_y = int(center_xy[0]), int(center_xy[1])

    x0 = center_x - half
    x1 = x0 + patch_size
    y0 = center_y - half
    y1 = y0 + patch_size

    patch = np.zeros((patch_size, patch_size), dtype=image.dtype)

    src_x0 = max(0, x0)
    src_x1 = min(width, x1)
    src_y0 = max(0, y0)
    src_y1 = min(height, y1)

    if src_x0 >= src_x1 or src_y0 >= src_y1:
        return patch

    dst_x0 = src_x0 - x0
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y0 = src_y0 - y0
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    patch[dst_y0:dst_y1, dst_x0:dst_x1] = image[src_y0:src_y1, src_x0:src_x1]
    return patch


def rotate_patch(patch):
    angle = np.random.randint(0, 360)
    matrix = cv2.getRotationMatrix2D((patch.shape[1] // 2, patch.shape[0] // 2), angle, 1.0)
    return cv2.warpAffine(
        patch,
        matrix,
        patch.shape[:2],
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def patch_to_tensor(patch):
    patch = (patch.astype(np.float32) / 256.0)
    patch = patch[np.newaxis, :, :].repeat(3, axis=0)
    return torch.from_numpy(patch)


class SBEVLocTrainingDataset(data.Dataset):
    def __init__(
        self,
        dataset_path='./data/KITTI/',
        train_seqs='00',
        subset_size=0,
        patch_size=201,
        distance_threshold_m=5.0,
        meters_per_pixel=0.4,
        negatives_per_query=10,
        apply_rotation_aug=True,
        fast_threshold=None,
    ):
        super().__init__()
        self.dataset_path = dataset_path
        self.train_seqs = parse_seq_list(train_seqs)
        self.patch_size = int(patch_size)
        self.distance_threshold_m = float(distance_threshold_m)
        self.meters_per_pixel = float(meters_per_pixel)
        self.negatives_per_query = int(negatives_per_query)
        self.apply_rotation_aug = bool(apply_rotation_aug)
        self.fast_threshold = fast_threshold
        self.distance_threshold_px = self.distance_threshold_m / self.meters_per_pixel
        samples = []
        for seq in self.train_seqs:
            img_dir = join(self.dataset_path, seq, 'bev_imgs')
            if not os.path.isdir(img_dir):
                raise FileNotFoundError(f'Cannot find BEV directory: {img_dir}')
            img_names = sorted(os.listdir(img_dir))
            samples.extend(
                {
                    'seq': seq,
                    'frame_name': img_name,
                    'img_path': join(img_dir, img_name),
                }
                for img_name in img_names
            )

        if subset_size and subset_size > 0:
            samples = samples[:subset_size]

        self.samples = self._build_metadata(samples, build_fast_detector(self.fast_threshold))
        if not self.samples:
            raise RuntimeError('No valid S-BEVLoc training samples were found')

    def _build_metadata(self, samples, detector):
        valid_samples = []
        for sample in tqdm(samples, desc='s-bevloc:init', leave=False):
            image = cv2.imread(sample['img_path'], cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue

            keypoints = detector.detect(image, None)
            if not keypoints:
                continue

            centers = np.array([[kp.pt[0], kp.pt[1]] for kp in keypoints], dtype=np.float32)
            centers = np.rint(centers).astype(np.int32)
            centers[:, 0] = np.clip(centers[:, 0], 0, image.shape[1] - 1)
            centers[:, 1] = np.clip(centers[:, 1], 0, image.shape[0] - 1)
            centers = np.unique(centers, axis=0)
            if centers.shape[0] <= self.negatives_per_query:
                continue

            diffs = centers[:, None, :] - centers[None, :, :]
            dists = np.linalg.norm(diffs.astype(np.float32), axis=-1)

            positives = []
            negatives = []
            valid_indices = []
            for idx in range(centers.shape[0]):
                positive_idx = np.where((dists[idx] < self.distance_threshold_px) & (dists[idx] > 0))[0]
                negative_idx = np.where(dists[idx] > self.distance_threshold_px)[0]
                positives.append(positive_idx.astype(np.int32))
                negatives.append(negative_idx.astype(np.int32))
                if len(positive_idx) > 0 and len(negative_idx) >= self.negatives_per_query:
                    valid_indices.append(idx)

            if not valid_indices:
                continue

            sample = dict(sample)
            sample['centers'] = centers
            sample['positives'] = positives
            sample['negatives'] = negatives
            sample['valid_indices'] = np.asarray(valid_indices, dtype=np.int32)
            valid_samples.append(sample)

        return valid_samples

    def __len__(self):
        return len(self.samples)

    def _read_image(self, index):
        image = cv2.imread(self.samples[index]['img_path'], cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f'Failed to read image: {self.samples[index]["img_path"]}')
        return image

    def _sample_center_triplet(self, index):
        sample = self.samples[index]
        query_center_idx = int(np.random.choice(sample['valid_indices']))
        positive_center_idx = int(np.random.choice(sample['positives'][query_center_idx]))
        negative_center_idx = np.random.choice(
            sample['negatives'][query_center_idx],
            self.negatives_per_query,
            replace=False,
        ).astype(np.int32)
        return query_center_idx, positive_center_idx, negative_center_idx

    def _build_patch(self, image, center_xy, augment):
        patch = crop_patch_with_padding(image, center_xy, self.patch_size)
        if augment and self.apply_rotation_aug:
            patch = rotate_patch(patch)
        return patch_to_tensor(patch)

    def sample_random_patch(self, index, augment=False):
        image = self._read_image(index)
        sample = self.samples[index]
        center_idx = int(np.random.choice(sample['valid_indices']))
        center = sample['centers'][center_idx]
        return self._build_patch(image, center, augment=augment)

    def __getitem__(self, index):
        image = self._read_image(index)
        sample = self.samples[index]
        query_center_idx, positive_center_idx, negative_center_idx = self._sample_center_triplet(index)

        query = self._build_patch(image, sample['centers'][query_center_idx], augment=True)
        positive = self._build_patch(image, sample['centers'][positive_center_idx], augment=True)
        negatives = [
            self._build_patch(image, sample['centers'][neg_idx], augment=True)
            for neg_idx in negative_center_idx.tolist()
        ]
        negatives = torch.stack(negatives, dim=0)
        return query, positive, negatives, index


class SBEVLocClusterDataset(data.Dataset):
    def __init__(self, train_dataset):
        super().__init__()
        self.train_dataset = train_dataset

    def __len__(self):
        return len(self.train_dataset)

    def __getitem__(self, index):
        return self.train_dataset.sample_random_patch(index, augment=False)


def s_bevloc_collate_fn(batch):
    batch = [sample for sample in batch if sample is not None]
    if not batch:
        return None, None, None, None

    query, positive, negatives, indices = zip(*batch)
    query = data.dataloader.default_collate(query)
    positive = data.dataloader.default_collate(positive)
    negatives = torch.cat(negatives, dim=0)
    indices = list(indices)
    return query, positive, negatives, indices
