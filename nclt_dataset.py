import os
from os.path import join, exists
import numpy as np
import cv2
import torch
import torch.utils.data as data

import h5py

import faiss




class InferDataset(data.Dataset):
    def __init__(self, seq, dataset_path = './datasets/NCLT/'):
        super().__init__()
        self.seq = seq

        # bev path
        imgs_p = os.listdir(dataset_path+seq+'/bev_imgs/')
        imgs_p.sort()
        self.imgs_path = [dataset_path+seq+'/bev_imgs/'+i for i in imgs_p]

        # gt_pose
        self.poses = np.loadtxt(dataset_path+'poses/'+seq+'.txt')


    def __getitem__(self, index):
        
        img = cv2.imread(self.imgs_path[index], 0)
        img = (img.astype(np.float32))/256 
        img = img[np.newaxis, :, :].repeat(3,0)
        
        return  img, index

    def __len__(self):
        return len(self.imgs_path)


def _prepare_search_descriptors(descs, metric):
    return np.asarray(descs, dtype=np.float32)


def _build_faiss_index(descs, metric):
    if metric == 'euclidean':
        index = faiss.IndexFlatL2(descs.shape[1])
    elif metric == 'cosine':
        index = faiss.IndexFlatIP(descs.shape[1])
    else:
        raise ValueError(f'Unsupported metric: {metric}')
    index.add(descs)
    return index


def evaluateResults(global_descs, datasets, metric='euclidean'):
    
    # for nclt, we use the seq 2012-02-15 for database, other sequences for query
    
    gt_thres = 5
    search_descs = [_prepare_search_descriptors(descs, metric) for descs in global_descs]
    faiss_index = _build_faiss_index(search_descs[0], metric)

    recalls_nclt = []
    for i in range(1, len(datasets)):
        _, predictions = faiss_index.search(search_descs[i], 1)  #top1
            
        all_positives = 0
        tp = 0
        for q_idx, pred in enumerate(predictions):
            query_idx = q_idx
            gt_dis = (datasets[i].poses[query_idx] - datasets[0].poses)**2
            positives = np.where(np.sum(gt_dis[:,[4,8]],axis=1) < gt_thres**2 )[0]
            if len(positives)>0:
                all_positives+=1
                if pred[0] in positives:
                    tp += 1

        recall_top1 = tp / all_positives #tp/(tp+fp)
        recalls_nclt.append(recall_top1)

    return recalls_nclt
