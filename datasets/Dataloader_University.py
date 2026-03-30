import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import os
import numpy as np
from PIL import Image
import glob
import cv2
from tqdm import tqdm
import time
import random
import copy
from collections import Counter


class Dataloader_University(Dataset):
    def __init__(self, root, transforms, names=['satellite', 'drone']):
        super(Dataloader_University).__init__()
        self.transforms_drone_street = transforms['train']
        self.transforms_satellite = transforms['satellite']
        self.root = root
        self.names = names
        # 获取所有图片的相对路径分别放到对应的类别中
        # {satelite:{0839:[0839.jpg],0840:[0840.jpg]}}
        dict_path = {}
        for name in names:
            dict_ = {}
            for cls_name in os.listdir(os.path.join(root, name)):
                img_list = os.listdir(os.path.join(root, name, cls_name))
                img_path_list = [os.path.join(
                    root, name, cls_name, img) for img in img_list]
                dict_[cls_name] = img_path_list
            dict_path[name] = dict_
            # dict_path[name+"/"+cls_name] = img_path_list

        # 获取设置名字与索引之间的镜像
        cls_names = os.listdir(os.path.join(root, names[0]))
        cls_names.sort()
        map_dict = {i: cls_names[i] for i in range(len(cls_names))}

        self.cls_names = cls_names
        self.map_dict = map_dict
        self.dict_path = dict_path
        self.index_cls_nums = 2

    # 从对应的类别中抽一张出来
    def sample_from_cls(self, name, cls_num):
        img_path = self.dict_path[name][cls_num]
        img_path = np.random.choice(img_path, 1)[0]
        # img = Image.open(img_path).convert("RGB")
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img

    def __getitem__(self, index):
        cls_nums = self.map_dict[index]
        img = self.sample_from_cls("satellite", cls_nums)
        # img_s = self.transforms_satellite(img)
        img_s = self.transforms_satellite(image=img)['image']

        # img = self.sample_from_cls("street",cls_nums)
        # img_st = self.transforms_drone_street(img)

        img = self.sample_from_cls("drone", cls_nums)
        # img_d = self.transforms_drone_street(img)
        img_d = self.transforms_drone_street(image=img)['image']
        return img_s, img_d, index

    def __len__(self):
        return len(self.cls_names)
    
    # def shuffle(self, ):

    #         '''
    #         custom shuffle function for unique class_id sampling in batch
    #         '''
            
    #         print("\nShuffle Dataset:")
            
    #         pair_pool = copy.deepcopy(self.pairs)
              
    #         # Shuffle pairs order
    #         random.shuffle(pair_pool)
           
            
    #         # Lookup if already used in epoch
    #         pairs_epoch = set()   
    #         idx_batch = set()
     
    #         # buckets
    #         batches = []
    #         current_batch = []
             
    #         # counter
    #         break_counter = 0
            
    #         # progressbar
    #         pbar = tqdm()
    
    #         while True:
                
    #             pbar.update()
                
    #             if len(pair_pool) > 0:
    #                 pair = pair_pool.pop(0)
                    
    #                 idx, _, _, _ = pair
                    
    #                 if idx not in idx_batch and pair not in pairs_epoch:
                        
    #                     idx_batch.add(idx)
    #                     current_batch.append(pair)
    #                     pairs_epoch.add(pair)
            
    #                     break_counter = 0
                        
    #                 else:
    #                     # if pair fits not in batch and is not already used in epoch -> back to pool
    #                     if pair not in pairs_epoch:
    #                         pair_pool.append(pair)
                            
    #                     break_counter += 1
                        
    #                 if break_counter >= 512:
    #                     break
                   
    #             else:
    #                 break

    #             if len(current_batch) >= self.shuffle_batch_size:
                
    #                 # empty current_batch bucket to batches
    #                 batches.extend(current_batch)
    #                 idx_batch = set()
    #                 current_batch = []
       
    #         pbar.close()
            
    #         # wait before closing progress bar
    #         time.sleep(0.3)
            
    #         self.samples = batches
            
    #         print("Original Length: {} - Length after Shuffle: {}".format(len(self.pairs), len(self.samples))) 
    #         print("Break Counter:", break_counter)
    #         print("Pairs left out of last batch to avoid creating noise:", len(self.pairs) - len(self.samples))
    #         print("First Element ID: {} - Last Element ID: {}".format(self.samples[0][0], self.samples[-1][0]))  


class DataLoader_Inference(Dataset):
    def __init__(self, root, transforms):
        super(DataLoader_Inference, self).__init__()
        self.root = root
        self.imgs = glob.glob(root+"/*.tif")
        self.tranforms = transforms
        sorted(self.imgs)
        self.labels = [os.path.basename(img).split(".tif")[
            0] for img in self.imgs]

    def __getitem__(self, index):
        img = Image.open(self.imgs[index])
        return self.tranforms(img), self.labels[index]

    def __len__(self):
        return len(self.imgs)


class Sampler_University(object):
    r"""Base class for all Samplers.
    Every Sampler subclass has to provide an :meth:`__iter__` method, providing a
    way to iterate over indices of dataset elements, and a :meth:`__len__` method
    that returns the length of the returned iterators.
    .. note:: The :meth:`__len__` method isn't strictly required by
              :class:`~torch.utils.data.DataLoader`, but is expected in any
              calculation involving the length of a :class:`~torch.utils.data.DataLoader`.
    """

    def __init__(self, data_source, batchsize=8, sample_num=4):
        self.data_len = len(data_source)
        self.batchsize = batchsize
        self.sample_num = sample_num

    def __iter__(self):
        while True:
            list = np.arange(0, self.data_len)
            np.random.shuffle(list)
            nums = np.repeat(list, self.sample_num, axis=0)
            np.random.shuffle(nums)
            # 保证每个 batch 中没有重复的标签
            batches = []
            count = 0
            while len(nums) >= self.batchsize:
                batch = nums[:self.batchsize]
                count = count + 1
                if count > 500:
                    break
                if len(np.unique(batch)) == self.batchsize:  # 如果每个批次的标签唯一
                    batches.append(batch)
                    nums = nums[self.batchsize:]  # 取下一个批次
                    #count = count + 1
                    #if count > 500:
                        #break
                else:
                    # 如果标签不唯一，重新打乱并重新生成批次
                    np.random.shuffle(nums)
            if count > 500:
                continue
            if len(nums) < self.batchsize:
                break
            # for i in range(0, len(nums), self.batchsize):
            #     batch = nums[i:i + self.batchsize]
            #     # 检查 batch 是否符合要求，如果不符合，则重新打乱
            #     while len(batch) != len(np.unique(batch)):
            #         np.random.shuffle(nums)
            #         batch = nums[i:i + self.batchsize]
            #     batches.append(batch)
        new_nums = np.concatenate(batches)
        return iter(new_nums)
        # return iter(nums)

    def __len__(self):
        return len(self.data_source)
    

    


def train_collate_fn(batch):
    """
    # collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
    """
    img_s, img_d, ids = zip(*batch)
    ids = torch.tensor(ids, dtype=torch.int64)
    return [torch.stack(img_s, dim=0), ids], [torch.stack(img_d, dim=0), ids]


if __name__ == '__main__':
    transform_train_list = [
        # transforms.RandomResizedCrop(size=(opt.h, opt.w), scale=(0.75,1.0), ratio=(0.75,1.3333), interpolation=3), #Image.BICUBIC)
        transforms.Resize((256, 256), interpolation=3),
        transforms.Pad(10, padding_mode='edge'),
        transforms.RandomCrop((256, 256)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]

    transform_train_list = {"satellite": transforms.Compose(transform_train_list),
                            "train": transforms.Compose(transform_train_list)}
    datasets = Dataloader_University(root="/home/dmmm/University-Release/train",
                                     transforms=transform_train_list, names=['satellite', 'drone'])
    samper = Sampler_University(datasets, 8)
    dataloader = DataLoader(datasets, batch_size=8, num_workers=0,
                            sampler=samper, collate_fn=train_collate_fn)
    for data_s, data_d in dataloader:
        print()
