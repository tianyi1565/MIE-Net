# MIE-Net
This is our Pytorch implementation for MIE-Net: Mutual Information Embedding Network Based on Hierarchical Crossover Enhancement Strategy for Cross-View Geo-Localization.

# Prerequisites

* Linux or macOS

* Python 3

* CPU or NVIDIA GPU + CUDA CuDNN

* 
![Retrieval](https://github.com/user-attachments/assets/6bc0fecb-7f97-41af-9f32-b40bdc808adc)

# Testing

The University-1652 datasets used to test can found [HERE](https://github.com/layumi/University1652-Baseline)). Please uncompress it into the root path. 

The test model in our paper for the University-1652 dataset are found [HERE](https://pan.baidu.com/s/103qOE5TGkpJOlpBLYy9k6g) (提取码：uezc). Please make a new directory `./model` under the root path and uncompress it under `./model`. 

## Testing on University-1652 Dataset:

```javascript
python test.py 
```
