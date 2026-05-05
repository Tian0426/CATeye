## Title
Code for “CATeye: Coupled Attribute–Topology Invariance Learning for Voucher Abuse Detection”

## Environment Setup
Build an environment with Anaconda to install required packages.
```
conda create -n CATeye python=3.8.18
conda activate CATeye
pip install -r requirement.txt
```

## Dataset
[Elliptic](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)

## Usage
```
python main.py  --seed 24 --target_date 'elliptic' --gpu 0
```