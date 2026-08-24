## CATeye: Coupled Attribute–Topology Invariance Learning for Voucher Abuse Detection
Code for CIKM 2026 Applied Research Track paper “CATeye: Coupled Attribute–Topology Invariance Learning for Voucher Abuse Detection”. 

## Abstract
>Voucher abuse poses a major challenge in e-commerce, where malicious users exploit promotional vouchers for profit. Unfortunately, fraud patterns evolve rapidly over time and across regions, causing distribution shifts that degrade existing detection models unless retrained frequently. To tackle this, we propose the Coupled Attribute–Topology Invariance Learning framework (CATeye). The key challenge arises from coupled attribute–topology shift, where edges built from attribute proximity cause environment-driven attribute shift to induce shifted topology, thereby amplifying variant signals through GNN message passing. CATeye sees through such coupled shifts with two learnable selectors. First, an Attribute Invariance Selector (AIS) learns node-adaptive masks to filter out non-invariant attributes. Then, conditioned on retained invariant attributes, an Edge Invariance Selector (EIS) samples an invariant subgraph and isolates non-invariant edges. Using the resulting invariant and non-invariant components, CATeye constructs multiple views and applies view-specific objectives to emphasize domain-invariant representations while suppressing domain-specific variations. Experiments on both a proprietary dataset from Lazada, a major Southeast Asian e-commerce platform, and a public benchmark show that CATeye consistently outperforms nine strong domain generalization and graph anomaly detection baselines, achieving up to an 8.61% improvement in average F1 score over the strongest baseline.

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
