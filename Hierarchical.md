A sample example would run:

```python
from scvi.dataset import *
from scvi.inference import *
from scvi.models import *

# 1 - Purified populations datasets
dataset = (
    GeneExpressionDataset.load_pickle("data/10X/t_cells.pickle")
)

dataset.subsample_genes(3000)
dataset.X = dataset.X.A
dataset.dense = True

# 2 - Hardcoded label groups in the model -
labels_groups = [0, 0, 0, 1, 0, 1]
use_labels_groups = True
model = SVAEC(dataset.nb_genes, n_batch=dataset.n_batches, n_labels=dataset.n_labels,
              labels_groups=labels_groups, use_labels_groups=use_labels_groups)

infer = JointSemiSupervisedVariationalInference(model, dataset, verbose=True, frequency=1)
infer.data_loaders.to_monitor = ['unlabelled']
infer.metrics_to_monitor = ['ll', 'hierarchical_accuracy']
infer.train(n_epochs=20)
```

With Hierarchical
```
EPOCH [0/20]: 
LL for unlabelled is : 11119.5428
Acc for unlabelled is : 0.1859
H-Acc for unlabelled is : 0.3445


EPOCH [1/20]: 
LL for unlabelled is : 1544.8602
Acc for unlabelled is : 0.6292
H-Acc for unlabelled is : 0.9192


EPOCH [2/20]: 
LL for unlabelled is : 1473.4409
Acc for unlabelled is : 0.6828
H-Acc for unlabelled is : 0.9551


EPOCH [3/20]: 
LL for unlabelled is : 1445.0093
Acc for unlabelled is : 0.6969
H-Acc for unlabelled is : 0.9644
```

Without Hierarchical
```
EPOCH [0/20]: 
LL for unlabelled is : 11077.2824
Acc for unlabelled is : 0.1586
H-Acc for unlabelled is : 0.3445


EPOCH [1/20]: 
LL for unlabelled is : 1538.1344
Acc for unlabelled is : 0.6696
H-Acc for unlabelled is : 0.9375


EPOCH [2/20]: 
LL for unlabelled is : 1479.6357
Acc for unlabelled is : 0.6931
H-Acc for unlabelled is : 0.9544


EPOCH [3/20]: 
LL for unlabelled is : 1450.2207
Acc for unlabelled is : 0.7236
H-Acc for unlabelled is : 0.9775
```