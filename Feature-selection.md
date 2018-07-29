This is a small snippet on feature selection using cortex. Scmap argues HIV is worse than a m3drop like strategy. Here we see with RF classifier and test accuracy of that features selection is more relevant with respect to labels but find not meaningful signal pointing in that direction.

```python
from scvi.dataset import CortexDataset
from scvi.inference import  SemiSupervisedVariationalInference

from scvi.models import VAEC
import copy

import numpy as np

cortex_dataset_ = CortexDataset()
n_splits =[10,20,50]
n_genes_array = [50, 100, 200, 300]
scores = np.zeros((len(n_splits), len(n_genes_array),2))

for i,n_labels in enumerate(n_splits):
    for j, n_genes in enumerate(n_genes_array):
        cortex_dataset = copy.deepcopy(cortex_dataset_)
        cortex_dataset.subsample_genes(n_genes)
        model = VAEC(cortex_dataset.nb_genes, cortex_dataset.n_batches, cortex_dataset.n_labels)
        infer = SemiSupervisedVariationalInference(model,cortex_dataset, n_labelled_samples_per_class=n_labels)
        scores[i,j,0] = infer.svc_rf()[1].unweighted

        cortex_dataset = copy.deepcopy(cortex_dataset_)
        cortex_dataset.subsample_genes_m3drop(n_genes)

        model = VAEC(cortex_dataset.nb_genes, cortex_dataset.n_batches, cortex_dataset.n_labels)
        infer = SemiSupervisedVariationalInference(model,cortex_dataset, n_labelled_samples_per_class=n_labels)
        scores[i, j,1] = infer.svc_rf()[1].unweighted
```

And the output:
```
>>> scores
array([[[ 0.879046  ,  0.82282794],
        [ 0.8528109 ,  0.88006814],
        [ 0.92572402,  0.88926746],
        [ 0.92402044,  0.91856899]],

       [[ 0.87469459,  0.8069808 ],
        [ 0.904363  ,  0.92635253],
        [ 0.94764398,  0.93438045],
        [ 0.9417103 ,  0.94275742]],

       [[ 0.90885122,  0.90131827],
        [ 0.94463277,  0.94312618],
        [ 0.95743879,  0.95291902],
        [ 0.94651601,  0.95894539]]])
```