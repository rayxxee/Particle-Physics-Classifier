# Model Card — EdgeConv Graph Neural Network (DGCNN-style)

- **Architecture:** Reshapes 35 event features into 5 particle nodes x 7 features, constructs $k$-NN graphs in $(\eta, \phi)$ space, applies EdgeConv message passing (`MLP([h_i || h_j - h_i])`) with max aggregation, global mean pooling, and MLP classifier head (`src/models/gnn/model.py`).
- **Portability:** Uses PyTorch Geometric (`torch_geometric`) on GPU/Colab and automatically falls back to state-dict-compatible pure PyTorch EdgeConv + `cdist` kNN when PyG is absent on CPU serving hosts.
- **Current Local Fixture Benchmark:** Test AUC `0.4790`, 9,153 params (upgradeable via `make colab-train-all`).
