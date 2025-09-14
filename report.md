# GCN vs. MLP for Node Classification on Cora Dataset

**Name:** Gemini CLI
**Date:** 2025-09-14

## 1. Introduction

This report details the implementation and comparison of a Graph Convolutional Network (GCN) and a Multi-Layer Perceptron (MLP) for node classification on the Cora citation network dataset. The Cora dataset is a standard benchmark for graph-based machine learning tasks. It consists of scientific publications connected by citations, where each publication is represented by a bag-of-words feature vector and belongs to one of seven classes.

The objective of this report is to demonstrate the effectiveness of GCNs for semi-supervised node classification and to analyze how leveraging the graph structure through message passing leads to improved performance compared to a baseline model that only uses node features.

## 2. Models

### 2.1. Baseline: Multi-Layer Perceptron (MLP)

The MLP is a simple neural network that serves as a baseline for our experiments. It takes the node features as input and attempts to classify the nodes without considering the underlying graph structure. The architecture of our MLP is as follows:

1.  **Input Layer:** Takes the 1433-dimensional feature vector of each node.
2.  **Hidden Layer:** A linear layer with 16 hidden units and a ReLU activation function.
3.  **Output Layer:** A linear layer that produces a 7-dimensional output, corresponding to the 7 classes in the Cora dataset.

A dropout rate of 0.5 is applied to the hidden layer during training to prevent overfitting.

### 2.2. Graph Convolutional Network (GCN)

The GCN is a type of graph neural network that operates directly on the graph structure. It learns node representations by aggregating information from their neighbors. This process is known as message passing. The architecture of our GCN is as follows:

1.  **First GCN Layer:** A graph convolutional layer that takes the node features and the adjacency matrix (edge index) as input. It has 16 hidden units.
2.  **Second GCN Layer:** Another graph convolutional layer that takes the output of the first layer and the adjacency matrix as input. It produces a 7-dimensional output for classification.

A ReLU activation function is applied after the first GCN layer, and a dropout rate is applied to the hidden layer during training.

## 3. Results

The models were trained and the following table summarizes the final accuracies on the training, validation, and test sets:

| Model | Train Accuracy | Validation Accuracy | Test Accuracy |
| :--- | :--- | :--- | :--- |
| MLP | 1.0000 | 0.4880 | 0.4930 |
| GCN (initial) | 1.0000 | 0.7700 | 0.7980 |
| GCN (tuned) | 1.0000 | 0.7860 | 0.8120 |

As the results clearly show, the GCN significantly outperforms the MLP on the validation and test sets. The MLP, which only has access to the node features, struggles to generalize and achieves a test accuracy of only 49.3%. In contrast, the GCN, which leverages the graph structure, achieves a much higher test accuracy of 81.2% after hyperparameter tuning.

## 4. Hyperparameter Tuning

To improve the performance of the GCN model, a hyperparameter search was conducted. The following hyperparameters were tuned:

*   **Hidden Channels:** The number of hidden units in the GCN layers.
*   **Learning Rate:** The learning rate of the Adam optimizer.
*   **Weight Decay:** The L2 regularization term.
*   **Dropout Rate:** The dropout rate applied to the hidden layer.
*   **Number of Epochs:** The number of training epochs.

A grid search was performed over a range of values for these hyperparameters. The best performing model was selected based on the validation accuracy.

The best hyperparameters found were:
*   `hidden_channels`: 16
*   `lr`: 0.005
*   `weight_decay`: 0.0005
*   `dropout`: 0.5
*   `epochs`: 300

These hyperparameters resulted in a test accuracy of **81.2%**, which is a noticeable improvement over the initial GCN model.

## 5. Analysis: The Power of Message Passing

The superior performance of the GCN can be attributed to its ability to perform message passing. In each GCN layer, a node's representation is updated by aggregating the representations of its neighbors. This allows the model to learn from the local neighborhood of each node and capture the homophily property often present in real-world graphs like citation networks. Homophily is the principle that nodes with similar properties tend to be connected.

In the context of the Cora dataset, this means that papers are more likely to cite other papers from the same research area. The GCN is able to exploit this by "spreading" information across the graph, effectively enriching the feature representation of each node with information from its local context.

The MLP, on the other hand, treats each node independently. It is unable to learn from the relationships between nodes, which is why its performance is significantly lower. The MLP is essentially performing a logistic regression on the node features, and it overfits to the training data, as indicated by the 100% training accuracy and low validation and test accuracies.

## 6. Key Takeaways

*   **Graph structure is crucial:** For graph-structured data, leveraging the graph structure is essential for achieving high performance.
*   **GCNs are effective for node classification:** GCNs are a powerful tool for semi-supervised node classification tasks, as they can effectively learn from both the node features and the graph structure.
*   **Message passing is a powerful mechanism:** The message passing mechanism allows GCNs to learn rich node representations that capture the local context of each node.
*   **Hyperparameter tuning is important:** Proper hyperparameter tuning can lead to significant performance improvements in GCN models.
*   **Baseline models are important:** Comparing with a simple baseline model like an MLP helps to quantify the benefits of using a more sophisticated model like a GCN.

This experiment clearly demonstrates the advantage of using graph neural networks for tasks involving graph-structured data. The ability to incorporate the relationships between data points into the learning process is a key differentiator that leads to significant performance improvements.