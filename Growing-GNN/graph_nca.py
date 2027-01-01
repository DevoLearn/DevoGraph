import pandas as pd
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv
import cma

class GraphNCA(nn.Module):
    def __init__(self, graph, csv_path, num_channels: int = 16):
        """
        Initializes the GraphNCA model.
        
        Args:
            graph (Graph): The graph structure on which the model operates.
            csv_path (str): Path to the CSV file containing true positions.
            num_channels (int): Number of channels or features for each node in the graph (default: 16).
        """
        super().__init__()
        self.graph = graph

        # Division being trained, see set_division()
        self.data = None
        self.parent_index = None

        # Initialize distance matrices
        self.predicted_distance_matrix = None
        self.true_distance_matrix = None

        # Load true positions of cells from CSV
        self.true_positions = self.load_positions_from_csv(csv_path)

        self.num_channels = num_channels

        # Perception network based on GCNConv
        self.perception_net = GCNConv(
            self.num_channels, self.num_channels * 3, bias=False
        )
        
        # Update network
        self.update_net = nn.Sequential(
            nn.Linear(self.num_channels * 3, 32),
            nn.ReLU(),
            nn.Linear(32, self.num_channels),
        )
        
        # Split network for generating daughter cells
        self.split_network = nn.Sequential(        
            nn.Linear(self.num_channels, 32),
            nn.ReLU(),
            nn.Linear(32, self.num_channels * 2),
        )


    def forward(self, xx, edge_index):
        """
        Forward pass for updating node features.

        Args:
            xx (Tensor): Input node features.
            edge_index (Tensor): Edge connectivity information.

        Returns:
            Tensor: Updated node features.
        """
        features = self.perception_net(xx, edge_index)        
        update = self.update_net(features)
        xx = xx.clone() + update

        return xx


    def load_positions_from_csv(self, csv_path):
        """
        Loads the true positions of cells from a CSV file.

        Args:
            csv_path (str): Path to the CSV file.

        Returns:
            dict: A dictionary mapping cell labels to their 3D positions as tensors.
        """
        df = pd.read_csv(csv_path)
        true_positions = {}
        for _, row in df.iterrows():
            cell_label = row['Parent Cell']
            position = (row['parent_x'], row['parent_y'], row['parent_z'])
            true_positions[cell_label] = torch.tensor(position, dtype=torch.float32)
        return true_positions


    def predict_daughters(self, data, parent_index):
        """
        Predict the features of the two daughters of a cell.

        Args:
            data (Data): The graph before the division.
            parent_index (int): Index of the dividing cell.

        Returns:
            Tensor: Features of the daughters, shape (2, num_channels).
        """
        # Normalize node features
        mean = data.x.mean(dim=0, keepdim=True)
        std = data.x.std(dim=0, keepdim=True) + 1e-6

        # Update node features using the forward pass
        xx = self.forward((data.x - mean) / std, data.edge_index)

        # Split parent cell into two daughter cells
        return self.split_network(xx[parent_index]).view(2, self.num_channels)


    def set_division(self, graph, parent_index, daughter_labels):
        """
        Select the division that objective_function() evaluates.

        Args:
            graph (Graph): The graph before the division.
            parent_index (int): Index of the dividing cell.
            daughter_labels (list): Labels of the two daughter cells.
        """
        self.graph = graph.copy()
        self.data = self.graph.to_data()
        self.parent_index = parent_index

        # Same order as Graph.add_daughter_cells(): the first daughter replaces
        # the parent, the second goes to the end.
        labels = list(self.graph.labels.values())
        labels[parent_index] = daughter_labels[0]
        labels.append(daughter_labels[1])
        positions = torch.stack([self.true_positions[label] for label in labels])
        self.true_distance_matrix = torch.cdist(positions, positions)


    def objective_function(self, params):
        """
        Objective function for optimization. Calculates the loss based on parameters.

        Args:
            params (list): List of model parameters to be optimized.

        Returns:
            float: The calculated loss.
        """
        # Assign the parameters to the model
        self.set_parameters(params)

        # Grow the graph with these parameters and compare the distances
        with torch.no_grad():
            self.update_distance_matrices()
            loss = self.calculate_loss()
        return loss.item()


    def set_parameters(self, params):
        """
        Set the parameters of the model.

        Args:
            params (list): Flattened list of model parameters.
        """
        start = 0
        for p in self.parameters():
            end = start + p.numel()
            p.data.copy_(torch.tensor(params[start:end]).view_as(p))
            start = end


    def optimize_with_cma_es(self, graph, parent_index, daughter_labels, sigma=0.02, max_iterations=50):
        """
        Optimize model parameters using CMA-ES (Covariance Matrix Adaptation Evolution Strategy).

        Trains the model on one division. Call it before grow(), which then
        places the daughters with the trained parameters.

        Args:
            graph (Graph): The graph before the division.
            parent_index (int): Index of the dividing cell.
            daughter_labels (list): Labels of the two daughter cells.
            sigma (float): Initial CMA-ES step size. Large steps make the weights, and
                with them the predicted positions, grow with every division.
            max_iterations (int): Maximum number of CMA-ES iterations.
        """
        initial_params = torch.cat([p.flatten() for p in self.parameters()]).detach().numpy()

        # Initialize CMA-ES optimizer
        es = cma.CMAEvolutionStrategy(initial_params, sigma, {'maxiter': max_iterations})

        self.set_division(graph, parent_index, daughter_labels)

        # Perform optimization loop
        while not es.stop():
            solutions = es.ask()
            losses = [self.objective_function(x) for x in solutions]
            es.tell(solutions, losses)

        # Retrieve optimized parameters
        optimized_params = es.result.xbest
        self.set_parameters(optimized_params)


    def update_distance_matrices(self):
        """
        Update the predicted distance matrix with the daughters placed by the current parameters.
        """
        daughters = self.predict_daughters(self.data, self.parent_index)
        x = torch.cat([self.data.x, daughters[1:]])
        x[self.parent_index] = daughters[0]
        x = torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=-1e6).clamp(min=-1e6, max=1e6)
        self.predicted_distance_matrix = torch.cdist(x, x)


    def calculate_loss(self):
        """
        Calculate the MSE (Mean Squared Error) loss between the predicted and true distance matrices.

        Returns:
            Tensor: The total loss, including regularization.
        """
        criterion = nn.MSELoss()
        mse_loss = criterion(self.predicted_distance_matrix, self.true_distance_matrix)

        # L2 regularization to avoid overfitting
        l2_lambda = 1e-5
        l2_norm = sum(p.pow(2.0).sum() for p in self.parameters())
        total_loss = mse_loss + l2_lambda * l2_norm

        return total_loss


    def grow(self, graph, parent_index, daughter_labels):
        """
        Simulate the growth of cells by splitting a parent cell into two daughter cells.

        Args:
            graph (Graph): The graph structure before growth.
            parent_index (int): Index of the parent cell in the graph.
            daughter_labels (list): List of labels for the daughter cells.

        Returns:
            new_graph (Graph): The graph after growth.
            updated_nodes (list): List of newly added nodes representing the daughter cells.
        """
        new_graph = graph.copy()
        daughters = self.predict_daughters(new_graph.to_data(), parent_index)

        # Add daughter cells to the graph
        new_graph, updated_nodes = new_graph.add_daughter_cells(daughters, parent_index, daughter_labels)

        return new_graph, updated_nodes
