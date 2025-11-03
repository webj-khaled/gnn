#!/usr/bin/env python3

import torch
import torch.nn as nn

class LinearNet(nn.Module):
    """
    Defines a feedforward neural network model with linear layers.

    Args:
        input_size (int): Size of the input features.
        num_hid_layers (int): Number of hidden layers.
        layers_size (int): Size of each hidden layer.
        output_size (int): Size of the output.
        hl_shape (str): Shape of hidden layers ('grow', 'rectangle', 'shrink')
        activation (torch.nn.Module): Activation function to use.
        dropout (float): Dropout rate (0.0 for no dropout)
    """

    def __init__(self, input_size, num_hid_layers, layers_size, output_size, hl_shape='rectangle', activation=nn.ReLU(), dropout=0.0):
        super(LinearNet, self).__init__()
        self.layers = nn.ModuleList()
        self.activations = nn.ModuleList()
        self.dropout = dropout > 0

        # Add the first layer
        self.layers.append(nn.Linear(input_size, layers_size))
        self.activations.append(activation)
        
        if hl_shape == 'rectangle':
            for i in range(1, num_hid_layers + 1):
                self.layers.append(nn.Linear(layers_size, layers_size))
                self.activations.append(activation)
                if self.dropout and i <= num_hid_layers - 1:
                    self.layers.append(nn.Dropout(dropout))
                
            # Add the output layer without activation
            self.layers.append(nn.Linear(layers_size, output_size))

        elif hl_shape == 'grow':
            num_hid_layers += 1  # for correct numerics
            for i in range(1, num_hid_layers):
                self.layers.append(nn.Linear(layers_size * i, layers_size * (i + 1)))
                self.activations.append(activation)
            # Add the output layer without activation
            self.layers.append(nn.Linear(layers_size * num_hid_layers, output_size))

        elif hl_shape == 'shrink':
            # scaling factor f ensures that last layer has at least two nodes
            f = min(1.0, layers_size / (2 * (num_hid_layers + 2)))
            for i in range(1, num_hid_layers + 1):
                ls = int(layers_size / ((i + 1) * f))
                self.layers.append(nn.Linear(int(layers_size / (i * f)), ls))
                self.activations.append(activation)
            # Add the output layer without activation
            self.layers.append(nn.Linear(ls, output_size))
                                   
        elif hl_shape == 'rhombus':
            print("hl_shape == 'rhombus' TBI")
            # Implementation for rhombus shape would go here
            raise NotImplementedError("Rhombus shape not yet implemented")

    def forward(self, x):
        if not self.dropout:
            for i in range(len(self.layers) - 1):
                x = self.layers[i](x)
                x = self.activations[i](x)
            x = self.layers[-1](x)  # No activation after the final layer
        else:
            for i in range(0, len(self.layers) - 2, 2):
                x = self.layers[i](x)
                x = self.activations[i // 2](x)
                x = self.layers[i + 1](x)
            x = self.layers[-1](x)
        return x