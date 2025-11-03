#!/usr/bin/env python3

import torch
import torch.optim as optim
import copy
import math
import numpy as np
import sys  # Add this line
import os   # Add this line
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import KFold, train_test_split
from gnn_utils import name_only

class BestLossData:
    """
    Helper class for collecting and outputting parameters associated with
    the best loss value.
    """
    def __init__(self):
        self.loss_val = float('inf')
        self.weights = None
        self.epoch = 0
        self.loss_function = None
        self.optimizer = None
        self.scaler = None
        self.batch_size = None
        self.lr = None
        self.n_epochs = None
        self.hidden_layers = None
        self.dropout_rate = 0.0
        self.num_nodes = None
        self.val_pred_values = []
        self.val_truth_values = []
        self.fold = None
        self.activation_function = None
        self.encoder = None
        self.assoc_val_pcc = 0.0
        self.val_losses_per_fold = []
        
    def print_vals(self, of):
        """
        Print best (hyper) parameters and associated epoch to file
        """
        print(f"Best loss fn: {self.loss_function}", file=of)
        print(f"Best optimizer: {self.optimizer}", file=of)
        print(f"Best epoch: {self.epoch + 1}", file=of)
        print("Loss: %.4f" % self.loss_val, file=of)
        print(f"Best scaler: {self.scaler}", file=of)
        print(f"Batch size used: {self.batch_size}", file=of)
        print(f"Best lr: {self.lr}", file=of)
        print(f"Number of epochs: {self.n_epochs}", file=of)
        print(f"Network hidden layers: {self.hidden_layers}", file=of) 
        print(f"Network nodes: {self.num_nodes}", file=of)
        print(f"Best dropout rate: {self.dropout_rate}", file=of)
        print(f"Best fold: {self.fold}", file=of)
        print(f"Best activation function: {self.activation_function}", file=of)
        print(f"Associated val PCC: {self.assoc_val_pcc}", file=of)

    def print_test_pred_args(self, of, args, foldername):
        """
        Print best (hyper) parameters as command line text to file.
        """
        oa = sys.argv[0]
        oa += ' --feature_file ' + args.feature_file
        oa += ' --num_feat_names ' + args.num_feat_names
        oa += ' --cat_feat_names ' + args.cat_feat_names
        oa += ' --target_name ' + args.target_name
        oap = oa  # also mandatory for prediction mode
        
        # Test mode args
        oa += ' --encoding ' + args.encoding  
        oa += ' --n_epochs ' + str(self.epoch + 1)
        oa += ' --hidden_layers ' + str(self.hidden_layers)
        oa += ' --num_nodes ' + str(self.num_nodes)
        oa += ' --net_shape ' + args.net_shape
        oa += ' --scalers ' + name_only(self.scaler)
        oa += ' --loss_functions ' + name_only(self.loss_function)
        oa += ' --learning_rates ' + str(self.lr)
        oa += ' --batch_sizes ' + str(self.batch_size)
        oa += ' --activation_functions ' + name_only(self.activation_function)
        oa += ' --mode test'

        # Prediction mode args
        fullpath = os.path.realpath(foldername)
        oap += ' --pickled_scaler  ' + os.path.join(fullpath, 'best_scaler.pkl')
        oap += ' --pickled_encoder ' + os.path.join(fullpath, 'best_encoder.pkl')
        oap += ' --model_file ' + os.path.join(fullpath, 'best_model.pt')
        oap += ' --mode predict'
        
        if args.reproduce is not None:
            oa += ' --reproduce ' + str(args.reproduce)
            oap += ' --reproduce ' + str(args.reproduce)

        if args.silent:
            oa += ' --silent '
                
        print(oa, file=of)
        print(oap, file=of)

def train_model(model, X_train, y_train, optimizer, loss_function, batch_size, epochs, 
                X_val=None, y_val=None, silent=False):
    """
    Train a model with optional validation.
    
    Returns:
        tuple: (trained_model, train_losses, val_losses, best_epoch, best_val_loss)
    """
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_epoch = 0
    best_weights = None
    
    batch_starts = torch.arange(0, len(X_train), batch_size)
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        epoch_loss = 0.0
        
        for start in batch_starts:
            X_batch = X_train[start:start + batch_size]
            y_batch = y_train[start:start + batch_size]
            
            # Forward pass
            y_pred = model(X_batch)
            loss = loss_function(y_pred, y_batch)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        train_losses.append(epoch_loss / len(batch_starts))
        
        # Validation phase
        if X_val is not None and y_val is not None:
            model.eval()
            with torch.no_grad():
                y_val_pred = model(X_val)
                val_loss = loss_function(y_val_pred, y_val).item()
                val_losses.append(val_loss)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch
                    best_weights = copy.deepcopy(model.state_dict())
                    
            if not silent:
                print(f'Epoch {epoch + 1}/{epochs}, Train Loss: {train_losses[-1]:.4f}, Val Loss: {val_loss:.4f}')
        else:
            if not silent:
                print(f'Epoch {epoch + 1}/{epochs}, Train Loss: {train_losses[-1]:.4f}')
    
    # Load best weights if validation was used
    if best_weights is not None:
        model.load_state_dict(best_weights)
    
    return model, train_losses, val_losses, best_epoch, best_val_loss