import numpy as np
import trnn_utils as U
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(0)


def model_test(test_data_x, test_data_y, text_encoder, device, epoch_num, log=False):
    text_encoder.eval()
    
    test_ids = torch.LongTensor(test_data_x).to(device)
    test_labels = torch.LongTensor(test_data_y).to(device)
    
    with torch.no_grad():
        # Get predictions from the model (which includes the classifier)
        outputs = text_encoder(test_ids)
        
        # Get predicted class (highest probability)
        _, predicted = torch.max(outputs.data, 1)
        if log:
            for idx,num in enumerate(predicted):
                print(f" Predicted Label For index {idx} =  {num}")
        total = test_labels.size(0)
        correct = (predicted == test_labels).sum().item()
        
        test_acc = 100 * correct / total
        print(f'[Epoch {epoch_num}] Test Accuracy: {test_acc:.2f}%')
    
    return test_acc


def model_train(all_data, word_embed, train_data_x, train_data_y, test_data_x, test_data_y):
    # Hyperparameters as specified in instructions
    num_epochs = 10
    batch_size = 20  # As specified in PA-II-3
    learning_rate = 0.001
    
    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize the Text_Encoder model
    # The model includes LSTM and 2-layer MLP classifier internally
    text_encoder = U.Text_Encoder(all_data, word_embed)
    text_encoder = text_encoder.to(device)
    
    # Loss function: BCE Loss (since output layer has sigmoid activation)
    # Convert labels to one-hot for BCE loss
    criterion = nn.BCELoss()
    
    # Adam optimizer as specified
    optimizer = optim.Adam(text_encoder.parameters(), lr=learning_rate)
    
    # Prepare training data
    train_ids = torch.LongTensor(train_data_x)
    train_labels = torch.LongTensor(train_data_y)
    train_dataset = TensorDataset(train_ids, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    print(f"\nTraining with batch_size={batch_size}, epochs={num_epochs}, lr={learning_rate}")
    print(f"Training samples: {len(train_data_x)}, Test samples: {len(test_data_x)}\n")
    
    # Training loop
    for epoch in range(1, num_epochs + 1):
        text_encoder.train()
        
        total_loss = 0
        
        for batch_ids, batch_labels in train_loader:
            batch_ids = batch_ids.to(device)
            batch_labels = batch_labels.to(device)
            
            # Convert labels to one-hot encoding for BCE loss (5 classes)
            batch_labels_onehot = torch.zeros(batch_labels.size(0), 5).to(device)
            batch_labels_onehot.scatter_(1, batch_labels.unsqueeze(1), 1)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = text_encoder(batch_ids)
            
            # Compute loss
            loss = criterion(outputs, batch_labels_onehot)
            
            # Backward pass
            loss.backward()
            
            # Update weights
            optimizer.step()
            
            total_loss += loss.item()
        
        # Print average loss
        avg_loss = total_loss / len(train_loader)
        print(f'Epoch [{epoch}/{num_epochs}], Loss: {avg_loss:.4f}')
        
        # Test the model
        test_acc = model_test(test_data_x, test_data_y, text_encoder, device, epoch)
    
    print(f'\nTraining finished!')
    return text_encoder


if __name__ == '__main__':
    print("="*60)
    print("RNN Text Classification for Paper Abstracts")
    print("="*60)
    
    # Load datasets
    print("\nLoading data...")
    input_data = U.input_data()

    all_data, train_data, test_data = input_data.load_text_data()
    train_data_x = train_data[0]  # map content by id
    train_data_y = train_data[1]
    test_data_x = test_data[0]    # map content by id
    test_data_y = test_data[1]
    
    print(f"Training samples: {len(train_data_x)}")
    print(f"Test samples: {len(test_data_x)}")

    # Load pre-trained word embeddings
    print("\nLoading pre-trained word embeddings...")
    word_embed = input_data.load_word_embed()

    # Model train (model test function is called inside model_train)
    print("\n" + "="*60)
    print("Training Text_Encoder with Adam optimizer")
    print("="*60)
    text_encoder = model_train(all_data, word_embed, train_data_x, train_data_y, 
                                test_data_x, test_data_y)
    
    print("\n" + "="*60)
    print(" Final Test Results")
    print("="*60)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    final_acc = model_test(test_data_x, test_data_y, text_encoder, device, epoch_num=10,log=True)
    print(f"\nFinal Test Accuracy: {final_acc:.2f}%")