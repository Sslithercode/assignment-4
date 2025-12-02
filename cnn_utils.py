import numpy as np
import pickle as pkl
import torch
import torch.nn as nn
import torch.nn.functional as F
torch.manual_seed(0)

# data loader function, return four datasets: train_data_x, train_data_y, test_data_x, test_data_y
def load_dataset():
    # Load four pickle files from the current directory
    with open("datasets/train_data_x.pkl", "rb") as f:
        train_data_x = pkl.load(f,encoding='latin-1')

    with open("datasets/train_data_y.pkl", "rb") as f:
        train_data_y = pkl.load(f,encoding='latin-1')

    with open("datasets/test_data_x.pkl", "rb") as f:
        test_data_x = pkl.load(f,encoding='latin-1')

    with open("datasets/test_data_y.pkl", "rb") as f:
        test_data_y = pkl.load(f,encoding='latin-1')

    # Convert to numpy arrays and reshape 
    train_data_x = np.array(train_data_x)
    train_data_x = train_data_x.reshape(-1, 3, 64, 64)
    train_data_y = np.array(train_data_y)

    
    test_data_x = np.array(test_data_x)
    test_data_x = test_data_x.reshape(-1, 3, 64, 64)
    test_data_y = np.array(test_data_y)

    train_data_y = train_data_y.reshape(-1)
    test_data_y  = test_data_y.reshape(-1)

    return train_data_x, train_data_y, test_data_x, test_data_y

# CNN model with Dropout
# PA-II-3: Dropout added after second convolution layer and second fully connected layer
class Net(nn.Module):
    def __init__(self, dropout_ratio=0.2):
        super().__init__()
        # First convolutional layer: input channels=3, output channels=6, kernel=5x5, stride=1
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5, stride=1)
        # Max pooling layer: 2x2
        self.pool = nn.MaxPool2d(2, 2)
        # Second convolutional layer: input channels=6, output channels=12, kernel=5x5, stride=1
        self.conv2 = nn.Conv2d(6, 12, kernel_size=5, stride=1)
        
        # Dropout after second convolution layer (dropout ratio = 0.2)
        self.dropout_conv = nn.Dropout2d(p=dropout_ratio)
        
        # Calculate flattened size after convolutions and pooling
        # Input: 64x64
        # After conv1 (kernel=5, no padding): 60x60
        # After pool1 (2x2): 30x30
        # After conv2 (kernel=5, no padding): 26x26
        # After pool2 (2x2): 13x13
        # Flattened size: 12 * 13 * 13 = 2028
        flattened_size = 12 * 13 * 13
        
        # Three fully connected layers
        self.fc1 = nn.Linear(flattened_size, 120)
        self.fc2 = nn.Linear(120, 64)
        self.fc3 = nn.Linear(64, 2)
        
        # Dropout after second fully connected layer (dropout ratio = 0.2)
        self.dropout_fc = nn.Dropout(p=dropout_ratio)

    def forward(self, x):
        # First conv layer + ReLU + pooling
        x = self.pool(F.relu(self.conv1(x)))
        # Second conv layer + ReLU + pooling
        x = self.pool(F.relu(self.conv2(x)))
        # Dropout after second convolution layer
        x = self.dropout_conv(x)
        # Flatten
        x = torch.flatten(x, 1)
        # First FC layer + ReLU
        x = F.relu(self.fc1(x))
        # Second FC layer + ReLU
        x = F.relu(self.fc2(x))
        # Dropout after second fully connected layer
        x = self.dropout_fc(x)
        # Third FC layer + Sigmoid
        x = torch.sigmoid(self.fc3(x))
        return x


if __name__ == "__main__":
    train_data_x,train_data_y,test_data_x,test_data_y = load_dataset()
    print("train_data_x:", train_data_x.shape)
    print("train_data_y:", train_data_y.shape)
    print("test_data_x:", test_data_x.shape)
    print("test_data_y:", test_data_y.shape)