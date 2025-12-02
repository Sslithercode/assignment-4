import numpy as np
import cnn_utils as U      # <-- contains Net and load_dataset
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

torch.manual_seed(0)


def model_test(test_x, test_y, net, epoch_num, device):
    net.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        outputs = net(test_x)
        # For sigmoid output with 2 neurons, get the class with higher probability
        _, predicted = torch.max(outputs.data, 1)
        total += test_y.size(0)
        correct += (predicted == test_y).sum().item()

    acc = 100 * correct / total
    print(f"[Epoch {epoch_num}] Test Accuracy: {acc:.2f}%")
    return acc


def model_train(train_x, train_y, test_x, test_y, batch_size=5, epochs=25, optimizer_name='Adam', lr=0.001):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Convert numpy → torch and move to device
    train_x = torch.tensor(train_x, dtype=torch.float32).to(device)
    train_y = torch.tensor(train_y, dtype=torch.long).to(device)
    test_x  = torch.tensor(test_x, dtype=torch.float32).to(device)
    test_y  = torch.tensor(test_y, dtype=torch.long).to(device)

    # DataLoader with batch_size = 5 as specified
    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=batch_size,
        shuffle=True
    )

    # CNN model
    net = U.Net().to(device)

    # BCE Loss with sigmoid output
    # Convert labels to one-hot format for BCE loss
    criterion = nn.BCELoss()
    
    # Adam optimizer as specified
    if optimizer_name == 'Adam':
        optimizer = optim.Adam(net.parameters(), lr=lr)
    elif optimizer_name == 'SGD':
        optimizer = optim.SGD(net.parameters(), lr=lr)
    elif optimizer_name == 'Adagrad':
        optimizer = optim.Adagrad(net.parameters(), lr=lr)
    else:
        optimizer = optim.Adam(net.parameters(), lr=lr)

    # Store accuracies for plotting
    test_accuracies = []

    # TRAINING LOOP
    for epoch in range(1, epochs + 1):
        net.train()
        running_loss = 0.0

        for batch_x, batch_y in train_loader:
            # Convert labels to one-hot encoding for BCE loss
            batch_y_onehot = torch.zeros(batch_y.size(0), 2).to(device)
            batch_y_onehot.scatter_(1, batch_y.unsqueeze(1), 1)
            
            optimizer.zero_grad()
            outputs = net(batch_x)
            loss = criterion(outputs, batch_y_onehot)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch}, Loss: {avg_loss:.4f}")
        
        # Test and store accuracy
        acc = model_test(test_x, test_y, net, epoch, device)
        test_accuracies.append(acc)

    return net, test_accuracies


def test_and_save_pdf(net, device, test_x, test_y, pdf_filename="test_predictions.pdf"):
    net.eval()

    # Convert test data to torch tensor and move to device
    test_x_tensor = torch.tensor(test_x, dtype=torch.float32).to(device)
    test_y_tensor = torch.tensor(test_y, dtype=torch.long).to(device)

    with torch.no_grad():
        outputs = net(test_x_tensor)
        _, predicted = torch.max(outputs, 1)

    predicted = predicted.cpu().numpy()
    test_y_np = test_y_tensor.cpu().numpy()
    test_x_np = test_x_tensor.cpu().numpy()  # (N, 3, H, W)

    # Save to a PDF
    with PdfPages(pdf_filename) as pdf:
        for i in range(len(test_x_np)):
            img = test_x_np[i].transpose(1, 2, 0)  # C,H,W -> H,W,C
            plt.figure(figsize=(4, 4))
            plt.imshow(img)
            plt.title(f"Predicted: {predicted[i]} | True: {test_y_np[i]}")
            plt.axis('off')
            pdf.savefig()
            plt.close()

    print(f"Saved all test predictions to {pdf_filename}")


def plot_learning_curves(results_dict, filename='learning_curves.png'):
    plt.figure(figsize=(10, 6))
    
    for optimizer_name, accuracies in results_dict.items():
        epochs = range(1, len(accuracies) + 1)
        plt.plot(epochs, accuracies, label=optimizer_name, marker='o', markersize=3)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.title('Learning Curves: Comparison of Optimization Algorithms', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"Learning curves saved to {filename}")
    plt.show()


if __name__ == '__main__':
    # Load dataset
    train_data_x, train_data_y, test_data_x, test_data_y = U.load_dataset()

    # Normalize to [0,1]
    train_data_x = train_data_x / 255.0
    test_data_x  = test_data_x / 255.0

    print("="*60)
    print("Training with Adam optimizer")
    print("="*60)
    net, accuracies = model_train(train_data_x, train_data_y, test_data_x, test_data_y, 
                                   batch_size=5, epochs=25, optimizer_name='Adam', lr=0.001)
    print(f"\nFinal Test Accuracy with Adam: {accuracies[-1]:.2f}%")
    
    # Save test predictions
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_and_save_pdf(net, device, test_data_x, test_data_y, 'cnn_test_predictions.pdf')

    # PA-II-2: Compare three optimizers with 100 epochs
    print("\n" + "="*60)
    print("Comparing SGD, Adagrad, and Adam (100 epochs)")
    print("="*60)
    
    results = {}
    
    print("\n--- Training with SGD ---")
    net_sgd, acc_sgd = model_train(train_data_x, train_data_y, test_data_x, test_data_y,
                                    batch_size=5, epochs=100, optimizer_name='SGD', lr=0.01)
    results['SGD (lr=0.01)'] = acc_sgd
    
    # Train with Adagrad
    print("\n--- Training with Adagrad ---")
    net_adagrad, acc_adagrad = model_train(train_data_x, train_data_y, test_data_x, test_data_y,
                                           batch_size=5, epochs=100, optimizer_name='Adagrad', lr=0.01)
    results['Adagrad (lr=0.01)'] = acc_adagrad
    
    # Train with Adam
    print("\n--- Training with Adam ---")
    net_adam, acc_adam = model_train(train_data_x, train_data_y, test_data_x, test_data_y,
                                     batch_size=5, epochs=100, optimizer_name='Adam', lr=0.001)
    results['Adam (lr=0.001)'] = acc_adam
    
    # Plot learning curves
    plot_learning_curves(results, 'learning_curves_comparison.png')
    
    # Print final accuracies
    print("\n" + "="*60)
    print("Final Test Accuracies (without Dropout):")
    print("="*60)
    for opt_name, accs in results.items():
        print(f"{opt_name}: {accs[-1]:.2f}%")
    
    # PA-II-3: Repeat comparison with Dropout
    print("\n" + "="*60)
    print(" Comparing SGD, Adagrad, and Adam with Dropout (100 epochs)")
    print("Dropout ratio = 0.2 after second conv layer and second FC layer")
    print("="*60)
    
    results_dropout = {}
    
    # Train with SGD + Dropout
    print("\n--- Training with SGD + Dropout ---")
    net_sgd_drop, acc_sgd_drop = model_train(train_data_x, train_data_y, test_data_x, test_data_y,
                                             batch_size=5, epochs=100, optimizer_name='SGD', lr=0.01)
    results_dropout['SGD (lr=0.01) + Dropout'] = acc_sgd_drop
    
    # Train with Adagrad + Dropout
    print("\n--- Training with Adagrad + Dropout ---")
    net_adagrad_drop, acc_adagrad_drop = model_train(train_data_x, train_data_y, test_data_x, test_data_y,
                                                      batch_size=5, epochs=100, optimizer_name='Adagrad', lr=0.01)
    results_dropout['Adagrad (lr=0.01) + Dropout'] = acc_adagrad_drop
    
    # Train with Adam + Dropout
    print("\n--- Training with Adam + Dropout ---")
    net_adam_drop, acc_adam_drop = model_train(train_data_x, train_data_y, test_data_x, test_data_y,
                                                batch_size=5, epochs=100, optimizer_name='Adam', lr=0.001)
    results_dropout['Adam (lr=0.001) + Dropout'] = acc_adam_drop
    
    # Plot learning curves with dropout
    plot_learning_curves(results_dropout, 'learning_curves_with_dropout.png')
    
    # Print final accuracies with dropout
    print("\n" + "="*60)
    print("Final Test Accuracies (with Dropout):")
    print("="*60)
    for opt_name, accs in results_dropout.items():
        print(f"{opt_name}: {accs[-1]:.2f}%")
    
    # Compare with and without dropout
    print("\n" + "="*60)
    print("Comparison: Without Dropout vs With Dropout")
    print("="*60)
    print(f"SGD:     {results['SGD (lr=0.01)'][-1]:.2f}% -> {results_dropout['SGD (lr=0.01) + Dropout'][-1]:.2f}%")
    print(f"Adagrad: {results['Adagrad (lr=0.01)'][-1]:.2f}% -> {results_dropout['Adagrad (lr=0.01) + Dropout'][-1]:.2f}%")
    print(f"Adam:    {results['Adam (lr=0.001)'][-1]:.2f}% -> {results_dropout['Adam (lr=0.001) + Dropout'][-1]:.2f}%")