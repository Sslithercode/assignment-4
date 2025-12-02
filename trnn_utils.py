
import numpy as np
import pickle as pkl
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import *

torch.manual_seed(0)
c_len = 100
embed_d = 128

# data class
class input_data():
    def load_text_data(self, word_n=100000):
        f = open('datasets/paper_abstract.pkl', 'rb')
        p_content_set = pkl.load(f, encoding='latin-1')
        f.close()

        p_label = [0] * 21044
        label_f = open('datasets/paper_label.txt', 'r')
        for line in label_f:
            line = line.strip()
            label_s = re.split('\t', line)
            p_label[int(label_s[0])] = int(label_s[1])
        label_f.close()

        def remove_unk(x):
            return [[1 if w >= word_n else w for w in sen] for sen in x]

        p_content, p_content_id = p_content_set
        p_content = remove_unk(p_content)

        # padding with max len 
        for i in range(len(p_content)):
            if len(p_content[i]) > c_len:
                p_content[i] = p_content[i][:c_len]
            else:
                pad_len = c_len - len(p_content[i])
                p_content[i] = np.pad(p_content[i], (0, pad_len), 'constant', constant_values=(0, 0))

        p_id_train = []
        p_content_train = []
        p_label_train = []
        p_id_test = []
        p_content_test = []
        p_label_test = []
        for j in range(len(p_content)):
            if j % 10 in (3, 6, 9):
                p_id_test.append(p_content_id[j])
                p_label_test.append(p_label[j])
            else:
                p_id_train.append(p_content_id[j])
                p_label_train.append(p_label[j])

        p_train_set = (p_id_train, p_label_train)
        p_test_set = (p_id_test, p_label_test)

        return p_content, p_train_set, p_test_set

    def load_word_embed(self):
        # Initialize word embedding matrix
        # Vocabulary size: 32784 words + 2 special tokens (0 for padding, 1 for unknown)
        vocab_size = 32784 + 2
        embedding_dim = 128
        
        word_embed = np.zeros((vocab_size, embedding_dim))
        
        # Load word embeddings from file generated in Part I
        try:
            with open('word_embeddings.txt', 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == embedding_dim + 1:  # word_id + 128 embedding values
                        word_id = int(parts[0])
                        embedding = np.array([float(x) for x in parts[1:]])
                        
                        # Make sure word_id is within bounds
                        if word_id < vocab_size:
                            word_embed[word_id] = embedding
            
            print(f"Loaded word embeddings from word_embeddings.txt")
            print(f"Word embedding matrix shape: {word_embed.shape}")
        
        except FileNotFoundError:
            print("Warning: word_embeddings.txt not found. Using zero embeddings.")
            print("Please run word2vec.py first to generate word embeddings.")
        
        return word_embed


# Text RNN Encoder
class Text_Encoder(nn.Module):
    def __init__(self, p_content, word_embed):
        super(Text_Encoder, self).__init__()
        
        # Convert list of numpy arrays to single numpy array first, then to tensor
        p_content_array = np.array(p_content)
        self.p_content = torch.LongTensor(p_content_array)
        
        # Embedding layer - load pre-trained word embeddings
        vocab_size, embed_dim = word_embed.shape  # Should be (32786, 128)
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.embedding.weight.data.copy_(torch.from_numpy(word_embed))
        # Freeze embeddings (optional, but common practice with pre-trained embeddings)
        # self.embedding.weight.requires_grad = False
        
        # LSTM layer
        # Input embedding dimension = 128, hidden state dimension = 64
        self.lstm = nn.LSTM(embed_dim, 64, batch_first=True)
        
        # 2-layer MLP for classification
        # Layer 1: 64 (LSTM hidden) -> 32
        self.fc1 = nn.Linear(64, 32)
        # Layer 2: 32 -> 5 (5 labels)
        self.fc2 = nn.Linear(32, 5)

    def forward(self, id_batch):
        # Move id_batch to CPU to match p_content device, then get paper content
        batch_content = self.p_content[id_batch.cpu()]  # shape: (batch_size, c_len)
        
        # Move batch_content to the same device as the model parameters
        batch_content = batch_content.to(self.embedding.weight.device)
        
        # Embed the words
        embedded = self.embedding(batch_content)  # shape: (batch_size, c_len, 128)
        
        # Pass through LSTM
        # output: (batch_size, c_len, 64)
        # hidden: (h_n, c_n) where h_n: (1, batch_size, 64)
        output, (hidden, cell) = self.lstm(embedded)
        
        # Use the last hidden state as the text embedding
        text_embedding = hidden.squeeze(0)  # shape: (batch_size, 64)
        
        # 2-layer MLP for classification
        # First layer with ReLU activation
        x = F.relu(self.fc1(text_embedding))  # shape: (batch_size, 32)
        
        # Second layer with Sigmoid activation
        x = torch.sigmoid(self.fc2(x))  # shape: (batch_size, 5)
        
        return x