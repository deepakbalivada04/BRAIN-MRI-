import warnings
import torch
import torch.nn as nn
import torchvision.models as models
from config import (
    IMAGE_EMBEDDING_DIM,
    METADATA_EMBEDDING_DIM,
    FUSION_HIDDEN_DIM,
    NUM_CLASSES,
    DROPOUT_RATE,
    SUPPRESS_WARNINGS
)

if SUPPRESS_WARNINGS:
    warnings.filterwarnings("ignore")


class ImageBranch(nn.Module):
    
    def __init__(self, embedding_dim=IMAGE_EMBEDDING_DIM):
        super(ImageBranch, self).__init__()
        
        self.resnet = models.resnet18(pretrained=True)
        
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()
        
        self.projection = nn.Sequential(
            nn.Linear(num_features, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU()
        )
    
    def forward(self, x):
        features = self.resnet(x)
        embedding = self.projection(features)
        return embedding


class MetadataBranch(nn.Module):
    
    def __init__(self, input_dim=5, embedding_dim=METADATA_EMBEDDING_DIM, dropout=DROPOUT_RATE):
        super(MetadataBranch, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(64, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU()
        )
    
    def forward(self, x):
        return self.network(x)


class MultimodalBrainMRIClassifier(nn.Module):
    
    def __init__(
        self,
        num_classes=NUM_CLASSES,
        image_embedding_dim=IMAGE_EMBEDDING_DIM,
        metadata_embedding_dim=METADATA_EMBEDDING_DIM,
        fusion_hidden_dim=FUSION_HIDDEN_DIM,
        dropout=DROPOUT_RATE
    ):
        super(MultimodalBrainMRIClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.image_embedding_dim = image_embedding_dim
        self.metadata_embedding_dim = metadata_embedding_dim
        
        self.image_branch = ImageBranch(embedding_dim=image_embedding_dim)
        self.metadata_branch = MetadataBranch(embedding_dim=metadata_embedding_dim)
        
        fusion_input_dim = image_embedding_dim + metadata_embedding_dim
        
        self.classification_head = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_hidden_dim),
            nn.BatchNorm1d(fusion_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(fusion_hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            
            nn.Linear(128, num_classes)
        )
    
    def forward(self, image, metadata):
        image_emb = self.image_branch(image)
        metadata_emb = self.metadata_branch(metadata)
        
        fused = torch.cat([image_emb, metadata_emb], dim=1)
        
        logits = self.classification_head(fused)
        
        return logits
    
    def get_image_embeddings(self, image):
        return self.image_branch(image)
    
    def get_image_branch(self):
        return self.image_branch


def create_model(device):
    model = MultimodalBrainMRIClassifier(
        num_classes=NUM_CLASSES,
        image_embedding_dim=IMAGE_EMBEDDING_DIM,
        metadata_embedding_dim=METADATA_EMBEDDING_DIM,
        fusion_hidden_dim=FUSION_HIDDEN_DIM,
        dropout=DROPOUT_RATE
    )
    
    return model.to(device)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
