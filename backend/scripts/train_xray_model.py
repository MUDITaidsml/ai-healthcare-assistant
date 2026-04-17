"""
Train chest X-ray classification model on real medical data
Uses GPU acceleration for faster training
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
from pathlib import Path
import json
import time
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class XRayTrainer:
    """Train chest X-ray classification model"""
    
    def __init__(
        self,
        data_dir: str = None,
        model_dir: str = None,
        num_epochs: int = 15,
        batch_size: int = 32,
        learning_rate: float = 0.001
    ):
        """
        Initialize trainer
        
        Args:
            data_dir: Directory containing processed dataset
            model_dir: Directory to save trained models
            num_epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Initial learning rate
        """
        # Set directories
        backend_dir = Path(__file__).parent.parent
        
        if data_dir is None:
            data_dir = backend_dir / "data" / "xray_dataset" / "processed"
        
        if model_dir is None:
            model_dir = backend_dir / "models"
        
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Training parameters
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        
        # Device configuration (GPU if available)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        if torch.cuda.is_available():
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        # Model and data loaders (initialized later)
        self.model = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'epochs': []
        }
    
    def prepare_data(self):
        """Prepare data loaders with augmentation"""
        logger.info("Preparing data loaders...")
        
        # Data augmentation for training
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # No augmentation for validation/test
        eval_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Load datasets
        train_dataset = datasets.ImageFolder(
            root=self.data_dir / "train",
            transform=train_transform
        )
        
        val_dataset = datasets.ImageFolder(
            root=self.data_dir / "val",
            transform=eval_transform
        )
        
        test_dataset = datasets.ImageFolder(
            root=self.data_dir / "test",
            transform=eval_transform
        )
        
        # Create data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        self.test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        logger.info(f"✓ Train samples: {len(train_dataset)}")
        logger.info(f"✓ Validation samples: {len(val_dataset)}")
        logger.info(f"✓ Test samples: {len(test_dataset)}")
        logger.info(f"✓ Classes: {train_dataset.classes}")
    
    def build_model(self):
        """Build EfficientNet model for binary classification"""
        logger.info("Building model...")
        
        # Load pre-trained EfficientNet-B0
        self.model = timm.create_model(
            'efficientnet_b0',
            pretrained=True,
            num_classes=2  # NORMAL vs PNEUMONIA
        )
        
        # Move to device
        self.model = self.model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        logger.info(f"✓ Model: EfficientNet-B0")
        logger.info(f"✓ Total parameters: {total_params:,}")
        logger.info(f"✓ Trainable parameters: {trainable_params:,}")
    
    def train_epoch(self, epoch: int, criterion, optimizer):
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(self.train_loader):
            # Move to device
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Progress
            if (batch_idx + 1) % 10 == 0:
                logger.info(
                    f"Epoch [{epoch}/{self.num_epochs}] "
                    f"Batch [{batch_idx + 1}/{len(self.train_loader)}] "
                    f"Loss: {loss.item():.4f} "
                    f"Acc: {100. * correct / total:.2f}%"
                )
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, criterion):
        """Validate model"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_loss = running_loss / len(self.val_loader)
        val_acc = 100. * correct / total
        
        return val_loss, val_acc
    
    def test(self):
        """Test model on test set"""
        logger.info("\nEvaluating on test set...")
        self.model.eval()
        correct = 0
        total = 0
        
        # Confusion matrix
        true_positives = 0
        true_negatives = 0
        false_positives = 0
        false_negatives = 0
        
        with torch.no_grad():
            for images, labels in self.test_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                _, predicted = outputs.max(1)
                
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                # Update confusion matrix (assuming 0=NORMAL, 1=PNEUMONIA)
                for pred, label in zip(predicted, labels):
                    if pred == 1 and label == 1:
                        true_positives += 1
                    elif pred == 0 and label == 0:
                        true_negatives += 1
                    elif pred == 1 and label == 0:
                        false_positives += 1
                    elif pred == 0 and label == 1:
                        false_negatives += 1
        
        accuracy = 100. * correct / total
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        logger.info(f"Test Accuracy: {accuracy:.2f}%")
        logger.info(f"Precision: {precision:.4f}")
        logger.info(f"Recall: {recall:.4f}")
        logger.info(f"F1 Score: {f1_score:.4f}")
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'confusion_matrix': {
                'true_positives': true_positives,
                'true_negatives': true_negatives,
                'false_positives': false_positives,
                'false_negatives': false_negatives
            }
        }
    
    def train(self):
        """Main training loop"""
        logger.info("\n" + "=" * 60)
        logger.info("Starting Training")
        logger.info("=" * 60)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
        
        best_val_acc = 0.0
        start_time = time.time()
        
        for epoch in range(1, self.num_epochs + 1):
            epoch_start = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch(epoch, criterion, optimizer)
            
            # Validate
            val_loss, val_acc = self.validate(criterion)
            
            # Update learning rate
            scheduler.step(val_loss)
            
            # Save history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['epochs'].append(epoch)
            
            epoch_time = time.time() - epoch_start
            
            logger.info(
                f"\nEpoch {epoch}/{self.num_epochs} - {epoch_time:.1f}s\n"
                f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%\n"
                f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
            )
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_checkpoint(epoch, val_acc, is_best=True)
                logger.info(f"  ✓ New best model saved! (Val Acc: {val_acc:.2f}%)")
        
        total_time = time.time() - start_time
        logger.info(f"\n✓ Training completed in {total_time / 60:.1f} minutes")
        logger.info(f"✓ Best validation accuracy: {best_val_acc:.2f}%")
        
        # Test on test set
        test_metrics = self.test()
        
        # Save final model and metadata
        self.save_final_model(test_metrics)
    
    def save_checkpoint(self, epoch: int, val_acc: float, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'val_acc': val_acc,
            'history': self.history
        }
        
        if is_best:
            checkpoint_path = self.model_dir / "xray_classifier_best.pth"
            torch.save(checkpoint, checkpoint_path)
    
    def save_final_model(self, test_metrics: dict):
        """Save final model with metadata"""
        # Save model weights
        model_path = self.model_dir / "xray_classifier_v1.pth"
        torch.save(self.model.state_dict(), model_path)
        logger.info(f"✓ Model saved to {model_path}")
        
        # Save metadata
        metadata = {
            'model_name': 'xray_classifier_v1',
            'architecture': 'efficientnet_b0',
            'num_classes': 2,
            'classes': ['NORMAL', 'PNEUMONIA'],
            'training_date': datetime.now().isoformat(),
            'num_epochs': self.num_epochs,
            'batch_size': self.batch_size,
            'learning_rate': self.learning_rate,
            'device': str(self.device),
            'test_metrics': test_metrics,
            'best_val_acc': max(self.history['val_acc'])
        }
        
        metadata_path = self.model_dir / "model_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"✓ Metadata saved to {metadata_path}")
        
        # Save training history
        history_path = self.model_dir / "training_history.json"
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        logger.info(f"✓ Training history saved to {history_path}")


def main():
    """Main entry point"""
    logger.info("=" * 60)
    logger.info("Chest X-Ray Model Training")
    logger.info("=" * 60)
    
    # Check for GPU
    if not torch.cuda.is_available():
        logger.warning("⚠ GPU not available! Training will be slow on CPU.")
        logger.warning("Consider using Google Colab for GPU training.")
        response = input("Continue with CPU? (y/n): ").lower()
        if response != 'y':
            logger.info("Training cancelled")
            return 1
    
    # Initialize trainer
    trainer = XRayTrainer(
        num_epochs=15,
        batch_size=32,
        learning_rate=0.001
    )
    
    # Prepare data
    trainer.prepare_data()
    
    # Build model
    trainer.build_model()
    
    # Train
    trainer.train()
    
    logger.info("\n" + "=" * 60)
    logger.info("✓ Training Complete!")
    logger.info("=" * 60)
    logger.info("\nNext steps:")
    logger.info("1. The trained model is ready to use")
    logger.info("2. Restart your backend server to load the new model")
    logger.info("3. Test with real X-ray images!")
    
    return 0


if __name__ == "__main__":
    exit(main())
