"""
train_quick.py
--------------
Quick training script - trains all models with 10 epochs for faster results.
"""

from training.train_all_models_manual import main, train_model
from models import (
    build_efficientnetb0_model,
    build_resnet50_model,
    build_vgg16_model,
    build_densenet121_model,
    build_custom_cnn,
)

if __name__ == "__main__":
    # Train with 10 epochs for faster results
    models_to_train = [
        ("EfficientNetB0", build_efficientnetb0_model),
        ("ResNet50", build_resnet50_model),
        ("VGG16", build_vgg16_model),
        ("DenseNet121", build_densenet121_model),
        ("CustomCNN", build_custom_cnn),
    ]
    
    results = []
    epochs = 10  # Reduced for faster training
    
    for model_name, build_fn in models_to_train:
        try:
            metrics = train_model(model_name, build_fn, epochs=epochs, learning_rate=1e-4)
            results.append(metrics)
        except Exception as e:
            print(f"\nERROR training {model_name}: {e}\n")
            import traceback
            traceback.print_exc()
    
    # Print summary
    print("\n" + "="*80)
    print("TRAINING SUMMARY")
    print("="*80)
    print(f"{'Model':<20} {'Val Acc':<12} {'Test Acc':<12} {'Test Loss':<12}")
    print("-"*80)
    for r in results:
        print(
            f"{r['model_name']:<20} "
            f"{r['val_acc']*100:>6.2f}%     "
            f"{r['test_acc']*100:>6.2f}%     "
            f"{r['test_loss']:>10.4f}"
        )
    print("="*80)
    
    if results:
        best = max(results, key=lambda x: x['test_acc'])
        print(f"\nBest Model: {best['model_name']} with Test Accuracy: {best['test_acc']*100:.2f}%")
