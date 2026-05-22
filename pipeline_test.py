from functions import *
import albumentations as A
from torch.utils.data import DataLoader
import pandas as pd

# Funkcja trenująca i sprawdzająca poprawność wyników dla modelu o podanych parametrach, zwraca średnią wartość z 3 prób
def test_augmentation_pipeline(training_path, test_path, rotate_val, brightness_val, contrast_val):
    augmentation_pipeline = A.Compose([
        # 1. Geometria
        A.Rotate(limit=rotate_val, p=0.7),
        A.Perspective(scale=(0.05, 0.1), p=0.5),

        # 2. Jasność i kontrast
        A.RandomBrightnessContrast(brightness_limit=(-brightness_val, brightness_val),
                                   contrast_limit=(-contrast_val, contrast_val), p=0.7),
        A.RandomResizedCrop(size=(224, 224), scale=(0.7, 0.9), p=1.0),
    ])
    minimal_transform = A.Compose([
        A.Resize(224, 224)
    ])
    paths, labels, classes = get_data_paths(training_path)
    test_paths, test_labels, _ = get_data_paths(test_path)

    test_dataset = TrafficSignDataset(test_paths, test_labels, transform=minimal_transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    acc = 0
    for i in range(3):
        train_dataset = TrafficSignDataset(
            file_paths=paths,
            labels=labels,
            transform=augmentation_pipeline
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=32,
            shuffle=True,
            num_workers=3
        )
        model_augmented = get_model(len(classes))
        train_one_experiment(train_loader, model_augmented, print_results=False)
        acc = acc + evaluate_model(model_augmented, test_loader, "", print_results=False)

    return acc/3


if __name__ == '__main__':
    train_path = "images/train"
    test_path = "images/test"
    # Ilość maksymalnych stopni obrotu
    rotate_values = [15, 30, 45]
    #
    brightness_values = [0.15, 0.3, 0.45]
    contrast_values = [0.15, 0.3, 0.45]
    results_list = []

    for rot in rotate_values:
        for brightness in brightness_values:
            for contrast in contrast_values:
                accuracy = test_augmentation_pipeline(train_path, test_path, rot, brightness, contrast)
                results_list.append({
                    'Rotation': rot,
                    'Brightness': brightness,
                    'Contrast': contrast,
                    'Accuracy': accuracy
                })
                print(f"Przetestowano: Rot={rot}, Acc={accuracy}%, B={brightness},"
                      f" Con={contrast}")

    df = pd.DataFrame(results_list)
    df.to_csv('parameter_tests.csv', index=False, sep=';', decimal=',')
