import albumentations as A
from torch.utils.data import DataLoader
from functions import *

if __name__ == '__main__':
    # Pipeline podstawowy - zmiany geometryczne i świetlne
    augmentation_pipeline_1 = use_pipeline2()
    # Pipeline powiększony - zmiany geometryczne, świetlne i symulujące złą jakość
    augmentation_pipeline_2 = use_pipeline3()

    paths, labels, classes = get_data_paths("images/train")

    # Dane dla augmentacji geometrycznej + światła
    train_dataset_1 = TrafficSignDataset(
        file_paths=paths,
        labels=labels,
        transform=augmentation_pipeline_1
    )
    augmented_loader_1 = DataLoader(
        train_dataset_1,
        batch_size=20,
        shuffle=True,
        num_workers=3
    )

    # Dane dla augmentacji geometrycznej + świetła + szumy
    train_dataset_2 = TrafficSignDataset(
        file_paths=paths,
        labels=labels,
        transform=augmentation_pipeline_2
    )
    augmented_loader_2 = DataLoader(
        train_dataset_2,
        batch_size=20,
        shuffle=True,
        num_workers=3
    )

    # Dane bez augmentacji
    baseline_dataset = TrafficSignDataset(paths, labels, transform=no_aug_pipeline())
    baseline_loader = DataLoader(baseline_dataset, batch_size=32, shuffle=True)

    # Trenowanie modeli
    num_classes = len(classes)
    print("--- START TRENINGU: BEZ AUGMENTACJI ---")
    model_baseline = get_model(num_classes)
    history_baseline = train_one_experiment(baseline_loader, model_baseline, epochs=20)

    print("\n--- START TRENINGU: Z AUGMENTACJĄ ---")
    model_augmented_1 = get_model(num_classes)
    history_augmented_1 = train_one_experiment(augmented_loader_1, model_augmented_1, epochs=20, lr=0.0001)

    print("\n--- START TRENINGU: Z AUGMENTACJĄ POWIĘKSZONĄ ---")
    model_augmented_2 = get_model(num_classes)
    history_augmented_2 = train_one_experiment(augmented_loader_2, model_augmented_2, epochs=20, lr=0.0001)

    test_paths, test_labels, _ = get_data_paths("images/test")
    test_dataset = TrafficSignDataset(test_paths, test_labels, transform=no_aug_pipeline())
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    # Testowanie procentu trafionych klasyfikacji na zestawie testowym
    acc_baseline = evaluate_model(model_baseline, test_loader, "Baseline (Bez Aug)")
    acc_augmented_1 = evaluate_model(model_augmented_1, test_loader, "Z Augmentacją")
    acc_augmented_2 = evaluate_model(model_augmented_2, test_loader, "Z Augmentacją Powiększoną")
