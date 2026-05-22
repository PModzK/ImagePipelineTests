import matplotlib.pyplot as plt
from functions import use_pipeline1, use_pipeline2, use_pipeline3, import_image, no_aug_pipeline


def make_comparison_plot(images, desc, columns):
    fig, axes = plt.subplots(1, columns, figsize=(18, 7))

    for i, ax in enumerate(axes):
        ax.imshow(images[i])
        ax.set_title(desc[i], fontsize=14)
        ax.axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    target_size = (224, 224)
    image1 = import_image("images/train/0_crossing/road127.png")
    image2 = import_image("images/train/2_speed_limit/road191.png")
    image3 = import_image("images/train/1_light_signal/road20.png")
    image4 = import_image("images/train/3_stop_sign/road84.png")

    titles = ['1. Orginał', '2. Geometria', '3. Geometria + Światło', "4. Geom. + Światło + Jakość"]
    images1 = [no_aug_pipeline()(image=image1)["image"], use_pipeline1()(image=image1)["image"],
               use_pipeline2()(image=image1)["image"]]

    images2 = [no_aug_pipeline()(image=image2)["image"], use_pipeline1()(image=image2)["image"],
               use_pipeline2()(image=image2)["image"]]

    images3 = [no_aug_pipeline()(image=image3)["image"], use_pipeline1()(image=image3)["image"],
               use_pipeline2()(image=image3)["image"], use_pipeline3()(image=image3)["image"]]

    images4 = [no_aug_pipeline()(image=image4)["image"], use_pipeline1()(image=image4)["image"],
               use_pipeline2()(image=image4)["image"], use_pipeline3()(image=image4)["image"]]

    make_comparison_plot(images1, titles, 3)
    make_comparison_plot(images2, titles, 3)
    make_comparison_plot(images3, titles, 4)
    make_comparison_plot(images4, titles, 4)
