import os
import cv2
import kagglehub


def download_dataset():
    print("Downloading dataset...")

    path = kagglehub.dataset_download(
        "iarunava/cell-images-for-detecting-malaria"
    )

    return os.path.join(path, "cell_images")


def preprocess_dataset(data_path, image_size=(128, 128)):

    processed_images = []
    labels = []
    corrupted_count = 0

    folders = ["Uninfected", "Parasitized"]

    for folder in folders:

        folder_path = os.path.join(data_path, folder)

        if not os.path.isdir(folder_path):
            raise FileNotFoundError(f"Folder not found: {folder_path}")

        label = 0 if folder == "Uninfected" else 1

        print(f"Processing {folder}...")

        for file in sorted(os.listdir(folder_path)):

            image_path = os.path.join(folder_path, file)
            image = cv2.imread(image_path)

            if image is None:
                corrupted_count += 1
                continue

            image = cv2.resize(image, image_size)

            image = image.astype("float32") / 255.0

            processed_images.append(image)
            labels.append(label)

    print("\nPreprocessing completed!")
    print("Total images:", len(processed_images))
    print("Total labels:", len(labels))
    print("Corrupted images:", corrupted_count)

    return processed_images, labels


def main():

    data_path = download_dataset()

    images, labels = preprocess_dataset(data_path)

    if images:
        print("Image shape:", images[0].shape)
        print("Data type:", images[0].dtype)

    return images, labels


if __name__ == "__main__":
    images, labels = main()