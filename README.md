# Fashion Recommendation System

## Overview

This repository contains a Jupyter Notebook for building a fashion recommendation system using image features extracted from a pre-trained VGG16 model. The system analyzes women's fashion images and recommends similar items based on visual similarity (e.g., color, texture, style) using cosine distance.



## Dataset

- **Source**: Women's fashion images (zip file: `women_fashion.zip`).
- **Description**: 97 images of various outfits (dresses, sarees, etc.).
- **Classes**: Not labeled; focuses on visual similarity.
- Loaded and extracted in the notebook using `glob` and Pillow.

## Requirements

- Python 3.8+
- Libraries: `tensorflow`, `keras`, `numpy`, `scipy`, `matplotlib`, `Pillow`, `zipfile`, `os`, `glob`

Install via:
```bash
pip install tensorflow keras numpy scipy matplotlib pillow
```

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/santhoshkrishnan30/Fashion-Recommendation-System-using-Image-Features
   cd Fashion-Recommendation-System-using-Image-Features
   ```

2. Unzip the dataset (if needed) and run in Jupyter/Colab.

## Usage

- Open `Fashion_Recommendation_system.ipynb` in Jupyter or Colab.
- Execute cells to:
  1. Mount Google Drive (if using Colab).
  2. Extract zip file.
  3. List and display images.
  4. Extract features using VGG16.
  5. Recommend similar items via the `recommend_fashion_items_cnn` function.

Example:
```python
input_image_path = '/path/to/input/image.jpg'
recommend_fashion_items_cnn(input_image_path, all_features, image_paths_list, model, top_n=4)
```

## Results

- Recommends top N similar images visualized with Matplotlib.
- Expected: High visual matches (e.g., similar dresses by style/color).

## Contributing

Fork and submit PRs for improvements like better models or metrics.



## Author

- **Santhosh Krishnan**
- GitHub: [santhoshkrishnan30](https://github.com/santhoshkrishnan30)
