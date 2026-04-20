# SmartNutrition: AI-Based Food Nutritional Value Estimation from Images

## Abstract
SmartNutrition is an end-to-end data science mini project that predicts an Indian food class from an image and estimates its nutrition values. The pipeline combines an Indian food image dataset with an Indian food nutrition dataset and keeps only the exact overlapping classes so that image predictions and nutrition outputs stay consistent. The final merged dataset contains 9 classes: bhatura, butter chicken, dal makhani, dum aloo, lassi, naan, phirni, poha, and rasgulla. The project includes preprocessing, exploratory analysis, training, evaluation, saved artifacts, and a Streamlit app for prediction.

## Problem Statement
People often find it difficult to estimate the nutritional content of meals quickly and accurately. Manual lookup is slow and depends on prior knowledge. This project builds a simple AI-based system that classifies a food item from an image and returns estimated calories, protein, fat, and carbohydrates using a linked nutrition table.

## Dataset Source
- Kaggle image dataset: `iamsouravbanerjee/indian-food-images-dataset`
- Kaggle nutrition dataset: `batthulavinay/indian-food-nutrition`
- Only exact overlapping dish names from both datasets are used for model building.

## Methodology
1. Load the Indian food image dataset and Indian food nutrition dataset.
2. Normalize labels and keep only exact overlapping classes.
3. Build an image manifest and nutrition lookup table.
4. Split the merged image dataset into train and validation sets.
5. Train a MobileNetV2-based food classifier.
6. Evaluate the model with accuracy, precision, recall, F1-score, and confusion matrix.
7. Save metrics, reports, training curves, and plots.
8. Use the trained model in the Streamlit app for prediction and nutrition estimation.

## Tools Used
- Python
- PyTorch / TensorFlow fallback support
- Pandas
- NumPy
- Matplotlib
- OpenCV
- Pillow
- Streamlit
- Jupyter Notebook

## Results
- The rebuilt pipeline trains on 9 exact merged classes with 450 total images.
- Train/validation split: 360 training images and 90 validation images.
- Latest validation accuracy: `0.8222`
- Macro F1-score: `0.8179`
- Weighted F1-score: `0.8179`

## Team Members
- Your Name Here
- Team Member 2
- Team Member 3

## Project Structure
```text
MiniProject/
|-- README.md
|-- app.py
|-- requirements.txt
|-- docs/
|   |-- abstract.pdf
|   |-- problem_statement.pdf
|   `-- presentation.pptx
|-- dataset/
|   |-- raw_data/
|   `-- processed_data/
|       |-- image_manifest.csv
|       `-- nutrition_lookup.csv
|-- notebooks/
|   |-- data_understanding.ipynb
|   |-- preprocessing.ipynb
|   `-- visualization.ipynb
|-- outputs/
|   |-- graphs/
|   |   |-- class_distribution.png
|   |   |-- confusion_matrix.png
|   |   |-- nutrition_comparison.png
|   |   `-- training_history.png
|   `-- results/
|       |-- classification_report.csv
|       |-- dataset_summary.json
|       |-- food_classifier.pt
|       |-- label_map.json
|       |-- metrics.json
|       `-- training_history.csv
|-- report/
|   `-- mini_project_report.pdf
`-- src/
    |-- analysis.py
    |-- model.py
    `-- preprocessing.py
```

## How To Run
```bash
pip install -r requirements.txt
python src/model.py
streamlit run app.py
```

## Generated Outputs
- `dataset/processed_data/image_manifest.csv`
- `dataset/processed_data/nutrition_lookup.csv`
- `outputs/results/metrics.json`
- `outputs/results/classification_report.csv`
- `outputs/results/dataset_summary.json`
- `outputs/results/training_history.csv`
- `outputs/results/food_classifier.pt`
- `outputs/graphs/class_distribution.png`
- `outputs/graphs/confusion_matrix.png`
- `outputs/graphs/nutrition_comparison.png`
- `outputs/graphs/training_history.png`

## Notes
- The project uses only exact overlapping classes between the image and nutrition datasets.
- If pretrained MobileNetV2 weights are unavailable, the code falls back gracefully.
- The output is intended for educational and academic use, not clinical dietary advice.
