# Support Vector Machine (SVM) Assignment

## Overview
This project demonstrates the implementation and comparison of Support Vector Machine (SVM) models with different kernels on the Social Network Ads dataset. The assignment focuses on binary classification to predict whether a user will purchase a product based on their age and estimated salary.

## Dataset
- **Source**: [Social Network Ads Dataset](https://www.kaggle.com/datasets/rakeshrau/social-network-ads)
- **Target Variable**: `Purchased` (0 = Not Purchased, 1 = Purchased)
- **Features**: 
  - `Age`: Age of the user
  - `EstimatedSalary`: Estimated salary of the user
- **Dataset Size**: 400 samples

## Project Structure
```
SVM - Assignment/
├── 1.py                    # Main Python script with SVM implementation
├── README.md              # Project documentation
├── SVM - Assignment.pdf   # Assignment requirements
└── Social_Network_Ads.csv # Dataset (download required)
```

## Requirements
```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

## Installation & Setup

### Option 1: Using Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv myenv

# Activate virtual environment
# On Windows:
myenv\Scripts\activate
# On macOS/Linux:
source myenv/bin/activate

# Install required packages
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Option 2: Using pip directly
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## Dataset Setup
1. Download the `Social_Network_Ads.csv` file from [Kaggle](https://www.kaggle.com/datasets/rakeshrau/social-network-ads)
2. Place the CSV file in the same directory as `1.py`

## Usage
```bash
python 1.py
```

## Assignment Questions Covered

### Q1: Dataset Import and Display
- Loads the Social Network Ads dataset
- Displays the first 5 rows of the dataset

### Q2: Exploratory Data Analysis (EDA)
- Checks for null values
- Analyzes the distribution of the target variable
- Creates visualizations showing relationships between features and target

### Q3: Data Preprocessing
- Selects relevant features (Age and EstimatedSalary)
- Applies StandardScaler for feature standardization

### Q4: Data Splitting
- Splits data into training (75%) and testing (25%) sets
- Uses random_state=42 for reproducibility

### Q5: SVM Model Training
- **Model A**: Linear SVM (`kernel='linear'`)
- **Model B**: RBF SVM (`kernel='rbf'`)

### Q6: Performance Comparison
Evaluates both models using:
- Accuracy Score
- Confusion Matrix
- Classification Report (Precision, Recall, F1-score)

### Q7: Decision Boundary Visualization
- Visualizes decision boundaries for both Linear and RBF SVM models
- Shows how different kernels separate the data

### Q8: Gamma Parameter Analysis
Tests different gamma values (0.1, 1, 10) for RBF kernel and analyzes:
- **gamma = 0.1**: Smooth boundary (potential underfitting)
- **gamma = 1**: Balanced complexity (optimal)
- **gamma = 10**: Complex boundary (overfitting)

## Key Findings

### Model Performance
- **Linear SVM**: Provides a simple linear decision boundary
- **RBF SVM**: Captures non-linear relationships in the data

### Gamma Effect on RBF Kernel
- **Low gamma (0.1)**: Creates smooth, generalized boundaries
- **Medium gamma (1)**: Balanced complexity with good generalization
- **High gamma (10)**: Creates complex boundaries that may overfit

## Visualizations Generated
1. Distribution of target variable (Purchased)
2. Box plots showing Age vs Purchased and Salary vs Purchased
3. Decision boundary plots for Linear SVM
4. Decision boundary plots for RBF SVM
5. Decision boundary plots for different gamma values

## Learning Outcomes
- Understanding of SVM algorithm and different kernel types
- Hands-on experience with data preprocessing and standardization
- Model comparison and performance evaluation
- Impact of hyperparameters (gamma) on model behavior
- Overfitting vs underfitting concepts through visualization

## Notes
- Ensure the dataset file is present before running the script
- The script includes comprehensive comments and section dividers
- All plots will be displayed interactively when running the script
- Random state is set to 42 for reproducible results

## Troubleshooting

### Common Issues
1. **FileNotFoundError**: Download the `Social_Network_Ads.csv` file from Kaggle
2. **Import Errors**: Install required packages using pip
3. **Plot Display Issues**: Ensure matplotlib backend is properly configured

### Contact
For questions or issues related to this assignment, please refer to the course materials or contact the instructor.
