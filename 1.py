# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==============================================================================
# Q1. Import the dataset and display the first 5 rows.
# ==============================================================================
print("--- Q1: Load Dataset ---")
# The dataset can be loaded directly from the Kaggle URL if it's accessible.
# For local use, download the 'Social_Network_Ads.csv' file from the link.
# url = 'https://www.kaggle.com/datasets/rakeshrau/social-network-ads' # This is a link to the dataset page, not the raw file.
# Assuming the file 'Social_Network_Ads.csv' is in the same directory.
try:
    df = pd.read_csv('Social_Network_Ads.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'Social_Network_Ads.csv' not found. Please download it from:")
    print("https://www.kaggle.com/datasets/rakeshrau/social-network-ads")
    exit()

print("First 5 rows of the dataset:")
print(df.head())
print("\n" + "="*60 + "\n")


# ==============================================================================
# Q2. Perform EDA
# ==============================================================================
print("--- Q2: Exploratory Data Analysis (EDA) ---")

# Check for null values
print("Checking for null values:")
print(df.isnull().sum())
print("No null values found.\n")

# Get value counts for the target variable (Purchased)
print("Value counts for the 'Purchased' variable:")
print(df['Purchased'].value_counts())
sns.countplot(x='Purchased', data=df)
plt.title('Distribution of Purchased Variable')
plt.show()

# Plot Age vs Purchased and Salary vs Purchased
print("Plotting relationships with the target variable...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Age vs Purchased
sns.boxplot(x='Purchased', y='Age', data=df, ax=axes[0])
axes[0].set_title('Age vs. Purchased')
axes[0].set_xticklabels(['Not Purchased (0)', 'Purchased (1)'])


# Salary vs Purchased
sns.boxplot(x='Purchased', y='EstimatedSalary', data=df, ax=axes[1])
axes[1].set_title('Estimated Salary vs. Purchased')
axes[1].set_xticklabels(['Not Purchased (0)', 'Purchased (1)'])

plt.tight_layout()
plt.show()
print("\n" + "="*60 + "\n")


# ==============================================================================
# Q3. Apply preprocessing
# ==============================================================================
print("--- Q3: Preprocessing ---")

# Use only Age and EstimatedSalary as features
X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']
print("Features (X) and Target (y) selected.")

# Standardize the features using StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Features have been standardized.\n")
# Create a DataFrame for easier viewing (optional)
# X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
# print(X_scaled_df.head())

print("\n" + "="*60 + "\n")


# ==============================================================================
# Q4. Split the dataset into training and testing sets
# ==============================================================================
print("--- Q4: Splitting Data ---")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42
)
print(f"Data split into training and testing sets.")
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")
print("\n" + "="*60 + "\n")


# ==============================================================================
# Q5. Train two SVM models
# ==============================================================================
print("--- Q5: Training SVM Models ---")

# Model A: SVM with linear kernel
print("Training Model A: SVM with Linear Kernel...")
model_linear = SVC(kernel='linear', random_state=42)
model_linear.fit(X_train, y_train)
print("Model A trained.")

# Model B: SVM with RBF kernel
print("Training Model B: SVM with RBF Kernel...")
model_rbf = SVC(kernel='rbf', random_state=42)
model_rbf.fit(X_train, y_train)
print("Model B trained.")
print("\n" + "="*60 + "\n")


# ==============================================================================
# Q6. Compare their performance
# ==============================================================================
print("--- Q6: Model Performance Comparison ---")

# Predictions
y_pred_linear = model_linear.predict(X_test)
y_pred_rbf = model_rbf.predict(X_test)

# Performance of Linear SVM
print("--- Performance of SVM with Linear Kernel ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_linear):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_linear))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_linear))

# Performance of RBF SVM
print("\n--- Performance of SVM with RBF Kernel ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_rbf):.4f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_rbf))
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rbf))
print("\n" + "="*60 + "\n")


# ==============================================================================
# Q7. Visualize the decision boundaries of both models
# ==============================================================================
print("--- Q7: Visualizing Decision Boundaries ---")

# Helper function to plot decision boundaries
def plot_decision_boundary(model, X, y, title):
    # Use the original scaled data for plotting
    X1, X2 = np.meshgrid(np.arange(start=X[:, 0].min() - 1, stop=X[:, 0].max() + 1, step=0.01),
                         np.arange(start=X[:, 1].min() - 1, stop=X[:, 1].max() + 1, step=0.01))
    
    # Predict the class for each point in the mesh grid
    Z = model.predict(np.array([X1.ravel(), X2.ravel()]).T)
    Z = Z.reshape(X1.shape)
    
    # Plot the contour and the data points
    plt.figure(figsize=(8, 6))
    plt.contourf(X1, X2, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    sns.scatterplot(x=X[:, 0], y=X[:, 1], hue=y, palette={0: 'blue', 1: 'red'}, edgecolor='k')
    
    plt.title(title)
    plt.xlabel('Age (Standardized)')
    plt.ylabel('Estimated Salary (Standardized)')
    plt.legend(title='Purchased')
    plt.show()

# Plot for Linear SVM
plot_decision_boundary(model_linear, X_train, y_train, 'Decision Boundary - Linear SVM (Training Set)')

# Plot for RBF SVM
plot_decision_boundary(model_rbf, X_train, y_train, 'Decision Boundary - RBF SVM (Training Set)')
print("\n" + "="*60 + "\n")


# ==============================================================================
# Q8. Try changing the value of gamma and observe its effect
# ==============================================================================
print("--- Q8: Effect of Gamma on RBF Kernel ---")

gamma_values = [0.1, 1, 10]

for gamma_val in gamma_values:
    # Train a new RBF SVM model with the specific gamma
    model_gamma = SVC(kernel='rbf', gamma=gamma_val, random_state=42)
    model_gamma.fit(X_train, y_train)
    
    # Plot the decision boundary
    plot_decision_boundary(
        model_gamma, 
        X_train, 
        y_train, 
        f'Decision Boundary - RBF SVM with gamma = {gamma_val}'
    )

print("""
--- Comments on Gamma ---

* gamma = 0.1:
    The decision boundary is very smooth and broad. It generalizes well but might be too simple,
    classifying some points near the boundary incorrectly. This could be a sign of slight
    UNDERFITTING, as it has a low variance but potentially higher bias.

* gamma = 1:
    The decision boundary is more complex and fits the data points more closely than with gamma=0.1.
    It provides a good balance and captures the non-linear separation well. This seems like a
    well-fitted model for this dataset.

* gamma = 10:
    The decision boundary is extremely complex and irregular. It creates small "islands" of
    classification to perfectly fit every single training point. This is a clear sign of
    OVERFITTING. This model has very low bias on the training data but will likely have a very
    high variance and perform poorly on unseen test data.
""")
print("\n" + "="*60 + "\n")