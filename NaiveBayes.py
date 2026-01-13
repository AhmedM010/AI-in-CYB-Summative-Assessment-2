import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report,
                           roc_auc_score, roc_curve)
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

def load_and_explore_data():
    """Load the mushroom dataset and perform initial exploration."""
    print("=" * 60)
    print("MUSHROOM EDIBILITY CLASSIFICATION - CATEGORICAL NAIVE BAYES")
    print("=" * 60)
    
    # Load the dataset from UCI repository
    column_names = [
        'class', 'cap-shape', 'cap-surface', 'cap-color', 'bruises', 'odor',
        'gill-attachment', 'gill-spacing', 'gill-size', 'gill-color',
        'stalk-shape', 'stalk-root', 'stalk-surface-above-ring',
        'stalk-surface-below-ring', 'stalk-color-above-ring',
        'stalk-color-below-ring', 'veil-type', 'veil-color', 'ring-number',
        'ring-type', 'spore-print-color', 'population', 'habitat'
    ]
    
    # Download and load the dataset
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/mushroom/agaricus-lepiota.data"
    
    try:
        print("Loading dataset from UCI repository...")
        df = pd.read_csv(url, header=None, names=column_names)
        print(f"Dataset loaded successfully: {df.shape[0]} instances, {df.shape[1]} features")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("\nCreating sample dataset for demonstration...")
        df = create_sample_dataset()
    
    # Basic dataset exploration
    print("\n" + "=" * 40)
    print("DATASET EXPLORATION")
    print("=" * 40)
    
    print(f"\nDataset shape: {df.shape}")
    print(f"Features: {list(df.columns)}")
    
    # Check for missing values (encoded as '?')
    print("\nChecking for missing values (encoded as '?')...")
    missing_count = 0
    for col in df.columns:
        if '?' in df[col].values:
            count = (df[col] == '?').sum()
            missing_count += count
            if count > 0:
                print(f"  {col}: {count} missing values ({count/len(df)*100:.1f}%)")
    
    if missing_count == 0:
        print("  No missing values found")
    
    # Target variable distribution
    print("\nTarget variable distribution:")
    target_dist = df['class'].value_counts()
    edible_count = target_dist.get('e', 0)
    poisonous_count = target_dist.get('p', 0)
    total_count = len(df)
    
    print(f"Edible (e): {edible_count} ({edible_count/total_count*100:.1f}%)")
    print(f"Poisonous (p): {poisonous_count} ({poisonous_count/total_count*100:.1f}%)")
    
    return df

def create_sample_dataset():
    """Create a sample dataset if online loading fails."""
    print("Creating sample dataset for demonstration...")
    
    np.random.seed(42)
    n_samples = 1000
    
    # Create a realistic sample dataset
    data = {
        'class': np.random.choice(['e', 'p'], n_samples, p=[0.52, 0.48]),
        'cap-shape': np.random.choice(['b', 'c', 'x', 'f', 'k', 's'], n_samples),
        'cap-surface': np.random.choice(['f', 'g', 'y', 's'], n_samples),
        'cap-color': np.random.choice(['n', 'b', 'c', 'g', 'r', 'p', 'u', 'e', 'w', 'y'], n_samples),
        'bruises': np.random.choice(['t', 'f'], n_samples),
        'odor': np.random.choice(['a', 'l', 'c', 'y', 'f', 'm', 'n', 'p', 's'], n_samples),
        'gill-color': np.random.choice(['k', 'n', 'b', 'h', 'g', 'r', 'o', 'p', 'u', 'e', 'w', 'y'], n_samples),
        'population': np.random.choice(['a', 'c', 'n', 's', 'v', 'y'], n_samples),
        'habitat': np.random.choice(['g', 'l', 'm', 'p', 'u', 'w', 'd'], n_samples),
    }
    
    df = pd.DataFrame(data)
    print(f"Sample dataset created with {n_samples} instances and {len(df.columns)} features")
    return df

def preprocess_data_naive_bayes(df):
    """Preprocess the dataset specifically for Categorical Naive Bayes."""
    print("\n" + "=" * 40)
    print("DATA PREPROCESSING FOR NAIVE BAYES")
    print("=" * 40)
    
    # Create a copy
    df_processed = df.copy()
    
    # Handle missing values (encoded as '?')
    print("\nHandling missing values...")
    for col in df_processed.columns:
        if '?' in df_processed[col].values:
            # Find the most frequent non-'?' value
            non_missing = df_processed[col][df_processed[col] != '?']
            if len(non_missing) > 0:
                most_frequent = non_missing.mode()[0]
                df_processed[col] = df_processed[col].replace('?', most_frequent)
                count = (df_processed[col] == '?').sum()
                print(f"  {col}: Replaced '?' with '{most_frequent}' ({count} '?' remaining)")
    
    # Encode target variable
    label_encoder = LabelEncoder()
    df_processed['class_encoded'] = label_encoder.fit_transform(df_processed['class'])
    
    class_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
    print(f"\nTarget encoding: {class_mapping}")
    
    # Drop original class column
    df_processed = df_processed.drop('class', axis=1)
    
    print("\nEncoding categorical features for CategoricalNB...")
    
    # Get the number of unique categories for each feature
    # This is required for CategoricalNB
    n_categories = []
    encoded_columns = {}
    
    for column in df_processed.columns:
        if column != 'class_encoded':
            # Get unique values
            unique_vals = df_processed[column].unique()
            n_categories.append(len(unique_vals))
            
            # Create encoding for reference
            encoding_dict = {val: idx for idx, val in enumerate(sorted(unique_vals))}
            df_processed[column] = df_processed[column].map(encoding_dict)
            encoded_columns[column] = encoding_dict
            
            print(f"  {column}: {len(unique_vals)} categories")
    
    # Prepare features and target
    X = df_processed.drop('class_encoded', axis=1)
    y = df_processed['class_encoded']
    
    print(f"\nPreprocessed data shape: X={X.shape}, y={y.shape}")
    print(f"Number of features: {X.shape[1]}")
    print(f"Total categories across features: {sum(n_categories)}")
    
    return X, y, encoded_columns, n_categories

def train_naive_bayes(X_train, X_test, y_train, y_test, n_categories):
    """Train and evaluate Categorical Naive Bayes classifier with hyperparameter tuning."""
    print("\n" + "=" * 40)
    print("NAIVE BAYES TRAINING & TUNING")
    print("=" * 40)
    
    # Initialize Categorical Naive Bayes classifier with min_categories
    nb_classifier = CategoricalNB(min_categories=n_categories)
    
    # Define hyperparameter grid for tuning
    param_grid = {
        'alpha': [0.1, 0.5, 1.0, 2.0, 5.0],
        'fit_prior': [True, False]
    }
    
    print("Performing Grid Search with 3-fold CV...")
    grid_search = GridSearchCV(
        estimator=nb_classifier,
        param_grid=param_grid,
        cv=3,  # Reduced for speed
        scoring='f1',
        n_jobs=-1,
        verbose=0
    )
    
    # Fit the grid search
    grid_search.fit(X_train, y_train)
    
    # Get best model
    best_nb = grid_search.best_estimator_
    
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best cross-validation F1 score: {grid_search.best_score_:.4f}")
    
    return best_nb, grid_search

def evaluate_naive_bayes(model, X_train, X_test, y_train, y_test, feature_names):
    """Evaluate the trained Naive Bayes model and generate performance metrics."""
    print("\n" + "=" * 40)
    print("MODEL EVALUATION")
    print("=" * 40)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    y_test_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    
    test_precision = precision_score(y_test, y_test_pred, zero_division=0)
    test_recall = recall_score(y_test, y_test_pred, zero_division=0)
    test_f1 = f1_score(y_test, y_test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, y_test_proba)
    
    # Display metrics
    print("\nTRAINING SET PERFORMANCE:")
    print(f"Accuracy: {train_accuracy:.4f}")
    
    print("\nTEST SET PERFORMANCE:")
    print(f"Accuracy:  {test_accuracy:.4f}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall:    {test_recall:.4f}")
    print(f"F1-Score:  {test_f1:.4f}")
    print(f"AUC-ROC:   {test_auc:.4f}")
    
    # Detailed classification report
    print("\nCLASSIFICATION REPORT:")
    print(classification_report(y_test, y_test_pred, 
                               target_names=['Edible', 'Poisonous'],
                               zero_division=0))
    
    # Confusion Matrix
    print("\nCONFUSION MATRIX:")
    cm = confusion_matrix(y_test, y_test_pred)
    print(cm)
    
    # Visualize confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds',
                xticklabels=['Edible', 'Poisonous'],
                yticklabels=['Edible', 'Poisonous'])
    plt.title('Naive Bayes - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('naive_bayes_confusion_matrix.png', dpi=300)
    plt.show()
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkgreen', lw=2, 
             label=f'ROC curve (AUC = {test_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Naive Bayes - ROC Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('naive_bayes_roc_curve.png', dpi=300)
    plt.show()
    
    # Calibration curve
    try:
        prob_true, prob_pred = calibration_curve(y_test, y_test_proba, n_bins=10, strategy='uniform')
        
        plt.figure(figsize=(8, 6))
        plt.plot(prob_pred, prob_true, marker='o', linewidth=2, label='Naive Bayes')
        plt.plot([0, 1], [0, 1], linestyle='--', label='Perfectly calibrated')
        plt.xlabel('Mean predicted probability')
        plt.ylabel('Fraction of positives')
        plt.title('Naive Bayes - Calibration Curve')
        plt.legend(loc='best')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('naive_bayes_calibration_curve.png', dpi=300)
        plt.show()
    except Exception as e:
        print(f"\nNote: Could not create calibration curve: {e}")
    
    return {
        'accuracy': test_accuracy,
        'precision': test_precision,
        'recall': test_recall,
        'f1': test_f1,
        'auc': test_auc,
        'confusion_matrix': cm
    }

def analyze_feature_probabilities(model, X_train, y_train, feature_names, encoders):
    """Analyze and visualize feature probabilities from Naive Bayes."""
    print("\n" + "=" * 40)
    print("FEATURE PROBABILITY ANALYSIS")
    print("=" * 40)
    
    # Get class prior probabilities
    class_priors = np.exp(model.class_log_prior_)
    print(f"\nClass prior probabilities:")
    print(f"  Edible (class 0): {class_priors[0]:.4f}")
    print(f"  Poisonous (class 1): {class_priors[1]:.4f}")
    
    # CategoricalNB returns a list of arrays when features have different numbers of categories
    feature_log_probs = model.feature_log_prob_
    
    # Convert to list of arrays if not already
    if isinstance(feature_log_probs, np.ndarray):
        feature_log_probs_list = list(feature_log_probs)
    else:
        feature_log_probs_list = feature_log_probs
    
    # Analyze discriminative features
    print("\nAnalyzing most discriminative features...")
    
    discriminative_scores = []
    
    for feature_idx, (feature_name, log_probs) in enumerate(zip(feature_names, feature_log_probs_list)):
        # log_probs is a 2D array: [class, categories]
        # Convert to probabilities
        probs = np.exp(log_probs)
        
        # Calculate discriminative score
        # For each category, calculate the absolute difference between class probabilities
        # Then take the maximum difference across categories
        if probs.shape[0] == 2:  # Should have 2 classes
            differences = np.abs(probs[1, :] - probs[0, :])
            max_diff = np.max(differences)
            discriminative_scores.append((feature_name, max_diff))
        else:
            discriminative_scores.append((feature_name, 0))
    
    # Sort by discriminative power
    discriminative_scores.sort(key=lambda x: x[1], reverse=True)
    
    print("\nTOP 10 MOST DISCRIMINATIVE FEATURES:")
    print("Feature".ljust(25) + "Discriminative Score")
    print("-" * 45)
    for feature, score in discriminative_scores[:10]:
        print(f"{feature.ljust(25)} {score:.4f}")
    
    # Visualize top features
    top_features = [f[0] for f in discriminative_scores[:10]]
    top_scores = [f[1] for f in discriminative_scores[:10]]
    
    plt.figure(figsize=(10, 6))
    plt.barh(range(len(top_features)), top_scores)
    plt.yticks(range(len(top_features)), top_features)
    plt.xlabel('Discriminative Power (Max Probability Difference)')
    plt.title('Naive Bayes - Top 10 Discriminative Features')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('naive_bayes_discriminative_features.png', dpi=300)
    plt.show()
    
    # Detailed analysis for top 3 features
    print("\n" + "=" * 40)
    print("DETAILED PROBABILITY ANALYSIS - TOP 3 FEATURES")
    print("=" * 40)
    
    for i in range(min(3, len(discriminative_scores))):
        feature_name = discriminative_scores[i][0]
        feature_idx = list(feature_names).index(feature_name)
        
        print(f"\nFeature: {feature_name}")
        print("-" * 30)
        
        # Get the probabilities for this feature
        log_probs = feature_log_probs_list[feature_idx]
        probs = np.exp(log_probs)
        
        # Get encoder for this feature
        if feature_name in encoders:
            encoder = encoders[feature_name]
            reverse_encoder = {v: k for k, v in encoder.items()}
            
            print("Value distributions:")
            print("Value".ljust(15) + "P(Value|Edible)".ljust(20) + "P(Value|Poisonous)".ljust(20) + "Ratio (Pois/Ed)")
            print("-" * 75)
            
            # For each category
            n_categories = probs.shape[1]
            for cat_idx in range(n_categories):
                prob_edible = probs[0, cat_idx]
                prob_poisonous = probs[1, cat_idx]
                
                # Avoid division by zero
                if prob_edible > 0 and prob_poisonous > 0:
                    ratio = prob_poisonous / prob_edible
                    ratio_str = f"{ratio:.4f}"
                elif prob_poisonous > 0:
                    ratio_str = "inf"
                else:
                    ratio_str = "0.0000"
                
                # Get original value name
                if cat_idx in reverse_encoder:
                    value_name = reverse_encoder[cat_idx]
                else:
                    value_name = f"Cat{cat_idx}"
                
                print(f"{value_name.ljust(15)} {prob_edible:.4f}".ljust(20) + 
                      f"{prob_poisonous:.4f}".ljust(20) + ratio_str)
        
        # Calculate overall discriminative metrics
        if probs.shape[0] == 2:
            avg_edible = np.mean(probs[0, :])
            avg_poisonous = np.mean(probs[1, :])
            print(f"\nAverage P(value|edible): {avg_edible:.4f}")
            print(f"Average P(value|poisonous): {avg_poisonous:.4f}")
            print(f"Overall ratio: {avg_poisonous/avg_edible:.4f}")

def main():
    """Main execution function."""
    # Load and explore data
    df = load_and_explore_data()
    if df is None or len(df) == 0:
        print("Failed to load dataset. Exiting.")
        return
    
    # Preprocess data specifically for Naive Bayes
    X, y, encoders, n_categories = preprocess_data_naive_bayes(df)
    feature_names = list(X.columns)
    
    # Split data into train and test sets
    print("\n" + "=" * 40)
    print("DATA SPLITTING")
    print("=" * 40)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Number of features: {X_train.shape[1]}")
    
    # Check class distribution
    print(f"\nTraining set class distribution:")
    train_edible = (y_train == 0).sum()
    train_poisonous = (y_train == 1).sum()
    print(f"  Edible: {train_edible} ({train_edible/len(y_train)*100:.1f}%)")
    print(f"  Poisonous: {train_poisonous} ({train_poisonous/len(y_train)*100:.1f}%)")
    
    print(f"\nTest set class distribution:")
    test_edible = (y_test == 0).sum()
    test_poisonous = (y_test == 1).sum()
    print(f"  Edible: {test_edible} ({test_edible/len(y_test)*100:.1f}%)")
    print(f"  Poisonous: {test_poisonous} ({test_poisonous/len(y_test)*100:.1f}%)")
    
    # Train Naive Bayes with hyperparameter tuning
    best_model, grid_search = train_naive_bayes(X_train, X_test, y_train, y_test, n_categories)
    
    # Evaluate model
    metrics = evaluate_naive_bayes(best_model, X_train, X_test, y_train, y_test, feature_names)
    
    # Analyze feature probabilities
    analyze_feature_probabilities(best_model, X_train, y_train, feature_names, encoders)
    
    # Cross-validation scores
    print("\n" + "=" * 40)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 40)
    
    cv_scores = cross_val_score(best_model, X, y, cv=3, scoring='f1')
    print(f"3-Fold CV F1 Scores: {cv_scores}")
    print(f"Mean CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Summary
    print("\n" + "=" * 60)
    print("CATEGORICAL NAIVE BAYES - FINAL SUMMARY")
    print("=" * 60)
    print(f"Test Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Test F1-Score:  {metrics['f1']:.4f}")
    print(f"Test AUC-ROC:   {metrics['auc']:.4f}")
    print(f"Alpha (Laplace smoothing): {best_model.alpha}")
    print(f"Fit prior: {best_model.fit_prior}")
    
    print("\nModel saved visualizations:")
    print("- naive_bayes_confusion_matrix.png")
    print("- naive_bayes_roc_curve.png")
    print("- naive_bayes_calibration_curve.png")
    print("- naive_bayes_discriminative_features.png")
    
    # Interpretation
    print("\n" + "=" * 40)
    print("INTERPRETATION")
    print("=" * 40)
    print("Key insights:")
    print("1. Laplace smoothing (alpha) helps prevent zero probabilities")
    print("2. Feature probabilities show which features are most predictive")
    print("3. Probability ratios > 1 indicate higher probability for poisonous")
    print("4. Ratios < 1 indicate higher probability for edible")

if __name__ == "__main__":
    main()