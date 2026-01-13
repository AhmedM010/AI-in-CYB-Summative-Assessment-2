import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text, export_graphviz, _tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, confusion_matrix, classification_report,
                           roc_auc_score, roc_curve)
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

def load_and_explore_data():
    """Load the mushroom dataset and perform initial exploration."""
    print("=" * 60)
    print("MUSHROOM EDIBILITY CLASSIFICATION - DECISION TREE")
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
        print("\nTrying alternative approach: Creating sample dataset for demonstration...")
        # Create a smaller sample dataset for demonstration
        df = create_sample_dataset()
    
    # Basic dataset exploration
    print("\n" + "=" * 40)
    print("DATASET EXPLORATION")
    print("=" * 40)
    
    # Display basic information
    print(f"\nDataset shape: {df.shape}")
    print(f"Features: {list(df.columns)}")
    
    # Check for missing values
    missing_values = df.isnull().sum().sum()
    print(f"\nMissing values: {missing_values}")
    
    # Check for '?' values which indicate missing values in this dataset
    question_mark_count = (df == '?').sum().sum()
    print(f"Values encoded as '?': {question_mark_count}")
    
    # Target variable distribution
    print("\nTarget variable distribution:")
    target_dist = df['class'].value_counts()
    edible_count = target_dist.get('e', 0)
    poisonous_count = target_dist.get('p', 0)
    total_count = len(df)
    
    print(f"Edible (e): {edible_count} ({edible_count/total_count*100:.1f}%)")
    print(f"Poisonous (p): {poisonous_count} ({poisonous_count/total_count*100:.1f}%)")
    
    # Check unique values per feature
    print("\nUnique values per feature (first 5 features):")
    for col in df.columns[:5]:
        unique_vals = df[col].unique()
        print(f"{col}: {len(unique_vals)} unique values")
    
    return df

def create_sample_dataset():
    """Create a sample dataset if online loading fails."""
    print("Creating sample dataset for demonstration...")
    
    # Create a smaller sample with similar characteristics
    np.random.seed(42)
    n_samples = 1000
    
    # Define possible values for each feature based on UCI dataset description
    data = {
        'class': np.random.choice(['e', 'p'], n_samples, p=[0.52, 0.48]),
        'cap-shape': np.random.choice(['b', 'c', 'x', 'f', 'k', 's'], n_samples),
        'cap-surface': np.random.choice(['f', 'g', 'y', 's'], n_samples),
        'cap-color': np.random.choice(['n', 'b', 'c', 'g', 'r', 'p', 'u', 'e', 'w', 'y'], n_samples),
        'odor': np.random.choice(['a', 'l', 'c', 'y', 'f', 'm', 'n', 'p', 's'], n_samples),
        'gill-color': np.random.choice(['k', 'n', 'b', 'h', 'g', 'r', 'o', 'p', 'u', 'e', 'w', 'y'], n_samples),
    }
    
    df = pd.DataFrame(data)
    print(f"Sample dataset created with {n_samples} instances")
    return df

def preprocess_data(df):
    """Preprocess the dataset for Decision Tree training."""
    print("\n" + "=" * 40)
    print("DATA PREPROCESSING")
    print("=" * 40)
    
    # Create a copy to avoid modifying original
    df_processed = df.copy()
    
    # Handle missing values encoded as '?'
    print("\nHandling missing values (encoded as '?')...")
    for column in df_processed.columns:
        if '?' in df_processed[column].values:
            # Replace '?' with the most frequent value
            most_frequent = df_processed[column][df_processed[column] != '?'].mode()[0]
            df_processed[column] = df_processed[column].replace('?', most_frequent)
            print(f"  {column}: Replaced '?' with '{most_frequent}'")
    
    label_encoder = LabelEncoder()
    df_processed['class_encoded'] = label_encoder.fit_transform(df_processed['class'])
    
    # Map for interpretation
    class_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
    print(f"\nTarget encoding: {class_mapping}")
    
    # Drop original class column
    df_processed = df_processed.drop('class', axis=1)
    
    # Decision trees can handle label-encoded categorical features
    print("\nApplying label encoding to categorical features...")
    
    encoded_columns = {}
    for column in df_processed.columns:
        if column != 'class_encoded':
            le = LabelEncoder()
            df_processed[column] = le.fit_transform(df_processed[column].astype(str))
            encoded_columns[column] = le
    
    # Prepare features and target
    X = df_processed.drop('class_encoded', axis=1)
    y = df_processed['class_encoded']
    
    print(f"\nPreprocessed data shape: X={X.shape}, y={y.shape}")
    print(f"Number of features: {X.shape[1]}")
    
    return X, y, encoded_columns

def train_decision_tree(X_train, X_test, y_train, y_test):
    """Train and evaluate Decision Tree classifier with hyperparameter tuning."""
    print("\n" + "=" * 40)
    print("DECISION TREE TRAINING & TUNING")
    print("=" * 40)
    
    # Initialize Decision Tree classifier
    dt_classifier = DecisionTreeClassifier(random_state=42)
    
    # Define hyperparameter grid for tuning
    # Simplified for faster execution
    param_grid = {
        'criterion': ['gini', 'entropy'],
        'max_depth': [3, 5, 10, 15, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    print("Performing Grid Search with 3-fold CV (for speed)...")
    grid_search = GridSearchCV(
        estimator=dt_classifier,
        param_grid=param_grid,
        cv=3,  # Reduced from 5 for speed
        scoring='f1',
        n_jobs=-1,
        verbose=0  # Reduced verbosity
    )
    
    # Fit the grid search
    grid_search.fit(X_train, y_train)
    
    # Get best model
    best_dt = grid_search.best_estimator_
    
    print(f"\nBest parameters: {grid_search.best_params_}")
    print(f"Best cross-validation F1 score: {grid_search.best_score_:.4f}")
    
    return best_dt, grid_search

def check_for_overfitting(model, X_train, X_test, y_train, y_test, feature_names):
    """Diagnostic checks for overfitting."""
    print("\n" + "=" * 40)
    print("OVERFITTING DIAGNOSTICS")
    print("=" * 40)
    
    # 1. Check training vs test performance
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    print(f"Training Accuracy: {train_acc:.4f}")
    print(f"Test Accuracy:     {test_acc:.4f}")
    print(f"Accuracy Gap:      {abs(train_acc - test_acc):.4f}")
    
    # Rule of thumb: Gap > 0.05 suggests overfitting
    if abs(train_acc - test_acc) > 0.05:
        print("⚠️ WARNING: Large accuracy gap suggests overfitting")
    else:
        print("✓ Training and test accuracy are similar")
    
    # 2. Check tree complexity
    depth = model.get_depth()
    leaves = model.get_n_leaves()
    n_samples = len(X_train)
    
    print(f"\nTree Depth: {depth}")
    print(f"Number of Leaves: {leaves}")
    print(f"Training Samples: {n_samples}")
    print(f"Samples per Leaf (avg): {n_samples/leaves:.1f}")
    
    # Rule of thumb: < 20 samples per leaf suggests overfitting
    if n_samples/leaves < 20:
        print("⚠️ WARNING: Few samples per leaf - tree may be too specific")
    else:
        print(f"✓ Average {n_samples/leaves:.1f} samples per leaf - reasonable")
    
    # 3. Check if tree is memorizing individual samples
    # Look for leaves with very few samples
    leaf_samples = []
    tree_ = model.tree_
    
    for i in range(tree_.node_count):
        if tree_.feature[i] == _tree.TREE_UNDEFINED:  # It's a leaf
            leaf_samples.append(tree_.n_node_samples[i])
    
    small_leaves = sum(1 for samples in leaf_samples if samples < 5)
    small_leaves_ratio = small_leaves / len(leaf_samples) if len(leaf_samples) > 0 else 0
    
    print(f"\nLeaves with < 5 samples: {small_leaves}/{len(leaf_samples)} ({small_leaves_ratio*100:.1f}%)")
    
    if small_leaves_ratio > 0.1:  # >10% are small leaves
        print("⚠️ WARNING: Many leaves with few samples - possible memorization")
    else:
        print("✓ Few leaves have very few samples")
    
    # 4. Compare with simpler model (pruned tree)
    print("\n" + "-" * 40)
    print("COMPARISON WITH PRUNED TREE")
    print("-" * 40)
    
    # Create a pruned tree
    dt_pruned = DecisionTreeClassifier(
        max_depth=5,
        min_samples_leaf=10,
        random_state=42
    )
    dt_pruned.fit(X_train, y_train)
    
    # Visualize the pruned tree
    plt.figure(figsize=(18, 10))  # Slightly different but clean ratio
    plot_tree(dt_pruned, filled=True,
             feature_names=feature_names,
             class_names=['Edible', 'Poisonous'],
             rounded=True,
             proportion=True,
             fontsize=8,  # Smaller font for better fit
             precision=1)  # Fewer decimals
    plt.title(f'Pruned Decision Tree (Depth: {dt_pruned.get_depth()})', fontsize=12)
    plt.tight_layout()
    plt.savefig('decision_tree_pruned_clean.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved: decision_tree_pruned_clean.png")
    
    pruned_train_acc = accuracy_score(y_train, dt_pruned.predict(X_train))
    pruned_test_acc = accuracy_score(y_test, dt_pruned.predict(X_test))
    
    print(f"Pruned Tree (max_depth=5, min_samples_leaf=10):")
    print(f"  Training Accuracy: {pruned_train_acc:.4f}")
    print(f"  Test Accuracy:     {pruned_test_acc:.4f}")
    print(f"  Pruned Tree Depth: {dt_pruned.get_depth()}")
    print(f"  Pruned Tree Leaves: {dt_pruned.get_n_leaves()}")
    
    performance_ratio = pruned_test_acc / test_acc if test_acc > 0 else 0
    
    if performance_ratio >= 0.98:  # Within 2% of full tree
        print(f"✓ Pruned tree performs similarly ({performance_ratio*100:.1f}% of original)")
        print("  Suggests original tree isn't significantly overfit")
    else:
        print(f"⚠️ Pruned tree performs worse ({performance_ratio*100:.1f}% of original)")
        print("  Original tree may be overfitting to training data")
    
    # 5. Cross-validation consistency check
    print("\n" + "-" * 40)
    print("CROSS-VALIDATION CONSISTENCY")
    print("-" * 40)
    
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"5-Fold CV on Training Data:")
    print(f"  CV Scores: {cv_scores}")
    print(f"  Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    cv_std = cv_scores.std()
    if cv_std > 0.05:
        print(f"⚠️ High CV variance ({cv_std:.4f}) suggests instability/overfitting")
    else:
        print(f"✓ Low CV variance ({cv_std:.4f}) suggests stable performance")
    
    # 6. Feature importance sanity check
    print("\n" + "-" * 40)
    print("FEATURE IMPORTANCE ANALYSIS")
    print("-" * 40)
    
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    # Check if importance is concentrated in few features (good) or spread too thin (bad)
    top_3_importance = feature_importance['importance'].head(3).sum()
    print(f"Top 3 features account for {top_3_importance*100:.1f}% of importance")
    
    if top_3_importance > 0.6:
        print("✓ Importance concentrated in key features - biologically plausible")
    else:
        print("⚠️ Importance spread thinly - might be learning noise")
    
    # Check for zero-importance features
    zero_importance = (feature_importance['importance'] == 0).sum()
    print(f"Features with zero importance: {zero_importance}/{len(feature_names)}")
    
    if zero_importance > len(feature_names) * 0.5:
        print("⚠️ Many unused features - tree might be too simple or over-regularized")
    
    return {
        'accuracy_gap': abs(train_acc - test_acc),
        'samples_per_leaf': n_samples/leaves,
        'small_leaves_ratio': small_leaves_ratio,
        'pruned_performance_ratio': performance_ratio,
        'cv_std': cv_std,
        'top_3_importance': top_3_importance
    }

def evaluate_model(model, X_train, X_test, y_train, y_test, feature_names):
    """Evaluate the trained model and generate performance metrics."""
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
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Edible', 'Poisonous'],
                yticklabels=['Edible', 'Poisonous'])
    plt.title('Decision Tree - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('decision_tree_confusion_matrix.png', dpi=300)
    plt.show()
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {test_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Decision Tree - ROC Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('decision_tree_roc_curve.png', dpi=300)
    plt.show()
    
    # Feature Importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nTOP 10 FEATURE IMPORTANCES:")
    print(feature_importance.head(10).to_string(index=False))
    
    # Visualize feature importance
    plt.figure(figsize=(10, 6))
    top_features = feature_importance.head(10)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance')
    plt.title('Decision Tree - Top 10 Feature Importances')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('decision_tree_feature_importance.png', dpi=300)
    plt.show()
    
    return {
        'accuracy': test_accuracy,
        'precision': test_precision,
        'recall': test_recall,
        'f1': test_f1,
        'auc': test_auc,
        'confusion_matrix': cm,
        'feature_importance': feature_importance
    }

def visualize_decision_tree(model, X_train, y_train, feature_names, class_names):
    """Visualize the decision tree structure."""
    print("\n" + "=" * 40)
    print("DECISION TREE VISUALIZATION")
    print("=" * 40)
    
    # Text representation of the full tree
    tree_rules = export_text(model, feature_names=list(feature_names))
    print("\nDecision Tree Rules (first 1000 chars):")
    print(tree_rules[:1000] + "..." if len(tree_rules) > 1000 else tree_rules)
    
    # Save full tree rules to file
    with open('decision_tree_rules.txt', 'w') as f:
        f.write(tree_rules)
    
    # Get tree depth and leaves
    max_depth = model.get_depth()
    n_leaves = model.get_n_leaves()
    
    print(f"\nTree depth: {max_depth}")
    print(f"Number of leaves: {n_leaves}")
    
    # Visualize the full tree if it's not too large
    if max_depth <= 7:  # Reasonable for visualization
        plt.figure(figsize=(20, 10))
        plot_tree(model, filled=True, 
                 feature_names=feature_names,
                 class_names=class_names,
                 rounded=True, 
                 proportion=True,
                 max_depth=min(5, max_depth))  # Limit depth for readability
        plt.title(f'Decision Tree Structure (Depth: {max_depth})')
        plt.tight_layout()
        plt.savefig('decision_tree_structure.png', dpi=300, bbox_inches='tight')
        plt.show()
    else:
        # Tree is too deep - create a pruned version for visualization
        print(f"\nTree is too deep ({max_depth} levels) for clear visualization.")
        print("Creating and visualizing a pruned tree (max_depth=5)...")
        
        # Create and fit a pruned tree
        dt_pruned = DecisionTreeClassifier(
            max_depth=5,
            random_state=42,
            criterion=model.criterion
        )
        dt_pruned.fit(X_train, y_train)
        
        # Visualize the pruned tree
        plt.figure(figsize=(20, 10))
        plot_tree(dt_pruned, filled=True, 
                 feature_names=feature_names,
                 class_names=class_names,
                 rounded=True, 
                 proportion=True)
        plt.title('Pruned Decision Tree Structure (Max Depth = 5)')
        plt.tight_layout()
        plt.savefig('decision_tree_pruned_structure.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Also save the full tree to a dot file for external visualization
        export_graphviz(model, out_file='decision_tree_full.dot',
                       feature_names=feature_names,
                       class_names=class_names,
                       filled=True, rounded=True,
                       special_characters=True)
        print("Full tree exported to 'decision_tree_full.dot'")
        print("Use Graphviz to visualize: dot -Tpng decision_tree_full.dot -o decision_tree_full.png")

def main():
    """Main execution function."""
    # Load and explore data
    df = load_and_explore_data()
    if df is None or len(df) == 0:
        print("Failed to load dataset. Exiting.")
        return
    
    # Preprocess data
    X, y, encoders = preprocess_data(df)
    feature_names = list(X.columns)
    class_names = ['Edible', 'Poisonous']
    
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
    
    # Check class distribution in train/test sets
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
    
    # Train Decision Tree with hyperparameter tuning
    best_model, grid_search = train_decision_tree(X_train, X_test, y_train, y_test)
    
    # Evaluate model
    metrics = evaluate_model(best_model, X_train, X_test, y_train, y_test, feature_names)
    
    # Run overfitting diagnostics
    overfitting_diagnostics = check_for_overfitting(best_model, X_train, X_test, 
                                                    y_train, y_test, feature_names)
    
    # Visualize decision tree
    visualize_decision_tree(best_model, X_train, y_train, feature_names, class_names)
    
    # Cross-validation scores on full dataset
    print("\n" + "=" * 40)
    print("FINAL CROSS-VALIDATION RESULTS")
    print("=" * 40)
    
    # Use a simpler cross-validation for speed
    cv_scores = cross_val_score(best_model, X, y, cv=3, scoring='f1')
    print(f"3-Fold CV F1 Scores: {cv_scores}")
    print(f"Mean CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Summary with overfitting assessment
    print("\n" + "=" * 60)
    print("DECISION TREE - FINAL SUMMARY WITH OVERFITTING ASSESSMENT")
    print("=" * 60)
    print(f"Test Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Test F1-Score:  {metrics['f1']:.4f}")
    print(f"Test AUC-ROC:   {metrics['auc']:.4f}")
    print(f"Tree Depth:     {best_model.get_depth()}")
    print(f"Number of Leaves: {best_model.get_n_leaves()}")
    
    # Overfitting assessment
    print("\n--- OVERFITTING ASSESSMENT ---")
    accuracy_gap = overfitting_diagnostics['accuracy_gap']
    samples_per_leaf = overfitting_diagnostics['samples_per_leaf']
    small_leaves_ratio = overfitting_diagnostics['small_leaves_ratio']
    
    if accuracy_gap < 0.05 and samples_per_leaf >= 20 and small_leaves_ratio < 0.1:
        print("✓ LOW risk of overfitting")
        print("  Reasons:")
        print(f"  - Small accuracy gap ({accuracy_gap:.4f} < 0.05)")
        print(f"  - Good samples per leaf ({samples_per_leaf:.1f} >= 20)")
        print(f"  - Few small leaves ({small_leaves_ratio*100:.1f}% < 10%)")
    else:
        print("⚠️ POTENTIAL overfitting concerns")
        if accuracy_gap >= 0.05:
            print(f"  - Large accuracy gap: {accuracy_gap:.4f}")
        if samples_per_leaf < 20:
            print(f"  - Few samples per leaf: {samples_per_leaf:.1f}")
        if small_leaves_ratio >= 0.1:
            print(f"  - Many small leaves: {small_leaves_ratio*100:.1f}%")
    
    # Show top 3 most important features
    print("\n--- BIOLOGICAL INTERPRETATION ---")
    print("Top 3 Most Important Features:")
    top_features = metrics['feature_importance'].head(3)
    for idx, row in top_features.iterrows():
        print(f"  {row['feature']}: {row['importance']:.4f}")
    
    print("\nModel saved visualizations:")
    print("- decision_tree_confusion_matrix.png")
    print("- decision_tree_roc_curve.png")
    print("- decision_tree_feature_importance.png")
    print("- decision_tree_pruned_structure.png (or decision_tree_structure.png)")
    print("- decision_tree_rules.txt")
    print("- decision_tree_full.dot (for external visualization)")

if __name__ == "__main__":
    main()