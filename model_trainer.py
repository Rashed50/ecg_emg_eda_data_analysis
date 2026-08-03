from sklearn.model_selection import train_test_split,learning_curve, cross_val_score, StratifiedKFold,cross_val_predict
from sklearn.feature_selection import SelectKBest,mutual_info_regression
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC,SVR
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, accuracy_score,log_loss
import seaborn as sns
from sklearn import metrics
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler,MinMaxScaler
import numpy as np
import pandas as pd

from sklearn.feature_selection import RFECV,RFE
from sklearn.tree import DecisionTreeClassifier
# Synthetic data generation
from sdv.metadata import  Metadata
from sdv.single_table import  GaussianCopulaSynthesizer
from sdv.evaluation.single_table import  evaluate_quality

class EMGSignalModel:
    def __init__(self,):
        print("Initializing ModelTrainer")

    def generate_sythetic_data(self, X_train, y_train, expected_sample_size=300):
        """
        Synthesizes tabular feature data along with target labels using GaussianCopulaSynthesizer.
        """
        #  Combine X_train and y_train into a single DataFrame so target correlations are learned
        combined_df = X_train.copy()
        combined_df['Group_Label'] = y_train

        #  Detect metadata from the combined DataFrame
        metadata = Metadata.detect_from_dataframe(data=combined_df)

        #  Fit the synthesizer on the combined data
        synthesizer = GaussianCopulaSynthesizer(metadata=metadata)
        synthesizer.fit(data=combined_df)

        #  Generate synthetic data
        synthetic_data = synthesizer.sample(num_rows=expected_sample_size)

        print(f"Original dataset size: {combined_df.shape}")
        print(f"Synthetic dataset size: {synthetic_data.shape}")

        # Evaluate quality
        try:
            quality_report = evaluate_quality(
                real_data=combined_df,
                synthetic_data=synthetic_data,
                metadata=metadata
            )
            print(f"Overall Quality Score: {quality_report.get_score() * 100:.2f}%")
        except Exception as e:
            print(f"Quality evaluation note: {e}")

        # 6. Separate the synthetic DataFrame back into X_train and y_train
        X_train_resampled = synthetic_data.drop(columns=['Group_Label'])
        y_train_resampled = synthetic_data['Group_Label'].values

        return X_train_resampled, y_train_resampled




    def prepare_data_for_model(self,df):
        print("Logistic Regression")
        # Create a clean transition string feature
        df['Transition'] = df['tran_A'] + '_to_' + df['tran_B']

        # 2. AGGREGATE DATA (18 rows -> 1 row per file/subject)
        # We group by the file unique group identifiers (Script sequence + data_group)
        # To pivot effectively, we use pivot_table
        features_pivoted = df.pivot_table(
            index=['Subject_ID', 'Group_Label'],  # Keep track of who is K or P
            columns='Script',  # 'Transition',
            values=  ['script_A_duration','script_A_events', 'script_B_duration','script_B_events'],
            aggfunc='sum' # sum, mean
        )
        # features_pivoted = df.pivot_table(
        #     index=['Subject_ID', 'Group_Label'],  # Keep track of who is K or P
        #     columns='Transition',  # 'Transition',
        #     values=['script_A_duration', 'script_A_events', 'script_B_duration', 'script_B_events']
        # )
        print(f"\nFinal Sample Shape: {features_pivoted.shape}\n\n\n {features_pivoted.columns}")
        # convert multiple row index to single index row
        features_pivoted.columns = [f"{col[0]}_{col[1]}" for col in
                                    features_pivoted.columns]  # [f"{val}_{col]}" for val, col in features_pivoted.columns]
        # Reset the index so Subject_ID and Group_Label become normal columns again
        features_pivoted = features_pivoted.reset_index()
        #print(f'Datasets size {len(features_pivoted)}\n{features_pivoted[features_pivoted.columns[1]]}')
        print("Unique values in target:", features_pivoted['Group_Label'].unique())
        return features_pivoted

    def extract_features_from_sample_data_for_model(self,df):
        # Create a clean transition string feature
        df['Transition'] = df['tran_A'] + '_to_' + df['tran_B']
        features = df.columns.tolist()
        features.remove('Subject_ID')
        features.remove('Group_Label')
        features.remove('Script')
        features.remove('Transition')
        features.remove('tran_A')
        features.remove('tran_B')
        print(f'all features {features}')

        # 2. AGGREGATE DATA (18 rows -> 1 row per file/subject)
        # We group by the file unique group identifiers (Script sequence + data_group)
        # To pivot effectively, we use pivot_table
        features_pivoted = df.pivot_table(
            index=['Subject_ID', 'Group_Label'],  # Keep track of who is K or P
            columns= 'Transition', # 'Script',  # 'Transition', #
            values=features, # ['script_A_duration','script_A_events', 'script_B_duration','script_B_events'],
            aggfunc='sum' # sum, mean
        )
        # features_pivoted = df.pivot_table(
        #     index=['Subject_ID', 'Group_Label'],  # Keep track of who is K or P
        #     columns='Script',  # 'Transition',
        #     values=['script_A_duration', 'script_A_events', 'script_B_duration', 'script_B_events']
        # )

        print(features_pivoted.head(10))
        print(f"\nFinal Sample Shape: {features_pivoted.shape}\n\n\n {features_pivoted.columns}")
        # convert multiple row index to single index row
        features_pivoted.columns = [f"{col[0]}_{col[1]}" for col in features_pivoted.columns]
        # Reset the index so Subject_ID and Group_Label become normal columns again
        features_pivoted = features_pivoted.reset_index()
        print("Unique values in target:", features_pivoted['Group_Label'].unique())
        return features_pivoted

    def aggregate_by_subject_and_transition(self,df):
        """
        Aggregate features by Subject_ID and Transition type
        This creates one row per subject, with separate columns for each transition

        Parameters:
        - df: DataFrame with Subject_ID, features, and transition columns

        Returns:
        - DataFrame with one row per subject
        """

        group_labels = df['Subject_ID'].unique()
        print(f"Group Labels: {group_labels}")
        final_features  =['Group_Label','script_A_duration','script_A_mean_amp','script_A_rms',
                          'script_B_duration','script_B_mean_amp','script_B_rms']
        # ,'script_A_events' ,'script_A_rmssd', 'script_B_events','script_B_rmssd'
        final_list = []
        for agroup_name in group_labels:
            records = df[df['Subject_ID'] == agroup_name]
            gname = "Control" if agroup_name.split('_')[0][0] == "K" else "Patient"
            dic  ={
                'Group_Label': gname,
                'script_A_duration':records['script_A_duration'].sum() / records['script_A_events'].sum(),
                'script_A_mean_amp': records['script_A_mean_amp'].sum(),
               # 'script_A_events': records['script_A_events'].sum(),
               # 'script_A_rmssd': records['script_A_rmssd'].sum(),
                'script_A_rms': records['script_A_rms'].sum(),

                'script_B_duration': records['script_B_duration'].sum() / records['script_B_events'].sum(),
                'script_B_mean_amp': records['script_B_mean_amp'].sum(),
               # 'script_B_events': records['script_B_events'].sum(),
              #  'script_B_rmssd': records['script_B_rmssd'].sum(),
                'script_B_rms': records['script_B_rms'].sum(),

            }
            final_list.append(dic)
            print(f'final features info {(dic)}')


        final_df = pd.DataFrame(final_list,columns=final_features)
        # Replace inf with NaN
        final_df = final_df.replace([np.inf, -np.inf], np.nan)
        #  Fill NaN with 0
        final_df = final_df.fillna(0)
        return final_df

    def recursive_features_elimination(self,estimator, X_features, y_target,top_n=20):
        """
        Recursive Feature Elimination with Cross-Validation
        Parameters:
        - X_features: pandas DataFrame of features
        - y_target: pandas Series of target labels
        Returns:
        - X_selected: Selected features as DataFrame
        - selected_features: List of selected feature names
        """

        print(f"X features shape: {X_features.shape}")
        print(f"Y target shape: {y_target.shape}")
        # Create estimator
        # estimator = DecisionTreeClassifier(random_state=42, max_depth=5)
        # RFECV with cross-validation
        selector = RFECV(
            estimator,
            cv=5,
            scoring='accuracy',  # ROC_AUC =(for binary classification), accuracy= (for binary classification), this showed better result of RFC model
            min_features_to_select=4,
            n_jobs=-1
        )
        # Fit selector
        selector = selector.fit(X_features, y_target)

        # Print results
        print("\n" + "=" * 50)
        print("Recursive Features Elimination (EFE) RESULTS")
        print(f"Optimal number of features found: {selector.n_features_}")
        print(f"Total features: {X_features.shape[1]}")
        print(f"Features selected(True = keep, False = remove): {sum(selector.support_)}")
        # High ranking feature keep and less ranking features removed
        print(f"Features ranking: {selector.ranking_}")

        # Get selected features from DataFrame
        X_selected = X_features.iloc[:, selector.support_]
        # Selected features (True = keep, False = remove)
        selected_features = X_features.columns[selector.support_].tolist()
        print(f"\nTotal Selected features:{len(selected_features)}\n {selected_features}")

        # Print removed features
        removed_features = X_features.columns[~selector.support_].tolist()
        print(f"\nTotal Removed features :{len(removed_features)}\n{removed_features}")


        # Train final model
        estimator.fit(X_selected, y_target)
        y_pred = estimator.predict(X_selected)

        # Evaluate
        print("\n" + "=" * 50)
        print("FINAL MODEL PERFORMANCE")
        print("=" * 50)
        print(f"Training Accuracy: {accuracy_score(y_target, y_pred):.4f}")

        # Cross-validation score
        cv_scores = cross_val_score(estimator, X_selected, y_target, cv=5)
        print(f"CV Mean Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

        if hasattr(estimator, 'feature_importances_'):
            importances = estimator.feature_importances_
            selected_df = pd.DataFrame({
                'Feature': selected_features,
                'Importance': importances
            }).sort_values(by='Importance', ascending=False)
            top_20_feature_df = selected_df.iloc[:top_n] # selected_df.head(20)
            top_20_features_list = top_20_feature_df['Feature'].to_list()
            print(f'RFE Top {len(top_20_features_list)} features: {top_20_features_list}\n {top_20_feature_df.head(5)}')

        else:
            # Fallback to Option 1 if feature_importances_ is not available
            feature_ranks = pd.DataFrame({
                'Feature': X_features.columns,
                'Ranking': selector.ranking_
            }).sort_values(by='Ranking')
            top_20_features_list = feature_ranks.head(top_n)['Feature'].tolist()


        # Print first few predictions
        # print(f"\nSample predictions: {y_pred[:10]}")
        # Cross-validation scores during RFE
        #print(f"\nRFE CV Scores: {selector.cv_results_['mean_test_score']}")


        return X_selected[top_20_features_list], top_20_features_list # selected_features

        plt.plot(selector.cv_results_['mean_test_score'])
        plt.xlabel('Number of Features')
        plt.ylabel('CV Mean Accuracy')
        plt.title('Recursive Feature Elimination(RFE) CV Performance')
        plt.legend(['CV Mean Accuracy'])
        plt.show()



    def find_correlation(self,df):
        # Convert target to 0 and 1, then check correlation if value is then 0.20 then no better relation amount features
        print(f'Total Features:\n{df.columns}')
        correlations = df.apply(
            lambda x: x.astype('category').cat.codes if x.dtype == 'object' else x).corr()['Group_Label']
        print(f'data correlation:\n{correlations.sort_values(ascending=False)}')

        # Separate features (X) and target (y)
        X = df.drop(columns=['Group_Label'])
        y = df['Group_Label']

        # Encode target first
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y)  # 'Control' -> 0, 'Patient' -> 1

        # Calculate Mutual Information scores for regression
        # Use mutual_info_class if your target is categorical
        mi_scores = mutual_info_regression(X, y)
        mi_scores = pd.Series(mi_scores, name="MI Scores", index=X.columns)
        mi_scores = mi_scores.sort_values(ascending=False)
        print(f'Mutual Information(MI) CORRELATION Scores\n{mi_scores.sort_values(ascending=False)}')

    def train_LogisticRegressionModel(self,df):
        print("Logistic Regression is good for small datasets")

        # convert multi row sample  to single row  features
       # final_df = self.extract_features_from_sample_data_for_model(df)  # self.prepare_data_for_model(df) #
        final_df = self.aggregate_by_subject_and_transition(df)
        print(f'Final Dataset:\n{final_df.shape}')
        self.find_correlation(final_df)
        # Isolate features and target
        X = final_df.drop(columns=['Group_Label'])
        y = final_df['Group_Label']  # 'Control' or 'Patient'

        #  Encode target categories patient and control => 0,1
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        #  TRAIN/TEST SPLIT FIRST (Crucial to prevent leakage)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.20, shuffle=True, random_state=42, stratify=y_encoded
        )

        # RUN Recursive Feature Extraction ONLY ON X_train and y_train
        estimator = DecisionTreeClassifier(random_state=42, max_depth=2)

        # Fit RFE using X_train only!
        _, selected_features = self.recursive_features_elimination(estimator, X_train, y_train,top_n=40)

        # 5. Slice both sets to keep only selected features
        X_train = X_train[selected_features]
        X_test = X_test[selected_features]

        # GENERATE SYNTHETIC DATA (Updates BOTH X_train AND y_train)
        # Make sure your method returns both resampled X and resampled y
        X_train, y_train = self.generate_sythetic_data(X_train, y_train, expected_sample_size=300)

        print(f"Resampled X_train shape: {X_train.shape}")  # Should be (300, n_selected_features)
        print(f"Resampled y_train shape: {y_train.shape}")  # Should be (300,)

        unique_classes = final_df['Group_Label'].unique()  # number of unique value
        chosen_solver = 'liblinear' if len(
            unique_classes) == 2 else 'lbfgs'  # liblinear only for exact binary classification
        print(f'LR unique classes: {unique_classes}')
        # 1. Create a robust Pipeline combining scaling and the recommended solver
        # Removed penalty='l2' to prevent the FutureWarning. Added solver='liblinear' for small data.
        # lr_pipeline = make_pipeline(
        #     StandardScaler(),
        #     PCA(n_components= 3, random_state=42),  # Compresses all columns into 2 principal components
        #     LogisticRegression(C=0.3 ,l1_ratio=0.1, solver='saga', class_weight='balanced', random_state=42)
        # )
        # above is better than below combination
        lr_pipeline = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, solver=chosen_solver, class_weight='balanced', random_state=42)
        )

        # Fit and evaluate on the test split
        lr_pipeline.fit(X_train, y_train)
        lr_pred = lr_pipeline.predict(X_test)
        print(f"Logistic Regression Validation Accuracy: {accuracy_score(y_test, lr_pred):.4f}")

        lr_cv_acc = cross_val_score(lr_pipeline, X, y_encoded, cv=5).mean()
        y_lr_proba = cross_val_predict(lr_pipeline, X, y_encoded, cv=5, method='predict_proba')
        lr_loss = log_loss(y_encoded, y_lr_proba)


        print(f'Logistic Regress Classifier  Test prediction:\nTrue: {y_test}\nPred: {lr_pred}')
        print(f"Logistic Regress Classifier Model Accuracy on Test Split: {accuracy_score(y_test, lr_pred) * 100:.2f}%")
        print(f"Logistic Regression CV Accuracy: {lr_cv_acc:.4f}")  # Might be similar (~0.65)
        print(f"Logistic Regression CV Loss: {lr_loss:.4f}")  # Might be slightly better (~0.60)

        self.make_training_cross_validation_learning_curve(lr_pipeline, X, y_encoded, "Logistic Regression Validation Accuracy")

        return







        final_df =   self.extract_features_from_sample_data_for_model(df) # self.prepare_data_for_model(df) #

        self.find_correlation(final_df)
        # REMOVE EXTRA  SPACE
        final_df['Group_Label'] = final_df['Group_Label'].astype(str).str.strip()
        final_df['Subject_ID'] = final_df['Subject_ID'].astype(str).str.strip()

        # Generate Synthetic Data
        #final_df = self.generate_sythetic_data(final_df,expected_sample_size=300) # TS = 73, CV =79.8

        X = final_df.drop(columns=['Subject_ID', 'Group_Label'])
        y = final_df['Group_Label']  # 'Control' or 'Patient'


        # Encode target categories into numbers (Control -> 0, Patient -> 1)
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)


        estimator = DecisionTreeClassifier(random_state=42, max_depth=5)
        X,_ = self.recursive_features_elimination(estimator,X,y_encoded)


        # Split train-test dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.20, shuffle=True, random_state=42, stratify=y_encoded
        )



        unique_classes = final_df['Group_Label'].unique() # number of unique value
        chosen_solver = 'liblinear' if len(unique_classes) == 2 else 'lbfgs' # liblinear only for exact binary classification
        print(f'LR unique classes: {unique_classes}')
        # 1. Create a robust Pipeline combining scaling and the recommended solver
        # Removed penalty='l2' to prevent the FutureWarning. Added solver='liblinear' for small data.
        # lr_pipeline = make_pipeline(
        #     StandardScaler(),
        #     PCA(n_components= 3, random_state=42),  # Compresses all columns into 2 principal components
        #     LogisticRegression(C=0.3 ,l1_ratio=0.1, solver='saga', class_weight='balanced', random_state=42)
        # )
        # above is better than below combination
        lr_pipeline = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.1, solver=chosen_solver, class_weight='balanced', random_state=42)
        )

        # Fit and evaluate on the test split
        lr_pipeline.fit(X_train, y_train)
        lr_pred = lr_pipeline.predict(X_test)
        print(f"Logistic Regression Validation Accuracy: {accuracy_score(y_test, lr_pred):.4f}")

        lr_cv_acc = cross_val_score(lr_pipeline, X, y_encoded, cv=5).mean()
        y_lr_proba = cross_val_predict(lr_pipeline, X, y_encoded, cv=5, method='predict_proba')
        lr_loss = log_loss(y_encoded, y_lr_proba)

        print(f"Logistic Regression CV Accuracy: {lr_cv_acc:.4f}")  # Might be similar (~0.65)
        print(f"Logistic Regression CV Loss: {lr_loss:.4f}")  # Might be slightly better (~0.60)

       #make_training_cross_validation_learning_curve(lr_pipeline, X_test, y_test,title="Logistic Regression Validation Accuracy")


        # 2. Calculate learning curve scores safely
        # Bumped the starting fraction to 0.4 (40%) to ensure both classes (0 and 1) exist in the smallest slice.
        # Passed 'lr_pipeline' instead of the raw model so that data scaling happens correctly per fold.
        train_sizes, train_scores, test_scores = learning_curve(
            lr_pipeline, X, y_encoded, cv=5, scoring='accuracy',shuffle=True,
            train_sizes=np.linspace(0.4, 1.0, 5), random_state=42
        )

        # Calculate mean scores
        train_mean = np.mean(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)

        # Plot the Learning Curve
        plt.figure(figsize=(8, 5))
        plt.plot(train_sizes, train_mean, 'o-', color="blue", label="Training Score")
        plt.plot(train_sizes, test_mean, 'o-', color="green", label="Cross-Validation Score")

        plt.title("Logistic Regression Learning Curve")
        plt.xlabel("Training Set Size (Rows)")
        plt.ylabel("Accuracy Score")
        plt.legend(loc="best")
        plt.grid(True)
        plt.show()



    def train_RandomForestClassifierModel(self,df):

        # convert multi row sample  to single row  features
        #final_df = self.extract_features_from_sample_data_for_model(df)  # self.prepare_data_for_model(df) #
        final_df = self.aggregate_by_subject_and_transition(df)
        # Isolate features and target
        X = final_df.drop(columns=['Group_Label'])
        y = final_df['Group_Label']  # 'Control' or 'Patient'

        #  Encode target categories patient and control => 0,1
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        #  TRAIN/TEST SPLIT FIRST (Crucial to prevent leakage)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.20, shuffle=True, random_state=42, stratify=y_encoded
        )

        # RUN Recursive Feature Extraction ONLY ON X_train and y_train
        #estimator = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=2)
        estimator = RandomForestClassifier(
            n_estimators=50,
            max_depth=2,  # Very shallow trees force high feature competition
            min_samples_leaf=5,
            random_state=42
        )

        # Fit RFE using X_train only!
        _, selected_features = self.recursive_features_elimination(estimator, X_train, y_train,top_n=20)

        # 5. Slice both sets to keep only selected features
        X_train = X_train[selected_features]
        X_test = X_test[selected_features]

        # GENERATE SYNTHETIC DATA (Updates BOTH X_train AND y_train)
        # Make sure your method returns both resampled X and resampled y
        X_train, y_train = self.generate_sythetic_data(X_train, y_train, expected_sample_size=300)

        print(f"Resampled X_train shape: {X_train.shape}")  # Should be (300, n_selected_features)
        print(f"Resampled y_train shape: {y_train.shape}")  # Should be (300,)

        # 7. TRAIN THE CLASSIFIER MODEL
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=3,
            min_samples_split=10,
            class_weight='balanced',
            random_state=42
        )

        # Fits cleanly now!
        rf_model.fit(X_train, y_train)

        # 8. EVALUATION
        y_train_proba = rf_model.predict_proba(X_train)
        y_pred = rf_model.predict(X_test)

        print(f'Random Forest Test prediction:\nTrue: {y_test}\nPred: {y_pred}')
        print(f"Random Forest Model Accuracy on Test Split: {accuracy_score(y_test, y_pred) * 100:.2f}%")
        print(f"Classification Report:\n", classification_report(y_test, y_pred, target_names=label_encoder.classes_))

        lr_cv_acc = cross_val_score(rf_model, X, y_encoded, cv=5).mean()
        y_lr_proba = cross_val_predict(rf_model, X, y_encoded, cv=5, method='predict_proba')
        lr_loss = log_loss(y_encoded, y_lr_proba)

        print(f"Random Forest Test CV Accuracy: {lr_cv_acc:.4f}")  # Might be similar (~0.65)
        print(f"Random Forest Test CV Loss: {lr_loss:.4f}")  # Might be slightly better (~0.60)

        self.make_training_cross_validation_learning_curve(rf_model, X, y_encoded, "Random Forest Model Learning Curve")

        return







        # Drop metadata columns to isolate training features
        final_df =   self.extract_features_from_sample_data_for_model(df) # self.prepare_data_for_model(df) #
        #drop_features = [final_df.columns[0], final_df.columns[1]]

        # CALCULATE CORRELATION
        #self.find_correlation(final_df)

        X = final_df.drop(columns=['Subject_ID', 'Group_Label'])
        y = final_df['Group_Label']  # 'Control' or 'Patient'

        # Encode target categories into numbers (Control -> 0, Patient -> 1)
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        # scaler = StandardScaler()
        # scaler = MinMaxScaler()
        # X_normalize = scaler.fit_transform(X) # return a array
        # print(X_normalize)
        # X = pd.DataFrame(X_normalize, columns=X.columns) # back to original dataframe

        # TRAIN/TEST SPLIT
        # Stratify ensures both train and test sets have balanced proportions of K and P
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.20, shuffle=True, random_state=42, stratify=y_encoded
        )


        estimator = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=3)
        X, selected_features = self.recursive_features_elimination(estimator, X, y_encoded)

        X_train = X_train[selected_features]
        X_test = X_test[selected_features]
        # y_train = y_train[selected_features]
        # y_test = y_test[selected_features]

        # Generate Synthetic Data
        X_train = self.generate_sythetic_data(X_train,expected_sample_size=300)


        # TRAIN THE CLASSIFIER MODEL
        #rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=3,  # Keep it shallow to prevent overfitting small data
            min_samples_split=10, # Don't split if less than 5 samples
            class_weight='balanced',
           # min_samples_leaf=5, # Each leaf needs at least 5 samples
            random_state=42
        )
        rf_model.fit(X_train, y_train)

        # target train probability
        y_train_proba = rf_model.predict_proba(X_train)
        # Evaluate the model on test split
        y_pred = rf_model.predict(X_test)
        print(f'Random Forest Test/prediction \n{y_test}\n{y_pred}')

        print(f"Random Forest Model Accuracy on Test Split: {accuracy_score(y_test, y_pred) * 100:.2f}%")
        print(f'Random Forest Training Binary Cross-Entropy = -[y * log(p) + (1-y) * log(1-p)]: {log_loss(y_train,y_train_proba):.2f}%')
        print(f'Random Forest Testing Binary Cross-Entropy : {log_loss(y_test, y_pred):.2f}%')
        print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=label_encoder.classes_))

        # 1. Get cross-validated predictions (not a single split)
        y_cv_proba = cross_val_predict(rf_model, X, y_encoded, cv=5, method='predict_proba')
        y_cv_pred = np.argmax(y_cv_proba, axis=1)

        # 2. Calculate TRUE performance
        true_accuracy = accuracy_score(y_encoded, y_cv_pred)
        true_loss = log_loss(y_encoded, y_cv_proba)

        print(f"✅ True CV Accuracy: {true_accuracy:.4f}")  # Should be ~0.78
        print(f"✅ True CV Loss: {true_loss:.4f}")

        self.make_training_cross_validation_learning_curve(rf_model, X,y_encoded,"Random Forest Model Learning Curve")

    def train_SVMModel(self,df):

        # convert multi row sample  to single row  features
       # final_df = self.extract_features_from_sample_data_for_model(df)  # self.prepare_data_for_model(df) #
        final_df = self.aggregate_by_subject_and_transition(df)
        # Isolate features and target
        X = final_df.drop(columns=['Group_Label'])
        y = final_df['Group_Label']  # 'Control' or 'Patient'

        #  Encode target categories patient and control => 0,1
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)

        #  TRAIN/TEST SPLIT FIRST (Crucial to prevent leakage)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.20, shuffle=True, random_state=42, stratify=y_encoded
        )

        # RUN Recursive Feature Extraction ONLY ON X_train and y_train
        estimator = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=3)
        # Fit RFE using X_train only!
        _, selected_features = self.recursive_features_elimination(estimator, X_train, y_train,top_n=30)

        # 5. Slice both sets to keep only selected features
        X_train = X_train[selected_features]
        X_test = X_test[selected_features]

        # 6. GENERATE SYNTHETIC DATA (Updates BOTH X_train AND y_train)
        # Make sure your method returns both resampled X and resampled y
        X_train, y_train = self.generate_sythetic_data(X_train, y_train, expected_sample_size=300)

        print(f"SVC Resampled X_train shape: {X_train.shape}")  # Should be (300, n_selected_features)
        print(f"SVC Resampled y_train shape: {y_train.shape}")  # Should be (300,)
        # The kernel coefficient for 'rbf', 'poly', and 'sigmoid' kernels.
        svc_model = make_pipeline(StandardScaler(), SVC(kernel='rbf', C=0.6,gamma=0.1))
        # when c = 0.8, gamma = 0.1 then Accuracy: 0.6364,  when c = 0.5, gamma = 0.1 then accuracy = 0.5455
        # C: Regularization parameter. A lower C encourages a simpler decision boundary (fixes overfitting), while a higher C aims to classify all training examples perfectly (fixes underfitting).
        # kernel: The choice of mapping function. If linear isn't capturing the data's complexity, switch to 'poly' or 'rbf'
        # gamma: Kernel coefficient for 'rbf', 'poly' and 'sigmoid'. Higher values try to exact-match the training dataset (can cause overfitting), while lower values create broader decision regions.
        svc_model.fit(X_train, y_train)
        svc_y_pred = svc_model.predict(X_test)
        print(f'Support Vector Test/prediction \n{y_test}\n{svc_y_pred}')
        print( f"Support Vector Classifier Model Prediction\n{svc_y_pred}\nAccuracy: {accuracy_score(y_test, svc_y_pred):.4f}")
        print(f"decision function result {svc_model.decision_function(X_test)}")
        self.make_training_cross_validation_learning_curve(svc_model, X,y_encoded,"SVC Learning Curve")


    def make_training_cross_validation_learning_curve(self, model, X, y, title):
        '''
        Parameters
        ----------
            model
            X
            y
            title
        Returns
        -------
        '''
        # A learning curve plots model performance (training and validation scores) against varying amounts of training data,
        # this helps to diagnosis the model is overfitting(High variance) or underfitting(High bias) and also indicates whether adding more data will improve accuracy.

        # Use a robust cross-validation strategy
        cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        # Calculate training and validation scores across different dataset sizes
        train_sizes, train_scores, test_scores = learning_curve(
            model, X, y, cv=cv_strategy, scoring='accuracy', shuffle=True, train_sizes=np.linspace(0.4, 1.0, 5),
        )
        # Calculate mean scores
        train_mean = np.mean(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)

        # Plot the Learning Curve
        plt.figure(figsize=(8, 5))
        plt.plot(train_sizes, train_mean, 'o-', color="blue", label="Training Score")
        plt.plot(train_sizes, test_mean, 'o-', color="green", label="Cross-Validation Score")

        plt.title(title)
        plt.xlabel("Training Set Size (Rows)")
        plt.ylabel("Accuracy Score")
        plt.legend(loc="best")
        plt.grid(True)
        plt.show()