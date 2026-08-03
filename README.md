# ECG, EDA and EMG data analysis project



### learning_curve 
- Overfitting (High Variance): The training score is significantly higher than the validation score. 
  The training score remains high, but the validation score levels off well below it.
  - Solution: Collect more training data, adjust the regularization parameter C (lower C to penalize complex boundaries), 
   or constrain the kernel (e.g., increase gamma or tune degrees in polynomial kernels).
  
- Underfitting (High Bias): Both the training score and the validation score are low and plateau together.
  - Solution: The model is too simple for the data. Use a more complex kernel (e.g., Radial Basis Function or Polynomial), increase C, or engineer better features.