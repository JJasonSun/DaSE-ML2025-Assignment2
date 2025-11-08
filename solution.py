import numpy as np
from model import Model

class Solution:
    """
    SVM-based Solution class for handwritten digit classification
    """
    def __init__(self, C=0.8, kernel='auto', degree=2, gamma='scale', 
                 tol=1e-3, max_iter=800, verbose=True):
        self.n_features = 28 * 28
        self.n_classes = 10

        self.model = Model(
            n_features=self.n_features,
            n_classes=self.n_classes,
            C=C,
            kernel=kernel,
            degree=degree,
            gamma=gamma,
            tol=tol,
            max_iter=max_iter,
            verbose=verbose
        )
        
        try:
            data = np.load("data/train.npz")
            X_train = data["X_train"]
            y_train = data["y_train"]
        except Exception as e:
            raise RuntimeError(f"Failed to load training data: {e}")

        print("Training SVM model with automatic kernel selection...")
        print("This will compare polynomial and RBF kernels for best performance.")
        self.model.fit(X_train, y_train)
        
        # 分析模型性能
        print("\nAnalyzing model performance...")
        performance = self.model.analyze_performance(X_train, y_train)
        
        print("\nTraining completed!")
        print(f"Final model uses kernel with best validation performance.")

    def forward(self, sample):
        x = sample["image"] if isinstance(sample, dict) else sample
        x = np.asarray(x, dtype=float).reshape(1, -1)  
        preds = self.model.predict(x)
        return {"prediction": int(preds[0])}
