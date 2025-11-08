import numpy as np

class KernelSVM:
    """
    二分类支持向量机，使用SMO算法优化
    支持多种核函数：线性、多项式、高斯(RBF)
    """
    def __init__(self, C=1.0, kernel='rbf', degree=3, gamma='scale', tol=1e-3, max_iter=1000, verbose=False):
        self.C = C  # 正则化参数
        self.kernel = kernel  # 核函数类型
        self.degree = degree  # 多项式核的度数
        self.gamma = gamma  # RBF核的gamma参数
        self.tol = tol  # 容忍度
        self.max_iter = max_iter  # 最大迭代次数
        self.verbose = verbose
        
        self.alpha = None  # 拉格朗日乘子
        self.b = 0  # 偏置项
        self.support_vectors = None  # 支持向量
        self.support_vector_labels = None  # 支持向量标签
        self.support_vector_alphas = None  # 支持向量的alpha值
        
    def _kernel_function(self, X1, X2):
        """计算核函数矩阵"""
        if self.kernel == 'linear':
            return np.dot(X1, X2.T)
        elif self.kernel == 'poly':
            if self.gamma == 'scale':
                gamma = 1.0 / (X1.shape[1] * np.var(X1))
            else:
                gamma = float(self.gamma)
            return (gamma * np.dot(X1, X2.T) + 1) ** self.degree
        elif self.kernel == 'rbf':
            if self.gamma == 'scale':
                gamma = 1.0 / (X1.shape[1] * np.var(X1))
            else:
                gamma = float(self.gamma)
            # 计算RBF核
            X1_norm = np.sum(X1**2, axis=1).reshape(-1, 1)
            X2_norm = np.sum(X2**2, axis=1).reshape(1, -1)
            K = X1_norm + X2_norm - 2 * np.dot(X1, X2.T)
            return np.exp(-gamma * K)
        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")
    
    def _select_second_alpha(self, i, E_i, alphas, y_train, kernel_matrix):
        """选择第二个alpha进行优化"""
        non_bound_indices = np.where((alphas > 0) & (alphas < self.C))[0]
        
        # 确保不选择相同的索引
        non_bound_indices = non_bound_indices[non_bound_indices != i]
        
        if len(non_bound_indices) > 0:
            # 计算所有非边界样本的误差
            E_non_bound = np.array([
                np.sum(alphas * y_train * kernel_matrix[idx]) + self.b - y_train[idx] 
                for idx in non_bound_indices
            ])
            
            # 选择使|E1 - E2|最大的alpha2
            if E_i > 0:
                j_idx = np.argmin(E_non_bound)
            else:
                j_idx = np.argmax(E_non_bound)
            return non_bound_indices[j_idx]
        else:
            # 如果没有非边界样本，随机选择一个不同的索引
            all_indices = np.arange(len(alphas))
            all_indices = all_indices[all_indices != i]
            return np.random.choice(all_indices)
    
    def _compute_bounds(self, alpha1, alpha2, y1, y2):
        """计算alpha的边界"""
        if y1 != y2:
            L = max(0, alpha2 - alpha1)
            H = min(self.C, self.C + alpha2 - alpha1)
        else:
            L = max(0, alpha1 + alpha2 - self.C)
            H = min(self.C, alpha1 + alpha2)
        return L, H
    
    def fit(self, X, y):
        """训练SVM模型"""
        n_samples = X.shape[0]
        
        # 将标签转换为-1和1
        y_binary = np.where(y == 1, 1, -1)
        
        # 初始化参数
        self.alpha = np.zeros(n_samples)
        self.b = 0
        
        # 计算核矩阵
        kernel_matrix = self._kernel_function(X, X)
        
        # SMO算法
        iter_count = 0
        passes = 0  # 连续没有alpha变化的轮数
        
        while iter_count < self.max_iter and passes < 3:
            alpha_changed = 0
            
            for i in range(n_samples):
                # 计算预测值和误差
                f_i = np.sum(self.alpha * y_binary * kernel_matrix[i]) + self.b
                E_i = f_i - y_binary[i]
                
                # 检查KKT条件
                if (y_binary[i] * E_i < -self.tol and self.alpha[i] < self.C) or \
                   (y_binary[i] * E_i > self.tol and self.alpha[i] > 0):
                    
                    # 选择第二个alpha
                    j = self._select_second_alpha(i, E_i, self.alpha, y_binary, kernel_matrix)
                    
                    # 计算预测值和误差
                    f_j = np.sum(self.alpha * y_binary * kernel_matrix[j]) + self.b
                    E_j = f_j - y_binary[j]
                    
                    # 保存旧的alpha值
                    alpha_i_old = self.alpha[i]
                    alpha_j_old = self.alpha[j]
                    
                    # 计算边界
                    L, H = self._compute_bounds(alpha_i_old, alpha_j_old, y_binary[i], y_binary[j])
                    
                    if abs(L - H) < 1e-8:
                        continue
                    
                    # 计算eta
                    eta = 2 * kernel_matrix[i, j] - kernel_matrix[i, i] - kernel_matrix[j, j]
                    if eta >= 0:
                        continue
                    
                    # 更新alpha_j
                    self.alpha[j] -= y_binary[j] * (E_i - E_j) / eta
                    self.alpha[j] = np.clip(self.alpha[j], L, H)
                    
                    # 检查alpha_j是否有显著变化
                    if abs(self.alpha[j] - alpha_j_old) < 1e-5:
                        continue
                    
                    # 更新alpha_i
                    self.alpha[i] += y_binary[i] * y_binary[j] * (alpha_j_old - self.alpha[j])
                    
                    # 更新偏置项
                    b1 = self.b - E_i - y_binary[i] * (self.alpha[i] - alpha_i_old) * kernel_matrix[i, i] - \
                         y_binary[j] * (self.alpha[j] - alpha_j_old) * kernel_matrix[i, j]
                    b2 = self.b - E_j - y_binary[i] * (self.alpha[i] - alpha_i_old) * kernel_matrix[i, j] - \
                         y_binary[j] * (self.alpha[j] - alpha_j_old) * kernel_matrix[j, j]
                    
                    if 0 < self.alpha[i] < self.C:
                        self.b = b1
                    elif 0 < self.alpha[j] < self.C:
                        self.b = b2
                    else:
                        self.b = (b1 + b2) / 2
                    
                    alpha_changed += 1
            
            if self.verbose and iter_count % 100 == 0:
                print(f"Iteration {iter_count}, Alpha changes: {alpha_changed}")
            
            if alpha_changed == 0:
                passes += 1
            else:
                passes = 0
                
            iter_count += 1
        
        # 保存支持向量
        support_vector_indices = np.where(self.alpha > 1e-5)[0]
        self.support_vectors = X[support_vector_indices]
        self.support_vector_labels = y_binary[support_vector_indices]
        self.support_vector_alphas = self.alpha[support_vector_indices]
        
        if self.verbose:
            print(f"Training completed. Number of support vectors: {len(support_vector_indices)}")
    
    def decision_function(self, X):
        """计算决策函数值"""
        if self.support_vectors is None:
            raise ValueError("Model not trained yet")
        
        K = self._kernel_function(X, self.support_vectors)
        decision = np.sum(self.support_vector_alphas * self.support_vector_labels * K, axis=1) + self.b
        return decision
    
    def predict(self, X):
        """预测类别"""
        decision = self.decision_function(X)
        return np.where(decision >= 0, 1, 0)


class Model:
    """
    多分类SVM，使用一对多(One-vs-Rest)策略
    支持多种核函数，自动对比多项式核和高斯核效果
    """
    def __init__(self, n_features=784, n_classes=10, C=1.0, kernel='rbf', 
                 degree=3, gamma='scale', tol=1e-3, max_iter=1000, verbose=True):
        self.n_features = n_features
        self.n_classes = n_classes
        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.tol = tol
        self.max_iter = max_iter
        self.verbose = verbose
        
        # 为每个类别训练一个二分类SVM
        self.classifiers = []
        
        # 数据预处理参数
        self.X_mean = np.zeros(n_features)
        self.X_std = np.ones(n_features)
        self.trained = False
        
        # 性能统计
        self.kernel_performance = {}
        
    def fit(self, X, y):
        """训练多分类SVM模型"""
        # 数据预处理
        X = X.reshape(X.shape[0], -1).astype(np.float32)
        y = np.asarray(y, dtype=np.int64).ravel()
        
        # 标准化
        self.X_mean = X.mean(axis=0)
        self.X_std = X.std(axis=0)
        self.X_std[self.X_std < 1e-6] = 1.0
        X = (X - self.X_mean) / self.X_std
        
        # 使用交叉验证对比不同核函数的性能
        kernels_to_test = ['poly', 'rbf'] if self.kernel == 'auto' else [self.kernel]
        
        best_kernel = None
        best_score = -np.inf
        
        # 分割训练集和验证集（80%-20%）
        n_samples = X.shape[0]
        n_val = n_samples // 5
        indices = np.random.permutation(n_samples)
        val_indices = indices[:n_val]
        train_indices = indices[n_val:]
        
        X_train_split, X_val_split = X[train_indices], X[val_indices]
        y_train_split, y_val_split = y[train_indices], y[val_indices]
        
        for test_kernel in kernels_to_test:
            if self.verbose:
                print(f"\nTesting {test_kernel} kernel...")
            
            # 临时训练一个分类器来评估性能
            temp_classifier = KernelSVM(
                C=self.C, 
                kernel=test_kernel, 
                degree=self.degree, 
                gamma=self.gamma,
                tol=self.tol, 
                max_iter=min(300, self.max_iter),  # 用较少迭代次数快速评估
                verbose=False
            )
            
            # 只用第一个类别进行快速评估
            y_binary_train = (y_train_split == 0).astype(int)
            y_binary_val = (y_val_split == 0).astype(int)
            temp_classifier.fit(X_train_split, y_binary_train)
            
            # 计算验证准确率
            decision = temp_classifier.decision_function(X_val_split)
            preds = np.where(decision >= 0, 1, 0)
            score = np.mean(preds == y_binary_val)
            
            self.kernel_performance[test_kernel] = score
            
            if self.verbose:
                print(f"{test_kernel} kernel validation score: {score:.4f}")
            
            if score > best_score:
                best_score = score
                best_kernel = test_kernel
        
        # 使用最佳核函数训练所有分类器
        if self.verbose:
            print(f"\nUsing {best_kernel} kernel for final training...")
        
        self.classifiers = []
        
        # 为每个类别训练一个二分类SVM（一对多策略）
        for i in range(self.n_classes):
            if self.verbose:
                print(f"Training classifier for class {i}...")
            
            # 创建二分类标签
            y_binary = np.where(y == i, 1, 0)
            
            # 训练SVM
            classifier = KernelSVM(
                C=self.C,
                kernel=best_kernel if best_kernel is not None else 'rbf',
                degree=self.degree,
                gamma=self.gamma,
                tol=self.tol,
                max_iter=self.max_iter,
                verbose=False
            )
            
            classifier.fit(X, y_binary)
            self.classifiers.append(classifier)
        
        self.trained = True
        
        if self.verbose:
            print(f"\nTraining completed!")
            print(f"Kernel performance comparison: {self.kernel_performance}")
            print(f"Selected kernel: {best_kernel}")
    
    def predict(self, X):
        """预测类别"""
        if not self.trained:
            raise ValueError("Model not trained yet")
        
        # 数据预处理
        X = X.reshape(X.shape[0], -1)
        X = (X - self.X_mean) / self.X_std
        
        # 计算每个分类器的决策值
        decision_values = np.zeros((X.shape[0], self.n_classes))
        
        for i, classifier in enumerate(self.classifiers):
            decision_values[:, i] = classifier.decision_function(X)
        
        # 选择决策值最大的类别
        return np.argmax(decision_values, axis=1)
    
    def get_confusion_matrix(self, X, y):
        """获取混淆矩阵"""
        y_pred = self.predict(X)
        n_classes = self.n_classes
        confusion_matrix = np.zeros((n_classes, n_classes), dtype=int)
        
        for i in range(len(y)):
            confusion_matrix[y[i], y_pred[i]] += 1
        
        return confusion_matrix
    
    def analyze_performance(self, X, y):
        """分析模型性能，包括混淆矩阵和各类别准确率"""
        confusion_mat = self.get_confusion_matrix(X, y)
        
        # 计算各类别准确率
        class_accuracy = confusion_mat.diagonal() / confusion_mat.sum(axis=1)
        
        # 计算总体准确率
        overall_accuracy = np.trace(confusion_mat) / confusion_mat.sum()
        
        print(f"\n=== Performance Analysis ===")
        print(f"Overall Accuracy: {overall_accuracy:.4f}")
        print(f"\nClass-wise Accuracy:")
        for i in range(self.n_classes):
            print(f"Class {i}: {class_accuracy[i]:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(confusion_mat)
        
        # 分析最容易混淆的类别对
        print(f"\nMost Confused Class Pairs:")
        for i in range(self.n_classes):
            for j in range(self.n_classes):
                if i != j and confusion_mat[i, j] > 0:
                    confusion_rate = confusion_mat[i, j] / confusion_mat[i].sum()
                    print(f"Class {i} -> Class {j}: {confusion_rate:.4f} ({confusion_mat[i, j]} samples)")
        
        return {
            'overall_accuracy': overall_accuracy,
            'class_accuracy': class_accuracy,
            'confusion_matrix': confusion_mat,
            'kernel_performance': self.kernel_performance
        }
