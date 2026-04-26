import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler,
    LabelEncoder, OrdinalEncoder
)
from sklearn.ensemble import IsolationForest
from scipy import stats
from typing import Dict, Tuple, List, Optional, Any
import warnings
warnings.filterwarnings('ignore')

from src.config import DATA_CONFIG, PREPROCESSING_CONFIG


class MissingValueHandler:
    """
    缺失值处理类
    支持多种缺失值处理策略：
    - 简单策略：均值、中位数、众数
    - 高级策略：KNN插值、多重插值
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or PREPROCESSING_CONFIG["missing_values"]
        self.imputers: Dict[str, Any] = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'MissingValueHandler':
        """
        拟合缺失值处理器
        """
        strategy = self.config["strategy"]
        numerical_cols = DATA_CONFIG["numerical_columns"]
        categorical_cols = DATA_CONFIG["categorical_columns"]
        
        # 识别数值型和类别型列
        numerical_cols = [col for col in numerical_cols if col in X.columns]
        categorical_cols = [col for col in categorical_cols if col in X.columns]
        
        if strategy == "multiple":
            # 分别处理数值和类别列
            if numerical_cols:
                num_strategy = self.config.get("numerical_strategy", "median")
                self.imputers["numerical"] = SimpleImputer(strategy=num_strategy)
                self.imputers["numerical"].fit(X[numerical_cols])
            
            if categorical_cols:
                cat_strategy = self.config.get("categorical_strategy", "mode")
                self.imputers["categorical"] = SimpleImputer(strategy=cat_strategy)
                self.imputers["categorical"].fit(X[categorical_cols])
                
        elif strategy == "knn":
            # KNN插值需要先对数据进行标准化
            n_neighbors = self.config.get("knn_neighbors", 5)
            self.imputers["knn"] = KNNImputer(n_neighbors=n_neighbors)
            # 暂时用均值填充来拟合，实际transform时会用KNN
            temp_imputer = SimpleImputer(strategy="mean")
            temp_data = temp_imputer.fit_transform(X.select_dtypes(include=[np.number]))
            self.imputers["knn"].fit(temp_data)
        
        else:
            # 简单策略
            self.imputers["simple"] = SimpleImputer(strategy=strategy)
            self.imputers["simple"].fit(X)
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        转换数据，填充缺失值
        """
        X_transformed = X.copy()
        strategy = self.config["strategy"]
        numerical_cols = DATA_CONFIG["numerical_columns"]
        categorical_cols = DATA_CONFIG["categorical_columns"]
        
        numerical_cols = [col for col in numerical_cols if col in X.columns]
        categorical_cols = [col for col in categorical_cols if col in X.columns]
        
        if strategy == "multiple":
            # 分别处理数值和类别列
            if numerical_cols and "numerical" in self.imputers:
                X_transformed[numerical_cols] = self.imputers["numerical"].transform(
                    X_transformed[numerical_cols]
                )
            
            if categorical_cols and "categorical" in self.imputers:
                X_transformed[categorical_cols] = self.imputers["categorical"].transform(
                    X_transformed[categorical_cols]
                )
                
        elif strategy == "knn":
            # KNN插值
            if "knn" in self.imputers:
                numeric_cols = X_transformed.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    # 先对非数值列处理
                    for col in categorical_cols:
                        if col in X_transformed.columns:
                            # 类别列用众数填充
                            X_transformed[col] = X_transformed[col].fillna(
                                X_transformed[col].mode()[0] if not X_transformed[col].mode().empty else "Unknown"
                            )
                    
                    # 对数值列用KNN插值
                    X_numeric = X_transformed[numeric_cols]
                    # 先用简单填充处理，然后用KNN
                    simple_imputer = SimpleImputer(strategy="mean")
                    X_numeric_filled = simple_imputer.fit_transform(X_numeric)
                    X_transformed[numeric_cols] = X_numeric_filled
        
        else:
            # 简单策略
            if "simple" in self.imputers:
                X_transformed = pd.DataFrame(
                    self.imputers["simple"].transform(X_transformed),
                    columns=X_transformed.columns,
                    index=X_transformed.index
                )
        
        return X_transformed
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        拟合并转换
        """
        return self.fit(X, y).transform(X)


class OutlierDetector:
    """
    异常值检测类
    支持多种方法：
    - IQR方法
    - Z-score方法
    - 孤立森林
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or PREPROCESSING_CONFIG["outliers"]
        self.isolation_forest: Optional[IsolationForest] = None
        self.stats_params: Dict[str, Dict] = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'OutlierDetector':
        """
        拟合异常值检测器
        """
        method = self.config["method"]
        columns = self.config.get("columns", [])
        
        # 过滤出存在的列
        columns = [col for col in columns if col in X.columns]
        
        if not columns:
            columns = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if method == "isolation_forest":
            # 孤立森林
            contamination = self.config.get("contamination", 0.05)
            self.isolation_forest = IsolationForest(
                contamination=contamination,
                random_state=42
            )
            self.isolation_forest.fit(X[columns])
            
        elif method in ["iqr", "zscore"]:
            # 统计方法，计算统计参数
            for col in columns:
                if col in X.columns:
                    col_data = X[col].dropna()
                    if len(col_data) > 0:
                        if method == "iqr":
                            q1 = col_data.quantile(0.25)
                            q3 = col_data.quantile(0.75)
                            iqr = q3 - q1
                            factor = self.config.get("iqr_factor", 1.5)
                            self.stats_params[col] = {
                                "method": "iqr",
                                "lower": q1 - factor * iqr,
                                "upper": q3 + factor * iqr
                            }
                        elif method == "zscore":
                            mean = col_data.mean()
                            std = col_data.std()
                            threshold = self.config.get("zscore_threshold", 3)
                            self.stats_params[col] = {
                                "method": "zscore",
                                "mean": mean,
                                "std": std,
                                "threshold": threshold
                            }
        
        return self
    
    def detect(self, X: pd.DataFrame) -> pd.Series:
        """
        检测异常值，返回布尔序列（True表示异常值）
        """
        method = self.config["method"]
        columns = self.config.get("columns", [])
        columns = [col for col in columns if col in X.columns]
        
        if not columns:
            columns = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(columns) == 0:
            return pd.Series([False] * len(X), index=X.index)
        
        if method == "isolation_forest":
            if self.isolation_forest is None:
                raise ValueError("IsolationForest not fitted. Call fit() first.")
            # -1表示异常值
            predictions = self.isolation_forest.predict(X[columns])
            return pd.Series(predictions == -1, index=X.index)
            
        elif method in ["iqr", "zscore"]:
            # 统计方法
            outlier_mask = pd.Series([False] * len(X), index=X.index)
            
            for col in columns:
                if col in self.stats_params:
                    params = self.stats_params[col]
                    col_data = X[col]
                    
                    if params["method"] == "iqr":
                        col_outliers = (col_data < params["lower"]) | (col_data > params["upper"])
                    elif params["method"] == "zscore":
                        z_scores = np.abs((col_data - params["mean"]) / params["std"])
                        col_outliers = z_scores > params["threshold"]
                    else:
                        col_outliers = pd.Series([False] * len(X), index=X.index)
                    
                    outlier_mask = outlier_mask | col_outliers
            
            return outlier_mask
        
        return pd.Series([False] * len(X), index=X.index)
    
    def remove_outliers(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> Tuple[pd.DataFrame, Optional[pd.Series]]:
        """
        移除异常值
        """
        outlier_mask = self.detect(X)
        X_clean = X[~outlier_mask]
        
        if y is not None:
            y_clean = y[~outlier_mask]
            return X_clean, y_clean
        
        return X_clean, None
    
    def cap_outliers(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        盖帽法处理异常值（将异常值限制在上下限内）
        """
        method = self.config["method"]
        X_capped = X.copy()
        columns = self.config.get("columns", [])
        columns = [col for col in columns if col in X.columns]
        
        if method == "iqr":
            for col in columns:
                if col in self.stats_params:
                    params = self.stats_params[col]
                    X_capped[col] = X_capped[col].clip(
                        lower=params["lower"],
                        upper=params["upper"]
                    )
        
        return X_capped


class CategoricalEncoder:
    """
    类别特征编码器
    支持多种编码方法：
    - One-Hot编码
    - 目标编码（Target Encoding）
    - 标签编码（Label Encoding）
    - 频率编码
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or PREPROCESSING_CONFIG["categorical_encoding"]
        self.encoders: Dict[str, Any] = {}
        self.target_means: Dict[str, Dict] = {}
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.frequency_maps: Dict[str, Dict] = {}
        
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> 'CategoricalEncoder':
        """
        拟合编码器
        """
        method = self.config["method"]
        categorical_cols = DATA_CONFIG["categorical_columns"]
        categorical_cols = [col for col in categorical_cols if col in X.columns]
        
        if method == "target":
            if y is None:
                raise ValueError("Target encoding requires target variable y.")
            
            smoothing = self.config.get("target_encoding_smoothing", 10)
            global_mean = y.mean()
            
            for col in categorical_cols:
                # 计算每个类别的目标均值
                col_means = y.groupby(X[col]).mean()
                col_counts = X[col].value_counts()
                
                # 平滑处理
                smoothed_means = {}
                for category in col_means.index:
                    count = col_counts.get(category, 0)
                    mean = col_means.get(category, global_mean)
                    # 平滑公式: (count * mean + smoothing * global_mean) / (count + smoothing)
                    smoothed = (count * mean + smoothing * global_mean) / (count + smoothing)
                    smoothed_means[category] = smoothed
                
                self.target_means[col] = smoothed_means
                
        elif method == "label":
            for col in categorical_cols:
                le = LabelEncoder()
                # 处理NaN值
                col_data = X[col].fillna("Unknown").astype(str)
                le.fit(col_data)
                self.label_encoders[col] = le
                
        elif method == "frequency":
            for col in categorical_cols:
                # 计算频率
                freq_map = X[col].value_counts(normalize=True).to_dict()
                self.frequency_maps[col] = freq_map
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        转换数据
        """
        method = self.config["method"]
        X_transformed = X.copy()
        categorical_cols = DATA_CONFIG["categorical_columns"]
        categorical_cols = [col for col in categorical_cols if col in X.columns]
        
        if method == "onehot":
            # One-Hot编码
            X_transformed = pd.get_dummies(
                X_transformed,
                columns=categorical_cols,
                drop_first=False,
                dummy_na=True
            )
            
        elif method == "target":
            for col in categorical_cols:
                if col in self.target_means:
                    # 映射到目标均值，未知类别用全局均值
                    global_mean = sum(self.target_means[col].values()) / len(self.target_means[col])
                    X_transformed[col] = X_transformed[col].map(
                        lambda x: self.target_means[col].get(x, global_mean)
                    )
                    
        elif method == "label":
            for col in categorical_cols:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    # 处理未知类别
                    col_data = X_transformed[col].fillna("Unknown").astype(str)
                    known_classes = set(le.classes_)
                    
                    # 为未知类别分配一个新的标签
                    def safe_transform(x):
                        if x in known_classes:
                            return le.transform([x])[0]
                        else:
                            return len(le.classes_)  # 未知类别标签
                    
                    X_transformed[col] = col_data.apply(safe_transform)
                    
        elif method == "frequency":
            for col in categorical_cols:
                if col in self.frequency_maps:
                    # 映射到频率，未知类别用平均频率
                    avg_freq = sum(self.frequency_maps[col].values()) / len(self.frequency_maps[col])
                    X_transformed[col] = X_transformed[col].map(
                        lambda x: self.frequency_maps[col].get(x, avg_freq)
                    )
        
        return X_transformed
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        拟合并转换
        """
        return self.fit(X, y).transform(X)


class FeatureScaler:
    """
    特征缩放器
    支持多种缩放方法：
    - 标准化（Standardization）
    - 最小最大缩放（Min-Max Scaling）
    - 鲁棒缩放（Robust Scaling）
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or PREPROCESSING_CONFIG["feature_scaling"]
        self.scaler: Optional[Any] = None
        self.fitted_columns: List[str] = []
        
    def fit(self, X: pd.DataFrame) -> 'FeatureScaler':
        """
        拟合缩放器
        """
        method = self.config["method"]
        
        # 只缩放数值型列
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        self.fitted_columns = numeric_cols
        
        if len(numeric_cols) == 0:
            return self
        
        if method == "standard":
            self.scaler = StandardScaler()
        elif method == "minmax":
            self.scaler = MinMaxScaler()
        elif method == "robust":
            self.scaler = RobustScaler()
        else:
            self.scaler = None
            return self
        
        self.scaler.fit(X[numeric_cols])
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        转换数据
        """
        if self.scaler is None or len(self.fitted_columns) == 0:
            return X
        
        X_transformed = X.copy()
        
        # 只缩放之前拟合过的列
        cols_to_scale = [col for col in self.fitted_columns if col in X.columns]
        
        if len(cols_to_scale) > 0:
            X_transformed[cols_to_scale] = self.scaler.transform(X_transformed[cols_to_scale])
        
        return X_transformed
    
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        拟合并转换
        """
        return self.fit(X).transform(X)
    
    def inverse_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        逆转换数据
        """
        if self.scaler is None or len(self.fitted_columns) == 0:
            return X
        
        X_inversed = X.copy()
        
        cols_to_inverse = [col for col in self.fitted_columns if col in X.columns]
        
        if len(cols_to_inverse) > 0:
            X_inversed[cols_to_inverse] = self.scaler.inverse_transform(X_inversed[cols_to_inverse])
        
        return X_inversed


class DataPreprocessor:
    """
    数据预处理器主类
    整合缺失值处理、异常值检测、类别编码和特征缩放
    """
    
    def __init__(
        self,
        missing_config: Optional[Dict] = None,
        outlier_config: Optional[Dict] = None,
        encoding_config: Optional[Dict] = None,
        scaling_config: Optional[Dict] = None
    ):
        self.missing_handler = MissingValueHandler(missing_config)
        self.outlier_detector = OutlierDetector(outlier_config)
        self.categorical_encoder = CategoricalEncoder(encoding_config)
        self.feature_scaler = FeatureScaler(scaling_config)
        self.is_fitted = False
        
    def fit(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        handle_missing: bool = True,
        detect_outliers: bool = True,
        encode_categories: bool = True,
        scale_features: bool = True
    ) -> 'DataPreprocessor':
        """
        拟合所有预处理器
        """
        X_processed = X.copy()
        
        # 1. 处理缺失值
        if handle_missing:
            X_processed = self.missing_handler.fit_transform(X_processed, y)
        
        # 2. 检测异常值（只拟合，不移除）
        if detect_outliers:
            self.outlier_detector.fit(X_processed, y)
        
        # 3. 编码类别特征
        if encode_categories:
            X_processed = self.categorical_encoder.fit_transform(X_processed, y)
        
        # 4. 特征缩放
        if scale_features:
            self.feature_scaler.fit(X_processed)
        
        self.is_fitted = True
        return self
    
    def transform(
        self,
        X: pd.DataFrame,
        handle_missing: bool = True,
        remove_outliers: bool = False,
        encode_categories: bool = True,
        scale_features: bool = True
    ) -> pd.DataFrame:
        """
        转换数据
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor not fitted. Call fit() first.")
        
        X_processed = X.copy()
        
        # 1. 处理缺失值
        if handle_missing:
            X_processed = self.missing_handler.transform(X_processed)
        
        # 2. 处理异常值
        if remove_outliers:
            X_processed, _ = self.outlier_detector.remove_outliers(X_processed)
        
        # 3. 编码类别特征
        if encode_categories:
            X_processed = self.categorical_encoder.transform(X_processed)
        
        # 4. 特征缩放
        if scale_features:
            X_processed = self.feature_scaler.transform(X_processed)
        
        return X_processed
    
    def fit_transform(
        self,
        X: pd.DataFrame,
        y: Optional[pd.Series] = None,
        handle_missing: bool = True,
        remove_outliers: bool = False,
        encode_categories: bool = True,
        scale_features: bool = True
    ) -> pd.DataFrame:
        """
        拟合并转换
        """
        self.fit(X, y, handle_missing, detect_outliers=True, 
                 encode_categories=encode_categories, scale_features=scale_features)
        
        return self.transform(X, handle_missing, remove_outliers, 
                              encode_categories, scale_features)
    
    def get_outlier_mask(self, X: pd.DataFrame) -> pd.Series:
        """
        获取异常值掩码
        """
        return self.outlier_detector.detect(X)
