import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from abc import ABC, abstractmethod
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.base import BaseEstimator, RegressorMixin

from src.config import MODEL_CONFIG, TRAINING_CONFIG


class BaseModel(ABC, BaseEstimator, RegressorMixin):
    """
    模型基类
    定义所有模型的通用接口
    """
    
    def __init__(self, params: Optional[Dict] = None):
        self.params = params or {}
        self.model: Optional[Any] = None
        self.is_fitted = False
        self.feature_names_: Optional[List[str]] = None
        
    @abstractmethod
    def _build_model(self) -> Any:
        """
        构建具体的模型实例
        """
        pass
    
    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> 'BaseModel':
        """
        训练模型
        
        Args:
            X: 特征矩阵
            y: 目标变量
            **kwargs: 其他参数
        
        Returns:
            训练后的模型实例
        """
        if self.model is None:
            self.model = self._build_model()
        
        # 保存特征名称
        if hasattr(X, 'columns'):
            self.feature_names_ = list(X.columns)
        
        # 训练模型
        self.model.fit(X, y, **kwargs)
        self.is_fitted = True
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测
        
        Args:
            X: 特征矩阵
        
        Returns:
            预测结果数组
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        return self.model.predict(X)
    
    def fit_predict(self, X: pd.DataFrame, y: pd.Series, **kwargs) -> np.ndarray:
        """
        训练并预测
        """
        return self.fit(X, y, **kwargs).predict(X)
    
    def get_params(self, deep: bool = True) -> Dict:
        """
        获取模型参数
        """
        return self.params
    
    def set_params(self, **params) -> 'BaseModel':
        """
        设置模型参数
        """
        self.params.update(params)
        if self.model is not None:
            self.model.set_params(**params)
        return self
    
    def save(self, filepath: str) -> None:
        """
        保存模型到文件
        """
        if not self.is_fitted:
            warnings.warn("Saving unfitted model.")
        
        joblib.dump(self, filepath)
    
    @classmethod
    def load(cls, filepath: str) -> 'BaseModel':
        """
        从文件加载模型
        """
        return joblib.load(filepath)
    
    def get_feature_importance(self) -> Optional[pd.Series]:
        """
        获取特征重要性
        
        Returns:
            特征重要性Series，如果模型不支持则返回None
        """
        if not self.is_fitted:
            return None
        
        if hasattr(self.model, 'feature_importances_'):
            if self.feature_names_ is not None:
                return pd.Series(
                    self.model.feature_importances_,
                    index=self.feature_names_,
                    name='importance'
                ).sort_values(ascending=False)
            else:
                return pd.Series(self.model.feature_importances_, name='importance')
        
        elif hasattr(self.model, 'coef_'):
            if self.feature_names_ is not None:
                return pd.Series(
                    np.abs(self.model.coef_),
                    index=self.feature_names_,
                    name='importance'
                ).sort_values(ascending=False)
            else:
                return pd.Series(np.abs(self.model.coef_), name='importance')
        
        return None


class LinearRegressionModel(BaseModel):
    """
    线性回归模型
    支持普通最小二乘、岭回归、Lasso回归和弹性网
    """
    
    def __init__(self, params: Optional[Dict] = None, model_type: str = 'ols'):
        """
        初始化线性回归模型
        
        Args:
            params: 模型参数
            model_type: 模型类型，'ols'（普通最小二乘）、'ridge'（岭回归）、
                       'lasso'（Lasso回归）、'elasticnet'（弹性网）
        """
        super().__init__(params)
        self.model_type = model_type.lower()
        
    def _build_model(self) -> Any:
        """
        构建线性回归模型实例
        """
        params = self.params.copy()
        
        if self.model_type == 'ols':
            # 普通最小二乘线性回归
            return LinearRegression(**params)
        
        elif self.model_type == 'ridge':
            # 岭回归
            return Ridge(**params)
        
        elif self.model_type == 'lasso':
            # Lasso回归
            return Lasso(**params)
        
        elif self.model_type == 'elasticnet':
            # 弹性网
            return ElasticNet(**params)
        
        else:
            raise ValueError(f"Unknown linear model type: {self.model_type}")


class RandomForestModel(BaseModel):
    """
    随机森林回归模型
    基于sklearn的RandomForestRegressor
    """
    
    def __init__(self, params: Optional[Dict] = None):
        """
        初始化随机森林模型
        
        Args:
            params: 模型参数
        """
        super().__init__(params)
        
    def _build_model(self) -> RandomForestRegressor:
        """
        构建随机森林模型实例
        """
        return RandomForestRegressor(**self.params)


class MLPModel(BaseModel):
    """
    多层感知器（神经网络）回归模型
    基于sklearn的MLPRegressor
    """
    
    def __init__(self, params: Optional[Dict] = None):
        """
        初始化MLP模型
        
        Args:
            params: 模型参数
        """
        super().__init__(params)
        
    def _build_model(self) -> MLPRegressor:
        """
        构建MLP模型实例
        """
        return MLPRegressor(**self.params)


class ModelFactory:
    """
    模型工厂类
    根据模型类型创建对应的模型实例
    """
    
    @staticmethod
    def create_model(model_type: str, params: Optional[Dict] = None) -> BaseModel:
        """
        创建模型实例
        
        Args:
            model_type: 模型类型，'linear_regression'、'random_forest'、'mlp'
            params: 模型参数
        
        Returns:
            模型实例
        """
        model_type = model_type.lower()
        
        # 获取默认参数
        default_params = MODEL_CONFIG.get(model_type, {}).get('params', {})
        
        # 合并用户参数和默认参数
        if params is None:
            params = {}
        merged_params = {**default_params, **params}
        
        if model_type == 'linear_regression':
            return LinearRegressionModel(merged_params)
        
        elif model_type == 'random_forest':
            return RandomForestModel(merged_params)
        
        elif model_type == 'mlp':
            return MLPModel(merged_params)
        
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    @staticmethod
    def get_param_grid(model_type: str) -> Dict:
        """
        获取模型的超参数搜索网格
        
        Args:
            model_type: 模型类型
        
        Returns:
            超参数搜索网格字典
        """
        return MODEL_CONFIG.get(model_type, {}).get('param_grid', {})


class ModelEvaluator:
    """
    模型评估器
    提供多种回归评估指标
    """
    
    @staticmethod
    def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        计算多种评估指标
        
        Args:
            y_true: 真实值
            y_pred: 预测值
        
        Returns:
            包含所有评估指标的字典
        """
        metrics = {}
        
        # 平均绝对误差 (MAE)
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        
        # 均方误差 (MSE)
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        
        # 均方根误差 (RMSE)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        
        # R²分数
        metrics['r2'] = r2_score(y_true, y_pred)
        
        # 平均绝对百分比误差 (MAPE)
        # 注意：MAPE对零值敏感
        try:
            metrics['mape'] = mean_absolute_percentage_error(y_true, y_pred)
        except:
            # 如果出现除零错误，使用自定义计算
            mask = y_true != 0
            if np.sum(mask) > 0:
                metrics['mape'] = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
            else:
                metrics['mape'] = np.nan
        
        # 中位数绝对误差 (MedAE)
        metrics['medae'] = np.median(np.abs(y_true - y_pred))
        
        # 解释方差分数
        y_mean = np.mean(y_true)
        ss_tot = np.sum((y_true - y_mean) ** 2)
        ss_res = np.sum((y_true - y_pred) ** 2)
        metrics['explained_variance'] = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        return metrics
    
    @staticmethod
    def print_metrics(metrics: Dict[str, float], model_name: str = "") -> None:
        """
        打印评估指标
        
        Args:
            metrics: 评估指标字典
            model_name: 模型名称
        """
        if model_name:
            print(f"\n{'='*50}")
            print(f"Model: {model_name}")
            print(f"{'='*50}")
        
        print(f"MAE (Mean Absolute Error):          {metrics.get('mae', 0):.4f}")
        print(f"MSE (Mean Squared Error):           {metrics.get('mse', 0):.4f}")
        print(f"RMSE (Root Mean Squared Error):     {metrics.get('rmse', 0):.4f}")
        print(f"R² Score:                            {metrics.get('r2', 0):.4f}")
        print(f"MAPE (Mean Absolute % Error):        {metrics.get('mape', 0):.4f}%")
        print(f"MedAE (Median Absolute Error):       {metrics.get('medae', 0):.4f}")
        print(f"Explained Variance:                  {metrics.get('explained_variance', 0):.4f}")


class HyperparameterTuner:
    """
    超参数调优器
    支持网格搜索和随机搜索
    """
    
    def __init__(
        self,
        model: BaseModel,
        param_grid: Dict,
        cv: Any = 5,
        scoring: str = 'neg_mean_squared_error',
        method: str = 'grid_search',
        n_iter: int = 50,
        random_state: int = 42
    ):
        """
        初始化超参数调优器
        
        Args:
            model: 基础模型实例
            param_grid: 超参数搜索网格
            cv: 交叉验证策略
            scoring: 评分指标
            method: 调优方法，'grid_search'或'random_search'
            n_iter: 随机搜索的迭代次数
            random_state: 随机种子
        """
        self.model = model
        self.param_grid = param_grid
        self.cv = cv
        self.scoring = scoring
        self.method = method
        self.n_iter = n_iter
        self.random_state = random_state
        self.searcher: Optional[Any] = None
        self.best_model_: Optional[BaseModel] = None
        self.best_params_: Optional[Dict] = None
        self.best_score_: Optional[float] = None
        
    def tune(self, X: pd.DataFrame, y: pd.Series) -> 'HyperparameterTuner':
        """
        执行超参数调优
        
        Args:
            X: 特征矩阵
            y: 目标变量
        
        Returns:
            调优器实例
        """
        if self.method == 'grid_search':
            # 网格搜索
            self.searcher = GridSearchCV(
                estimator=self.model,
                param_grid=self.param_grid,
                cv=self.cv,
                scoring=self.scoring,
                n_jobs=-1,
                verbose=1
            )
        elif self.method == 'random_search':
            # 随机搜索
            self.searcher = RandomizedSearchCV(
                estimator=self.model,
                param_distributions=self.param_grid,
                n_iter=self.n_iter,
                cv=self.cv,
                scoring=self.scoring,
                n_jobs=-1,
                verbose=1,
                random_state=self.random_state
            )
        else:
            raise ValueError(f"Unknown tuning method: {self.method}")
        
        # 执行搜索
        self.searcher.fit(X, y)
        
        # 保存结果
        self.best_params_ = self.searcher.best_params_
        self.best_score_ = self.searcher.best_score_
        self.best_model_ = self.searcher.best_estimator_
        
        return self
    
    def get_best_model(self) -> BaseModel:
        """
        获取最优模型
        """
        if self.best_model_ is None:
            raise ValueError("No tuning performed. Call tune() first.")
        return self.best_model_
    
    def get_cv_results(self) -> pd.DataFrame:
        """
        获取交叉验证结果
        """
        if self.searcher is None:
            raise ValueError("No tuning performed. Call tune() first.")
        return pd.DataFrame(self.searcher.cv_results_)


class ModelTrainer:
    """
    模型训练器
    整合模型训练、评估和超参数调优
    """
    
    def __init__(
        self,
        model_type: str,
        model_params: Optional[Dict] = None,
        use_cross_validation: bool = True,
        cv_strategy: Optional[Any] = None,
        hyperparameter_tuning: bool = False,
        tuning_method: str = 'grid_search',
        random_state: int = 42
    ):
        """
        初始化模型训练器
        
        Args:
            model_type: 模型类型
            model_params: 模型参数
            use_cross_validation: 是否使用交叉验证
            cv_strategy: 交叉验证策略
            hyperparameter_tuning: 是否进行超参数调优
            tuning_method: 调优方法
            random_state: 随机种子
        """
        self.model_type = model_type
        self.model_params = model_params
        self.use_cross_validation = use_cross_validation
        self.cv_strategy = cv_strategy
        self.hyperparameter_tuning = hyperparameter_tuning
        self.tuning_method = tuning_method
        self.random_state = random_state
        
        self.model: Optional[BaseModel] = None
        self.tuner: Optional[HyperparameterTuner] = None
        self.train_metrics_: Optional[Dict] = None
        self.val_metrics_: Optional[Dict] = None
        self.cv_results_: Optional[pd.DataFrame] = None
        
    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None
    ) -> 'ModelTrainer':
        """
        训练模型
        
        Args:
            X_train: 训练集特征
            y_train: 训练集目标
            X_val: 验证集特征（可选）
            y_val: 验证集目标（可选）
        
        Returns:
            训练器实例
        """
        # 创建基础模型
        self.model = ModelFactory.create_model(self.model_type, self.model_params)
        
        if self.hyperparameter_tuning:
            # 超参数调优
            param_grid = ModelFactory.get_param_grid(self.model_type)
            
            if param_grid:
                self.tuner = HyperparameterTuner(
                    model=self.model,
                    param_grid=param_grid,
                    cv=self.cv_strategy or 5,
                    method=self.tuning_method,
                    random_state=self.random_state
                )
                
                self.tuner.tune(X_train, y_train)
                self.model = self.tuner.get_best_model()
                self.cv_results_ = self.tuner.get_cv_results()
                
                print(f"Best parameters: {self.tuner.best_params_}")
                print(f"Best CV score: {self.tuner.best_score_:.4f}")
        else:
            # 直接训练
            self.model.fit(X_train, y_train)
        
        # 计算训练集指标
        y_train_pred = self.model.predict(X_train)
        self.train_metrics_ = ModelEvaluator.calculate_metrics(y_train, y_train_pred)
        
        # 计算验证集指标（如果提供）
        if X_val is not None and y_val is not None:
            y_val_pred = self.model.predict(X_val)
            self.val_metrics_ = ModelEvaluator.calculate_metrics(y_val, y_val_pred)
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict(X)
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        评估模型
        """
        y_pred = self.predict(X)
        return ModelEvaluator.calculate_metrics(y, y_pred)
    
    def get_feature_importance(self) -> Optional[pd.Series]:
        """
        获取特征重要性
        """
        if self.model is None:
            return None
        return self.model.get_feature_importance()
    
    def save_model(self, filepath: str) -> None:
        """
        保存模型
        """
        if self.model is not None:
            self.model.save(filepath)
    
    @classmethod
    def load_model(cls, filepath: str) -> BaseModel:
        """
        加载模型
        """
        return BaseModel.load(filepath)


class ModelComparator:
    """
    模型比较器
    比较不同模型的性能
    """
    
    def __init__(self, model_types: List[str] = None):
        """
        初始化模型比较器
        
        Args:
            model_types: 要比较的模型类型列表
        """
        if model_types is None:
            model_types = ['linear_regression', 'random_forest', 'mlp']
        
        self.model_types = model_types
        self.trainers: Dict[str, ModelTrainer] = {}
        self.results: Dict[str, Dict] = {}
        
    def compare(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        cv_strategy: Optional[Any] = None,
        hyperparameter_tuning: bool = False,
        random_state: int = 42
    ) -> pd.DataFrame:
        """
        比较多个模型的性能
        
        Args:
            X_train: 训练集特征
            y_train: 训练集目标
            X_test: 测试集特征
            y_test: 测试集目标
            cv_strategy: 交叉验证策略
            hyperparameter_tuning: 是否进行超参数调优
            random_state: 随机种子
        
        Returns:
            包含所有模型性能指标的DataFrame
        """
        all_metrics = []
        
        for model_type in self.model_types:
            print(f"\n{'='*60}")
            print(f"Training and evaluating: {model_type}")
            print(f"{'='*60}")
            
            # 创建训练器
            trainer = ModelTrainer(
                model_type=model_type,
                use_cross_validation=cv_strategy is not None,
                cv_strategy=cv_strategy,
                hyperparameter_tuning=hyperparameter_tuning,
                random_state=random_state
            )
            
            # 训练模型
            trainer.train(X_train, y_train)
            
            # 在测试集上评估
            test_metrics = trainer.evaluate(X_test, y_test)
            
            # 保存结果
            self.trainers[model_type] = trainer
            self.results[model_type] = {
                'train_metrics': trainer.train_metrics_,
                'val_metrics': trainer.val_metrics_,
                'test_metrics': test_metrics,
                'feature_importance': trainer.get_feature_importance()
            }
            
            # 打印结果
            print(f"\nTraining Metrics:")
            ModelEvaluator.print_metrics(trainer.train_metrics_)
            
            print(f"\nTest Metrics:")
            ModelEvaluator.print_metrics(test_metrics)
            
            # 收集指标用于比较
            metrics_row = {'model': model_type}
            for metric_name, value in test_metrics.items():
                metrics_row[f'test_{metric_name}'] = value
            for metric_name, value in trainer.train_metrics_.items():
                metrics_row[f'train_{metric_name}'] = value
            
            all_metrics.append(metrics_row)
        
        # 创建比较DataFrame
        comparison_df = pd.DataFrame(all_metrics)
        
        # 按R²分数排序
        if 'test_r2' in comparison_df.columns:
            comparison_df = comparison_df.sort_values('test_r2', ascending=False).reset_index(drop=True)
        
        return comparison_df
    
    def get_best_model(self, metric: str = 'test_r2', higher_is_better: bool = True) -> Tuple[str, ModelTrainer]:
        """
        获取最佳模型
        
        Args:
            metric: 用于比较的指标
            higher_is_better: 指标值越高越好
        
        Returns:
            (最佳模型类型, 最佳模型训练器)
        """
        if not self.results:
            raise ValueError("No models compared yet. Call compare() first.")
        
        best_score = None
        best_model_type = None
        
        for model_type, result in self.results.items():
            test_metrics = result.get('test_metrics', {})
            score = test_metrics.get(metric.split('_', 1)[-1] if '_' in metric else metric)
            
            if score is None:
                continue
            
            if best_score is None:
                best_score = score
                best_model_type = model_type
            else:
                if higher_is_better:
                    if score > best_score:
                        best_score = score
                        best_model_type = model_type
                else:
                    if score < best_score:
                        best_score = score
                        best_model_type = model_type
        
        if best_model_type is None:
            raise ValueError(f"Could not find metric '{metric}' in results.")
        
        return best_model_type, self.trainers[best_model_type]
