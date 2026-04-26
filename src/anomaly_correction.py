import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.neighbors import NearestNeighbors, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from scipy import stats

from src.spatial_features import DistanceCalculator, POIManager, SpatialFeatureEngineer


class AnomalyType(Enum):
    """
    异常类型枚举
    """
    AREA_ERROR = "area_error"  # 面积记录错误
    SPECIAL_TRANSACTION = "special_transaction"  # 特殊交易
    DATA_ENTRY_ERROR = "data_entry_error"  # 数据录入错误
    OUTLIER = "outlier"  # 普通异常值
    UNKNOWN = "unknown"  # 未知原因


class CorrectionAction(Enum):
    """
    修正行动枚举
    """
    KEEP = "keep"  # 保持原样
    CORRECT_BY_SIMILAR = "correct_by_similar"  # 基于相似房源修正
    CORRECT_BY_REGION = "correct_by_region"  # 基于区域均值修正
    CORRECT_AREA = "correct_area"  # 修正面积
    FLAG_AS_SUSPICIOUS = "flag_as_suspicious"  # 标记为可疑
    REMOVE = "remove"  # 建议删除


@dataclass
class AnomalyReport:
    """
    异常检测报告类
    """
    index: int  # 样本索引
    is_anomaly: bool  # 是否为异常
    anomaly_type: AnomalyType  # 异常类型
    anomaly_score: float  # 异常分数
    expected_rent: float  # 预期租金
    actual_rent: float  # 实际租金
    rent_deviation: float  # 租金偏差（实际-预期）
    rent_deviation_pct: float  # 租金偏差百分比
    area_deviation: Optional[float] = None  # 面积偏差
    area_deviation_pct: Optional[float] = None  # 面积偏差百分比
    suggested_action: CorrectionAction = CorrectionAction.KEEP  # 建议行动
    corrected_rent: Optional[float] = None  # 修正后的租金
    corrected_area: Optional[float] = None  # 修正后的面积
    similar_samples: List[int] = field(default_factory=list)  # 相似样本索引
    reasoning: str = ""  # 异常原因说明


class PremiumLocationIdentifier:
    """
    优质地段识别器
    识别学区房、地铁口等优质地段的房源
    """
    
    def __init__(
        self,
        poi_manager: Optional[POIManager] = None,
        distance_thresholds: Optional[Dict[str, float]] = None,
        distance_unit: str = 'km'
    ):
        """
        初始化优质地段识别器
        
        Args:
            poi_manager: POI管理器实例
            distance_thresholds: 各类POI的距离阈值（公里）
            distance_unit: 距离单位
        """
        self.poi_manager = poi_manager
        self.distance_unit = distance_unit
        
        # 默认距离阈值（公里）
        self.distance_thresholds = distance_thresholds or {
            'school': 1.0,  # 1公里内视为学区房
            'subway': 0.5,   # 500米内视为地铁口
            'hospital': 2.0, # 2公里内
            'mall': 1.5,     # 1.5公里内
            'park': 1.0,     # 1公里内
        }
        
        self._distance_calc = DistanceCalculator()
        self._feature_engineer: Optional[SpatialFeatureEngineer] = None
        
        if poi_manager:
            self._feature_engineer = SpatialFeatureEngineer(
                poi_manager=poi_manager,
                distance_method='haversine',
                distance_unit=distance_unit
            )
    
    def set_poi_manager(self, poi_manager: POIManager) -> 'PremiumLocationIdentifier':
        """
        设置POI管理器
        """
        self.poi_manager = poi_manager
        self._feature_engineer = SpatialFeatureEngineer(
            poi_manager=poi_manager,
            distance_method='haversine',
            distance_unit=self.distance_unit
        )
        return self
    
    def identify_premium_locations(
        self,
        df: pd.DataFrame,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        poi_types: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        识别优质地段房源
        
        Args:
            df: 包含经纬度的DataFrame
            lat_col: 纬度列名
            lon_col: 经度列名
            poi_types: 要检查的POI类型列表
        
        Returns:
            添加了优质地段标记的DataFrame
        """
        if self._feature_engineer is None:
            warnings.warn("POIManager not set. Cannot identify premium locations.")
            return df.copy()
        
        if poi_types is None:
            poi_types = list(self.distance_thresholds.keys())
        
        df_result = df.copy()
        
        # 计算到各类POI的最近距离
        for poi_type in poi_types:
            if poi_type not in self.distance_thresholds:
                continue
            
            threshold = self.distance_thresholds[poi_type]
            
            # 计算每个样本到最近POI的距离
            distances = []
            for _, row in df_result.iterrows():
                dist = self._feature_engineer.calculate_nearest_poi_distance(
                    row[lat_col], row[lon_col], poi_type
                )
                distances.append(dist)
            
            # 添加距离列
            dist_col = f'distance_to_{poi_type}'
            df_result[dist_col] = distances
            
            # 添加优质地段标记
            premium_col = f'is_{poi_type}_premium'
            df_result[premium_col] = (df_result[dist_col] <= threshold).astype(int)
        
        # 综合优质地段标记（满足任意一种即视为优质地段）
        premium_cols = [col for col in df_result.columns if col.startswith('is_') and col.endswith('_premium')]
        if premium_cols:
            df_result['is_premium_location'] = (df_result[premium_cols].sum(axis=1) > 0).astype(int)
        
        return df_result
    
    def get_premium_samples(
        self,
        df: pd.DataFrame,
        poi_type: Optional[str] = None
    ) -> pd.DataFrame:
        """
        获取优质地段样本
        
        Args:
            df: 包含优质地段标记的DataFrame
            poi_type: 特定POI类型，如果为None则返回所有优质地段
        
        Returns:
            优质地段样本的DataFrame
        """
        if poi_type:
            col = f'is_{poi_type}_premium'
            if col in df.columns:
                return df[df[col] == 1].copy()
            else:
                warnings.warn(f"Column {col} not found. Run identify_premium_locations first.")
                return pd.DataFrame()
        else:
            if 'is_premium_location' in df.columns:
                return df[df['is_premium_location'] == 1].copy()
            else:
                warnings.warn("Column is_premium_location not found. Run identify_premium_locations first.")
                return pd.DataFrame()


class PriceDeviationAnalyzer:
    """
    价格偏差分析器
    分析实际价格与预期价格的偏差，检测异常低价
    """
    
    def __init__(
        self,
        model_type: str = 'random_forest',
        random_state: int = 42
    ):
        """
        初始化价格偏差分析器
        
        Args:
            model_type: 用于预测预期价格的模型类型
            random_state: 随机种子
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model: Optional[Any] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_cols: Optional[List[str]] = None
        
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_cols: Optional[List[str]] = None
    ) -> 'PriceDeviationAnalyzer':
        """
        拟合价格预测模型
        
        Args:
            X: 特征矩阵
            y: 目标变量（租金）
            feature_cols: 用于预测的特征列名列表
        
        Returns:
            自身实例
        """
        # 确定特征列
        if feature_cols is None:
            # 使用所有数值型列
            feature_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        self.feature_cols = feature_cols
        
        # 准备数据
        X_train = X[feature_cols].copy()
        
        # 填充缺失值
        X_train = X_train.fillna(X_train.median())
        
        # 标准化
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X_train)
        
        # 选择模型
        if self.model_type == 'random_forest':
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_leaf=5,
                random_state=self.random_state
            )
        elif self.model_type == 'ridge':
            self.model = Ridge(alpha=1.0, random_state=self.random_state)
        elif self.model_type == 'knn':
            self.model = KNeighborsRegressor(n_neighbors=10)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        # 训练模型
        self.model.fit(X_scaled, y)
        
        return self
    
    def predict_expected_price(self, X: pd.DataFrame) -> np.ndarray:
        """
        预测预期价格
        
        Args:
            X: 特征矩阵
        
        Returns:
            预期价格数组
        """
        if self.model is None or self.scaler is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # 准备数据
        X_test = X[self.feature_cols].copy()
        X_test = X_test.fillna(X_test.median())
        
        # 标准化
        X_scaled = self.scaler.transform(X_test)
        
        # 预测
        return self.model.predict(X_scaled)
    
    def calculate_deviation(
        self,
        X: pd.DataFrame,
        actual_rent: pd.Series
    ) -> pd.DataFrame:
        """
        计算价格偏差
        
        Args:
            X: 特征矩阵
            actual_rent: 实际租金
        
        Returns:
            包含偏差信息的DataFrame
        """
        expected_rent = self.predict_expected_price(X)
        
        deviation_df = pd.DataFrame({
            'actual_rent': actual_rent,
            'expected_rent': expected_rent,
            'rent_deviation': actual_rent - expected_rent,
            'rent_deviation_pct': ((actual_rent - expected_rent) / expected_rent) * 100
        }, index=X.index)
        
        # 计算残差的Z-score
        residuals = deviation_df['rent_deviation'].values
        z_scores = np.abs(stats.zscore(residuals, nan_policy='omit'))
        deviation_df['deviation_zscore'] = z_scores
        
        return deviation_df


class AreaAnomalyDetector:
    """
    面积异常检测器
    检测面积记录错误（如面积过大或过小导致的价格异常）
    """
    
    def __init__(
        self,
        iqr_factor: float = 1.5,
        zscore_threshold: float = 3.0
    ):
        """
        初始化面积异常检测器
        
        Args:
            iqr_factor: IQR方法的因子
            zscore_threshold: Z-score阈值
        """
        self.iqr_factor = iqr_factor
        self.zscore_threshold = zscore_threshold
        self.area_stats: Dict[str, Dict] = {}
        
    def fit(
        self,
        df: pd.DataFrame,
        area_col: str = 'area',
        group_cols: Optional[List[str]] = None
    ) -> 'AreaAnomalyDetector':
        """
        拟合面积统计信息
        
        Args:
            df: 数据DataFrame
            area_col: 面积列名
            group_cols: 分组列名列表（用于分组统计，如按区域、房间数分组）
        
        Returns:
            自身实例
        """
        # 全局统计
        area_data = df[area_col].dropna()
        
        if len(area_data) > 0:
            q1 = area_data.quantile(0.25)
            q3 = area_data.quantile(0.75)
            iqr = q3 - q1
            
            self.area_stats['global'] = {
                'mean': area_data.mean(),
                'median': area_data.median(),
                'std': area_data.std(),
                'q1': q1,
                'q3': q3,
                'iqr': iqr,
                'lower_bound': q1 - self.iqr_factor * iqr,
                'upper_bound': q3 + self.iqr_factor * iqr,
                'min': area_data.min(),
                'max': area_data.max()
            }
        
        # 分组统计
        if group_cols:
            for group_col in group_cols:
                if group_col not in df.columns:
                    continue
                
                groups = df[group_col].dropna().unique()
                
                for group in groups:
                    group_data = df[df[group_col] == group][area_col].dropna()
                    
                    if len(group_data) > 5:  # 至少5个样本才统计
                        q1 = group_data.quantile(0.25)
                        q3 = group_data.quantile(0.75)
                        iqr = q3 - q1
                        
                        key = f'{group_col}_{group}'
                        self.area_stats[key] = {
                            'mean': group_data.mean(),
                            'median': group_data.median(),
                            'std': group_data.std(),
                            'q1': q1,
                            'q3': q3,
                            'iqr': iqr,
                            'lower_bound': q1 - self.iqr_factor * iqr,
                            'upper_bound': q3 + self.iqr_factor * iqr,
                            'group_col': group_col,
                            'group_value': group
                        }
        
        return self
    
    def detect_area_anomaly(
        self,
        area_value: float,
        group_key: Optional[str] = None
    ) -> Tuple[bool, float, float, str]:
        """
        检测单个面积值是否异常
        
        Args:
            area_value: 面积值
            group_key: 分组键（如 'district_朝阳区'）
        
        Returns:
            (是否异常, 面积偏差, 偏差百分比, 检测方法)
        """
        if pd.isna(area_value):
            return False, 0.0, 0.0, 'missing'
        
        # 优先使用分组统计
        stats = None
        if group_key and group_key in self.area_stats:
            stats = self.area_stats[group_key]
        elif 'global' in self.area_stats:
            stats = self.area_stats['global']
        
        if stats is None:
            return False, 0.0, 0.0, 'no_stats'
        
        # 计算偏差
        median = stats['median']
        mean = stats['mean']
        
        deviation = area_value - median
        deviation_pct = (deviation / median) * 100 if median != 0 else 0
        
        # IQR方法检测
        lower_bound = stats['lower_bound']
        upper_bound = stats['upper_bound']
        
        is_outlier_iqr = area_value < lower_bound or area_value > upper_bound
        
        # Z-score方法检测
        std = stats['std']
        if std > 0:
            z_score = abs(area_value - mean) / std
            is_outlier_zscore = z_score > self.zscore_threshold
        else:
            is_outlier_zscore = False
        
        is_anomaly = is_outlier_iqr or is_outlier_zscore
        
        # 确定检测方法
        method = []
        if is_outlier_iqr:
            method.append('IQR')
        if is_outlier_zscore:
            method.append('Z-score')
        
        return is_anomaly, deviation, deviation_pct, '+'.join(method) if method else 'normal'


class SimilarHouseFinder:
    """
    相似房源查找器
    用于基于相似房源修正异常价格
    """
    
    def __init__(
        self,
        n_neighbors: int = 10,
        distance_metric: str = 'euclidean'
    ):
        """
        初始化相似房源查找器
        
        Args:
            n_neighbors: 邻居数量
            distance_metric: 距离度量
        """
        self.n_neighbors = n_neighbors
        self.distance_metric = distance_metric
        self.nn_model: Optional[NearestNeighbors] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_cols: Optional[List[str]] = None
        self.training_data: Optional[pd.DataFrame] = None
        self.training_rent: Optional[pd.Series] = None
        
    def fit(
        self,
        df: pd.DataFrame,
        rent_col: str = 'rent_price',
        feature_cols: Optional[List[str]] = None,
        weight_col: Optional[str] = None
    ) -> 'SimilarHouseFinder':
        """
        拟合相似房源查找器
        
        Args:
            df: 数据DataFrame
            rent_col: 租金列名
            feature_cols: 用于查找相似房源的特征列
            weight_col: 权重列（可选，用于加权平均）
        
        Returns:
            自身实例
        """
        # 确定特征列
        if feature_cols is None:
            # 默认使用这些特征
            default_features = ['area', 'rooms', 'bathrooms', 'floor', 'total_floors', 
                               'latitude', 'longitude', 'building_age']
            feature_cols = [col for col in default_features if col in df.columns]
        
        self.feature_cols = feature_cols
        self.training_data = df.copy()
        self.training_rent = df[rent_col].copy()
        
        # 准备特征矩阵
        X = df[feature_cols].copy()
        
        # 填充缺失值
        X = X.fillna(X.median())
        
        # 标准化
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # 构建KNN模型
        self.nn_model = NearestNeighbors(
            n_neighbors=min(self.n_neighbors + 1, len(X)),  # +1是为了排除自己
            metric=self.distance_metric
        )
        self.nn_model.fit(X_scaled)
        
        return self
    
    def find_similar(
        self,
        sample: pd.Series,
        exclude_self: bool = True
    ) -> Tuple[List[int], np.ndarray, np.ndarray]:
        """
        查找相似房源
        
        Args:
            sample: 单个样本的Series
            exclude_self: 是否排除自己（如果在训练集中）
        
        Returns:
            (相似样本索引列表, 距离数组, 租金数组)
        """
        if self.nn_model is None or self.scaler is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # 准备样本特征
        X_sample = sample[self.feature_cols].copy()
        X_sample = X_sample.fillna(self.training_data[self.feature_cols].median())
        
        # 标准化
        X_scaled = self.scaler.transform(X_sample.values.reshape(1, -1))
        
        # 查找邻居
        distances, indices = self.nn_model.kneighbors(X_scaled)
        
        distances = distances[0]
        indices = indices[0]
        
        # 排除自己（如果需要）
        if exclude_self:
            # 找到距离为0的（可能是自己）
            zero_dist_mask = distances < 1e-6
            if np.any(zero_dist_mask):
                distances = distances[~zero_dist_mask]
                indices = indices[~zero_dist_mask]
        
        # 限制邻居数量
        n_use = min(self.n_neighbors, len(indices))
        indices = indices[:n_use]
        distances = distances[:n_use]
        
        # 获取租金
        similar_rents = self.training_rent.iloc[indices].values
        
        return list(indices), distances, similar_rents
    
    def predict_by_similar(
        self,
        sample: pd.Series,
        method: str = 'weighted_distance',
        exclude_self: bool = True
    ) -> Tuple[float, List[int], np.ndarray]:
        """
        基于相似房源预测租金
        
        Args:
            sample: 单个样本的Series
            method: 聚合方法
                - 'mean': 简单平均
                - 'median': 中位数
                - 'weighted_distance': 距离加权平均
            exclude_self: 是否排除自己
        
        Returns:
            (预测租金, 相似样本索引列表, 相似租金数组)
        """
        similar_indices, distances, similar_rents = self.find_similar(sample, exclude_self)
        
        if len(similar_rents) == 0:
            # 没有找到相似房源，返回None
            return np.nan, [], np.array([])
        
        if method == 'mean':
            predicted = np.mean(similar_rents)
        elif method == 'median':
            predicted = np.median(similar_rents)
        elif method == 'weighted_distance':
            # 距离加权：距离越近权重越大
            # 权重 = 1 / (distance + epsilon)
            epsilon = 1e-6
            weights = 1.0 / (distances + epsilon)
            weights = weights / np.sum(weights)  # 归一化
            predicted = np.sum(weights * similar_rents)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return predicted, similar_indices, similar_rents


class PremiumLocationAnomalyCorrector:
    """
    优质地段异常修正器
    专门针对学区房、地铁口等优质地段的异常低价样本进行检测和修正
    """
    
    def __init__(
        self,
        poi_manager: Optional[POIManager] = None,
        random_state: int = 42
    ):
        """
        初始化优质地段异常修正器
        
        Args:
            poi_manager: POI管理器实例
            random_state: 随机种子
        """
        self.poi_manager = poi_manager
        self.random_state = random_state
        
        # 子组件
        self.location_identifier: Optional[PremiumLocationIdentifier] = None
        self.price_analyzer: Optional[PriceDeviationAnalyzer] = None
        self.area_detector: Optional[AreaAnomalyDetector] = None
        self.similar_finder: Optional[SimilarHouseFinder] = None
        
        # 配置
        self.rent_deviation_threshold_pct: float = -30.0  # 低于预期30%视为异常低价
        self.rent_zscore_threshold: float = 2.0  # Z-score大于2视为异常
        
        if poi_manager:
            self.location_identifier = PremiumLocationIdentifier(poi_manager=poi_manager)
    
    def set_poi_manager(self, poi_manager: POIManager) -> 'PremiumLocationAnomalyCorrector':
        """
        设置POI管理器
        """
        self.poi_manager = poi_manager
        self.location_identifier = PremiumLocationIdentifier(poi_manager=poi_manager)
        return self
    
    def fit(
        self,
        df: pd.DataFrame,
        rent_col: str = 'rent_price',
        area_col: str = 'area',
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        feature_cols: Optional[List[str]] = None,
        group_cols: Optional[List[str]] = None
    ) -> 'PremiumLocationAnomalyCorrector':
        """
        拟合所有子组件
        
        Args:
            df: 数据DataFrame
            rent_col: 租金列名
            area_col: 面积列名
            lat_col: 纬度列名
            lon_col: 经度列名
            feature_cols: 用于价格预测的特征列
            group_cols: 用于面积统计的分组列
        
        Returns:
            自身实例
        """
        # 1. 识别优质地段（如果有POI管理器）
        if self.location_identifier:
            df = self.location_identifier.identify_premium_locations(
                df, lat_col, lon_col
            )
        
        # 2. 准备特征数据（排除目标变量）
        X = df.drop(columns=[rent_col], errors='ignore')
        y = df[rent_col]
        
        # 3. 拟价格偏差分析器
        self.price_analyzer = PriceDeviationAnalyzer(
            model_type='random_forest',
            random_state=self.random_state
        )
        self.price_analyzer.fit(X, y, feature_cols)
        
        # 4. 拟合面积异常检测器
        self.area_detector = AreaAnomalyDetector()
        self.area_detector.fit(df, area_col, group_cols)
        
        # 5. 拟合相似房源查找器
        self.similar_finder = SimilarHouseFinder(n_neighbors=10)
        self.similar_finder.fit(df, rent_col, feature_cols)
        
        return self
    
    def detect_and_analyze(
        self,
        df: pd.DataFrame,
        rent_col: str = 'rent_price',
        area_col: str = 'area',
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        only_premium: bool = True
    ) -> List[AnomalyReport]:
        """
        检测并分析异常样本
        
        Args:
            df: 数据DataFrame
            rent_col: 租金列名
            area_col: 面积列名
            lat_col: 纬度列名
            lon_col: 经度列名
            only_premium: 是否只检测优质地段的样本
        
        Returns:
            异常报告列表
        """
        reports = []
        
        # 首先识别优质地段
        df_analyze = df.copy()
        if self.location_identifier:
            df_analyze = self.location_identifier.identify_premium_locations(
                df_analyze, lat_col, lon_col
            )
        
        # 如果只检测优质地段
        if only_premium and 'is_premium_location' in df_analyze.columns:
            analyze_indices = df_analyze[df_analyze['is_premium_location'] == 1].index
        else:
            analyze_indices = df_analyze.index
        
        # 计算价格偏差
        X = df_analyze.drop(columns=[rent_col], errors='ignore')
        deviation_df = self.price_analyzer.calculate_deviation(X, df_analyze[rent_col])
        
        # 逐个分析样本
        for idx in analyze_indices:
            row = df_analyze.loc[idx]
            deviation = deviation_df.loc[idx]
            
            actual_rent = deviation['actual_rent']
            expected_rent = deviation['expected_rent']
            rent_deviation = deviation['rent_deviation']
            rent_deviation_pct = deviation['rent_deviation_pct']
            rent_zscore = deviation['deviation_zscore']
            
            # 检测是否为异常低价
            is_price_anomaly = (
                rent_deviation_pct < self.rent_deviation_threshold_pct or 
                rent_zscore > self.rent_zscore_threshold
            )
            
            # 检测面积异常
            area_value = row.get(area_col)
            area_anomaly = False
            area_deviation = None
            area_deviation_pct = None
            area_method = 'normal'
            
            if self.area_detector and pd.notna(area_value):
                # 尝试按区域分组
                group_key = None
                if 'district' in row.index and pd.notna(row['district']):
                    group_key = f'district_{row["district"]}'
                
                area_anomaly, area_deviation, area_deviation_pct, area_method = \
                    self.area_detector.detect_area_anomaly(area_value, group_key)
            
            # 综合判断异常类型
            is_anomaly = is_price_anomaly or area_anomaly
            
            if not is_anomaly:
                # 不是异常，创建简单报告
                report = AnomalyReport(
                    index=int(idx),
                    is_anomaly=False,
                    anomaly_type=AnomalyType.UNKNOWN,
                    anomaly_score=0.0,
                    expected_rent=float(expected_rent),
                    actual_rent=float(actual_rent),
                    rent_deviation=float(rent_deviation),
                    rent_deviation_pct=float(rent_deviation_pct),
                    suggested_action=CorrectionAction.KEEP,
                    reasoning="样本正常，无明显异常"
                )
                reports.append(report)
                continue
            
            # 是异常，进一步分析
            anomaly_type = AnomalyType.UNKNOWN
            reasoning_parts = []
            anomaly_score = 0.0
            
            # 计算异常分数
            if rent_deviation_pct < 0:
                anomaly_score += abs(rent_deviation_pct) / 10  # 每10%偏差加1分
            anomaly_score += rent_zscore
            
            if area_anomaly:
                anomaly_score += abs(area_deviation_pct) / 10 if area_deviation_pct else 2
            
            # 判断异常类型
            if area_anomaly and area_deviation_pct is not None:
                if area_deviation_pct < -30:  # 面积偏小超过30%
                    anomaly_type = AnomalyType.AREA_ERROR
                    reasoning_parts.append(
                        f"面积记录异常：实际面积{area_value:.0f}㎡，"
                        f"与同区域均值偏差{area_deviation_pct:.1f}%（检测方法：{area_method}）"
                    )
                elif area_deviation_pct > 30:  # 面积偏大超过30%
                    anomaly_type = AnomalyType.AREA_ERROR
                    reasoning_parts.append(
                        f"面积记录异常：实际面积{area_value:.0f}㎡，"
                        f"与同区域均值偏差{area_deviation_pct:.1f}%（检测方法：{area_method}）"
                    )
            
            if is_price_anomaly:
                if anomaly_type == AnomalyType.UNKNOWN:
                    # 检查是否为特殊交易
                    # 这里简化处理：价格异常但面积正常，可能是特殊交易
                    if not area_anomaly:
                        anomaly_type = AnomalyType.SPECIAL_TRANSACTION
                        reasoning_parts.append(
                            f"价格异常但面积正常，可能为特殊交易："
                            f"实际租金{actual_rent:.0f}元，预期租金{expected_rent:.0f}元，"
                            f"偏差{rent_deviation_pct:.1f}%"
                        )
                    else:
                        anomaly_type = AnomalyType.DATA_ENTRY_ERROR
                        reasoning_parts.append(
                            f"综合异常：价格偏差{rent_deviation_pct:.1f}%，"
                            f"面积偏差{area_deviation_pct:.1f}%，可能为数据录入错误"
                        )
                else:
                    reasoning_parts.append(
                        f"价格异常：实际租金{actual_rent:.0f}元，预期租金{expected_rent:.0f}元，"
                        f"偏差{rent_deviation_pct:.1f}%"
                    )
            
            # 确定修正建议
            suggested_action = CorrectionAction.KEEP
            corrected_rent = None
            corrected_area = None
            similar_indices = []
            
            if anomaly_type == AnomalyType.AREA_ERROR:
                # 面积错误：建议修正面积或删除
                if area_deviation_pct is not None and abs(area_deviation_pct) > 50:
                    # 偏差太大，建议删除
                    suggested_action = CorrectionAction.REMOVE
                    reasoning_parts.append("建议：面积偏差过大，建议删除此样本")
                else:
                    # 基于相似房源修正
                    suggested_action = CorrectionAction.CORRECT_AREA
                    
                    # 查找相似房源
                    if self.similar_finder:
                        pred_rent, sim_indices, sim_rents = self.similar_finder.predict_by_similar(
                            row, method='weighted_distance'
                        )
                        similar_indices = sim_indices
                        
                        # 基于相似房源的平均面积来修正
                        if sim_indices:
                            similar_areas = self.similar_finder.training_data.loc[sim_indices][area_col].values
                            corrected_area = float(np.median(similar_areas))
                            reasoning_parts.append(
                                f"建议：基于相似房源修正面积，建议面积约{corrected_area:.0f}㎡"
                            )
            
            elif anomaly_type in [AnomalyType.SPECIAL_TRANSACTION, AnomalyType.DATA_ENTRY_ERROR]:
                # 特殊交易或数据错误：基于相似房源修正价格
                suggested_action = CorrectionAction.CORRECT_BY_SIMILAR
                
                if self.similar_finder:
                    pred_rent, sim_indices, sim_rents = self.similar_finder.predict_by_similar(
                        row, method='weighted_distance'
                    )
                    similar_indices = sim_indices
                    corrected_rent = float(pred_rent) if pd.notna(pred_rent) else None
                    
                    if corrected_rent:
                        reasoning_parts.append(
                            f"建议：基于相似房源修正租金，建议租金约{corrected_rent:.0f}元"
                        )
            
            elif anomaly_type == AnomalyType.OUTLIER:
                # 普通异常值：标记为可疑
                suggested_action = CorrectionAction.FLAG_AS_SUSPICIOUS
                reasoning_parts.append("建议：标记为可疑样本，需进一步核查")
            
            # 创建报告
            report = AnomalyReport(
                index=int(idx),
                is_anomaly=True,
                anomaly_type=anomaly_type,
                anomaly_score=float(anomaly_score),
                expected_rent=float(expected_rent),
                actual_rent=float(actual_rent),
                rent_deviation=float(rent_deviation),
                rent_deviation_pct=float(rent_deviation_pct),
                area_deviation=float(area_deviation) if area_deviation is not None else None,
                area_deviation_pct=float(area_deviation_pct) if area_deviation_pct is not None else None,
                suggested_action=suggested_action,
                corrected_rent=corrected_rent,
                corrected_area=corrected_area,
                similar_samples=similar_indices,
                reasoning="；".join(reasoning_parts)
            )
            
            reports.append(report)
        
        return reports
    
    def correct_anomalies(
        self,
        df: pd.DataFrame,
        reports: List[AnomalyReport],
        action_types: Optional[List[CorrectionAction]] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        修正异常样本
        
        Args:
            df: 原始数据DataFrame
            reports: 异常报告列表
            action_types: 要执行的修正行动类型，如果为None则执行所有建议
        
        Returns:
            (修正后的数据DataFrame, 修正记录DataFrame)
        """
        df_corrected = df.copy()
        correction_records = []
        
        for report in reports:
            if not report.is_anomaly:
                continue
            
            # 检查是否执行此修正行动
            if action_types and report.suggested_action not in action_types:
                continue
            
            idx = report.index
            
            if report.suggested_action == CorrectionAction.REMOVE:
                # 标记为删除（不实际删除，而是标记）
                df_corrected.loc[idx, 'is_removed'] = 1
                correction_records.append({
                    'index': idx,
                    'action': 'remove',
                    'reason': report.reasoning,
                    'anomaly_type': report.anomaly_type.value
                })
            
            elif report.suggested_action == CorrectionAction.CORRECT_BY_SIMILAR:
                # 基于相似房源修正租金
                if report.corrected_rent is not None:
                    original_rent = df_corrected.loc[idx, 'rent_price']
                    df_corrected.loc[idx, 'rent_price'] = report.corrected_rent
                    df_corrected.loc[idx, 'is_rent_corrected'] = 1
                    df_corrected.loc[idx, 'original_rent'] = original_rent
                    
                    correction_records.append({
                        'index': idx,
                        'action': 'correct_rent',
                        'original_rent': original_rent,
                        'corrected_rent': report.corrected_rent,
                        'reason': report.reasoning,
                        'anomaly_type': report.anomaly_type.value,
                        'similar_samples': report.similar_samples
                    })
            
            elif report.suggested_action == CorrectionAction.CORRECT_AREA:
                # 修正面积
                if report.corrected_area is not None:
                    original_area = df_corrected.loc[idx, 'area']
                    df_corrected.loc[idx, 'area'] = report.corrected_area
                    df_corrected.loc[idx, 'is_area_corrected'] = 1
                    df_corrected.loc[idx, 'original_area'] = original_area
                    
                    correction_records.append({
                        'index': idx,
                        'action': 'correct_area',
                        'original_area': original_area,
                        'corrected_area': report.corrected_area,
                        'reason': report.reasoning,
                        'anomaly_type': report.anomaly_type.value
                    })
            
            elif report.suggested_action == CorrectionAction.FLAG_AS_SUSPICIOUS:
                # 标记为可疑
                df_corrected.loc[idx, 'is_suspicious'] = 1
                df_corrected.loc[idx, 'suspicious_reason'] = report.reasoning
                
                correction_records.append({
                    'index': idx,
                    'action': 'flag',
                    'reason': report.reasoning,
                    'anomaly_type': report.anomaly_type.value
                })
        
        # 转换修正记录为DataFrame
        correction_df = pd.DataFrame(correction_records) if correction_records else pd.DataFrame()
        
        return df_corrected, correction_df
    
    def generate_summary_report(
        self,
        reports: List[AnomalyReport],
        correction_df: Optional[pd.DataFrame] = None
    ) -> Dict:
        """
        生成摘要报告
        
        Args:
            reports: 异常报告列表
            correction_df: 修正记录DataFrame
        
        Returns:
            包含摘要信息的字典
        """
        total_samples = len(reports)
        anomaly_reports = [r for r in reports if r.is_anomaly]
        normal_reports = [r for r in reports if not r.is_anomaly]
        
        # 按异常类型统计
        anomaly_by_type = {}
        for report in anomaly_reports:
            type_str = report.anomaly_type.value
            if type_str not in anomaly_by_type:
                anomaly_by_type[type_str] = 0
            anomaly_by_type[type_str] += 1
        
        # 按建议行动统计
        action_by_type = {}
        for report in anomaly_reports:
            action_str = report.suggested_action.value
            if action_str not in action_by_type:
                action_by_type[action_str] = 0
            action_by_type[action_str] += 1
        
        # 统计偏差
        rent_deviations = [r.rent_deviation_pct for r in anomaly_reports]
        avg_rent_deviation = np.mean(rent_deviations) if rent_deviations else 0
        
        area_deviations = [r.area_deviation_pct for r in anomaly_reports 
                          if r.area_deviation_pct is not None]
        avg_area_deviation = np.mean(area_deviations) if area_deviations else 0
        
        summary = {
            'total_samples_analyzed': total_samples,
            'normal_samples': len(normal_reports),
            'anomaly_samples': len(anomaly_reports),
            'anomaly_rate': len(anomaly_reports) / total_samples if total_samples > 0 else 0,
            'anomaly_by_type': anomaly_by_type,
            'suggested_actions': action_by_type,
            'avg_rent_deviation_pct': float(avg_rent_deviation),
            'avg_area_deviation_pct': float(avg_area_deviation),
        }
        
        if correction_df is not None and len(correction_df) > 0:
            summary['corrections'] = {
                'total_corrected': len(correction_df),
                'by_action': correction_df['action'].value_counts().to_dict()
            }
        
        return summary
    
    def print_summary(
        self,
        reports: List[AnomalyReport],
        correction_df: Optional[pd.DataFrame] = None
    ) -> None:
        """
        打印摘要报告
        """
        summary = self.generate_summary_report(reports, correction_df)
        
        print("\n" + "="*70)
        print("优质地段异常检测摘要报告")
        print("="*70)
        
        print(f"\n分析样本数: {summary['total_samples_analyzed']}")
        print(f"正常样本数: {summary['normal_samples']}")
        print(f"异常样本数: {summary['anomaly_samples']}")
        print(f"异常率: {summary['anomaly_rate']*100:.1f}%")
        
        print(f"\n平均租金偏差: {summary['avg_rent_deviation_pct']:.1f}%")
        if summary['avg_area_deviation_pct'] != 0:
            print(f"平均面积偏差: {summary['avg_area_deviation_pct']:.1f}%")
        
        print("\n异常类型分布:")
        for anomaly_type, count in summary['anomaly_by_type'].items():
            print(f"  {anomaly_type}: {count}")
        
        print("\n建议行动分布:")
        for action, count in summary['suggested_actions'].items():
            print(f"  {action}: {count}")
        
        if 'corrections' in summary:
            print("\n修正执行情况:")
            for action, count in summary['corrections']['by_action'].items():
                print(f"  {action}: {count}")
        
        print("\n" + "="*70)
