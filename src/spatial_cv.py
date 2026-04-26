import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Iterator, Generator
from abc import ABC, abstractmethod
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import BaseCrossValidator, KFold, StratifiedKFold
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from src.config import CV_CONFIG, DATA_CONFIG
from src.spatial_features import DistanceCalculator


@dataclass
class SpatialSplit:
    """
    空间划分结果类
    """
    train_idx: np.ndarray
    val_idx: np.ndarray
    train_bounds: Optional[Dict] = None
    val_bounds: Optional[Dict] = None


class BaseSpatialCV(BaseCrossValidator, ABC):
    """
    空间交叉验证基类
    继承自sklearn的BaseCrossValidator，可直接用于GridSearchCV等
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        shuffle: bool = True,
        random_state: int = 42
    ):
        """
        初始化空间交叉验证基类
        
        Args:
            n_splits: 折数
            lat_col: 纬度列名
            lon_col: 经度列名
            shuffle: 是否打乱顺序
            random_state: 随机种子
        """
        self.n_splits = n_splits
        self.lat_col = lat_col
        self.lon_col = lon_col
        self.shuffle = shuffle
        self.random_state = random_state
        
    @abstractmethod
    def _split_indices(self, X: pd.DataFrame, y: Optional[pd.Series] = None, 
                       groups: Optional[Any] = None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        具体的划分逻辑，由子类实现
        """
        pass
    
    def split(self, X: pd.DataFrame, y: Optional[pd.Series] = None, 
              groups: Optional[Any] = None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        sklearn兼容的split方法
        
        Args:
            X: 特征DataFrame，必须包含经纬度列
            y: 目标变量（可选）
            groups: 分组信息（可选）
        
        Yields:
            (train_indices, val_indices) 元组
        """
        # 检查经纬度列是否存在
        if isinstance(X, pd.DataFrame):
            if self.lat_col not in X.columns or self.lon_col not in X.columns:
                raise ValueError(
                    f"DataFrame must contain '{self.lat_col}' and '{self.lon_col}' columns. "
                    f"Available columns: {list(X.columns)}"
                )
        else:
            # 如果是numpy数组，假设最后两列是经纬度
            warnings.warn(
                "X is not a DataFrame. Assuming last two columns are latitude and longitude."
            )
        
        return self._split_indices(X, y, groups)
    
    def get_n_splits(self, X: Optional[Any] = None, y: Optional[Any] = None, 
                     groups: Optional[Any] = None) -> int:
        """
        返回折数（sklearn兼容）
        """
        return self.n_splits
    
    def _get_coords(self, X: pd.DataFrame) -> np.ndarray:
        """
        从DataFrame中提取坐标数组
        
        Args:
            X: 特征DataFrame
        
        Returns:
            形状为 (n_samples, 2) 的坐标数组
        """
        if isinstance(X, pd.DataFrame):
            return X[[self.lat_col, self.lon_col]].values
        else:
            # 假设是numpy数组，取最后两列
            return X[:, -2:]


class SpatialBlockCV(BaseSpatialCV):
    """
    空间块交叉验证
    将地理空间划分为不重叠的矩形块，每个块轮流作为验证集
    这种方法可以有效避免空间自相关导致的数据泄露
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        block_size: Optional[float] = None,
        buffer_radius: float = 0.0,
        shuffle: bool = True,
        random_state: int = 42
    ):
        """
        初始化空间块交叉验证
        
        Args:
            n_splits: 折数
            lat_col: 纬度列名
            lon_col: 经度列名
            block_size: 块大小（度），如果为None则根据n_splits自动计算
            buffer_radius: 缓冲区半径（度），用于排除训练集和验证集边界附近的样本
            shuffle: 是否打乱块的顺序
            random_state: 随机种子
        """
        super().__init__(n_splits, lat_col, lon_col, shuffle, random_state)
        self.block_size = block_size
        self.buffer_radius = buffer_radius
        self._blocks: Optional[List[Dict]] = None
        
    def _create_blocks(self, coords: np.ndarray) -> List[Dict]:
        """
        创建空间块
        
        Args:
            coords: 坐标数组，形状为 (n_samples, 2)
        
        Returns:
            块列表，每个块包含边界信息
        """
        lats = coords[:, 0]
        lons = coords[:, 1]
        
        # 计算数据边界
        min_lat, max_lat = lats.min(), lats.max()
        min_lon, max_lon = lons.min(), lons.max()
        
        lat_range = max_lat - min_lat
        lon_range = max_lon - min_lon
        
        # 计算块大小
        if self.block_size is None:
            # 根据n_splits计算块数量
            n_blocks_lat = int(np.ceil(np.sqrt(self.n_splits)))
            n_blocks_lon = int(np.ceil(self.n_splits / n_blocks_lat))
            
            lat_block_size = lat_range / n_blocks_lat
            lon_block_size = lon_range / n_blocks_lon
        else:
            # 使用指定的块大小
            lat_block_size = self.block_size
            lon_block_size = self.block_size
            
            n_blocks_lat = int(np.ceil(lat_range / lat_block_size))
            n_blocks_lon = int(np.ceil(lon_range / lon_block_size))
        
        blocks = []
        block_id = 0
        
        for i in range(n_blocks_lat):
            for j in range(n_blocks_lon):
                block_min_lat = min_lat + i * lat_block_size
                block_max_lat = min_lat + (i + 1) * lat_block_size
                block_min_lon = min_lon + j * lon_block_size
                block_max_lon = min_lon + (j + 1) * lon_block_size
                
                blocks.append({
                    'block_id': block_id,
                    'min_lat': block_min_lat,
                    'max_lat': block_max_lat,
                    'min_lon': block_min_lon,
                    'max_lon': block_max_lon,
                    'row': i,
                    'col': j
                })
                block_id += 1
        
        return blocks
    
    def _split_indices(self, X: pd.DataFrame, y: Optional[pd.Series] = None, 
                       groups: Optional[Any] = None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        空间块划分逻辑
        """
        coords = self._get_coords(X)
        n_samples = len(coords)
        
        # 创建空间块
        if self._blocks is None:
            self._blocks = self._create_blocks(coords)
        
        # 为每个样本分配块
        sample_blocks = np.zeros(n_samples, dtype=int)
        
        for idx, (lat, lon) in enumerate(coords):
            assigned = False
            for block in self._blocks:
                if (block['min_lat'] <= lat <= block['max_lat'] and 
                    block['min_lon'] <= lon <= block['max_lon']):
                    sample_blocks[idx] = block['block_id']
                    assigned = True
                    break
            if not assigned:
                # 边界样本分配给最近的块
                sample_blocks[idx] = 0
        
        # 获取所有包含样本的块
        unique_blocks = np.unique(sample_blocks)
        
        # 如果块数量小于n_splits，使用标准K折
        if len(unique_blocks) < self.n_splits:
            warnings.warn(
                f"Number of blocks ({len(unique_blocks)}) is less than n_splits ({self.n_splits}). "
                f"Using standard K-fold instead."
            )
            kf = KFold(n_splits=self.n_splits, shuffle=self.shuffle, random_state=self.random_state)
            yield from kf.split(X)
            return
        
        # 打乱块顺序
        if self.shuffle:
            rng = np.random.RandomState(self.random_state)
            rng.shuffle(unique_blocks)
        
        # 将块分配到各折
        blocks_per_fold = len(unique_blocks) // self.n_splits
        
        for fold_idx in range(self.n_splits):
            # 确定当前折的验证块
            start = fold_idx * blocks_per_fold
            if fold_idx == self.n_splits - 1:
                # 最后一折包含剩余的所有块
                val_blocks = unique_blocks[start:]
            else:
                val_blocks = unique_blocks[start:start + blocks_per_fold]
            
            # 获取验证集索引
            val_mask = np.isin(sample_blocks, val_blocks)
            val_idx = np.where(val_mask)[0]
            
            # 获取训练集索引
            train_mask = ~val_mask
            
            # 应用缓冲区（排除训练集中靠近验证集边界的样本）
            if self.buffer_radius > 0:
                train_idx = self._apply_buffer(coords, train_mask, val_idx)
            else:
                train_idx = np.where(train_mask)[0]
            
            # 确保训练集不为空
            if len(train_idx) == 0:
                warnings.warn(f"Fold {fold_idx} has empty training set. Skipping.")
                continue
            
            yield train_idx, val_idx
    
    def _apply_buffer(
        self,
        coords: np.ndarray,
        train_mask: np.ndarray,
        val_idx: np.ndarray
    ) -> np.ndarray:
        """
        应用缓冲区，排除训练集中靠近验证集边界的样本
        
        Args:
            coords: 所有样本的坐标
            train_mask: 训练集掩码
            val_idx: 验证集索引
        
        Returns:
            过滤后的训练集索引
        """
        if len(val_idx) == 0 or self.buffer_radius <= 0:
            return np.where(train_mask)[0]
        
        train_idx = np.where(train_mask)[0]
        if len(train_idx) == 0:
            return train_idx
        
        # 获取验证集坐标
        val_coords = coords[val_idx]
        
        # 训练集坐标
        train_coords = coords[train_idx]
        
        # 使用KD树查找训练集中靠近验证集的样本
        from scipy.spatial import KDTree
        
        tree = KDTree(val_coords)
        distances, _ = tree.query(train_coords, k=1)
        
        # 排除距离小于buffer_radius的样本
        # 注意：这里的距离是经纬度差，需要近似转换
        # 粗略近似：1度 ≈ 111km
        keep_mask = distances > self.buffer_radius
        
        return train_idx[keep_mask]


class SpatialKFoldCV(BaseSpatialCV):
    """
    空间K折交叉验证
    基于地理位置进行聚类，每个簇作为一个折
    使用KMeans对坐标进行聚类，确保空间相近的样本在同一折
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        buffer_radius: float = 0.0,
        random_state: int = 42
    ):
        """
        初始化空间K折交叉验证
        
        Args:
            n_splits: 折数（同时也是聚类数）
            lat_col: 纬度列名
            lon_col: 经度列名
            buffer_radius: 缓冲区半径
            random_state: 随机种子
        """
        super().__init__(n_splits, lat_col, lon_col, shuffle=False, random_state=random_state)
        self.buffer_radius = buffer_radius
        self._cluster_labels: Optional[np.ndarray] = None
        
    def _split_indices(self, X: pd.DataFrame, y: Optional[pd.Series] = None, 
                       groups: Optional[Any] = None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        空间K折划分逻辑
        """
        coords = self._get_coords(X)
        n_samples = len(coords)
        
        # 使用KMeans对坐标进行聚类
        if self._cluster_labels is None:
            kmeans = KMeans(n_clusters=self.n_splits, random_state=self.random_state)
            self._cluster_labels = kmeans.fit_predict(coords)
        
        # 每一折使用一个簇作为验证集
        for fold_idx in range(self.n_splits):
            # 验证集：当前簇
            val_mask = self._cluster_labels == fold_idx
            val_idx = np.where(val_mask)[0]
            
            # 训练集：其他簇
            train_mask = ~val_mask
            
            # 应用缓冲区
            if self.buffer_radius > 0 and len(val_idx) > 0:
                train_idx = self._apply_buffer(coords, train_mask, val_idx)
            else:
                train_idx = np.where(train_mask)[0]
            
            if len(train_idx) == 0:
                warnings.warn(f"Fold {fold_idx} has empty training set. Skipping.")
                continue
            
            yield train_idx, val_idx
    
    def _apply_buffer(
        self,
        coords: np.ndarray,
        train_mask: np.ndarray,
        val_idx: np.ndarray
    ) -> np.ndarray:
        """
        应用缓冲区
        """
        train_idx = np.where(train_mask)[0]
        if len(train_idx) == 0 or self.buffer_radius <= 0:
            return train_idx
        
        from scipy.spatial import KDTree
        
        val_coords = coords[val_idx]
        train_coords = coords[train_idx]
        
        tree = KDTree(val_coords)
        distances, _ = tree.query(train_coords, k=1)
        
        keep_mask = distances > self.buffer_radius
        return train_idx[keep_mask]


class LeaveOneRegionOutCV(BaseSpatialCV):
    """
    留一区域交叉验证
    将数据按预定义的地理区域（如行政区、区块）划分，每次留出一个区域作为验证集
    适用于有明确地理区域划分的情况
    """
    
    def __init__(
        self,
        region_col: str,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        buffer_radius: float = 0.0,
        shuffle: bool = False,
        random_state: int = 42
    ):
        """
        初始化留一区域交叉验证
        
        Args:
            region_col: 区域列名（如 'district', 'block_id' 等）
            lat_col: 纬度列名
            lon_col: 经度列名
            buffer_radius: 缓冲区半径
            shuffle: 是否打乱区域顺序
            random_state: 随机种子
        """
        super().__init__(n_splits=0, lat_col=lat_col, lon_col=lon_col, 
                         shuffle=shuffle, random_state=random_state)
        self.region_col = region_col
        self.buffer_radius = buffer_radius
        
    def _split_indices(self, X: pd.DataFrame, y: Optional[pd.Series] = None, 
                       groups: Optional[Any] = None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        留一区域划分逻辑
        """
        if not isinstance(X, pd.DataFrame):
            raise ValueError("LeaveOneRegionOutCV requires X to be a DataFrame with region column.")
        
        if self.region_col not in X.columns:
            raise ValueError(f"Region column '{self.region_col}' not found in DataFrame.")
        
        coords = self._get_coords(X)
        regions = X[self.region_col].values
        unique_regions = np.unique(regions)
        
        # 更新n_splits
        self.n_splits = len(unique_regions)
        
        # 打乱区域顺序
        if self.shuffle:
            rng = np.random.RandomState(self.random_state)
            rng.shuffle(unique_regions)
        
        for region in unique_regions:
            # 验证集：当前区域
            val_mask = regions == region
            val_idx = np.where(val_mask)[0]
            
            # 训练集：其他区域
            train_mask = ~val_mask
            
            # 应用缓冲区
            if self.buffer_radius > 0 and len(val_idx) > 0:
                train_idx = self._apply_buffer(coords, train_mask, val_idx)
            else:
                train_idx = np.where(train_mask)[0]
            
            if len(train_idx) == 0:
                warnings.warn(f"Region '{region}' has empty training set. Skipping.")
                continue
            
            yield train_idx, val_idx
    
    def _apply_buffer(
        self,
        coords: np.ndarray,
        train_mask: np.ndarray,
        val_idx: np.ndarray
    ) -> np.ndarray:
        """
        应用缓冲区
        """
        train_idx = np.where(train_mask)[0]
        if len(train_idx) == 0 or self.buffer_radius <= 0:
            return train_idx
        
        from scipy.spatial import KDTree
        
        val_coords = coords[val_idx]
        train_coords = coords[train_idx]
        
        tree = KDTree(val_coords)
        distances, _ = tree.query(train_coords, k=1)
        
        keep_mask = distances > self.buffer_radius
        return train_idx[keep_mask]


class TimeSeriesSpatialCV(BaseSpatialCV):
    """
    时间序列空间交叉验证
    适用于同时包含时间和空间信息的数据
    训练集使用过去时间的数据，验证集使用未来时间的数据
    同时确保空间上的分离
    """
    
    def __init__(
        self,
        time_col: str,
        n_splits: int = 5,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        min_train_size: float = 0.5,
        gap: int = 0,
        random_state: int = 42
    ):
        """
        初始化时间序列空间交叉验证
        
        Args:
            time_col: 时间列名
            n_splits: 折数
            lat_col: 纬度列名
            lon_col: 经度列名
            min_train_size: 最小训练集比例
            gap: 训练集和验证集之间的时间间隔
            random_state: 随机种子
        """
        super().__init__(n_splits, lat_col, lon_col, shuffle=False, random_state=random_state)
        self.time_col = time_col
        self.min_train_size = min_train_size
        self.gap = gap
        
    def _split_indices(self, X: pd.DataFrame, y: Optional[pd.Series] = None, 
                       groups: Optional[Any] = None) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        时间序列空间划分逻辑
        """
        if not isinstance(X, pd.DataFrame):
            raise ValueError("TimeSeriesSpatialCV requires X to be a DataFrame with time column.")
        
        if self.time_col not in X.columns:
            raise ValueError(f"Time column '{self.time_col}' not found in DataFrame.")
        
        # 获取时间值
        times = pd.to_datetime(X[self.time_col]).values
        sorted_indices = np.argsort(times)
        
        n_samples = len(X)
        min_train_samples = int(n_samples * self.min_train_size)
        
        # 计算每个折的验证集大小
        val_size = (n_samples - min_train_samples - self.gap) // self.n_splits
        
        for fold_idx in range(self.n_splits):
            # 验证集结束位置
            val_end = min_train_samples + self.gap + (fold_idx + 1) * val_size
            # 验证集开始位置
            val_start = min_train_samples + self.gap + fold_idx * val_size
            
            # 训练集结束位置（考虑gap）
            train_end = val_start - self.gap
            
            if train_end <= 0:
                continue
            
            # 获取索引
            train_idx = sorted_indices[:train_end]
            val_idx = sorted_indices[val_start:val_end]
            
            if len(train_idx) == 0 or len(val_idx) == 0:
                continue
            
            yield train_idx, val_idx


class SpatialCVFactory:
    """
    空间交叉验证工厂类
    根据配置创建对应的交叉验证实例
    """
    
    @staticmethod
    def create_cv(
        method: str = 'spatial_block',
        n_splits: int = 5,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        **kwargs
    ) -> BaseSpatialCV:
        """
        创建空间交叉验证实例
        
        Args:
            method: 交叉验证方法
                - 'spatial_block': 空间块交叉验证
                - 'spatial_kfold': 空间K折交叉验证（基于聚类）
                - 'leave_one_region_out': 留一区域交叉验证
                - 'time_series': 时间序列空间交叉验证
                - 'standard_kfold': 标准K折（用于对比）
            n_splits: 折数
            lat_col: 纬度列名
            lon_col: 经度列名
            **kwargs: 其他参数
        
        Returns:
            交叉验证实例
        """
        method = method.lower()
        
        if method == 'spatial_block':
            return SpatialBlockCV(
                n_splits=n_splits,
                lat_col=lat_col,
                lon_col=lon_col,
                block_size=kwargs.get('block_size'),
                buffer_radius=kwargs.get('buffer_radius', 0.0),
                shuffle=kwargs.get('shuffle', True),
                random_state=kwargs.get('random_state', 42)
            )
        
        elif method == 'spatial_kfold':
            return SpatialKFoldCV(
                n_splits=n_splits,
                lat_col=lat_col,
                lon_col=lon_col,
                buffer_radius=kwargs.get('buffer_radius', 0.0),
                random_state=kwargs.get('random_state', 42)
            )
        
        elif method == 'leave_one_region_out':
            region_col = kwargs.get('region_col')
            if region_col is None:
                raise ValueError("region_col must be specified for leave_one_region_out method.")
            
            return LeaveOneRegionOutCV(
                region_col=region_col,
                lat_col=lat_col,
                lon_col=lon_col,
                buffer_radius=kwargs.get('buffer_radius', 0.0),
                shuffle=kwargs.get('shuffle', False),
                random_state=kwargs.get('random_state', 42)
            )
        
        elif method == 'time_series':
            time_col = kwargs.get('time_col')
            if time_col is None:
                raise ValueError("time_col must be specified for time_series method.")
            
            return TimeSeriesSpatialCV(
                time_col=time_col,
                n_splits=n_splits,
                lat_col=lat_col,
                lon_col=lon_col,
                min_train_size=kwargs.get('min_train_size', 0.5),
                gap=kwargs.get('gap', 0),
                random_state=kwargs.get('random_state', 42)
            )
        
        elif method == 'standard_kfold':
            # 返回标准K折作为对比
            from sklearn.model_selection import KFold
            return KFold(
                n_splits=n_splits,
                shuffle=kwargs.get('shuffle', True),
                random_state=kwargs.get('random_state', 42)
            )
        
        else:
            raise ValueError(f"Unknown CV method: {method}")


class DataLeakageChecker:
    """
    数据泄露检测器
    检查空间交叉验证中是否存在数据泄露
    """
    
    def __init__(
        self,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        distance_threshold: float = 0.01  # 约1公里
    ):
        """
        初始化数据泄露检测器
        
        Args:
            lat_col: 纬度列名
            lon_col: 经度列名
            distance_threshold: 距离阈值（度），小于此值认为存在空间泄露风险
        """
        self.lat_col = lat_col
        self.lon_col = lon_col
        self.distance_threshold = distance_threshold
        
    def check_spatial_leakage(
        self,
        X: pd.DataFrame,
        train_idx: np.ndarray,
        val_idx: np.ndarray
    ) -> Dict[str, Any]:
        """
        检查训练集和验证集之间是否存在空间泄露
        
        Args:
            X: 特征DataFrame
            train_idx: 训练集索引
            val_idx: 验证集索引
        
        Returns:
            包含泄露检测结果的字典
        """
        if self.lat_col not in X.columns or self.lon_col not in X.columns:
            raise ValueError(f"DataFrame must contain '{self.lat_col}' and '{self.lon_col}' columns.")
        
        coords = X[[self.lat_col, self.lon_col]].values
        
        train_coords = coords[train_idx]
        val_coords = coords[val_idx]
        
        # 计算训练集和验证集样本之间的最小距离
        from scipy.spatial import KDTree
        
        if len(train_coords) == 0 or len(val_coords) == 0:
            return {
                'has_leakage': False,
                'min_distance': float('inf'),
                'n_leaking_pairs': 0,
                'leaking_train_indices': [],
                'leaking_val_indices': []
            }
        
        tree = KDTree(train_coords)
        distances, indices = tree.query(val_coords, k=1)
        
        # 检查是否有距离小于阈值的样本对
        leak_mask = distances < self.distance_threshold
        n_leaking = np.sum(leak_mask)
        
        if n_leaking > 0:
            leaking_val_indices = val_idx[leak_mask]
            leaking_train_indices = train_idx[indices[leak_mask]]
            min_distance = distances.min()
        else:
            leaking_val_indices = []
            leaking_train_indices = []
            min_distance = distances.min() if len(distances) > 0 else float('inf')
        
        return {
            'has_leakage': n_leaking > 0,
            'min_distance': float(min_distance),
            'n_leaking_pairs': int(n_leaking),
            'leaking_train_indices': [int(i) for i in leaking_train_indices],
            'leaking_val_indices': [int(i) for i in leaking_val_indices],
            'distance_threshold': self.distance_threshold
        }
    
    def check_cv_leakage(
        self,
        X: pd.DataFrame,
        cv: Any,
        y: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        检查整个交叉验证过程中的数据泄露
        
        Args:
            X: 特征DataFrame
            cv: 交叉验证实例
            y: 目标变量（可选）
        
        Returns:
            包含每折泄露检测结果的DataFrame
        """
        results = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            leakage_result = self.check_spatial_leakage(X, train_idx, val_idx)
            
            result_row = {
                'fold': fold_idx,
                'train_size': len(train_idx),
                'val_size': len(val_idx),
                'has_leakage': leakage_result['has_leakage'],
                'min_distance': leakage_result['min_distance'],
                'n_leaking_pairs': leakage_result['n_leaking_pairs']
            }
            results.append(result_row)
        
        return pd.DataFrame(results)
    
    @staticmethod
    def print_leakage_report(results_df: pd.DataFrame) -> None:
        """
        打印泄露检测报告
        
        Args:
            results_df: 检查结果DataFrame
        """
        print("\n" + "="*60)
        print("Data Leakage Detection Report")
        print("="*60)
        
        total_leaks = results_df['has_leakage'].sum()
        total_folds = len(results_df)
        
        print(f"\nTotal folds: {total_folds}")
        print(f"Folds with potential leakage: {total_leaks}")
        
        if total_leaks > 0:
            print("\nWARNING: Potential data leakage detected!")
            print("\nDetails by fold:")
            print("-" * 60)
            
            for _, row in results_df.iterrows():
                status = "⚠️ LEAKAGE" if row['has_leakage'] else "✓ OK"
                print(f"Fold {int(row['fold'])}: {status}")
                print(f"  Train size: {int(row['train_size'])}, Val size: {int(row['val_size'])}")
                print(f"  Min distance between train/val: {row['min_distance']:.6f} degrees")
                if row['has_leakage']:
                    print(f"  Leaking sample pairs: {int(row['n_leaking_pairs'])}")
                print()
        else:
            print("\n✓ No spatial data leakage detected.")
        
        print("="*60)
