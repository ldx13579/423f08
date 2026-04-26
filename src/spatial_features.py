import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import warnings
warnings.filterwarnings('ignore')

from src.config import DATA_CONFIG


@dataclass
class POI:
    """
    POI（兴趣点）数据类
    """
    poi_id: str
    poi_type: str
    latitude: float
    longitude: float
    name: Optional[str] = None


class DistanceCalculator:
    """
    距离计算器
    支持多种距离计算方法：
    - Haversine距离（地球表面距离，考虑曲率）
    - 欧氏距离（平面距离）
    - 曼哈顿距离
    """
    
    @staticmethod
    def haversine_distance(
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        unit: str = 'km'
    ) -> float:
        """
        计算两点之间的Haversine距离（考虑地球曲率）
        
        Args:
            lat1, lon1: 第一个点的纬度和经度
            lat2, lon2: 第二个点的纬度和经度
            unit: 距离单位，'km'（千米）或 'm'（米）
        
        Returns:
            两点之间的距离
        """
        # 地球半径
        if unit == 'km':
            R = 6371.0
        elif unit == 'm':
            R = 6371000.0
        else:
            raise ValueError("Unit must be 'km' or 'm'")
        
        # 转换为弧度
        lat1_rad = np.radians(lat1)
        lon1_rad = np.radians(lon1)
        lat2_rad = np.radians(lat2)
        lon2_rad = np.radians(lon2)
        
        # 计算差值
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        # Haversine公式
        a = np.sin(dlat / 2.0)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0)**2
        c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
        
        return R * c
    
    @staticmethod
    def euclidean_distance(
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        scale_factor: float = 111.0
    ) -> float:
        """
        计算两点之间的欧氏距离（平面近似）
        
        Args:
            lat1, lon1: 第一个点的纬度和经度
            lat2, lon2: 第二个点的纬度和经度
            scale_factor: 经纬度到距离的缩放因子（默认111km/度）
        
        Returns:
            两点之间的距离（千米）
        """
        dlat = (lat2 - lat1) * scale_factor
        dlon = (lon2 - lon1) * scale_factor * np.cos(np.radians((lat1 + lat2) / 2))
        
        return np.sqrt(dlat**2 + dlon**2)
    
    @staticmethod
    def manhattan_distance(
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float,
        scale_factor: float = 111.0
    ) -> float:
        """
        计算两点之间的曼哈顿距离
        
        Args:
            lat1, lon1: 第一个点的纬度和经度
            lat2, lon2: 第二个点的纬度和经度
            scale_factor: 经纬度到距离的缩放因子
        
        Returns:
            两点之间的曼哈顿距离（千米）
        """
        dlat = abs(lat2 - lat1) * scale_factor
        dlon = abs(lon2 - lon1) * scale_factor * np.cos(np.radians((lat1 + lat2) / 2))
        
        return dlat + dlon


class POIManager:
    """
    POI管理器
    负责加载、存储和管理POI数据
    """
    
    def __init__(self):
        self.pois: Dict[str, List[POI]] = {}
        self.poi_df: Optional[pd.DataFrame] = None
        
    def load_from_dataframe(self, df: pd.DataFrame) -> 'POIManager':
        """
        从DataFrame加载POI数据
        期望的列：poi_id, poi_type, latitude, longitude, name（可选）
        """
        required_cols = ['poi_id', 'poi_type', 'latitude', 'longitude']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")
        
        self.poi_df = df.copy()
        
        # 按类型组织POI
        self.pois = {}
        for poi_type in df['poi_type'].unique():
            type_df = df[df['poi_type'] == poi_type]
            self.pois[poi_type] = [
                POI(
                    poi_id=row['poi_id'],
                    poi_type=row['poi_type'],
                    latitude=row['latitude'],
                    longitude=row['longitude'],
                    name=row.get('name')
                )
                for _, row in type_df.iterrows()
            ]
        
        return self
    
    def load_from_csv(self, file_path: str) -> 'POIManager':
        """
        从CSV文件加载POI数据
        """
        df = pd.read_csv(file_path)
        return self.load_from_dataframe(df)
    
    def generate_sample_pois(
        self,
        center_lat: float = 39.9042,
        center_lon: float = 116.4074,
        radius: float = 0.2,
        poi_types: Optional[List[str]] = None,
        count_per_type: int = 50
    ) -> 'POIManager':
        """
        生成样本POI数据（用于测试）
        
        Args:
            center_lat: 中心点纬度（默认北京）
            center_lon: 中心点经度
            radius: 半径（度）
            poi_types: POI类型列表
            count_per_type: 每种类型的POI数量
        """
        if poi_types is None:
            poi_types = DATA_CONFIG["poi_types"]
        
        pois_data = []
        poi_id_counter = 1
        
        for poi_type in poi_types:
            for i in range(count_per_type):
                # 在半径范围内随机生成点
                angle = np.random.uniform(0, 2 * np.pi)
                r = np.random.uniform(0, radius)
                
                lat = center_lat + r * np.cos(angle)
                lon = center_lon + r * np.sin(angle)
                
                pois_data.append({
                    'poi_id': f'POI_{poi_id_counter:06d}',
                    'poi_type': poi_type,
                    'latitude': lat,
                    'longitude': lon,
                    'name': f'{poi_type}_{i+1}'
                })
                poi_id_counter += 1
        
        df = pd.DataFrame(pois_data)
        return self.load_from_dataframe(df)
    
    def get_pois_by_type(self, poi_type: str) -> List[POI]:
        """
        获取指定类型的所有POI
        """
        return self.pois.get(poi_type, [])
    
    def get_all_poi_types(self) -> List[str]:
        """
        获取所有POI类型
        """
        return list(self.pois.keys())


class SpatialFeatureEngineer:
    """
    空间特征工程类
    负责从地理位置数据中构造空间特征：
    1. 到各类POI的距离特征（最近距离、平均距离等）
    2. 周边POI密度特征
    3. 空间聚类特征
    """
    
    def __init__(
        self,
        poi_manager: Optional[POIManager] = None,
        distance_method: str = 'haversine',
        distance_unit: str = 'km'
    ):
        """
        初始化空间特征工程器
        
        Args:
            poi_manager: POI管理器实例
            distance_method: 距离计算方法，'haversine'、'euclidean'或'manhattan'
            distance_unit: 距离单位，'km'或'm'
        """
        self.poi_manager = poi_manager or POIManager()
        self.distance_method = distance_method
        self.distance_unit = distance_unit
        self._distance_calc = DistanceCalculator()
        
    def set_poi_manager(self, poi_manager: POIManager) -> 'SpatialFeatureEngineer':
        """
        设置POI管理器
        """
        self.poi_manager = poi_manager
        return self
    
    def _calculate_distance(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float
    ) -> float:
        """
        根据配置计算两点之间的距离
        """
        if self.distance_method == 'haversine':
            return self._distance_calc.haversine_distance(
                lat1, lon1, lat2, lon2, self.distance_unit
            )
        elif self.distance_method == 'euclidean':
            return self._distance_calc.euclidean_distance(lat1, lon1, lat2, lon2)
        elif self.distance_method == 'manhattan':
            return self._distance_calc.manhattan_distance(lat1, lon1, lat2, lon2)
        else:
            raise ValueError(f"Unknown distance method: {self.distance_method}")
    
    def calculate_nearest_poi_distance(
        self,
        lat: float,
        lon: float,
        poi_type: str
    ) -> float:
        """
        计算到最近指定类型POI的距离
        
        Args:
            lat: 纬度
            lon: 经度
            poi_type: POI类型
        
        Returns:
            到最近POI的距离，如果没有该类型POI则返回无穷大
        """
        pois = self.poi_manager.get_pois_by_type(poi_type)
        
        if not pois:
            return float('inf')
        
        min_distance = float('inf')
        for poi in pois:
            distance = self._calculate_distance(lat, lon, poi.latitude, poi.longitude)
            if distance < min_distance:
                min_distance = distance
        
        return min_distance
    
    def calculate_poi_distances(
        self,
        lat: float,
        lon: float,
        poi_type: str,
        top_k: int = 3
    ) -> Dict[str, float]:
        """
        计算到指定类型POI的距离统计特征
        
        Args:
            lat: 纬度
            lon: 经度
            poi_type: POI类型
            top_k: 计算最近K个POI的统计
        
        Returns:
            包含距离特征的字典：最近距离、平均距离、中位数距离等
        """
        pois = self.poi_manager.get_pois_by_type(poi_type)
        
        if not pois:
            return {
                f'{poi_type}_nearest': float('inf'),
                f'{poi_type}_avg_top{top_k}': float('inf'),
                f'{poi_type}_median': float('inf'),
                f'{poi_type}_count': 0
            }
        
        # 计算到所有POI的距离
        distances = []
        for poi in pois:
            distance = self._calculate_distance(lat, lon, poi.latitude, poi.longitude)
            distances.append(distance)
        
        distances = np.array(distances)
        
        # 计算统计特征
        nearest = np.min(distances)
        sorted_distances = np.sort(distances)
        avg_top_k = np.mean(sorted_distances[:min(top_k, len(sorted_distances))])
        median = np.median(distances)
        count = len(distances)
        
        return {
            f'{poi_type}_nearest': nearest,
            f'{poi_type}_avg_top{top_k}': avg_top_k,
            f'{poi_type}_median': median,
            f'{poi_type}_count': count
        }
    
    def calculate_poi_density(
        self,
        lat: float,
        lon: float,
        poi_type: str,
        radius: float = 1.0
    ) -> int:
        """
        计算指定半径范围内的POI数量（密度）
        
        Args:
            lat: 纬度
            lon: 经度
            poi_type: POI类型
            radius: 搜索半径（距离单位由distance_unit决定）
        
        Returns:
            半径范围内的POI数量
        """
        pois = self.poi_manager.get_pois_by_type(poi_type)
        
        if not pois:
            return 0
        
        count = 0
        for poi in pois:
            distance = self._calculate_distance(lat, lon, poi.latitude, poi.longitude)
            if distance <= radius:
                count += 1
        
        return count
    
    def calculate_all_spatial_features(
        self,
        df: pd.DataFrame,
        poi_types: Optional[List[str]] = None,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        top_k: int = 3,
        density_radius: float = 1.0,
        include_distance_features: bool = True,
        include_density_features: bool = True
    ) -> pd.DataFrame:
        """
        为DataFrame中的所有样本计算空间特征
        
        Args:
            df: 包含经纬度的DataFrame
            poi_types: 要计算的POI类型列表，如果为None则使用所有类型
            lat_col: 纬度列名
            lon_col: 经度列名
            top_k: 最近K个POI的统计
            density_radius: 密度计算半径
            include_distance_features: 是否包含距离特征
            include_density_features: 是否包含密度特征
        
        Returns:
            添加了空间特征的DataFrame
        """
        if poi_types is None:
            poi_types = self.poi_manager.get_all_poi_types()
        
        if not poi_types:
            warnings.warn("No POI types available. Returning original DataFrame.")
            return df.copy()
        
        # 检查经纬度列是否存在
        if lat_col not in df.columns or lon_col not in df.columns:
            raise ValueError(f"Latitude column '{lat_col}' or longitude column '{lon_col}' not found in DataFrame.")
        
        df_result = df.copy()
        
        # 对每一行计算空间特征
        spatial_features_list = []
        
        for _, row in df_result.iterrows():
            lat = row[lat_col]
            lon = row[lon_col]
            
            features = {}
            
            for poi_type in poi_types:
                if include_distance_features:
                    # 距离特征
                    distance_features = self.calculate_poi_distances(lat, lon, poi_type, top_k)
                    features.update(distance_features)
                
                if include_density_features:
                    # 密度特征
                    density = self.calculate_poi_density(lat, lon, poi_type, density_radius)
                    features[f'{poi_type}_density_{density_radius}{self.distance_unit}'] = density
            
            spatial_features_list.append(features)
        
        # 将空间特征转换为DataFrame并合并
        spatial_features_df = pd.DataFrame(spatial_features_list, index=df_result.index)
        df_result = pd.concat([df_result, spatial_features_df], axis=1)
        
        return df_result
    
    def create_location_clusters(
        self,
        df: pd.DataFrame,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        n_clusters: int = 10,
        method: str = 'kmeans',
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, Any]:
        """
        基于地理位置创建聚类特征
        
        Args:
            df: 包含经纬度的DataFrame
            lat_col: 纬度列名
            lon_col: 经度列名
            n_clusters: 聚类数量
            method: 聚类方法，'kmeans'或'dbscan'
            random_state: 随机种子
        
        Returns:
            添加了聚类特征的DataFrame和聚类模型
        """
        from sklearn.cluster import KMeans, DBSCAN
        
        if lat_col not in df.columns or lon_col not in df.columns:
            raise ValueError(f"Latitude column '{lat_col}' or longitude column '{lon_col}' not found.")
        
        # 提取坐标数据
        coords = df[[lat_col, lon_col]].values
        
        if method == 'kmeans':
            model = KMeans(n_clusters=n_clusters, random_state=random_state)
            clusters = model.fit_predict(coords)
        elif method == 'dbscan':
            # DBSCAN不需要指定聚类数量
            model = DBSCAN(eps=0.01, min_samples=5)  # eps约1公里
            clusters = model.fit_predict(coords)
            n_clusters = len(set(clusters)) - (1 if -1 in clusters else 0)
        else:
            raise ValueError(f"Unknown clustering method: {method}")
        
        # 添加聚类特征
        df_result = df.copy()
        df_result['location_cluster'] = clusters
        
        # 也可以添加聚类中心距离特征
        if method == 'kmeans':
            distances = model.transform(coords)
            for i in range(n_clusters):
                df_result[f'distance_to_cluster_{i}'] = distances[:, i]
        
        return df_result, model


class GeoHashEncoder:
    """
    GeoHash编码器
    将经纬度编码为GeoHash字符串，用于空间聚合特征
    """
    
    def __init__(self, precision: int = 6):
        """
        初始化GeoHash编码器
        
        Args:
            precision: GeoHash精度，1-12，精度越高网格越小
        """
        self.precision = precision
        self._base32 = '0123456789bcdefghjkmnpqrstuvwxyz'
        
    def encode(self, latitude: float, longitude: float) -> str:
        """
        将经纬度编码为GeoHash字符串
        
        Args:
            latitude: 纬度
            longitude: 经度
        
        Returns:
            GeoHash字符串
        """
        lat_interval = [-90.0, 90.0]
        lon_interval = [-180.0, 180.0]
        
        geohash = []
        bits = []
        even = True
        bit = 0
        ch = 0
        
        while len(geohash) < self.precision:
            if even:
                mid = (lon_interval[0] + lon_interval[1]) / 2
                if longitude > mid:
                    ch |= (1 << (4 - bit))
                    lon_interval[0] = mid
                else:
                    lon_interval[1] = mid
            else:
                mid = (lat_interval[0] + lat_interval[1]) / 2
                if latitude > mid:
                    ch |= (1 << (4 - bit))
                    lat_interval[0] = mid
                else:
                    lat_interval[1] = mid
            
            even = not even
            
            if bit < 4:
                bit += 1
            else:
                geohash.append(self._base32[ch])
                bit = 0
                ch = 0
        
        return ''.join(geohash)
    
    def encode_dataframe(
        self,
        df: pd.DataFrame,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        new_col_name: str = 'geohash'
    ) -> pd.DataFrame:
        """
        为DataFrame添加GeoHash编码列
        
        Args:
            df: 包含经纬度的DataFrame
            lat_col: 纬度列名
            lon_col: 经度列名
            new_col_name: 新列名
        
        Returns:
            添加了GeoHash列的DataFrame
        """
        if lat_col not in df.columns or lon_col not in df.columns:
            raise ValueError(f"Latitude column '{lat_col}' or longitude column '{lon_col}' not found.")
        
        df_result = df.copy()
        df_result[new_col_name] = df_result.apply(
            lambda row: self.encode(row[lat_col], row[lon_col]),
            axis=1
        )
        
        return df_result
    
    def create_geohash_features(
        self,
        df: pd.DataFrame,
        target_col: str,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        precision_levels: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        基于GeoHash创建空间聚合特征（如区域平均租金）
        
        Args:
            df: 包含经纬度和目标变量的DataFrame
            target_col: 目标变量列名（用于计算聚合统计）
            lat_col: 纬度列名
            lon_col: 经度列名
            precision_levels: GeoHash精度级别列表
        
        Returns:
            添加了GeoHash聚合特征的DataFrame
        """
        if precision_levels is None:
            precision_levels = [4, 5, 6]
        
        df_result = df.copy()
        
        for precision in precision_levels:
            encoder = GeoHashEncoder(precision=precision)
            geohash_col = f'geohash_{precision}'
            
            # 添加GeoHash列
            df_result = encoder.encode_dataframe(
                df_result, lat_col, lon_col, geohash_col
            )
            
            # 计算每个GeoHash区域的目标变量统计
            geohash_stats = df_result.groupby(geohash_col)[target_col].agg([
                'mean', 'median', 'std', 'count'
            ]).reset_index()
            
            geohash_stats.columns = [
                geohash_col,
                f'{geohash_col}_mean',
                f'{geohash_col}_median',
                f'{geohash_col}_std',
                f'{geohash_col}_count'
            ]
            
            # 合并回原DataFrame
            df_result = df_result.merge(geohash_stats, on=geohash_col, how='left')
        
        return df_result
