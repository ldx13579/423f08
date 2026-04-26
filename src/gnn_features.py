import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings('ignore')

try:
    from scipy.spatial import KDTree, distance_matrix
    from scipy.sparse import csr_matrix, lil_matrix
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    warnings.warn("scipy not installed. Some GNN features may not work.")

from src.spatial_features import DistanceCalculator


@dataclass
class SpatialGraph:
    """
    空间图数据类
    存储图的结构信息
    """
    adjacency_matrix: Any  # 邻接矩阵（稀疏或稠密）
    edge_weights: np.ndarray  # 边权重
    node_coords: np.ndarray  # 节点坐标 (n_nodes, 2)
    n_nodes: int  # 节点数量
    n_edges: int  # 边数量
    is_sparse: bool  # 是否为稀疏矩阵


class GraphBuilder:
    """
    空间图构建器
    基于经纬度构建房源之间的空间邻接图
    """
    
    def __init__(
        self,
        distance_method: str = 'haversine',
        distance_unit: str = 'km'
    ):
        """
        初始化图构建器
        
        Args:
            distance_method: 距离计算方法
            distance_unit: 距离单位
        """
        self.distance_method = distance_method
        self.distance_unit = distance_unit
        self._distance_calc = DistanceCalculator()
        
    def _calculate_pairwise_distances(self, coords: np.ndarray) -> np.ndarray:
        """
        计算所有节点对之间的距离
        
        Args:
            coords: 坐标数组 (n_nodes, 2)
        
        Returns:
            距离矩阵 (n_nodes, n_nodes)
        """
        n_nodes = len(coords)
        dist_matrix = np.zeros((n_nodes, n_nodes))
        
        for i in range(n_nodes):
            for j in range(i + 1, n_nodes):
                if self.distance_method == 'haversine':
                    dist = self._distance_calc.haversine_distance(
                        coords[i, 0], coords[i, 1],
                        coords[j, 0], coords[j, 1],
                        self.distance_unit
                    )
                else:
                    # 欧氏距离（近似）
                    dist = self._distance_calc.euclidean_distance(
                        coords[i, 0], coords[i, 1],
                        coords[j, 0], coords[j, 1]
                    )
                
                dist_matrix[i, j] = dist
                dist_matrix[j, i] = dist
        
        return dist_matrix
    
    def build_knn_graph(
        self,
        coords: np.ndarray,
        k: int = 10,
        include_self: bool = False,
        use_sparse: bool = True
    ) -> SpatialGraph:
        """
        构建K近邻图
        每个节点连接到最近的K个邻居
        
        Args:
            coords: 坐标数组 (n_nodes, 2)
            k: 邻居数量
            include_self: 是否包含自环
            use_sparse: 是否使用稀疏矩阵
        
        Returns:
            SpatialGraph实例
        """
        n_nodes = len(coords)
        
        if SCIPY_AVAILABLE:
            # 使用KDTree高效查找K近邻
            tree = KDTree(coords)
            distances, indices = tree.query(coords, k=k + (0 if include_self else 1))
            
            if not include_self:
                # 排除自己（最近的点通常是自己）
                distances = distances[:, 1:]
                indices = indices[:, 1:]
        else:
            # 无scipy时使用暴力计算
            dist_matrix = self._calculate_pairwise_distances(coords)
            
            if not include_self:
                np.fill_diagonal(dist_matrix, np.inf)
            
            # 找到每个节点的k个最近邻居
            indices = np.argsort(dist_matrix, axis=1)[:, :k]
            distances = np.take_along_axis(dist_matrix, indices, axis=1)
        
        # 构建邻接矩阵
        if use_sparse and SCIPY_AVAILABLE:
            adj = lil_matrix((n_nodes, n_nodes))
            edge_weights = []
            
            for i in range(n_nodes):
                for j, dist in zip(indices[i], distances[i]):
                    adj[i, j] = 1
                    edge_weights.append(dist)
            
            adj = adj.tocsr()
            edge_weights = np.array(edge_weights)
        else:
            adj = np.zeros((n_nodes, n_nodes))
            edge_weights_list = []
            
            for i in range(n_nodes):
                for j, dist in zip(indices[i], distances[i]):
                    adj[i, j] = 1
                    edge_weights_list.append(dist)
            
            edge_weights = np.array(edge_weights_list)
        
        n_edges = int(np.sum(adj))
        
        return SpatialGraph(
            adjacency_matrix=adj,
            edge_weights=edge_weights,
            node_coords=coords,
            n_nodes=n_nodes,
            n_edges=n_edges,
            is_sparse=use_sparse and SCIPY_AVAILABLE
        )
    
    def build_radius_graph(
        self,
        coords: np.ndarray,
        radius: float = 1.0,
        include_self: bool = False,
        use_sparse: bool = True
    ) -> SpatialGraph:
        """
        构建半径图
        每个节点连接到指定半径范围内的所有邻居
        
        Args:
            coords: 坐标数组 (n_nodes, 2)
            radius: 半径阈值（距离单位由distance_unit决定）
            include_self: 是否包含自环
            use_sparse: 是否使用稀疏矩阵
        
        Returns:
            SpatialGraph实例
        """
        n_nodes = len(coords)
        
        if SCIPY_AVAILABLE:
            # 使用KDTree高效查找半径范围内的邻居
            tree = KDTree(coords)
            neighbors_list = tree.query_radius(coords, r=radius)
        else:
            # 无scipy时使用暴力计算
            dist_matrix = self._calculate_pairwise_distances(coords)
            neighbors_list = [np.where(dist_matrix[i] <= radius)[0] for i in range(n_nodes)]
        
        # 构建邻接矩阵
        if use_sparse and SCIPY_AVAILABLE:
            adj = lil_matrix((n_nodes, n_nodes))
            edge_weights = []
            
            for i in range(n_nodes):
                neighbors = neighbors_list[i]
                
                for j in neighbors:
                    if i == j and not include_self:
                        continue
                    
                    # 计算实际距离
                    if self.distance_method == 'haversine':
                        dist = self._distance_calc.haversine_distance(
                            coords[i, 0], coords[i, 1],
                            coords[j, 0], coords[j, 1],
                            self.distance_unit
                        )
                    else:
                        dist = self._distance_calc.euclidean_distance(
                            coords[i, 0], coords[i, 1],
                            coords[j, 0], coords[j, 1]
                        )
                    
                    if dist <= radius:
                        adj[i, j] = 1
                        edge_weights.append(dist)
            
            adj = adj.tocsr()
            edge_weights = np.array(edge_weights)
        else:
            # 先计算完整距离矩阵
            dist_matrix = self._calculate_pairwise_distances(coords)
            
            if not include_self:
                np.fill_diagonal(dist_matrix, np.inf)
            
            adj = (dist_matrix <= radius).astype(float)
            
            # 收集边权重
            edge_weights = dist_matrix[adj.astype(bool)]
        
        n_edges = int(np.sum(adj))
        
        return SpatialGraph(
            adjacency_matrix=adj,
            edge_weights=edge_weights,
            node_coords=coords,
            n_nodes=n_nodes,
            n_edges=n_edges,
            is_sparse=use_sparse and SCIPY_AVAILABLE
        )
    
    def build_gaussian_kernel_graph(
        self,
        coords: np.ndarray,
        sigma: float = 0.5,
        threshold: float = 0.01,
        use_sparse: bool = True
    ) -> SpatialGraph:
        """
        构建高斯核图
        边权重基于高斯核函数：w = exp(-d²/(2σ²))
        
        Args:
            coords: 坐标数组 (n_nodes, 2)
            sigma: 高斯核带宽参数
            threshold: 权重阈值，低于此值的边被忽略
            use_sparse: 是否使用稀疏矩阵
        
        Returns:
            SpatialGraph实例
        """
        n_nodes = len(coords)
        
        # 计算距离矩阵
        dist_matrix = self._calculate_pairwise_distances(coords)
        np.fill_diagonal(dist_matrix, 0)
        
        # 计算高斯核权重
        weights = np.exp(-dist_matrix**2 / (2 * sigma**2))
        
        # 应用阈值
        weights[weights < threshold] = 0
        
        # 构建邻接矩阵
        if use_sparse and SCIPY_AVAILABLE:
            adj = csr_matrix(weights)
        else:
            adj = weights
        
        n_edges = int(np.sum(weights > 0))
        edge_weights = weights[weights > 0]
        
        return SpatialGraph(
            adjacency_matrix=adj,
            edge_weights=edge_weights,
            node_coords=coords,
            n_nodes=n_nodes,
            n_edges=n_edges,
            is_sparse=use_sparse and SCIPY_AVAILABLE
        )


class NodeFeatureExtractor:
    """
    节点特征提取器
    从空间图中提取各种节点级特征
    """
    
    def __init__(self, graph: SpatialGraph):
        """
        初始化节点特征提取器
        
        Args:
            graph: SpatialGraph实例
        """
        self.graph = graph
        self._cached_features: Dict[str, np.ndarray] = {}
        
    def get_degree(self, weighted: bool = False) -> np.ndarray:
        """
        计算节点度
        度是指每个节点连接的邻居数量
        
        Args:
            weighted: 是否计算加权度（边权重之和）
        
        Returns:
            节点度数组 (n_nodes,)
        """
        cache_key = f'degree_weighted{weighted}'
        
        if cache_key in self._cached_features:
            return self._cached_features[cache_key]
        
        if self.graph.is_sparse and SCIPY_AVAILABLE:
            if weighted:
                degree = np.array(self.graph.adjacency_matrix.sum(axis=1)).flatten()
            else:
                degree = np.array((self.graph.adjacency_matrix > 0).sum(axis=1)).flatten()
        else:
            adj = self.graph.adjacency_matrix
            if weighted:
                degree = np.sum(adj, axis=1)
            else:
                degree = np.sum(adj > 0, axis=1)
        
        self._cached_features[cache_key] = degree
        return degree
    
    def get_closeness_centrality(self) -> np.ndarray:
        """
        计算接近中心性
        接近中心性衡量节点到其他所有节点的平均距离的倒数
        
        Returns:
            接近中心性数组 (n_nodes,)
        """
        cache_key = 'closeness_centrality'
        
        if cache_key in self._cached_features:
            return self._cached_features[cache_key]
        
        n_nodes = self.graph.n_nodes
        closeness = np.zeros(n_nodes)
        
        # 需要完整的距离矩阵
        coords = self.graph.node_coords
        dist_calc = DistanceCalculator()
        
        for i in range(n_nodes):
            total_dist = 0.0
            reachable = 0
            
            for j in range(n_nodes):
                if i == j:
                    continue
                
                dist = dist_calc.haversine_distance(
                    coords[i, 0], coords[i, 1],
                    coords[j, 0], coords[j, 1]
                )
                
                total_dist += dist
                reachable += 1
            
            if reachable > 0 and total_dist > 0:
                closeness[i] = (reachable - 1) / total_dist
            else:
                closeness[i] = 0
        
        # 归一化
        if np.max(closeness) > 0:
            closeness = closeness / np.max(closeness)
        
        self._cached_features[cache_key] = closeness
        return closeness
    
    def get_betweenness_centrality(self, sample_size: int = 100) -> np.ndarray:
        """
        计算中介中心性（近似版本）
        中介中心性衡量节点作为最短路径桥梁的次数
        
        Args:
            sample_size: 采样的节点对数量（用于近似计算）
        
        Returns:
            中介中心性数组 (n_nodes,)
        """
        cache_key = 'betweenness_centrality'
        
        if cache_key in self._cached_features:
            return self._cached_features[cache_key]
        
        n_nodes = self.graph.n_nodes
        betweenness = np.zeros(n_nodes)
        
        # 使用近似方法：随机采样节点对
        np.random.seed(42)
        
        for _ in range(min(sample_size, n_nodes * (n_nodes - 1) // 2)):
            # 随机选择起点和终点
            s, t = np.random.choice(n_nodes, 2, replace=False)
            
            # 简单的地理最短路径（直线距离）
            # 在空间图中，最短路径通常就是直接的地理距离
            # 这里简化处理：计算经过每个中间节点的路径长度
            
            s_coord = self.graph.node_coords[s]
            t_coord = self.graph.node_coords[t]
            
            # 直接距离
            direct_dist = DistanceCalculator.haversine_distance(
                s_coord[0], s_coord[1],
                t_coord[0], t_coord[1]
            )
            
            # 检查每个中间节点
            for v in range(n_nodes):
                if v == s or v == t:
                    continue
                
                v_coord = self.graph.node_coords[v]
                
                # 经过v的路径长度
                path_dist = (
                    DistanceCalculator.haversine_distance(s_coord[0], s_coord[1], v_coord[0], v_coord[1]) +
                    DistanceCalculator.haversine_distance(v_coord[0], v_coord[1], t_coord[0], t_coord[1])
                )
                
                # 如果经过v的路径比直接路径短（考虑到图的限制）
                # 这里简化处理：如果路径长度在直接路径的1.1倍以内，认为v在最短路径上
                if path_dist <= direct_dist * 1.1:
                    betweenness[v] += 1
        
        # 归一化
        if np.max(betweenness) > 0:
            betweenness = betweenness / np.max(betweenness)
        
        self._cached_features[cache_key] = betweenness
        return betweenness
    
    def get_eigenvector_centrality(self, max_iter: int = 100, tol: float = 1e-6) -> np.ndarray:
        """
        计算特征向量中心性
        特征向量中心性衡量节点连接到重要节点的程度
        
        Args:
            max_iter: 最大迭代次数
            tol: 收敛阈值
        
        Returns:
            特征向量中心性数组 (n_nodes,)
        """
        cache_key = 'eigenvector_centrality'
        
        if cache_key in self._cached_features:
            return self._cached_features[cache_key]
        
        n_nodes = self.graph.n_nodes
        
        # 获取邻接矩阵（稠密形式）
        if self.graph.is_sparse and SCIPY_AVAILABLE:
            adj = self.graph.adjacency_matrix.toarray()
        else:
            adj = self.graph.adjacency_matrix
        
        # 幂迭代法计算主特征向量
        centrality = np.ones(n_nodes) / n_nodes
        
        for _ in range(max_iter):
            new_centrality = adj.dot(centrality)
            
            # 归一化
            norm = np.linalg.norm(new_centrality)
            if norm > 0:
                new_centrality = new_centrality / norm
            
            # 检查收敛
            if np.linalg.norm(new_centrality - centrality) < tol:
                break
            
            centrality = new_centrality
        
        # 归一化到[0, 1]
        if np.max(centrality) > 0:
            centrality = centrality / np.max(centrality)
        
        self._cached_features[cache_key] = centrality
        return centrality
    
    def get_local_clustering_coefficient(self) -> np.ndarray:
        """
        计算局部聚类系数
        衡量节点的邻居之间也相互连接的比例
        
        Returns:
            局部聚类系数数组 (n_nodes,)
        """
        cache_key = 'local_clustering_coefficient'
        
        if cache_key in self._cached_features:
            return self._cached_features[cache_key]
        
        n_nodes = self.graph.n_nodes
        
        # 获取邻接矩阵
        if self.graph.is_sparse and SCIPY_AVAILABLE:
            adj = self.graph.adjacency_matrix.toarray()
        else:
            adj = self.graph.adjacency_matrix
        
        # 二值化邻接矩阵
        adj_binary = (adj > 0).astype(int)
        
        clustering = np.zeros(n_nodes)
        
        for i in range(n_nodes):
            # 获取邻居
            neighbors = np.where(adj_binary[i] == 1)[0]
            k = len(neighbors)
            
            if k < 2:
                clustering[i] = 0.0
                continue
            
            # 计算邻居之间的边数
            neighbor_adj = adj_binary[neighbors][:, neighbors]
            n_triangles = np.sum(neighbor_adj) // 2  # 除以2因为每条边被计算两次
            
            # 可能的最大三角形数
            max_triangles = k * (k - 1) // 2
            
            if max_triangles > 0:
                clustering[i] = n_triangles / max_triangles
            else:
                clustering[i] = 0.0
        
        self._cached_features[cache_key] = clustering
        return clustering
    
    def get_pagerank(self, alpha: float = 0.85, max_iter: int = 100, tol: float = 1e-6) -> np.ndarray:
        """
        计算PageRank分数
        PageRank衡量节点在图中的重要性
        
        Args:
            alpha: 阻尼因子
            max_iter: 最大迭代次数
            tol: 收敛阈值
        
        Returns:
            PageRank分数数组 (n_nodes,)
        """
        cache_key = f'pagerank_alpha{alpha}'
        
        if cache_key in self._cached_features:
            return self._cached_features[cache_key]
        
        n_nodes = self.graph.n_nodes
        
        # 获取邻接矩阵
        if self.graph.is_sparse and SCIPY_AVAILABLE:
            adj = self.graph.adjacency_matrix.toarray()
        else:
            adj = self.graph.adjacency_matrix
        
        # 构建转移矩阵
        row_sums = np.sum(adj, axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1  # 避免除零
        
        transition = adj / row_sums
        
        # PageRank迭代
        pagerank = np.ones(n_nodes) / n_nodes
        
        for _ in range(max_iter):
            new_pagerank = alpha * transition.T.dot(pagerank) + (1 - alpha) / n_nodes
            
            if np.linalg.norm(new_pagerank - pagerank) < tol:
                break
            
            pagerank = new_pagerank
        
        # 归一化
        pagerank = pagerank / np.sum(pagerank)
        
        self._cached_features[cache_key] = pagerank
        return pagerank


class NeighborhoodAggregator:
    """
    邻域聚合器
    模拟GNN的消息传递机制，聚合邻居节点的特征
    捕捉邻近房源的租金相互影响
    """
    
    def __init__(self, graph: SpatialGraph):
        """
        初始化邻域聚合器
        
        Args:
            graph: SpatialGraph实例
        """
        self.graph = graph
        self.feature_extractor = NodeFeatureExtractor(graph)
        
    def _get_neighbors(self, node_idx: int) -> np.ndarray:
        """
        获取节点的邻居索引
        
        Args:
            node_idx: 节点索引
        
        Returns:
            邻居索引数组
        """
        if self.graph.is_sparse and SCIPY_AVAILABLE:
            neighbors = self.graph.adjacency_matrix[node_idx].indices
        else:
            neighbors = np.where(self.graph.adjacency_matrix[node_idx] > 0)[0]
        
        return neighbors
    
    def aggregate_neighborhood_features(
        self,
        node_features: np.ndarray,
        aggregation_types: Optional[List[str]] = None,
        use_weights: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        聚合邻居节点的特征
        
        Args:
            node_features: 节点特征矩阵 (n_nodes, n_features)
            aggregation_types: 聚合类型列表，可选 ['mean', 'sum', 'max', 'min', 'median', 'std']
            use_weights: 是否使用边权重进行加权聚合
        
        Returns:
            包含各种聚合结果的字典
        """
        if aggregation_types is None:
            aggregation_types = ['mean', 'sum', 'max', 'min', 'median', 'std']
        
        n_nodes = self.graph.n_nodes
        n_features = node_features.shape[1] if len(node_features.shape) > 1 else 1
        
        # 确保是二维
        if len(node_features.shape) == 1:
            node_features = node_features.reshape(-1, 1)
        
        # 获取邻接矩阵和权重
        if self.graph.is_sparse and SCIPY_AVAILABLE:
            adj = self.graph.adjacency_matrix.toarray()
        else:
            adj = self.graph.adjacency_matrix
        
        # 二值化邻接矩阵
        adj_binary = (adj > 0).astype(float)
        
        # 构建权重矩阵
        if use_weights:
            # 使用高斯核权重（基于距离）
            weights = np.exp(-adj**2 / 2)  # 简化的高斯核
            weights = weights * adj_binary  # 只保留邻居的权重
            
            # 归一化权重（每行和为1）
            row_sums = np.sum(weights, axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            weights = weights / row_sums
        else:
            # 均匀权重
            row_sums = np.sum(adj_binary, axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1
            weights = adj_binary / row_sums
        
        results = {}
        
        # 均值聚合（加权或不加权）
        if 'mean' in aggregation_types:
            mean_agg = weights.dot(node_features)
            results['mean'] = mean_agg
        
        # 求和聚合
        if 'sum' in aggregation_types:
            sum_agg = adj_binary.dot(node_features)
            results['sum'] = sum_agg
        
        # 最大值聚合
        if 'max' in aggregation_types:
            max_agg = np.zeros((n_nodes, n_features))
            for i in range(n_nodes):
                neighbors = np.where(adj_binary[i] > 0)[0]
                if len(neighbors) > 0:
                    max_agg[i] = np.max(node_features[neighbors], axis=0)
                else:
                    max_agg[i] = 0
            results['max'] = max_agg
        
        # 最小值聚合
        if 'min' in aggregation_types:
            min_agg = np.zeros((n_nodes, n_features))
            for i in range(n_nodes):
                neighbors = np.where(adj_binary[i] > 0)[0]
                if len(neighbors) > 0:
                    min_agg[i] = np.min(node_features[neighbors], axis=0)
                else:
                    min_agg[i] = 0
            results['min'] = min_agg
        
        # 中位数聚合
        if 'median' in aggregation_types:
            median_agg = np.zeros((n_nodes, n_features))
            for i in range(n_nodes):
                neighbors = np.where(adj_binary[i] > 0)[0]
                if len(neighbors) > 0:
                    median_agg[i] = np.median(node_features[neighbors], axis=0)
                else:
                    median_agg[i] = 0
            results['median'] = median_agg
        
        # 标准差聚合
        if 'std' in aggregation_types:
            std_agg = np.zeros((n_nodes, n_features))
            for i in range(n_nodes):
                neighbors = np.where(adj_binary[i] > 0)[0]
                if len(neighbors) > 1:
                    std_agg[i] = np.std(node_features[neighbors], axis=0)
                else:
                    std_agg[i] = 0
            results['std'] = std_agg
        
        return results
    
    def multi_layer_aggregation(
        self,
        node_features: np.ndarray,
        n_layers: int = 2,
        aggregation_types: Optional[List[str]] = None,
        use_weights: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        多层邻域聚合（模拟多层GCN）
        第1层：直接邻居
        第2层：邻居的邻居
        以此类推
        
        Args:
            node_features: 初始节点特征
            n_layers: 层数
            aggregation_types: 聚合类型
            use_weights: 是否使用边权重
        
        Returns:
            各层聚合结果的字典
        """
        if aggregation_types is None:
            aggregation_types = ['mean', 'max']
        
        results = {}
        current_features = node_features.copy()
        
        for layer in range(1, n_layers + 1):
            layer_results = self.aggregate_neighborhood_features(
                current_features,
                aggregation_types=aggregation_types,
                use_weights=use_weights
            )
            
            for agg_type, agg_result in layer_results.items():
                results[f'layer{layer}_{agg_type}'] = agg_result
            
            # 更新当前特征为聚合结果（用于下一层）
            # 使用均值聚合作为下一层的输入
            if 'mean' in layer_results:
                current_features = layer_results['mean']
        
        return results
    
    def compute_spatial_autocorrelation(
        self,
        values: np.ndarray,
        method: str = 'moran'
    ) -> Tuple[float, np.ndarray]:
        """
        计算空间自相关
        衡量邻近节点值的相似程度
        
        Args:
            values: 节点值数组 (n_nodes,)
            method: 方法类型，'moran'（莫兰指数）或 'geary'（吉尔里C）
        
        Returns:
            (全局自相关指数, 局部自相关指数数组)
        """
        n_nodes = len(values)
        
        # 获取邻接矩阵
        if self.graph.is_sparse and SCIPY_AVAILABLE:
            adj = self.graph.adjacency_matrix.toarray()
        else:
            adj = self.graph.adjacency_matrix
        
        # 二值化并添加自环（用于局部计算）
        adj_binary = (adj > 0).astype(float)
        
        # 归一化权重矩阵
        row_sums = np.sum(adj_binary, axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        W = adj_binary / row_sums
        
        # 标准化值
        values_mean = np.mean(values)
        values_std = np.std(values) if np.std(values) > 0 else 1
        z_scores = (values - values_mean) / values_std
        
        if method == 'moran':
            # 莫兰指数
            # I = (n / S0) * (z' * W * z) / (z' * z)
            
            n = n_nodes
            S0 = np.sum(adj_binary)
            
            if S0 == 0:
                return 0.0, np.zeros(n_nodes)
            
            # 全局莫兰指数
            numerator = z_scores.T.dot(W).dot(z_scores)
            denominator = z_scores.T.dot(z_scores)
            
            if denominator == 0:
                global_moran = 0.0
            else:
                global_moran = (n / S0) * (numerator / denominator)
            
            # 局部莫兰指数（LISA）
            local_moran = np.zeros(n_nodes)
            for i in range(n_nodes):
                # 局部莫兰：z_i * sum_j(W_ij * z_j)
                neighbor_z_sum = np.sum(W[i] * z_scores)
                local_moran[i] = z_scores[i] * neighbor_z_sum
            
            return global_moran, local_moran
        
        elif method == 'geary':
            # 吉尔里C
            # C = ((n-1) / (2*S0)) * sum_i(sum_j(W_ij * (z_i - z_j)^2)) / sum_i(z_i^2)
            
            n = n_nodes
            S0 = np.sum(adj_binary)
            
            if S0 == 0:
                return 0.0, np.zeros(n_nodes)
            
            # 计算差值平方
            diff_sq = np.zeros(n_nodes)
            for i in range(n_nodes):
                for j in range(n_nodes):
                    if adj_binary[i, j] > 0:
                        diff_sq[i] += (z_scores[i] - z_scores[j])**2
            
            numerator = np.sum(diff_sq)
            denominator = z_scores.T.dot(z_scores)
            
            if denominator == 0:
                global_geary = 0.0
            else:
                global_geary = ((n - 1) / (2 * S0)) * (numerator / denominator)
            
            # 局部吉尔里C
            local_geary = np.zeros(n_nodes)
            for i in range(n_nodes):
                k = np.sum(adj_binary[i])
                if k > 0:
                    local_geary[i] = diff_sq[i] / k
                else:
                    local_geary[i] = 0
            
            return global_geary, local_geary
        
        else:
            raise ValueError(f"Unknown method: {method}")


class GNNSpatialFeatures:
    """
    GNN空间特征生成器
    整合图构建、节点特征提取和邻域聚合
    生成完整的GNN风格特征用于租金预测
    """
    
    def __init__(
        self,
        graph_method: str = 'knn',
        distance_method: str = 'haversine',
        distance_unit: str = 'km',
        **graph_kwargs
    ):
        """
        初始化GNN空间特征生成器
        
        Args:
            graph_method: 图构建方法，'knn'、'radius'或'gaussian'
            distance_method: 距离计算方法
            distance_unit: 距离单位
            **graph_kwargs: 传递给图构建器的额外参数
        """
        self.graph_method = graph_method
        self.distance_method = distance_method
        self.distance_unit = distance_unit
        self.graph_kwargs = graph_kwargs
        
        self.graph_builder = GraphBuilder(distance_method, distance_unit)
        self.graph: Optional[SpatialGraph] = None
        self.feature_extractor: Optional[NodeFeatureExtractor] = None
        self.aggregator: Optional[NeighborhoodAggregator] = None
        
    def build_graph(
        self,
        df: pd.DataFrame,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude'
    ) -> 'GNNSpatialFeatures':
        """
        从DataFrame构建空间图
        
        Args:
            df: 包含经纬度的DataFrame
            lat_col: 纬度列名
            lon_col: 经度列名
        
        Returns:
            自身实例
        """
        # 提取坐标
        coords = df[[lat_col, lon_col]].values
        
        # 构建图
        if self.graph_method == 'knn':
            k = self.graph_kwargs.get('k', 10)
            include_self = self.graph_kwargs.get('include_self', False)
            use_sparse = self.graph_kwargs.get('use_sparse', True)
            
            self.graph = self.graph_builder.build_knn_graph(
                coords, k=k, include_self=include_self, use_sparse=use_sparse
            )
        
        elif self.graph_method == 'radius':
            radius = self.graph_kwargs.get('radius', 1.0)
            include_self = self.graph_kwargs.get('include_self', False)
            use_sparse = self.graph_kwargs.get('use_sparse', True)
            
            self.graph = self.graph_builder.build_radius_graph(
                coords, radius=radius, include_self=include_self, use_sparse=use_sparse
            )
        
        elif self.graph_method == 'gaussian':
            sigma = self.graph_kwargs.get('sigma', 0.5)
            threshold = self.graph_kwargs.get('threshold', 0.01)
            use_sparse = self.graph_kwargs.get('use_sparse', True)
            
            self.graph = self.graph_builder.build_gaussian_kernel_graph(
                coords, sigma=sigma, threshold=threshold, use_sparse=use_sparse
            )
        
        else:
            raise ValueError(f"Unknown graph method: {self.graph_method}")
        
        # 初始化特征提取器和聚合器
        self.feature_extractor = NodeFeatureExtractor(self.graph)
        self.aggregator = NeighborhoodAggregator(self.graph)
        
        return self
    
    def generate_all_features(
        self,
        df: pd.DataFrame,
        target_col: Optional[str] = None,
        feature_cols: Optional[List[str]] = None,
        lat_col: str = 'latitude',
        lon_col: str = 'longitude',
        include_graph_features: bool = True,
        include_neighborhood_agg: bool = True,
        include_spatial_autocorrelation: bool = True,
        n_agg_layers: int = 2
    ) -> pd.DataFrame:
        """
        生成所有GNN风格的空间特征
        
        Args:
            df: 原始DataFrame
            target_col: 目标变量列名（用于空间自相关计算）
            feature_cols: 用于邻域聚合的特征列名列表
            lat_col: 纬度列名
            lon_col: 经度列名
            include_graph_features: 是否包含图结构特征
            include_neighborhood_agg: 是否包含邻域聚合特征
            include_spatial_autocorrelation: 是否包含空间自相关特征
            n_agg_layers: 邻域聚合层数
        
        Returns:
            添加了所有GNN特征的DataFrame
        """
        if self.graph is None:
            self.build_graph(df, lat_col, lon_col)
        
        df_result = df.copy()
        n_nodes = len(df_result)
        
        # ==================== 1. 图结构特征 ====================
        if include_graph_features:
            # 节点度
            degree = self.feature_extractor.get_degree(weighted=False)
            df_result['gnn_degree'] = degree
            
            # 加权度
            weighted_degree = self.feature_extractor.get_degree(weighted=True)
            df_result['gnn_weighted_degree'] = weighted_degree
            
            # 接近中心性
            try:
                closeness = self.feature_extractor.get_closeness_centrality()
                df_result['gnn_closeness_centrality'] = closeness
            except:
                pass
            
            # 特征向量中心性
            try:
                eigenvector = self.feature_extractor.get_eigenvector_centrality()
                df_result['gnn_eigenvector_centrality'] = eigenvector
            except:
                pass
            
            # 局部聚类系数
            try:
                clustering = self.feature_extractor.get_local_clustering_coefficient()
                df_result['gnn_clustering_coefficient'] = clustering
            except:
                pass
            
            # PageRank
            try:
                pagerank = self.feature_extractor.get_pagerank()
                df_result['gnn_pagerank'] = pagerank
            except:
                pass
            
            # 图统计信息
            df_result['gnn_is_isolated'] = (degree == 0).astype(int)
            df_result['gnn_degree_normalized'] = degree / np.max(degree) if np.max(degree) > 0 else 0
        
        # ==================== 2. 邻域聚合特征 ====================
        if include_neighborhood_agg and feature_cols:
            # 提取用于聚合的特征
            agg_features = df_result[feature_cols].values
            
            # 多层聚合
            multi_layer_results = self.aggregator.multi_layer_aggregation(
                agg_features,
                n_layers=n_agg_layers,
                aggregation_types=['mean', 'max', 'sum', 'std'],
                use_weights=True
            )
            
            # 添加聚合特征到DataFrame
            for key, values in multi_layer_results.items():
                # values的形状是 (n_nodes, n_features)
                # 为每个特征创建单独的列
                for feat_idx, feat_name in enumerate(feature_cols):
                    if len(values.shape) > 1:
                        col_name = f'gnn_{key}_{feat_name}'
                        df_result[col_name] = values[:, feat_idx]
                    else:
                        col_name = f'gnn_{key}_{feat_name}'
                        df_result[col_name] = values
        
        # ==================== 3. 空间自相关特征 ====================
        if include_spatial_autocorrelation and target_col and target_col in df_result.columns:
            target_values = df_result[target_col].values
            
            # 莫兰指数
            try:
                global_moran, local_moran = self.aggregator.compute_spatial_autocorrelation(
                    target_values, method='moran'
                )
                df_result['gnn_local_moran'] = local_moran
                # 全局莫兰指数作为常数特征
                df_result['gnn_global_moran'] = global_moran
            except:
                pass
            
            # 吉尔里C
            try:
                global_geary, local_geary = self.aggregator.compute_spatial_autocorrelation(
                    target_values, method='geary'
                )
                df_result['gnn_local_geary'] = local_geary
                df_result['gnn_global_geary'] = global_geary
            except:
                pass
        
        return df_result
    
    def get_graph_info(self) -> Dict:
        """
        获取图的统计信息
        
        Returns:
            包含图统计信息的字典
        """
        if self.graph is None:
            return {}
        
        degree = self.feature_extractor.get_degree(weighted=False)
        
        return {
            'n_nodes': self.graph.n_nodes,
            'n_edges': self.graph.n_edges,
            'avg_degree': np.mean(degree),
            'min_degree': np.min(degree),
            'max_degree': np.max(degree),
            'density': self.graph.n_edges / (self.graph.n_nodes * (self.graph.n_nodes - 1)) 
                       if self.graph.n_nodes > 1 else 0,
            'n_isolated_nodes': np.sum(degree == 0),
            'graph_method': self.graph_method,
            'distance_method': self.distance_method,
        }
