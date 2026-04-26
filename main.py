"""
城市租金预测机器学习项目
=========================

本项目实现了一个完整的城市租金预测模型，包括：
1. 数据预处理（缺失值、异常值、类别编码）
2. 空间特征构造（POI距离、密度特征）
3. GNN图神经网络特征（空间邻接图、节点特征、邻域聚合）
4. 异常样本检测与修正（学区房/地铁口异常低价识别）
5. 模型对比（线性回归、随机森林、MLP）
6. 基于地理位置的交叉验证（避免数据泄露）

使用方法：
    python main.py --config config.yaml
    或直接运行本文件查看示例

作者：ML Team
版本：2.0.0
"""

import argparse
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

from src.config import (
    DATA_CONFIG, PREPROCESSING_CONFIG, MODEL_CONFIG, 
    CV_CONFIG, TRAINING_CONFIG, GNN_CONFIG, ANOMALY_CONFIG
)
from src.preprocessing import (
    DataPreprocessor, MissingValueHandler, OutlierDetector,
    CategoricalEncoder, FeatureScaler
)
from src.spatial_features import (
    SpatialFeatureEngineer, POIManager, GeoHashEncoder, DistanceCalculator
)
from src.gnn_features import (
    GNNSpatialFeatures, GraphBuilder, NodeFeatureExtractor, NeighborhoodAggregator
)
from src.anomaly_correction import (
    PremiumLocationAnomalyCorrector, PremiumLocationIdentifier,
    PriceDeviationAnalyzer, AreaAnomalyDetector, SimilarHouseFinder,
    AnomalyReport, AnomalyType, CorrectionAction
)
from src.models import ModelComparator, ModelTrainer, ModelEvaluator, ModelFactory
from src.spatial_cv import (
    SpatialCVFactory, SpatialBlockCV, SpatialKFoldCV, 
    LeaveOneRegionOutCV, DataLeakageChecker
)


def generate_sample_data(
    n_samples: int = 1000,
    random_state: int = 42,
    add_anomalies: bool = True
) -> pd.DataFrame:
    """
    生成样本数据用于演示
    
    Args:
        n_samples: 样本数量
        random_state: 随机种子
        add_anomalies: 是否添加异常样本用于测试
    
    Returns:
        包含所有特征的DataFrame
    """
    np.random.seed(random_state)
    
    # 北京中心坐标
    center_lat = 39.9042
    center_lon = 116.4074
    
    # 生成数据
    data = {
        # 地理位置
        'latitude': np.random.normal(center_lat, 0.05, n_samples),
        'longitude': np.random.normal(center_lon, 0.05, n_samples),
        
        # 区域信息
        'district': np.random.choice(['朝阳区', '海淀区', '西城区', '东城区', '丰台区', '石景山区'], n_samples),
        
        # 房屋特征
        'area': np.random.uniform(30, 150, n_samples),
        'rooms': np.random.randint(1, 5, n_samples),
        'bathrooms': np.random.randint(1, 4, n_samples),
        'floor': np.random.randint(1, 30, n_samples),
        'total_floors': np.random.randint(10, 40, n_samples),
        'building_age': np.random.randint(1, 30, n_samples),
        
        # 类别特征
        'decoration': np.random.choice(['简装', '精装', '豪装', '毛坯'], n_samples),
        'building_type': np.random.choice(['塔楼', '板楼', '塔板结合'], n_samples),
        'orientation': np.random.choice(['南北', '东西', '南', '北', '东南', '西南'], n_samples),
        
        # 时间特征（可选）
        'month': np.random.randint(1, 13, n_samples),
        'year': np.random.randint(2020, 2025, n_samples),
    }
    
    # 转换为DataFrame
    df = pd.DataFrame(data)
    
    # 计算目标变量（租金价格）- 基于特征的模拟
    # 基础租金
    base_rent = 3000
    
    # 区域影响
    district_effect = {
        '朝阳区': 500, '海淀区': 400, '西城区': 600,
        '东城区': 550, '丰台区': -200, '石景山区': -300
    }
    df['district_effect'] = df['district'].map(district_effect)
    
    # 装修影响
    decoration_effect = {'简装': 0, '精装': 300, '豪装': 800, '毛坯': -200}
    df['decoration_effect'] = df['decoration'].map(decoration_effect)
    
    # 面积影响（每平米约50元）
    df['area_effect'] = df['area'] * 50
    
    # 房间数影响
    df['rooms_effect'] = df['rooms'] * 200
    
    # 楼层影响（中间楼层更好）
    df['floor_ratio'] = df['floor'] / df['total_floors']
    df['floor_effect'] = -np.abs(df['floor_ratio'] - 0.5) * 500
    
    # 距离市中心的影响（每0.01度约50元）
    df['distance_to_center'] = np.sqrt(
        (df['latitude'] - center_lat)**2 + 
        (df['longitude'] - center_lon)**2
    )
    df['location_effect'] = -df['distance_to_center'] * 5000
    
    # 计算最终租金（加入随机噪声）
    df['rent_price'] = (
        base_rent +
        df['district_effect'] +
        df['decoration_effect'] +
        df['area_effect'] +
        df['rooms_effect'] +
        df['floor_effect'] +
        df['location_effect'] +
        np.random.normal(0, 500, n_samples)
    )
    
    # 确保租金为正
    df['rent_price'] = df['rent_price'].abs()
    
    # 添加异常样本（用于测试）
    if add_anomalies:
        np.random.seed(random_state + 100)
        
        # 选择一些样本作为异常
        n_anomalies = int(n_samples * 0.05)  # 5%的异常样本
        anomaly_indices = np.random.choice(df.index, n_anomalies, replace=False)
        
        for idx in anomaly_indices:
            anomaly_type = np.random.choice(['area_error', 'price_error', 'special_transaction'])
            
            if anomaly_type == 'area_error':
                # 面积记录错误：将面积改为异常值
                original_area = df.loc[idx, 'area']
                # 随机选择是偏大还是偏小
                if np.random.random() > 0.5:
                    # 偏小：记录面积为实际的1/3
                    df.loc[idx, 'area'] = original_area / 3
                else:
                    # 偏大：记录面积为实际的3倍
                    df.loc[idx, 'area'] = original_area * 3
            
            elif anomaly_type == 'price_error':
                # 价格异常：租金低于预期的30%
                df.loc[idx, 'rent_price'] = df.loc[idx, 'rent_price'] * 0.5
            
            elif anomaly_type == 'special_transaction':
                # 特殊交易：价格异常但面积正常
                df.loc[idx, 'rent_price'] = df.loc[idx, 'rent_price'] * 0.4
    
    # 添加一些缺失值用于演示
    df.loc[np.random.choice(df.index, int(n_samples * 0.05)), 'area'] = np.nan
    df.loc[np.random.choice(df.index, int(n_samples * 0.03)), 'decoration'] = np.nan
    df.loc[np.random.choice(df.index, int(n_samples * 0.02)), 'floor'] = np.nan
    
    # 删除临时列
    df = df.drop([
        'district_effect', 'decoration_effect', 'area_effect', 
        'rooms_effect', 'floor_ratio', 'floor_effect', 
        'distance_to_center', 'location_effect'
    ], axis=1)
    
    return df


def run_full_pipeline(
    df: pd.DataFrame,
    target_col: str = 'rent_price',
    lat_col: str = 'latitude',
    lon_col: str = 'longitude',
    use_spatial_features: bool = True,
    use_gnn_features: bool = True,
    use_anomaly_correction: bool = True,
    use_spatial_cv: bool = True,
    compare_models: bool = True,
    hyperparameter_tuning: bool = False,
    random_state: int = 42
) -> Dict:
    """
    运行完整的机器学习流程
    
    Args:
        df: 原始数据
        target_col: 目标变量列名
        lat_col: 纬度列名
        lon_col: 经度列名
        use_spatial_features: 是否使用空间特征
        use_gnn_features: 是否使用GNN特征
        use_anomaly_correction: 是否使用异常修正
        use_spatial_cv: 是否使用空间交叉验证
        compare_models: 是否比较多个模型
        hyperparameter_tuning: 是否进行超参数调优
        random_state: 随机种子
    
    Returns:
        包含所有结果的字典
    """
    print("\n" + "="*70)
    print("城市租金预测 - 完整机器学习流程 (v2.0)")
    print("="*70)
    
    results = {}
    
    # ==================== 步骤1: 数据准备 ====================
    print("\n【步骤1】数据准备")
    print("-"*50)
    
    print(f"样本数量: {len(df)}")
    print(f"特征数量: {len(df.columns) - 1}")
    print(f"目标变量: {target_col}")
    
    # ==================== 步骤2: 异常样本检测与修正 ====================
    if use_anomaly_correction:
        print("\n【步骤2】异常样本检测与修正")
        print("-"*50)
        
        # 生成POI数据（用于识别优质地段）
        print("生成POI数据用于优质地段识别...")
        poi_manager = POIManager()
        poi_manager.generate_sample_pois(
            center_lat=df[lat_col].mean(),
            center_lon=df[lon_col].mean(),
            radius=0.15,
            poi_types=['subway', 'school', 'hospital', 'mall', 'park'],
            count_per_type=30
        )
        
        # 创建异常修正器
        print("初始化异常检测与修正模块...")
        anomaly_corrector = PremiumLocationAnomalyCorrector(
            poi_manager=poi_manager,
            random_state=random_state
        )
        
        # 准备用于价格预测的特征列
        feature_cols = ['area', 'rooms', 'bathrooms', 'floor', 'total_floors', 
                       'building_age', 'latitude', 'longitude']
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        # 拟合并检测异常
        print("拟合异常检测模型...")
        anomaly_corrector.fit(
            df,
            rent_col=target_col,
            area_col='area',
            lat_col=lat_col,
            lon_col=lon_col,
            feature_cols=feature_cols,
            group_cols=['district', 'rooms']
        )
        
        # 检测异常
        print("检测异常样本...")
        reports = anomaly_corrector.detect_and_analyze(
            df,
            rent_col=target_col,
            area_col='area',
            lat_col=lat_col,
            lon_col=lon_col,
            only_premium=ANOMALY_CONFIG["only_premium_locations"]
        )
        
        # 打印摘要
        anomaly_corrector.print_summary(reports)
        
        # 执行修正
        print("\n执行异常修正...")
        df_corrected, correction_df = anomaly_corrector.correct_anomalies(
            df, reports,
            action_types=[
                CorrectionAction.CORRECT_BY_SIMILAR,
                CorrectionAction.CORRECT_AREA,
                CorrectionAction.FLAG_AS_SUSPICIOUS
            ]
        )
        
        if len(correction_df) > 0:
            print(f"修正样本数: {len(correction_df)}")
            print("\n修正详情:")
            print(correction_df[['index', 'action', 'anomaly_type', 'reason']].to_string())
        
        results['anomaly_reports'] = reports
        results['correction_df'] = correction_df
        
        # 使用修正后的数据
        df = df_corrected
    
    # ==================== 步骤3: 空间特征构造 ====================
    if use_spatial_features:
        print("\n【步骤3】空间特征构造")
        print("-"*50)
        
        # 生成POI数据
        print("生成POI数据...")
        poi_manager = POIManager()
        poi_manager.generate_sample_pois(
            center_lat=df[lat_col].mean(),
            center_lon=df[lon_col].mean(),
            radius=0.15,
            poi_types=DATA_CONFIG["poi_types"],
            count_per_type=30
        )
        
        print(f"生成POI类型: {poi_manager.get_all_poi_types()}")
        
        # 构造空间特征
        print("构造空间特征（POI距离、密度）...")
        spatial_engineer = SpatialFeatureEngineer(
            poi_manager=poi_manager,
            distance_method='haversine',
            distance_unit='km'
        )
        
        # 分离特征和目标变量（暂时）
        if target_col in df.columns:
            X_temp = df.drop(target_col, axis=1)
            y_temp = df[target_col]
        else:
            X_temp = df.copy()
            y_temp = None
        
        X_with_spatial = spatial_engineer.calculate_all_spatial_features(
            X_temp,
            poi_types=poi_manager.get_all_poi_types(),
            lat_col=lat_col,
            lon_col=lon_col,
            top_k=3,
            density_radius=1.0
        )
        
        print(f"添加空间特征后: {len(X_with_spatial.columns)} 列")
        
        # 重新合并目标变量
        if y_temp is not None:
            X_with_spatial[target_col] = y_temp.values
        
        df = X_with_spatial
    
    # ==================== 步骤4: GNN图神经网络特征 ====================
    if use_gnn_features:
        print("\n【步骤4】GNN图神经网络特征构造")
        print("-"*50)
        
        # 准备用于聚合的特征列
        agg_feature_cols = GNN_CONFIG["aggregation_feature_cols"]
        agg_feature_cols = [col for col in agg_feature_cols if col in df.columns and col != target_col]
        
        print(f"图构建方法: {GNN_CONFIG['graph_method']}")
        if GNN_CONFIG['graph_method'] == 'knn':
            print(f"K近邻数量: {GNN_CONFIG['k_neighbors']}")
        elif GNN_CONFIG['graph_method'] == 'radius':
            print(f"半径阈值: {GNN_CONFIG['radius_threshold']} km")
        
        # 创建GNN特征生成器
        gnn_feature_generator = GNNSpatialFeatures(
            graph_method=GNN_CONFIG['graph_method'],
            distance_method=GNN_CONFIG['distance_method'],
            distance_unit=GNN_CONFIG['distance_unit'],
            k=GNN_CONFIG.get('k_neighbors', 15),
            radius=GNN_CONFIG.get('radius_threshold', 1.0),
            sigma=GNN_CONFIG.get('gaussian_sigma', 0.5),
            threshold=GNN_CONFIG.get('gaussian_threshold', 0.01)
        )
        
        # 构建图
        print("构建空间邻接图...")
        gnn_feature_generator.build_graph(df, lat_col, lon_col)
        
        # 获取图信息
        graph_info = gnn_feature_generator.get_graph_info()
        print(f"\n图统计信息:")
        print(f"  节点数: {graph_info['n_nodes']}")
        print(f"  边数: {graph_info['n_edges']}")
        print(f"  平均度: {graph_info['avg_degree']:.2f}")
        print(f"  孤立节点数: {graph_info['n_isolated_nodes']}")
        
        # 生成GNN特征
        print("\n生成GNN特征...")
        
        # 分离目标变量
        if target_col in df.columns:
            X_gnn = df.drop(target_col, axis=1)
            y_gnn = df[target_col]
        else:
            X_gnn = df.copy()
            y_gnn = None
        
        X_with_gnn = gnn_feature_generator.generate_all_features(
            X_gnn,
            target_col=target_col if y_gnn is not None else None,
            feature_cols=agg_feature_cols,
            lat_col=lat_col,
            lon_col=lon_col,
            include_graph_features=GNN_CONFIG['include_graph_features'],
            include_neighborhood_agg=GNN_CONFIG['include_neighborhood_agg'],
            include_spatial_autocorrelation=GNN_CONFIG['include_spatial_autocorrelation'],
            n_agg_layers=GNN_CONFIG['n_agg_layers']
        )
        
        # 查看新添加的GNN特征
        new_gnn_features = [col for col in X_with_gnn.columns if col.startswith('gnn_')]
        print(f"\n新添加的GNN特征数: {len(new_gnn_features)}")
        print(f"GNN特征示例: {new_gnn_features[:10]}")
        
        # 重新合并目标变量
        if y_gnn is not None:
            X_with_gnn[target_col] = y_gnn.values
        
        df = X_with_gnn
    
    # ==================== 步骤5: 数据预处理 ====================
    print("\n【步骤5】数据预处理")
    print("-"*50)
    
    # 分离特征和目标变量
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    print(f"处理前特征数量: {len(X.columns)}")
    
    # 创建预处理器
    preprocessor = DataPreprocessor(
        missing_config=PREPROCESSING_CONFIG["missing_values"],
        outlier_config=PREPROCESSING_CONFIG["outliers"],
        encoding_config=PREPROCESSING_CONFIG["categorical_encoding"],
        scaling_config=PREPROCESSING_CONFIG["feature_scaling"]
    )
    
    # 拟合并转换数据
    print("处理缺失值...")
    print("编码类别特征...")
    print("特征缩放...")
    
    X_processed = preprocessor.fit_transform(X, y)
    
    print(f"处理后特征数量: {len(X_processed.columns)}")
    print(f"缺失值处理后: {X_processed.isnull().sum().sum()} 个缺失值")
    
    # 异常值检测
    print("\n异常值检测...")
    outlier_mask = preprocessor.get_outlier_mask(X_processed)
    print(f"检测到 {outlier_mask.sum()} 个潜在异常值")
    
    results['outlier_count'] = int(outlier_mask.sum())
    
    # ==================== 步骤6: 数据集划分 ====================
    print("\n【步骤6】数据集划分")
    print("-"*50)
    
    from sklearn.model_selection import train_test_split
    
    # 注意：对于空间数据，这里的划分只是初步的，真正的验证应该使用空间交叉验证
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=TRAINING_CONFIG["test_size"], 
        random_state=random_state
    )
    
    print(f"训练集大小: {len(X_train)}")
    print(f"测试集大小: {len(X_test)}")
    
    # ==================== 步骤7: 交叉验证策略 ====================
    print("\n【步骤7】交叉验证策略")
    print("-"*50)
    
    if use_spatial_cv:
        print("使用空间交叉验证（避免数据泄露）...")
        
        # 创建空间交叉验证
        cv = SpatialCVFactory.create_cv(
            method=CV_CONFIG["method"],
            n_splits=CV_CONFIG["n_splits"],
            lat_col=lat_col,
            lon_col=lon_col,
            buffer_radius=CV_CONFIG["buffer_radius"],
            random_state=CV_CONFIG["random_state"]
        )
        
        print(f"交叉验证方法: {CV_CONFIG['method']}")
        print(f"折数: {CV_CONFIG['n_splits']}")
        print(f"缓冲区半径: {CV_CONFIG['buffer_radius']} 度")
        
        # 检查数据泄露
        print("\n检查数据泄露...")
        leakage_checker = DataLeakageChecker(
            lat_col=lat_col,
            lon_col=lon_col,
            distance_threshold=0.01  # 约1公里
        )
        
        # 需要在原始坐标上检查，而不是处理后的数据
        # 重新获取坐标
        coords_df = pd.DataFrame({
            lat_col: X[lat_col].values,
            lon_col: X[lon_col].values
        }, index=X.index)
        
        leakage_results = leakage_checker.check_cv_leakage(coords_df, cv, y)
        DataLeakageChecker.print_leakage_report(leakage_results)
        
        results['leakage_check'] = leakage_results.to_dict()
        
    else:
        print("使用标准K折交叉验证...")
        from sklearn.model_selection import KFold
        cv = KFold(n_splits=CV_CONFIG["n_splits"], shuffle=True, random_state=random_state)
    
    # ==================== 步骤8: 模型训练和比较 ====================
    print("\n【步骤8】模型训练和评估")
    print("-"*50)
    
    if compare_models:
        print("比较多个模型...")
        
        comparator = ModelComparator(
            model_types=['linear_regression', 'random_forest', 'mlp']
        )
        
        comparison_df = comparator.compare(
            X_train, y_train,
            X_test, y_test,
            cv_strategy=cv if use_spatial_cv else None,
            hyperparameter_tuning=hyperparameter_tuning,
            random_state=random_state
        )
        
        print("\n" + "="*70)
        print("模型性能比较")
        print("="*70)
        print(comparison_df.to_string(index=False))
        
        results['model_comparison'] = comparison_df.to_dict()
        
        # 获取最佳模型
        best_model_type, best_trainer = comparator.get_best_model(metric='test_r2')
        
        print(f"\n最佳模型: {best_model_type}")
        
        # 特征重要性
        feature_importance = best_trainer.get_feature_importance()
        if feature_importance is not None:
            print("\nTop 15 重要特征:")
            print(feature_importance.head(15).to_string())
            
            # 检查GNN特征的重要性
            gnn_importance = feature_importance[feature_importance.index.str.startswith('gnn_')]
            if len(gnn_importance) > 0:
                print(f"\nGNN特征重要性 (Top 10):")
                print(gnn_importance.head(10).to_string())
            
            results['feature_importance'] = feature_importance.head(30).to_dict()
        
        results['best_model'] = {
            'type': best_model_type,
            'trainer': best_trainer
        }
        
    else:
        # 只训练一个模型
        print("训练随机森林模型...")
        
        trainer = ModelTrainer(
            model_type='random_forest',
            use_cross_validation=use_spatial_cv,
            cv_strategy=cv if use_spatial_cv else None,
            hyperparameter_tuning=hyperparameter_tuning,
            random_state=random_state
        )
        
        trainer.train(X_train, y_train)
        
        # 在测试集上评估
        test_metrics = trainer.evaluate(X_test, y_test)
        
        print("\n测试集性能:")
        ModelEvaluator.print_metrics(test_metrics)
        
        results['single_model'] = {
            'trainer': trainer,
            'test_metrics': test_metrics
        }
    
    # ==================== 步骤9: 结果总结 ====================
    print("\n" + "="*70)
    print("流程完成！")
    print("="*70)
    
    return results


def demonstrate_gnn_features():
    """
    演示GNN图神经网络特征功能
    """
    print("\n" + "="*70)
    print("GNN图神经网络特征功能演示")
    print("="*70)
    
    # 生成样本数据
    df = generate_sample_data(n_samples=200, random_state=42, add_anomalies=False)
    
    # 1. 图构建演示
    print("\n【1】图构建演示")
    print("-"*50)
    
    # K近邻图
    print("\n构建K近邻图 (K=10)...")
    gnn_knn = GNNSpatialFeatures(
        graph_method='knn',
        k=10,
        distance_method='haversine'
    )
    gnn_knn.build_graph(df, 'latitude', 'longitude')
    
    knn_info = gnn_knn.get_graph_info()
    print(f"K近邻图统计:")
    print(f"  节点数: {knn_info['n_nodes']}")
    print(f"  边数: {knn_info['n_edges']}")
    print(f"  平均度: {knn_info['avg_degree']:.2f}")
    
    # 半径图
    print("\n构建半径图 (半径=1.0km)...")
    gnn_radius = GNNSpatialFeatures(
        graph_method='radius',
        radius=1.0,
        distance_method='haversine'
    )
    gnn_radius.build_graph(df, 'latitude', 'longitude')
    
    radius_info = gnn_radius.get_graph_info()
    print(f"半径图统计:")
    print(f"  节点数: {radius_info['n_nodes']}")
    print(f"  边数: {radius_info['n_edges']}")
    print(f"  平均度: {radius_info['avg_degree']:.2f}")
    
    # 2. 节点特征提取演示
    print("\n【2】节点特征提取演示")
    print("-"*50)
    
    # 使用K近邻图
    gnn = gnn_knn
    extractor = gnn.feature_extractor
    
    # 计算各种节点特征
    degree = extractor.get_degree(weighted=False)
    weighted_degree = extractor.get_degree(weighted=True)
    
    print(f"\n节点度统计:")
    print(f"  平均度: {np.mean(degree):.2f}")
    print(f"  最大度: {np.max(degree)}")
    print(f"  最小度: {np.min(degree)}")
    print(f"  孤立节点数: {np.sum(degree == 0)}")
    
    # 尝试计算其他特征
    try:
        clustering = extractor.get_local_clustering_coefficient()
        print(f"\n局部聚类系数:")
        print(f"  平均值: {np.mean(clustering):.4f}")
        print(f"  中位数: {np.median(clustering):.4f}")
    except:
        pass
    
    # 3. 邻域聚合演示
    print("\n【3】邻域聚合演示")
    print("-"*50)
    
    aggregator = gnn.aggregator
    
    # 准备用于聚合的特征
    agg_features = df[['area', 'rooms', 'rent_price']].values
    
    # 执行多层聚合
    print("\n执行2层邻域聚合...")
    multi_layer_results = aggregator.multi_layer_aggregation(
        agg_features,
        n_layers=2,
        aggregation_types=['mean', 'max'],
        use_weights=True
    )
    
    print(f"\n聚合结果形状:")
    for key, values in multi_layer_results.items():
        print(f"  {key}: {values.shape}")
    
    # 4. 空间自相关演示
    print("\n【4】空间自相关演示")
    print("-"*50)
    
    rent_values = df['rent_price'].values
    
    try:
        global_moran, local_moran = aggregator.compute_spatial_autocorrelation(
            rent_values, method='moran'
        )
        
        print(f"\n莫兰指数 (Moran's I):")
        print(f"  全局莫兰指数: {global_moran:.4f}")
        print(f"  局部莫兰指数范围: [{np.min(local_moran):.4f}, {np.max(local_moran):.4f}]")
        
        # 解释莫兰指数
        if global_moran > 0.2:
            print(f"  解释: 存在正空间自相关（相似租金的房源倾向于聚集）")
        elif global_moran < -0.2:
            print(f"  解释: 存在负空间自相关（相似租金的房源倾向于分散）")
        else:
            print(f"  解释: 空间自相关性较弱")
    except:
        print("空间自相关计算失败")
    
    # 5. 完整GNN特征生成演示
    print("\n【5】完整GNN特征生成演示")
    print("-"*50)
    
    # 分离目标变量
    X = df.drop('rent_price', axis=1)
    y = df['rent_price']
    
    # 生成所有GNN特征
    print("\n生成所有GNN特征...")
    X_with_gnn = gnn.generate_all_features(
        X,
        target_col='rent_price',
        feature_cols=['area', 'rooms', 'bathrooms', 'floor'],
        lat_col='latitude',
        lon_col='longitude',
        include_graph_features=True,
        include_neighborhood_agg=True,
        include_spatial_autocorrelation=True,
        n_agg_layers=2
    )
    
    # 查看结果
    gnn_features = [col for col in X_with_gnn.columns if col.startswith('gnn_')]
    print(f"\n生成的GNN特征数: {len(gnn_features)}")
    print(f"\nGNN特征列表:")
    for feat in gnn_features:
        print(f"  - {feat}")
    
    print(f"\n最终特征数: {len(X_with_gnn.columns)}")


def demonstrate_anomaly_correction():
    """
    演示异常样本检测与修正功能
    """
    print("\n" + "="*70)
    print("异常样本检测与修正功能演示")
    print("="*70)
    
    # 生成包含异常的样本数据
    print("\n生成包含异常的样本数据...")
    df = generate_sample_data(n_samples=500, random_state=42, add_anomalies=True)
    
    print(f"样本数量: {len(df)}")
    print(f"特征列: {list(df.columns)}")
    
    # 1. 优质地段识别演示
    print("\n【1】优质地段识别演示")
    print("-"*50)
    
    # 生成POI数据
    print("生成POI数据...")
    poi_manager = POIManager()
    poi_manager.generate_sample_pois(
        center_lat=df['latitude'].mean(),
        center_lon=df['longitude'].mean(),
        radius=0.15,
        poi_types=['subway', 'school', 'hospital', 'mall', 'park'],
        count_per_type=20
    )
    
    # 创建优质地段识别器
    location_identifier = PremiumLocationIdentifier(
        poi_manager=poi_manager,
        distance_thresholds=ANOMALY_CONFIG["premium_distance_thresholds"]
    )
    
    # 识别优质地段
    print("\n识别优质地段...")
    df_with_premium = location_identifier.identify_premium_locations(
        df, 'latitude', 'longitude'
    )
    
    # 统计优质地段
    premium_cols = [col for col in df_with_premium.columns 
                   if col.startswith('is_') and col.endswith('_premium')]
    
    print(f"\n优质地段统计:")
    for col in premium_cols:
        count = df_with_premium[col].sum()
        print(f"  {col}: {count} 个样本")
    
    if 'is_premium_location' in df_with_premium.columns:
        total_premium = df_with_premium['is_premium_location'].sum()
        print(f"\n总优质地段样本: {total_premium} 个 ({total_premium/len(df)*100:.1f}%)")
    
    # 2. 价格偏差分析演示
    print("\n【2】价格偏差分析演示")
    print("-"*50)
    
    # 准备特征
    feature_cols = ['area', 'rooms', 'bathrooms', 'floor', 'total_floors',
                   'building_age', 'latitude', 'longitude']
    
    # 创建价格偏差分析器
    price_analyzer = PriceDeviationAnalyzer(
        model_type='random_forest',
        random_state=42
    )
    
    # 拟合模型
    print("拟合价格预测模型...")
    X = df[feature_cols].copy()
    y = df['rent_price']
    price_analyzer.fit(X, y, feature_cols)
    
    # 计算偏差
    print("计算价格偏差...")
    deviation_df = price_analyzer.calculate_deviation(X, y)
    
    print(f"\n价格偏差统计:")
    print(f"  平均偏差: {deviation_df['rent_deviation'].mean():.2f} 元")
    print(f"  平均偏差百分比: {deviation_df['rent_deviation_pct'].mean():.2f}%")
    print(f"  最大负偏差: {deviation_df['rent_deviation'].min():.2f} 元")
    print(f"  最大正偏差: {deviation_df['rent_deviation'].max():.2f} 元")
    
    # 找出异常低价样本
    low_price_mask = deviation_df['rent_deviation_pct'] < -30
    low_price_count = low_price_mask.sum()
    print(f"\n异常低价样本（低于预期30%）: {low_price_count} 个")
    
    if low_price_count > 0:
        print("\n异常低价样本示例:")
        sample_low = deviation_df[low_price_mask].head(3)
        for idx, row in sample_low.iterrows():
            print(f"  索引 {idx}: 实际租金={row['actual_rent']:.0f}元, "
                  f"预期租金={row['expected_rent']:.0f}元, "
                  f"偏差={row['rent_deviation_pct']:.1f}%")
    
    # 3. 面积异常检测演示
    print("\n【3】面积异常检测演示")
    print("-"*50)
    
    # 创建面积异常检测器
    area_detector = AreaAnomalyDetector(
        iqr_factor=1.5,
        zscore_threshold=3.0
    )
    
    # 拟合（按区域和房间数分组）
    print("拟合面积统计模型（按区域分组）...")
    area_detector.fit(
        df,
        area_col='area',
        group_cols=['district', 'rooms']
    )
    
    # 检测面积异常
    print("检测面积异常...")
    area_anomalies = []
    for idx, row in df.iterrows():
        area_value = row['area']
        if pd.isna(area_value):
            continue
        
        # 尝试按区域分组
        group_key = None
        if 'district' in row.index and pd.notna(row['district']):
            group_key = f'district_{row["district"]}'
        
        is_anomaly, deviation, deviation_pct, method = \
            area_detector.detect_area_anomaly(area_value, group_key)
        
        if is_anomaly:
            area_anomalies.append({
                'index': idx,
                'area': area_value,
                'deviation': deviation,
                'deviation_pct': deviation_pct,
                'method': method
            })
    
    print(f"\n检测到面积异常: {len(area_anomalies)} 个")
    
    if area_anomalies:
        print("\n面积异常示例:")
        for anomaly in area_anomalies[:3]:
            print(f"  索引 {anomaly['index']}: 面积={anomaly['area']:.1f}㎡, "
                  f"偏差={anomaly['deviation_pct']:.1f}%, 检测方法={anomaly['method']}")
    
    # 4. 相似房源查找演示
    print("\n【4】相似房源查找演示")
    print("-"*50)
    
    # 创建相似房源查找器
    similar_finder = SimilarHouseFinder(
        n_neighbors=10,
        distance_metric='euclidean'
    )
    
    # 拟合
    print("拟合相似房源查找器...")
    similar_finder.fit(
        df,
        rent_col='rent_price',
        feature_cols=['area', 'rooms', 'bathrooms', 'floor', 'latitude', 'longitude']
    )
    
    # 查找一个异常样本的相似房源
    if low_price_count > 0:
        anomaly_idx = deviation_df[low_price_mask].index[0]
        sample_row = df.loc[anomaly_idx]
        
        print(f"\n查找索引 {anomaly_idx} 的相似房源...")
        print(f"  该房源: 面积={sample_row['area']:.1f}㎡, "
              f"房间数={sample_row['rooms']}, 租金={sample_row['rent_price']:.0f}元")
        
        pred_rent, similar_indices, similar_rents = similar_finder.predict_by_similar(
            sample_row,
            method='weighted_distance'
        )
        
        print(f"\n找到 {len(similar_indices)} 个相似房源:")
        print(f"  相似房源租金范围: [{similar_rents.min():.0f}, {similar_rents.max():.0f}] 元")
        print(f"  相似房源平均租金: {similar_rents.mean():.0f} 元")
        print(f"  预测租金（加权平均）: {pred_rent:.0f} 元")
        print(f"  实际租金: {sample_row['rent_price']:.0f} 元")
        print(f"  建议修正幅度: {(pred_rent - sample_row['rent_price']):.0f} 元")
    
    # 5. 完整异常检测与修正演示
    print("\n【5】完整异常检测与修正演示")
    print("-"*50)
    
    # 创建完整的异常修正器
    print("初始化完整异常检测与修正模块...")
    anomaly_corrector = PremiumLocationAnomalyCorrector(
        poi_manager=poi_manager,
        random_state=42
    )
    
    # 拟合并检测
    print("\n拟合模型并检测异常...")
    anomaly_corrector.fit(
        df,
        rent_col='rent_price',
        area_col='area',
        lat_col='latitude',
        lon_col='longitude',
        feature_cols=feature_cols,
        group_cols=['district', 'rooms']
    )
    
    # 检测异常
    reports = anomaly_corrector.detect_and_analyze(
        df,
        rent_col='rent_price',
        area_col='area',
        lat_col='latitude',
        lon_col='longitude',
        only_premium=True
    )
    
    # 打印摘要
    print("\n" + "-"*50)
    anomaly_corrector.print_summary(reports)
    
    # 显示详细的异常报告
    anomaly_reports = [r for r in reports if r.is_anomaly]
    if anomaly_reports:
        print(f"\n异常报告详情 (前5个):")
        for report in anomaly_reports[:5]:
            print(f"\n  索引 {report.index}:")
            print(f"    异常类型: {report.anomaly_type.value}")
            print(f"    异常分数: {report.anomaly_score:.2f}")
            print(f"    实际租金: {report.actual_rent:.0f} 元")
            print(f"    预期租金: {report.expected_rent:.0f} 元")
            print(f"    租金偏差: {report.rent_deviation_pct:.1f}%")
            if report.area_deviation_pct:
                print(f"    面积偏差: {report.area_deviation_pct:.1f}%")
            print(f"    建议行动: {report.suggested_action.value}")
            print(f"    原因: {report.reasoning}")
    
    # 执行修正
    print("\n执行修正...")
    df_corrected, correction_df = anomaly_corrector.correct_anomalies(
        df, reports
    )
    
    if len(correction_df) > 0:
        print(f"\n修正记录:")
        print(correction_df.to_string())


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='城市租金预测机器学习项目 (v2.0)')
    parser.add_argument('--mode', type=str, default='full',
                        choices=['full', 'preprocessing', 'spatial_features', 
                                'spatial_cv', 'gnn_features', 'anomaly_correction'],
                        help='运行模式: full(完整流程), preprocessing(预处理演示), '
                             'spatial_features(空间特征演示), spatial_cv(空间CV演示), '
                             'gnn_features(GNN特征演示), anomaly_correction(异常修正演示)')
    parser.add_argument('--samples', type=int, default=1000,
                        help='样本数量')
    parser.add_argument('--no-spatial-features', action='store_true',
                        help='不使用空间特征')
    parser.add_argument('--no-gnn-features', action='store_true',
                        help='不使用GNN特征')
    parser.add_argument('--no-anomaly-correction', action='store_true',
                        help='不使用异常修正')
    parser.add_argument('--no-spatial-cv', action='store_true',
                        help='不使用空间交叉验证')
    parser.add_argument('--compare-models', action='store_true', default=True,
                        help='比较多个模型')
    parser.add_argument('--hyperparameter-tuning', action='store_true',
                        help='进行超参数调优')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(args.seed)
    
    # 根据模式运行
    if args.mode == 'preprocessing':
        demonstrate_preprocessing()
    
    elif args.mode == 'spatial_features':
        demonstrate_spatial_features()
    
    elif args.mode == 'spatial_cv':
        demonstrate_spatial_cv()
    
    elif args.mode == 'gnn_features':
        demonstrate_gnn_features()
    
    elif args.mode == 'anomaly_correction':
        demonstrate_anomaly_correction()
    
    else:  # full mode
        # 生成数据
        print(f"生成 {args.samples} 个样本数据（包含异常样本）...")
        df = generate_sample_data(
            n_samples=args.samples, 
            random_state=args.seed,
            add_anomalies=True
        )
        
        # 运行完整流程
        results = run_full_pipeline(
            df,
            target_col='rent_price',
            lat_col='latitude',
            lon_col='longitude',
            use_spatial_features=not args.no_spatial_features,
            use_gnn_features=GNN_CONFIG["enabled"] and not args.no_gnn_features,
            use_anomaly_correction=ANOMALY_CONFIG["enabled"] and not args.no_anomaly_correction,
            use_spatial_cv=not args.no_spatial_cv,
            compare_models=args.compare_models,
            hyperparameter_tuning=args.hyperparameter_tuning,
            random_state=args.seed
        )
        
        return results


if __name__ == '__main__':
    main()
