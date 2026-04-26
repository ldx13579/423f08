"""
城市租金预测机器学习项目
=========================

本项目实现了一个完整的城市租金预测模型，包括：
1. 数据预处理（缺失值、异常值、类别编码）
2. 空间特征构造（POI距离、密度特征）
3. 模型对比（线性回归、随机森林、MLP）
4. 基于地理位置的交叉验证（避免数据泄露）

使用方法：
    python main.py --config config.yaml
    或直接运行本文件查看示例

作者：ML Team
版本：1.0.0
"""

import argparse
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

from src.config import (
    DATA_CONFIG, PREPROCESSING_CONFIG, MODEL_CONFIG, 
    CV_CONFIG, TRAINING_CONFIG
)
from src.preprocessing import DataPreprocessor, MissingValueHandler, OutlierDetector
from src.spatial_features import (
    SpatialFeatureEngineer, POIManager, GeoHashEncoder, DistanceCalculator
)
from src.models import ModelComparator, ModelTrainer, ModelEvaluator, ModelFactory
from src.spatial_cv import (
    SpatialCVFactory, SpatialBlockCV, SpatialKFoldCV, 
    LeaveOneRegionOutCV, DataLeakageChecker
)


def generate_sample_data(
    n_samples: int = 1000,
    random_state: int = 42
) -> pd.DataFrame:
    """
    生成样本数据用于演示
    
    Args:
        n_samples: 样本数量
        random_state: 随机种子
    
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
        use_spatial_cv: 是否使用空间交叉验证
        compare_models: 是否比较多个模型
        hyperparameter_tuning: 是否进行超参数调优
        random_state: 随机种子
    
    Returns:
        包含所有结果的字典
    """
    print("\n" + "="*70)
    print("城市租金预测 - 完整机器学习流程")
    print("="*70)
    
    results = {}
    
    # ==================== 步骤1: 数据准备 ====================
    print("\n【步骤1】数据准备")
    print("-"*50)
    
    # 分离特征和目标变量
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    print(f"样本数量: {len(X)}")
    print(f"特征数量: {len(X.columns)}")
    print(f"目标变量: {target_col}")
    print(f"特征列: {list(X.columns)}")
    
    # ==================== 步骤2: 空间特征构造 ====================
    if use_spatial_features:
        print("\n【步骤2】空间特征构造")
        print("-"*50)
        
        # 生成POI数据
        print("生成POI数据...")
        poi_manager = POIManager()
        poi_manager.generate_sample_pois(
            center_lat=X[lat_col].mean(),
            center_lon=X[lon_col].mean(),
            radius=0.15,
            poi_types=DATA_CONFIG["poi_types"],
            count_per_type=30
        )
        
        print(f"生成POI类型: {poi_manager.get_all_poi_types()}")
        
        # 构造空间特征
        print("构造空间特征...")
        spatial_engineer = SpatialFeatureEngineer(
            poi_manager=poi_manager,
            distance_method='haversine',
            distance_unit='km'
        )
        
        X_with_spatial = spatial_engineer.calculate_all_spatial_features(
            X,
            poi_types=poi_manager.get_all_poi_types(),
            lat_col=lat_col,
            lon_col=lon_col,
            top_k=3,
            density_radius=1.0
        )
        
        print(f"添加空间特征后: {len(X_with_spatial.columns)} 列")
        print(f"新增加的空间特征: {list(set(X_with_spatial.columns) - set(X.columns))}")
        
        X = X_with_spatial
    
    # ==================== 步骤3: 数据预处理 ====================
    print("\n【步骤3】数据预处理")
    print("-"*50)
    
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
    
    # ==================== 步骤4: 数据集划分 ====================
    print("\n【步骤4】数据集划分")
    print("-"*50)
    
    from sklearn.model_selection import train_test_split
    
    # 注意：对于空间数据，这里的划分只是初步的，真正的验证应该使用空间交叉验证
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=TRAINING_CONFIG["test_size"], 
        random_state=random_state
    )
    
    print(f"训练集大小: {len(X_train)}")
    print(f"测试集大小: {len(X_test)}")
    
    # ==================== 步骤5: 交叉验证策略 ====================
    print("\n【步骤5】交叉验证策略")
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
    
    # ==================== 步骤6: 模型训练和比较 ====================
    print("\n【步骤6】模型训练和评估")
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
            print("\nTop 10 重要特征:")
            print(feature_importance.head(10).to_string())
            results['feature_importance'] = feature_importance.head(20).to_dict()
        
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
    
    # ==================== 步骤7: 结果总结 ====================
    print("\n" + "="*70)
    print("流程完成！")
    print("="*70)
    
    return results


def demonstrate_preprocessing():
    """
    演示数据预处理功能
    """
    print("\n" + "="*70)
    print("数据预处理功能演示")
    print("="*70)
    
    # 生成样本数据
    df = generate_sample_data(n_samples=500, random_state=42)
    
    print("\n原始数据形状:", df.shape)
    print("\n缺失值统计:")
    print(df.isnull().sum())
    
    # 1. 缺失值处理演示
    print("\n【1】缺失值处理演示")
    print("-"*50)
    
    missing_handler = MissingValueHandler({
        "strategy": "multiple",
        "numerical_strategy": "median",
        "categorical_strategy": "mode"
    })
    
    df_filled = missing_handler.fit_transform(df)
    print(f"处理后缺失值: {df_filled.isnull().sum().sum()}")
    
    # 2. 异常值检测演示
    print("\n【2】异常值检测演示")
    print("-"*50)
    
    outlier_detector = OutlierDetector({
        "method": "iqr",
        "iqr_factor": 1.5,
        "columns": ["area", "rent_price", "rooms"]
    })
    
    outlier_detector.fit(df_filled)
    outlier_mask = outlier_detector.detect(df_filled)
    print(f"检测到 {outlier_mask.sum()} 个异常值")
    
    # 移除异常值
    df_clean, y_clean = outlier_detector.remove_outliers(
        df_filled, df_filled.get('rent_price')
    )
    print(f"移除异常值后: {len(df_clean)} 个样本")
    
    # 3. 类别编码演示
    print("\n【3】类别编码演示")
    print("-"*50)
    
    encoder = CategoricalEncoder({
        "method": "target",
        "target_encoding_smoothing": 10
    })
    
    # 使用目标编码
    categorical_cols = ['district', 'decoration', 'building_type', 'orientation']
    X = df_clean[categorical_cols + ['area', 'rooms']]
    y = df_clean['rent_price']
    
    X_encoded = encoder.fit_transform(X, y)
    print(f"编码后特征: {list(X_encoded.columns)}")
    print(f"编码后形状: {X_encoded.shape}")
    
    # 4. 特征缩放演示
    print("\n【4】特征缩放演示")
    print("-"*50)
    
    scaler = FeatureScaler({"method": "standard"})
    X_scaled = scaler.fit_transform(X_encoded)
    
    print("缩放后统计:")
    print(X_scaled.describe().loc[['mean', 'std']])


def demonstrate_spatial_features():
    """
    演示空间特征构造功能
    """
    print("\n" + "="*70)
    print("空间特征构造功能演示")
    print("="*70)
    
    # 生成样本数据
    df = generate_sample_data(n_samples=200, random_state=42)
    
    # 1. 距离计算演示
    print("\n【1】距离计算演示")
    print("-"*50)
    
    # 北京两个点的距离
    lat1, lon1 = 39.9042, 116.4074  # 天安门
    lat2, lon2 = 39.9847, 116.3225  # 中关村
    
    haversine_dist = DistanceCalculator.haversine_distance(lat1, lon1, lat2, lon2, 'km')
    euclidean_dist = DistanceCalculator.euclidean_distance(lat1, lon1, lat2, lon2)
    
    print(f"天安门到中关村:")
    print(f"  Haversine距离: {haversine_dist:.2f} km")
    print(f"  欧氏距离: {euclidean_dist:.2f} km")
    
    # 2. POI管理演示
    print("\n【2】POI管理演示")
    print("-"*50)
    
    poi_manager = POIManager()
    poi_manager.generate_sample_pois(
        center_lat=df['latitude'].mean(),
        center_lon=df['longitude'].mean(),
        radius=0.1,
        poi_types=['subway', 'school', 'hospital', 'mall'],
        count_per_type=20
    )
    
    print(f"POI类型: {poi_manager.get_all_poi_types()}")
    print(f"地铁站数量: {len(poi_manager.get_pois_by_type('subway'))}")
    
    # 3. 空间特征工程演示
    print("\n【3】空间特征工程演示")
    print("-"*50)
    
    spatial_engineer = SpatialFeatureEngineer(
        poi_manager=poi_manager,
        distance_method='haversine'
    )
    
    # 为前10个样本计算空间特征
    sample_df = df.head(10)
    df_with_features = spatial_engineer.calculate_all_spatial_features(
        sample_df,
        poi_types=['subway', 'school', 'hospital'],
        lat_col='latitude',
        lon_col='longitude',
        top_k=3,
        density_radius=1.0
    )
    
    # 显示新添加的特征
    new_features = [col for col in df_with_features.columns if col not in sample_df.columns]
    print(f"新添加的空间特征:")
    for feat in new_features:
        print(f"  - {feat}")
    
    # 显示前几个样本的距离特征
    print("\n前5个样本到最近地铁站的距离:")
    distance_cols = [col for col in new_features if 'nearest' in col]
    print(df_with_features[['latitude', 'longitude'] + distance_cols].head())
    
    # 4. GeoHash编码演示
    print("\n【4】GeoHash编码演示")
    print("-"*50)
    
    geohasher = GeoHashEncoder(precision=6)
    
    # 编码几个点
    sample_points = [
        (39.9042, 116.4074, "天安门"),
        (39.9847, 116.3225, "中关村"),
        (39.9153, 116.4038, "故宫"),
    ]
    
    print("GeoHash编码示例:")
    for lat, lon, name in sample_points:
        geohash = geohasher.encode(lat, lon)
        print(f"  {name}: {geohash}")


def demonstrate_spatial_cv():
    """
    演示空间交叉验证功能
    """
    print("\n" + "="*70)
    print("空间交叉验证功能演示")
    print("="*70)
    
    # 生成样本数据
    df = generate_sample_data(n_samples=500, random_state=42)
    X = df.drop('rent_price', axis=1)
    y = df['rent_price']
    
    # 1. 空间块交叉验证演示
    print("\n【1】空间块交叉验证 (SpatialBlockCV)")
    print("-"*50)
    
    block_cv = SpatialBlockCV(
        n_splits=5,
        lat_col='latitude',
        lon_col='longitude',
        block_size=0.05,
        buffer_radius=0.01,
        shuffle=True,
        random_state=42
    )
    
    print(f"折数: {block_cv.get_n_splits()}")
    print(f"每折样本数:")
    
    for fold_idx, (train_idx, val_idx) in enumerate(block_cv.split(X, y)):
        print(f"  Fold {fold_idx}: 训练={len(train_idx)}, 验证={len(val_idx)}")
    
    # 2. 空间K折交叉验证演示
    print("\n【2】空间K折交叉验证 (SpatialKFoldCV)")
    print("-"*50)
    
    kfold_cv = SpatialKFoldCV(
        n_splits=5,
        lat_col='latitude',
        lon_col='longitude',
        buffer_radius=0.01,
        random_state=42
    )
    
    print(f"基于KMeans聚类的空间划分:")
    for fold_idx, (train_idx, val_idx) in enumerate(kfold_cv.split(X, y)):
        print(f"  Fold {fold_idx}: 训练={len(train_idx)}, 验证={len(val_idx)}")
    
    # 3. 留一区域交叉验证演示
    print("\n【3】留一区域交叉验证 (LeaveOneRegionOutCV)")
    print("-"*50)
    
    if 'district' in X.columns:
        region_cv = LeaveOneRegionOutCV(
            region_col='district',
            lat_col='latitude',
            lon_col='longitude'
        )
        
        print(f"按行政区划分 ({X['district'].nunique()} 个区域):")
        for fold_idx, (train_idx, val_idx) in enumerate(region_cv.split(X, y)):
            print(f"  Fold {fold_idx}: 训练={len(train_idx)}, 验证={len(val_idx)}")
    
    # 4. 数据泄露检测演示
    print("\n【4】数据泄露检测")
    print("-"*50)
    
    # 比较空间CV和标准CV的泄露情况
    from sklearn.model_selection import KFold
    
    standard_cv = KFold(n_splits=5, shuffle=True, random_state=42)
    
    checker = DataLeakageChecker(
        lat_col='latitude',
        lon_col='longitude',
        distance_threshold=0.01
    )
    
    print("\n标准K折交叉验证泄露检测:")
    standard_leakage = checker.check_cv_leakage(X, standard_cv, y)
    DataLeakageChecker.print_leakage_report(standard_leakage)
    
    print("\n空间块交叉验证泄露检测:")
    spatial_leakage = checker.check_cv_leakage(X, block_cv, y)
    DataLeakageChecker.print_leakage_report(spatial_leakage)


def main():
    """
    主函数
    """
    parser = argparse.ArgumentParser(description='城市租金预测机器学习项目')
    parser.add_argument('--mode', type=str, default='full',
                        choices=['full', 'preprocessing', 'spatial_features', 'spatial_cv'],
                        help='运行模式: full(完整流程), preprocessing(预处理演示), spatial_features(空间特征演示), spatial_cv(空间CV演示)')
    parser.add_argument('--samples', type=int, default=1000,
                        help='样本数量')
    parser.add_argument('--no-spatial-features', action='store_true',
                        help='不使用空间特征')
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
    
    else:  # full mode
        # 生成数据
        print(f"生成 {args.samples} 个样本数据...")
        df = generate_sample_data(n_samples=args.samples, random_state=args.seed)
        
        # 运行完整流程
        results = run_full_pipeline(
            df,
            target_col='rent_price',
            lat_col='latitude',
            lon_col='longitude',
            use_spatial_features=not args.no_spatial_features,
            use_spatial_cv=not args.no_spatial_cv,
            compare_models=args.compare_models,
            hyperparameter_tuning=args.hyperparameter_tuning,
            random_state=args.seed
        )
        
        return results


if __name__ == '__main__':
    main()
