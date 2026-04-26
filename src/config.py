import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent

# 数据目录
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# 模型目录
MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"

# 确保目录存在
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, RESULT_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# 数据配置
DATA_CONFIG = {
    "target_column": "rent_price",
    "location_columns": ["latitude", "longitude"],
    "categorical_columns": ["district", "decoration", "building_type", "orientation"],
    "numerical_columns": ["area", "rooms", "bathrooms", "floor", "total_floors", "building_age"],
    "poi_types": ["subway", "school", "hospital", "mall", "park", "restaurant"],
    "poi_distance_columns": ["distance_to_subway", "distance_to_school", "distance_to_hospital", 
                              "distance_to_mall", "distance_to_park", "distance_to_restaurant"],
}

# 预处理配置
PREPROCESSING_CONFIG = {
    "missing_values": {
        "strategy": "multiple",  # multiple, mean, median, mode
        "numerical_strategy": "median",
        "categorical_strategy": "mode",
        "knn_neighbors": 5,
    },
    "outliers": {
        "method": "iqr",  # iqr, zscore, isolation_forest
        "iqr_factor": 1.5,
        "zscore_threshold": 3,
        "contamination": 0.05,
        "columns": ["area", "rent_price", "rooms", "floor"],
    },
    "categorical_encoding": {
        "method": "target",  # onehot, target, label, frequency
        "target_encoding_smoothing": 10,
    },
    "feature_scaling": {
        "method": "standard",  # standard, minmax, robust
    },
}

# 模型配置
MODEL_CONFIG = {
    "linear_regression": {
        "params": {
            "fit_intercept": True,
            "normalize": False,
        },
        "param_grid": {
            "fit_intercept": [True, False],
        }
    },
    "random_forest": {
        "params": {
            "n_estimators": 100,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "random_state": 42,
        },
        "param_grid": {
            "n_estimators": [50, 100, 200],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        }
    },
    "mlp": {
        "params": {
            "hidden_layer_sizes": (100, 50),
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.0001,
            "learning_rate": "constant",
            "max_iter": 500,
            "random_state": 42,
        },
        "param_grid": {
            "hidden_layer_sizes": [(50,), (100,), (100, 50), (200, 100)],
            "activation": ["relu", "tanh"],
            "alpha": [0.0001, 0.001, 0.01],
            "learning_rate": ["constant", "adaptive"],
        }
    },
}

# 交叉验证配置
CV_CONFIG = {
    "method": "spatial_block",  # spatial_block, spatial_kfold, standard_kfold, time_series
    "n_splits": 5,
    "spatial_block_size": 0.05,  # 地理块大小（度）
    "buffer_radius": 0.02,  # 缓冲区半径（度），用于避免数据泄露
    "shuffle": True,
    "random_state": 42,
    "metrics": ["mae", "mse", "rmse", "r2"],
}

# 训练配置
TRAINING_CONFIG = {
    "test_size": 0.2,
    "validation_size": 0.2,
    "use_cross_validation": True,
    "hyperparameter_tuning": True,
    "tuning_method": "grid_search",  # grid_search, random_search
    "n_iter": 50,  # 仅用于 random_search
    "save_models": True,
    "save_predictions": True,
    "feature_importance": True,
}
