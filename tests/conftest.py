# -*- coding: utf-8 -*-
"""
conftest.py —— pytest 共享夹具
合成仿真参数只造一次（module 级缓存），所有测试共享同一份数据文件。
用 --synthetic 同款函数生成，保证「测试数据」和「联调数据」同源。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="session")
def synthetic_data_path(tmp_path_factory) -> Path:
    """生成一份合成 zone_rates.json，返回路径。
    session 级：整个测试进程只写一次磁盘。"""
    from data.preprocess_nyc import build_synthetic

    path = tmp_path_factory.mktemp("simdata") / "zone_rates.json"
    path.write_text(__import__("json").dumps(build_synthetic()), encoding="utf-8")
    return path


@pytest.fixture()
def env(synthetic_data_path):
    """每个测试一个全新环境实例（不共享状态）。"""
    from env.light_dispatch_env import LightDispatchEnv

    return LightDispatchEnv(data_path=str(synthetic_data_path))
