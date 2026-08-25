# -*- coding: utf-8 -*-
"""
preprocess_nyc.py —— NYC TLC 真实数据 → 仿真环境参数（§2 数据层）
=================================================================

输入（用户手动下载放入 data/raw/，见 server_runbook §2）：
    yellow_tripdata_2024-01.parquet   ~50MB，约 290 万行

输出 data/processed/zone_rates.json：
    zone_rates          每 zone 高峰时段的订单到达率 λ（单/分钟，泊松参数）
    zone_distances_min  zone 两两间行车时间（分钟）——直接就是环境的 eta 单位
    zone_fares          zone 两两间的中位数真实票价（美元）
    meta                数据来源、高峰小时、清洗口径（可追溯性）

💡 D0-P2-14 距离矩阵的来源升级（对计划文档 §2.3 的偏离）：
    原计划用 taxi_zone_lookup 的质心经纬度算 haversine。实查发现两个问题：
    ① lookup CSV 只有 LocationID/Borough/Zone 名字，**根本没有坐标**
      （坐标在 shapefile 里，还得引入 pyshp/geopandas 依赖）；
    ② 就算算了直线距离，也要再乘个系数折算行车时间——两层近似。
    而 parquet 本身就有几百万条真实行程：每对 OD 的 **trip 时长中位数**
    就是现成的、经历过的真实行车时间。零额外依赖、零近似层，
    还顺手把「费用矩阵」也用真实 OD 中位数票价解决了。
    （教训：引用外部数据前先打开实物看字段——和 P1 的 OptiBench 605≠816 同款教训）

清洗口径（写在 meta 里供面试追问）：
    - 只留 2024-01 内、时长 (0,120] 分钟、距离 (0,100] 英里、fare>0 的行程
    - λ 用「当月该 zone 该小时总单数 ÷ 31 天 ÷ 60 分钟」——月度平均的小时粒度到达率
    - episode 取全局最热的一小时（晚高峰），各 zone 用该小时的 λ

--synthetic 模式：无原始数据时的结构等价替代（D0-P2-4 解耦决策），
    参数化造一份 schema 完全相同的 json，让下游全链路随时可跑。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np                                          # noqa: E402
from configs import pipeline_config as cfg                  # noqa: E402


# ---------------------------------------------------------------------------
# 合成模式（开发期解耦用）
# ---------------------------------------------------------------------------

def build_synthetic() -> dict:
    """schema 与真实输出完全一致的合成参数。
    构造思路不是乱造数字，而是模拟真实的空间结构：
    zone 撒在 4km×4km 网格上（曼哈顿核心区尺度——Top10 热区间实际距离），
    行车时间=欧氏距离÷车速，票价=起步价+单价×距离+噪声——保证
    『远区贵、近区便宜』的经济结构成立，reward 的权衡逻辑在合成数据上就有意义。

    🔧 首版踩坑（DEVLOG D0-P2-16）：最初用 12km 网格 + 每 zone λ∈[0.15,0.45]，
       基线完成率只有 6%——行车 15-40 分钟 vs 订单 3-8 分钟取消，物理不可服务；
       且总需求 3 单/分钟远超 5 车运力 0.35 单/分钟。修正：
       ① 网格缩到 4km（热区间真实尺度）；② λ 归一化到 target_demand_per_step。"""
    rng = np.random.default_rng(cfg.DEFAULT_DATA.top_zones)   # 固定种子→可复现
    n = cfg.DEFAULT_DATA.top_zones
    speed_kmh = 25.0                                    # 曼哈顿平均车速的经验值

    pts = rng.uniform(0, 4, size=(n, 2))                # zone 质心坐标(km)
    dist_km = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    dist_min = np.ceil(dist_km / speed_kmh * 60).astype(int)
    np.fill_diagonal(dist_min, 0)

    fares = np.round(3.0 + 1.5 * dist_km + rng.normal(0, 0.5, (n, n)), 1)
    fares = np.clip(fares, 3.0, None)                   # NYC 起步价 $3.00（2024 口径）
    np.fill_diagonal(fares, 0.0)

    # 需求：按随机权重分配目标总量（权重本身也有结构：热点更高）
    w = rng.uniform(0.5, 1.5, size=n)
    lam = w / w.sum() * cfg.DEFAULT_DATA.target_demand_per_step
    rates = {str(z): round(float(v), 4) for z, v in enumerate(lam)}

    return {
        "meta": {"source": "synthetic", "hour": None,
                 "note": "合成参数，仅用于链路联调；正式结果必须用真实数据重跑"},
        "zone_rates": rates,
        "zone_distances_min": dist_min.tolist(),
        "zone_fares": fares.tolist(),
    }


# ---------------------------------------------------------------------------
# 真实 NYC TLC 数据处理
# ---------------------------------------------------------------------------

def build_from_nyc() -> dict:
    import pandas as pd                                  # 延迟导入：合成模式无需 pandas

    raw = cfg.RAW_DIR / cfg.DEFAULT_DATA.yellow_parquet
    if not raw.exists():
        raise FileNotFoundError(
            f"找不到 {raw}。请手动下载后放入（见 docs/server_runbook.md §2）：\n"
            "  https://d37ci6vzurychx.cloudfront.net/trip-data/"
            f"{cfg.DEFAULT_DATA.yellow_parquet}")

    print(f"读取 {raw.name} ...")
    df = pd.read_parquet(raw, columns=["tpep_pickup_datetime", "tpep_dropoff_datetime",
                                       "PULocationID", "DOLocationID",
                                       "trip_distance", "fare_amount"])
    n_raw = len(df)
    print(f"  原始行数: {n_raw:,}")

    # ---- 清洗：脏数据不清理，中位数都会被拖歪 ----
    df["duration_min"] = (df["tpep_dropoff_datetime"]
                          - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    mask = (
        (df["duration_min"] > 0) & (df["duration_min"] <= 120) &
        (df["trip_distance"] > 0) & (df["trip_distance"] <= 100) &
        (df["fare_amount"] > 0)
    )
    df = df[mask]
    print(f"  清洗后行数: {len(df):,} (剔除越界脏数据 {n_raw - len(df):,} 条)")

    # ---- Top-N 热点 pickup zone ----
    n_top = cfg.DEFAULT_DATA.top_zones
    top = df["PULocationID"].value_counts().head(n_top)
    zones = top.index.tolist()
    zone_map = {z: i for i, z in enumerate(zones)}       # 真 LocationID → 0..9
    cov = top.sum() / len(df)
    print(f"  Top{n_top} zones (LocationID): {zones}")
    print(f"  覆盖全部订单的 {cov:.1%}")

    sub = df[df["PULocationID"].isin(zones) &
             df["DOLocationID"].isin(zones)].copy()
    sub["pu"] = sub["PULocationID"].map(zone_map)
    sub["do_"] = sub["DOLocationID"].map(zone_map)

    # ---- 泊松 λ：zone × hour → 单/分钟 ----
    sub["hour"] = sub["tpep_pickup_datetime"].dt.hour
    days = cfg.DEFAULT_DATA.days_in_month
    zh = sub.groupby(["pu", "hour"]).size().unstack(fill_value=0) / days / 60.0
    peak_hour = int(zh.sum(axis=0).idxmax())             # 全局最热的小时 = episode 场景

    # 💡 D0-P2-16 需求-运力配平：真实热区高峰 λ 总量远超 5 车运力，
    # 直接用会让 95% 订单注定超时、reward 无区分度。保留各 zone 的相对份额，
    # 把总量缩放到 target_demand_per_step——「相对热度」是数据里真实的部分，
    # 「绝对总量」是车队规模决定的仿真设定，两者分开处理才既真实又可学。
    raw_rates = {z: float(zh.loc[z, peak_hour]) for z in range(n_top)}
    raw_total = sum(raw_rates.values())
    scale = cfg.DEFAULT_DATA.target_demand_per_step / max(raw_total, 1e-9)
    rates = {str(z): round(v * scale, 4) for z, v in raw_rates.items()}
    print(f"  高峰小时: {peak_hour}:00")
    print(f"  原始λ总量={raw_total:.3f}/min → 配平后={sum(rates.values()):.3f}/min "
          f"(scale={scale:.4f}, 见 DEVLOG D0-P2-16)")

    # ---- OD 中位数矩阵：行车时间(分钟) 与 票价(美元) ----
    g = sub.groupby(["pu", "do_"])
    dur_med = g["duration_min"].median().unstack(fill_value=np.nan)
    fare_med = g["fare_amount"].median().unstack(fill_value=np.nan)

    def fill(mat: np.ndarray) -> np.ndarray:
        """稀疏 OD 对的三级回退：对称对 → 行均值 → 全局均值。
        为什么不用 0 兜底：缺失≠免费/瞬时，用统计量填充才不扭曲 reward 结构。"""
        m = mat.copy()
        sym = m.T                                        # 反向 OD 是最好的代理
        m = np.where(np.isnan(m), sym, m)
        row_mean = np.nanmean(m, axis=1, keepdims=True)
        m = np.where(np.isnan(m), row_mean, m)
        glob = np.nanmean(m)
        return np.where(np.isnan(m), glob, m)

    dist_min = fill(dur_med.reindex(index=range(n_top), columns=range(n_top)).values)
    dist_min = np.ceil(np.nan_to_num(dist_min)).astype(int)
    np.fill_diagonal(dist_min, 0)
    fares = fill(fare_med.reindex(index=range(n_top), columns=range(n_top)).values)
    fares = np.round(np.nan_to_num(fares), 1)
    np.fill_diagonal(fares, 0.0)
    print(f"  距离矩阵(min) 对角线检查: {np.diag(dist_min)[:3]} ...")
    print(f"  票价矩阵($) 首行: {fares[0]}")

    return {
        "meta": {"source": "nyc_tlc_yellow_2024_01", "hour": peak_hour,
                 "top_zone_ids": [int(z) for z in zones],
                 "coverage": round(float(cov), 4),
                 "clean_rows": int(len(df)),
                 "raw_rows": int(n_raw),
                 "raw_lambda_total": round(raw_total, 4),
                 "demand_scale": round(scale, 6),
                 "note": "λ=月度平均小时到达率(单/分钟); 距离=OD时长中位数(分钟); "
                         "票价=OD fare_amount 中位数($)"},
        "zone_rates": rates,
        "zone_distances_min": dist_min.tolist(),
        "zone_fares": fares.tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true",
                    help="跳过真实数据，生成结构等价的合成参数（链路联调用）")
    args = ap.parse_args()

    data = build_synthetic() if args.synthetic else build_from_nyc()
    cfg.ensure_dirs()
    out = cfg.PROCESSED_DIR / "zone_rates.json"
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    src = data["meta"]["source"]
    print(f"\n✅ 仿真参数已写入 {out} (source={src})")
    print("   下一步: python baselines/run_baseline.py --episodes 20")


if __name__ == "__main__":
    main()
